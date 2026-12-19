/* Copyright 2025 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/pjrt/thread_pool_async_work_runner.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "tsl/platform/unbounded_work_queue.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla {

BoundedAsyncWorkRunner::BoundedAsyncWorkRunner(
    tsl::Env* env, absl::string_view name, int max_threads,
    const tsl::ThreadOptions& thread_options)
    : env_(env),
      name_(name),
      max_threads_(max_threads),
      thread_options_(thread_options) {
  CHECK(env_ != nullptr);
  CHECK_GT(max_threads_, 0);
}

BoundedAsyncWorkRunner::~BoundedAsyncWorkRunner() {
  std::vector<std::unique_ptr<tsl::Thread>> threads_to_join;
  {
    absl::MutexLock lock(mu_);
    mu_.Await(absl::Condition(this, &BoundedAsyncWorkRunner::IsIdle));
    stopped_ = true;
    threads_to_join.swap(threads_);
  }
  threads_to_join.clear();
}

void BoundedAsyncWorkRunner::Execute(Task task) {
  CHECK(task != nullptr);
  absl::MutexLock lock(mu_);
  CHECK(!stopped_);
  queue_.push_back(std::move(task));
  if (threads_.size() < static_cast<size_t>(max_threads_) &&
      threads_.size() < queue_.size() + static_cast<size_t>(num_active_)) {
    threads_.emplace_back(
        env_->StartThread(thread_options_, name_, [this]() { WorkerLoop(); }));
  }
}

void BoundedAsyncWorkRunner::WorkerLoop() {
  while (true) {
    {
      Task task;
      {
        absl::MutexLock lock(mu_);
        mu_.Await(
            absl::Condition(this, &BoundedAsyncWorkRunner::HasWorkOrStopped));
        if (stopped_) {
          return;
        }
        task = std::move(queue_.front());
        queue_.pop_front();
        ++num_active_;
      }
      std::move(task)();
    }  // Destroy `task` and its captures before decrementing `num_active_`.
    absl::MutexLock lock(mu_);
    --num_active_;
  }
}

ThreadPoolAsyncWorkRunner::ThreadPoolAsyncWorkRunner(
    tsl::Env* env, absl::string_view name, int num_threads,
    const tsl::ThreadOptions& thread_options)
    : pool_(env, thread_options, std::string(name), num_threads) {}

void ThreadPoolAsyncWorkRunner::Execute(Task task) {
  // TSL ThreadPool expects std::function that must be copyable, so we are
  // forced to do a little bit of manual memory management here.
  pool_.Schedule([ptr = new absl::AnyInvocable<void() &&>(std::move(task))]() {
    std::move (*ptr)();
    delete ptr;
  });
}

UnboundedAsyncWorkRunner::UnboundedAsyncWorkRunner(
    tsl::Env* env, absl::string_view name,
    const tsl::ThreadOptions& thread_options)
    : queue_(env, std::string(name), thread_options) {}

void UnboundedAsyncWorkRunner::Execute(Task task) {
  // UnboundedWorkQueue expects std::function that must be copyable, so we are
  // forced to do a little bit of manual memory management here.
  queue_.Schedule([ptr = new Task(std::move(task))] {
    std::move (*ptr)();
    delete ptr;
  });
}

std::unique_ptr<BoundedAsyncWorkRunner> MakeBoundedAsyncWorkRunner(
    tsl::Env* env, absl::string_view name, int max_threads,
    const tsl::ThreadOptions& thread_options) {
  return std::make_unique<BoundedAsyncWorkRunner>(env, name, max_threads,
                                                  thread_options);
}

std::unique_ptr<ThreadPoolAsyncWorkRunner> MakeThreadPoolAsyncWorkRunner(
    tsl::Env* env, absl::string_view name, int num_threads,
    const tsl::ThreadOptions& thread_options) {
  return std::make_unique<ThreadPoolAsyncWorkRunner>(env, name, num_threads,
                                                     thread_options);
}

std::unique_ptr<UnboundedAsyncWorkRunner> MakeUnboundedAsyncWorkRunner(
    tsl::Env* env, absl::string_view name,
    const tsl::ThreadOptions& thread_options) {
  return std::make_unique<UnboundedAsyncWorkRunner>(env, name, thread_options);
}

std::unique_ptr<UnboundedAsyncWorkRunner> MakeUnboundedAsyncWorkRunner(
    absl::string_view name, const tsl::ThreadOptions& thread_options) {
  return MakeUnboundedAsyncWorkRunner(tsl::Env::Default(), name,
                                      thread_options);
}

}  // namespace xla
