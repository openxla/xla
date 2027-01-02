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

#ifndef XLA_PJRT_THREAD_POOL_ASYNC_WORK_RUNNER_H_
#define XLA_PJRT_THREAD_POOL_ASYNC_WORK_RUNNER_H_

#include <cstddef>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "tsl/platform/unbounded_work_queue.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla {

// AsyncWorkRunner backed by up to `max_threads` lazily started worker threads
// draining an unbounded FIFO queue. Unlike ThreadPoolAsyncWorkRunner (whose
// underlying Eigen NonBlockingThreadPool falls back to inline execution on the
// caller thread when a worker queue rejects a push), Execute() never runs tasks
// inline on the caller thread. Because the thread count is bounded, tasks must
// not block waiting on other tasks enqueued on the same runner (doing so can
// deadlock if all workers are blocked waiting on queued work).
class BoundedAsyncWorkRunner : public AsyncWorkRunner {
 public:
  BoundedAsyncWorkRunner(tsl::Env* env, absl::string_view name, int max_threads,
                         const tsl::ThreadOptions& thread_options = {});
  ~BoundedAsyncWorkRunner() override;

  void Execute(Task task) final;

 private:
  bool HasWorkOrStopped() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    return !queue_.empty() || stopped_;
  }
  bool IsIdle() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    return queue_.empty() && num_active_ == 0;
  }
  void WorkerLoop();

  tsl::Env* const env_;
  const std::string name_;
  const int max_threads_;
  const tsl::ThreadOptions thread_options_;
  absl::Mutex mu_;
  std::deque<Task> queue_ ABSL_GUARDED_BY(mu_);
  int num_active_ ABSL_GUARDED_BY(mu_) = 0;
  bool stopped_ ABSL_GUARDED_BY(mu_) = false;
  std::vector<std::unique_ptr<tsl::Thread>> threads_ ABSL_GUARDED_BY(mu_);
};

// AsyncWorkRunner backed by a fixed-size tsl::thread::ThreadPool.
class ThreadPoolAsyncWorkRunner : public AsyncWorkRunner {
 public:
  ThreadPoolAsyncWorkRunner(tsl::Env* env, absl::string_view name,
                            int num_threads,
                            const tsl::ThreadOptions& thread_options = {});

  void Execute(Task task) final;

  // Returns the underlying thread pool.
  tsl::thread::ThreadPool* thread_pool() { return &pool_; }

 private:
  tsl::thread::ThreadPool pool_;
};

// AsyncWorkRunner backed by tsl::UnboundedWorkQueue that grows as needed.
class UnboundedAsyncWorkRunner : public AsyncWorkRunner {
 public:
  UnboundedAsyncWorkRunner(tsl::Env* env, absl::string_view name,
                           const tsl::ThreadOptions& thread_options = {});

  explicit UnboundedAsyncWorkRunner(
      absl::string_view name, const tsl::ThreadOptions& thread_options = {})
      : UnboundedAsyncWorkRunner(tsl::Env::Default(), name, thread_options) {}

  void Execute(Task task) final;

  // Returns the underlying unbounded work queue.
  tsl::UnboundedWorkQueue* unbounded_work_queue() { return &queue_; }

 private:
  tsl::UnboundedWorkQueue queue_;
};

std::unique_ptr<BoundedAsyncWorkRunner> MakeBoundedAsyncWorkRunner(
    tsl::Env* env, absl::string_view name, int max_threads,
    const tsl::ThreadOptions& thread_options = {});

std::unique_ptr<ThreadPoolAsyncWorkRunner> MakeThreadPoolAsyncWorkRunner(
    tsl::Env* env, absl::string_view name, int num_threads,
    const tsl::ThreadOptions& thread_options = {});

std::unique_ptr<UnboundedAsyncWorkRunner> MakeUnboundedAsyncWorkRunner(
    tsl::Env* env, absl::string_view name,
    const tsl::ThreadOptions& thread_options = {});

std::unique_ptr<UnboundedAsyncWorkRunner> MakeUnboundedAsyncWorkRunner(
    absl::string_view name, const tsl::ThreadOptions& thread_options = {});

}  // namespace xla

#endif  // XLA_PJRT_THREAD_POOL_ASYNC_WORK_RUNNER_H_
