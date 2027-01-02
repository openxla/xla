/* Copyright 2026 The OpenXLA Authors.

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

#include <gtest/gtest.h>

#include <atomic>
#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>

#include "absl/functional/any_invocable.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "xla/tsl/platform/env.h"

namespace xla {
namespace {

class CountingEnv : public tsl::EnvWrapper {
 public:
  CountingEnv() : tsl::EnvWrapper(tsl::Env::Default()) {}

  tsl::Thread* StartThread(const tsl::ThreadOptions& thread_options,
                           const std::string& name,
                           absl::AnyInvocable<void()> fn) override {
    ++threads_started_;
    return tsl::EnvWrapper::StartThread(thread_options, name, std::move(fn));
  }

  int threads_started() const { return threads_started_; }

 private:
  std::atomic<int> threads_started_{0};
};

TEST(BoundedAsyncWorkRunnerTest, StartsThreadsLazilyUpToCap) {
  constexpr int kMaxThreads = 4;
  constexpr int kNumTasks = 4096;
  CountingEnv env;
  std::atomic<int> ran{0};
  {
    auto runner = MakeBoundedAsyncWorkRunner(&env, "TestBounded", kMaxThreads);
    EXPECT_EQ(env.threads_started(), 0);

    absl::Notification first_done;
    runner->Execute([&first_done]() { first_done.Notify(); });
    first_done.WaitForNotification();
    EXPECT_EQ(env.threads_started(), 1);

    for (int i = 0; i < kNumTasks; ++i) {
      runner->Execute([&ran]() { ++ran; });
    }
    EXPECT_LE(env.threads_started(), kMaxThreads);
  }
  EXPECT_EQ(ran, kNumTasks);
  EXPECT_LE(env.threads_started(), kMaxThreads);
  EXPECT_GE(env.threads_started(), 1);
}

TEST(BoundedAsyncWorkRunnerTest, NeverExecutesInlineOnCallerThread) {
  // Block the single worker and enqueue more tasks than Eigen's per-worker
  // fixed RunQueue (1024) while holding a mutex that every task also acquires.
  // Any inline fallback on the caller thread would self-deadlock on `mu`.
  constexpr int kNumTasks = 4096;
  auto runner =
      MakeBoundedAsyncWorkRunner(tsl::Env::Default(), "TestNoInline", 1);

  absl::Notification worker_blocked;
  absl::Notification release_worker;
  runner->Execute([&]() {
    worker_blocked.Notify();
    release_worker.WaitForNotification();
  });
  worker_blocked.WaitForNotification();

  const std::thread::id caller_id = std::this_thread::get_id();
  absl::Mutex mu;
  int ran = 0;
  bool any_on_caller_thread = false;
  {
    absl::MutexLock lock(mu);
    for (int i = 0; i < kNumTasks; ++i) {
      runner->Execute([&]() {
        absl::MutexLock inner_lock(mu);
        if (std::this_thread::get_id() == caller_id) {
          any_on_caller_thread = true;
        }
        ++ran;
      });
    }
  }
  release_worker.Notify();
  runner.reset();  // Drains all queued tasks.

  EXPECT_EQ(ran, kNumTasks);
  EXPECT_FALSE(any_on_caller_thread);
}

TEST(BoundedAsyncWorkRunnerTest, DestructorDrainsFollowUpTasksAndCaptures) {
  struct TrackedCapture {
    explicit TrackedCapture(std::atomic<bool>* destroyed)
        : destroyed(destroyed) {}
    ~TrackedCapture() { *destroyed = true; }
    std::atomic<bool>* destroyed;
  };

  std::atomic<bool> capture_destroyed{false};
  std::atomic<bool> follow_up_ran{false};
  {
    auto runner = MakeBoundedAsyncWorkRunner(tsl::Env::Default(), "TestDrain",
                                             /*max_threads=*/2);
    BoundedAsyncWorkRunner* raw_runner = runner.get();
    absl::Notification first_started;
    auto capture = std::make_shared<TrackedCapture>(&capture_destroyed);
    raw_runner->Execute([raw_runner, &first_started, &follow_up_ran,
                         capture = std::move(capture)]() mutable {
      first_started.Notify();
      raw_runner->Execute([&follow_up_ran]() { follow_up_ran = true; });
    });
    first_started.WaitForNotification();
  }
  EXPECT_TRUE(follow_up_ran);
  EXPECT_TRUE(capture_destroyed);
}

}  // namespace
}  // namespace xla
