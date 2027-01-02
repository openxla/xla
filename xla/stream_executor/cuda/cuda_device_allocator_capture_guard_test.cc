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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "xla/stream_executor/cuda/cuda_device_allocator.h"
#include "xla/stream_executor/mock_stream_executor.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/framework/bfc_allocator.h"
#include "xla/tsl/platform/env.h"

namespace stream_executor::gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using Guard = CudaDeviceAllocator::ScopedSyncGuard;

std::unique_ptr<tsl::Thread> StartThread(absl::string_view name,
                                         absl::AnyInvocable<void()> fn) {
  return std::unique_ptr<tsl::Thread>(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions(), std::string(name), std::move(fn)));
}

TEST(CudaDeviceAllocatorCaptureTrackingTest,
     CudnnHandleKindTracksCaptureWithoutMarkingThreadStreamCapture) {
  static_assert(
      !std::is_copy_constructible_v<CudaDeviceAllocator::CaptureToken>);
  static_assert(!std::is_copy_assignable_v<CudaDeviceAllocator::CaptureToken>);
  static_assert(
      std::is_move_constructible_v<CudaDeviceAllocator::CaptureToken>);
  static_assert(std::is_move_assignable_v<CudaDeviceAllocator::CaptureToken>);

  using Kind = CudaDeviceAllocator::CaptureKind;
  MockStreamExecutor executor;
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 0);
  EXPECT_FALSE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));

  CudaDeviceAllocator::CaptureToken cudnn_token =
      CudaDeviceAllocator::EnterStreamCapture(&executor, Kind::kCudnnHandle);
  EXPECT_TRUE(cudnn_token.is_valid());
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 1);
  EXPECT_FALSE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));

  CudaDeviceAllocator::CaptureToken stream_token =
      CudaDeviceAllocator::EnterStreamCapture(&executor, Kind::kStreamCapture);
  EXPECT_TRUE(stream_token.is_valid());
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 2);
  EXPECT_TRUE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));

  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(stream_token));
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 1);
  EXPECT_FALSE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));

  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(cudnn_token));
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 0);
  EXPECT_FALSE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));
}

TEST(CudaDeviceAllocatorCaptureTrackingTest,
     NestedCapturesAndMixedKindsTrackDepthPerThread) {
  using Kind = CudaDeviceAllocator::CaptureKind;
  MockStreamExecutor executor;
  CudaDeviceAllocator::CaptureToken outer_stream =
      CudaDeviceAllocator::EnterStreamCapture(&executor, Kind::kStreamCapture);
  CudaDeviceAllocator::CaptureToken inner_cudnn =
      CudaDeviceAllocator::EnterStreamCapture(&executor, Kind::kCudnnHandle);
  CudaDeviceAllocator::CaptureToken inner_stream =
      CudaDeviceAllocator::EnterStreamCapture(&executor, Kind::kStreamCapture);
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 3);
  EXPECT_TRUE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));

  absl::Notification other_entered;
  absl::Notification release_other;
  std::unique_ptr<tsl::Thread> other = StartThread("other", [&] {
    EXPECT_FALSE(
        CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));
    CudaDeviceAllocator::CaptureToken other_token =
        CudaDeviceAllocator::EnterStreamCapture(&executor,
                                                Kind::kStreamCapture);
    EXPECT_TRUE(
        CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));
    other_entered.Notify();
    release_other.WaitForNotification();
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(other_token));
    EXPECT_FALSE(
        CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));
  });
  other_entered.WaitForNotification();
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 4);

  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(inner_stream));
  EXPECT_TRUE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));

  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(outer_stream));
  EXPECT_FALSE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 2);

  release_other.Notify();
  other.reset();
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 1);

  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(inner_cudnn));
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 0);
}

// An Enter/Exit pair split across threads via CaptureToken clears the
// originating thread immediately, moved-from/invalid tokens are safe no-ops,
// and duplicate valid token exits log and increment the unmatched-exit counter.
TEST(CudaDeviceAllocatorCaptureTrackingTest, CrossThreadExitSelfHeals) {
  MockStreamExecutor executor;
  const uint64_t before_unmatched =
      CudaDeviceAllocator::UnmatchedExitCountForTesting(&executor);

  // Default-constructed tokens are no-ops and do not count as unmatched exits.
  CudaDeviceAllocator::CaptureToken empty_token;
  EXPECT_FALSE(empty_token.is_valid());
  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(empty_token));
  EXPECT_EQ(CudaDeviceAllocator::UnmatchedExitCountForTesting(&executor),
            before_unmatched);

  CudaDeviceAllocator::CaptureToken token =
      CudaDeviceAllocator::EnterStreamCapture(&executor);
  CudaDeviceAllocator::CaptureToken duplicate =
      CudaDeviceAllocator::DuplicateCaptureTokenForTesting(token);
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 1);
  StartThread("cross_thread_exit", [&, t = std::move(token)]() mutable {
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
  }).reset();
  // Intentionally testing moved-from state.
  // NOLINTNEXTLINE(bugprone-use-after-move)
  EXPECT_FALSE(token.is_valid());
  EXPECT_EQ(CudaDeviceAllocator::UnmatchedExitCountForTesting(&executor),
            before_unmatched);
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 0);
  EXPECT_FALSE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));

  // Re-exiting with the moved-from token is a safe no-op.
  // NOLINTNEXTLINE(bugprone-use-after-move)
  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(token));
  EXPECT_EQ(CudaDeviceAllocator::UnmatchedExitCountForTesting(&executor),
            before_unmatched);

  // Re-exiting with a duplicate valid token ID increments the mismatch counter.
  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(duplicate));
  EXPECT_EQ(CudaDeviceAllocator::UnmatchedExitCountForTesting(&executor),
            before_unmatched + 1);
}

TEST(CudaDeviceAllocatorCaptureTrackingTest,
     CrossThreadTokenExitClearsExactRegistrationRegardlessOfOrder) {
  for (bool other_enters_first : {true, false}) {
    MockStreamExecutor executor;
    const uint64_t before_unmatched =
        CudaDeviceAllocator::UnmatchedExitCountForTesting(&executor);
    absl::Notification other_entered;
    absl::Notification check_other;
    absl::Notification other_checked;
    absl::Notification release_other;
    bool other_still_marked = false;
    std::unique_ptr<tsl::Thread> other;
    auto start_other = [&] {
      other = StartThread("other", [&] {
        CudaDeviceAllocator::CaptureToken other_token =
            CudaDeviceAllocator::EnterStreamCapture(&executor);
        other_entered.Notify();
        check_other.WaitForNotification();
        other_still_marked =
            CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(
                &executor);
        other_checked.Notify();
        release_other.WaitForNotification();
        CudaDeviceAllocator::ExitStreamCapture(&executor,
                                               std::move(other_token));
      });
      other_entered.WaitForNotification();
    };

    if (other_enters_first) {
      start_other();
    }
    CudaDeviceAllocator::CaptureToken main_token =
        CudaDeviceAllocator::EnterStreamCapture(&executor);
    if (!other_enters_first) {
      start_other();
    }
    StartThread("main_exiter", [&, t = std::move(main_token)]() mutable {
      CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
    }).reset();
    bool main_still_marked =
        CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor);
    check_other.Notify();
    other_checked.WaitForNotification();
    release_other.Notify();
    other.reset();
    EXPECT_FALSE(main_still_marked)
        << "other_enters_first=" << other_enters_first;
    EXPECT_TRUE(other_still_marked)
        << "other_enters_first=" << other_enters_first;
    EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 0);
    EXPECT_EQ(CudaDeviceAllocator::UnmatchedExitCountForTesting(&executor),
              before_unmatched);
  }
}

TEST(CudaDeviceAllocatorCaptureTrackingTest,
     CudnnHandleCrossThreadExitClearsActiveCapture) {
  using Kind = CudaDeviceAllocator::CaptureKind;
  MockStreamExecutor executor;
  const uint64_t before_unmatched =
      CudaDeviceAllocator::UnmatchedExitCountForTesting(&executor);
  CudaDeviceAllocator::CaptureToken cudnn_token =
      CudaDeviceAllocator::EnterStreamCapture(&executor, Kind::kCudnnHandle);
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 1);

  StartThread("cudnn_exiter", [&, t = std::move(cudnn_token)]() mutable {
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
  }).reset();

  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 0);
  EXPECT_EQ(CudaDeviceAllocator::UnmatchedExitCountForTesting(&executor),
            before_unmatched);
}

TEST(CudaDeviceAllocatorCaptureTrackingTest,
     MoveAssignmentTransfersAndAllowsSelfMove) {
  MockStreamExecutor executor;
  CudaDeviceAllocator::CaptureToken moved_into;
  EXPECT_FALSE(moved_into.is_valid());

  CudaDeviceAllocator::CaptureToken source =
      CudaDeviceAllocator::EnterStreamCapture(&executor);
  EXPECT_TRUE(source.is_valid());

  moved_into = std::move(source);
  EXPECT_TRUE(moved_into.is_valid());
  // Intentionally testing moved-from state.
  // NOLINTNEXTLINE(bugprone-use-after-move)
  EXPECT_FALSE(source.is_valid());

  CudaDeviceAllocator::CaptureToken& self = moved_into;
  moved_into = std::move(self);
  EXPECT_TRUE(moved_into.is_valid());
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 1);

  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(moved_into));
  EXPECT_EQ(CudaDeviceAllocator::ActiveCaptureCountForTesting(&executor), 0);
}

// Host-only SubAllocator that simulates DeviceMemAllocator::Free() acquiring
// ScopedSyncGuard (as SynchronizeAllActivity() does) while BFCAllocator holds
// its mutex_, letting TSAN detect lock-order inversions between
// BFCAllocator::mutex_ and the capture-guard mutex. A capturing thread may be
// blocked on BFCAllocator::mutex_, so the acquire may time out; it must never
// hang.
class SyncingSubAllocator : public tsl::SubAllocator {
 public:
  explicit SyncingSubAllocator(StreamExecutor* executor)
      : SubAllocator({}, {}), executor_(executor) {}

  void* Alloc(size_t alignment, size_t num_bytes,
              size_t* bytes_received) override {
    const size_t aligned = (next_ + alignment - 1) & ~(alignment - 1);
    next_ = aligned + num_bytes;
    *bytes_received = num_bytes;
    return reinterpret_cast<void*>(aligned);
  }

  void Free(void* /*ptr*/, size_t /*num_bytes*/) override {
    absl::StatusOr<Guard> guard =
        Guard::AcquireWithTimeout(executor_, absl::Milliseconds(100));
    (guard.ok() ? acquired_ : timed_out_)
        .fetch_add(1, std::memory_order_relaxed);
  }

  bool SupportsCoalescing() const override { return false; }

  int acquired() const { return acquired_.load(std::memory_order_relaxed); }
  int timed_out() const { return timed_out_.load(std::memory_order_relaxed); }

 private:
  StreamExecutor* executor_;
  uintptr_t next_ = 0x100000000ULL;
  std::atomic<int> acquired_{0};
  std::atomic<int> timed_out_{0};
};

struct EpisodeYieldStats {
  absl::Duration first_stall;
  absl::Duration later_stall;
  uint64_t before_long_yields = 0;
  uint64_t after_first_long_yields = 0;
  uint64_t after_later_long_yields = 0;
};

std::optional<EpisodeYieldStats> MeasureEpisodeYieldBudget(
    std::optional<absl::Duration> yield_timeout, int later_enters) {
  MockStreamExecutor executor;
  absl::Cleanup reset_yield = [&] {
    CudaDeviceAllocator::ResetCaptureYieldTimeoutForTesting(&executor);
  };
  if (yield_timeout.has_value()) {
    CudaDeviceAllocator::SetCaptureYieldTimeoutForTesting(&executor,
                                                          *yield_timeout);
  } else {
    std::move(reset_yield).Cancel();
  }

  EpisodeYieldStats stats;
  stats.before_long_yields =
      CudaDeviceAllocator::LongYieldCountForTesting(&executor);
  absl::Notification long_entered;
  absl::Notification release_long;
  std::unique_ptr<tsl::Thread> long_holder = StartThread("long_holder", [&] {
    CudaDeviceAllocator::CaptureToken t =
        CudaDeviceAllocator::EnterStreamCapture(&executor);
    long_entered.Notify();
    release_long.WaitForNotification();
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
  });
  long_entered.WaitForNotification();
  std::unique_ptr<tsl::Thread> sync_thread = StartThread("sync_thread", [&] {
    (void)Guard::AcquireWithTimeout(&executor, absl::Seconds(10));
  });
  absl::Cleanup release_on_exit = [&] {
    release_long.Notify();
    sync_thread.reset();
    long_holder.reset();
  };
  if (!CudaDeviceAllocator::WaitForWaitingSyncForTesting(&executor,
                                                         absl::Seconds(5))) {
    return std::nullopt;
  }

  absl::Time start = absl::Now();
  CudaDeviceAllocator::CaptureToken t0 =
      CudaDeviceAllocator::EnterStreamCapture(&executor);
  stats.first_stall = absl::Now() - start;
  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t0));
  stats.after_first_long_yields =
      CudaDeviceAllocator::LongYieldCountForTesting(&executor);

  start = absl::Now();
  for (int i = 0; i < later_enters; ++i) {
    CudaDeviceAllocator::CaptureToken t =
        CudaDeviceAllocator::EnterStreamCapture(&executor);
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
  }
  stats.later_stall = absl::Now() - start;
  stats.after_later_long_yields =
      CudaDeviceAllocator::LongYieldCountForTesting(&executor);

  return stats;
}

// Host-only version of the cuDNN-mutex cycle: C holds a lock (the cuDNN handle
// mutex) and enters a capture while a synchronizer B waits for the capture
// held by D, and D needs C's lock before it can exit.
TEST(CudaDeviceAllocatorCaptureGuardTest,
     CaptureEntryUnderLockDoesNotDeadlockWithWaitingSync) {
  MockStreamExecutor executor;
  absl::Notification done;
  std::unique_ptr<tsl::Thread> runner = StartThread("deadlock_watchdog", [&] {
    absl::Mutex dnn_mu;
    absl::Notification capture_entered;
    absl::Notification lock_taken;
    std::unique_ptr<tsl::Thread> capture_thread =
        StartThread("capture_thread", [&] {
          CudaDeviceAllocator::CaptureToken token =
              CudaDeviceAllocator::EnterStreamCapture(&executor);
          capture_entered.Notify();
          lock_taken.WaitForNotification();
          {
            absl::MutexLock lock(dnn_mu);
          }
          CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(token));
        });
    std::unique_ptr<tsl::Thread> sync_thread = StartThread("sync_thread", [&] {
      capture_entered.WaitForNotification();
      EXPECT_THAT(Guard::AcquireWithTimeout(&executor, absl::Seconds(10)),
                  IsOk());
    });
    std::unique_ptr<tsl::Thread> entry_thread =
        StartThread("entry_thread", [&] {
          capture_entered.WaitForNotification();
          EXPECT_TRUE(CudaDeviceAllocator::WaitForWaitingSyncForTesting(
              &executor, absl::Seconds(5)));
          absl::MutexLock lock(dnn_mu);
          lock_taken.Notify();
          CudaDeviceAllocator::CaptureToken entry_token =
              CudaDeviceAllocator::EnterStreamCapture(&executor);
          CudaDeviceAllocator::ExitStreamCapture(&executor,
                                                 std::move(entry_token));
        });
    entry_thread.reset();
    sync_thread.reset();
    capture_thread.reset();
    done.Notify();
  });
  if (!done.WaitForNotificationWithTimeout(absl::Seconds(30))) {
    // Crash OK: the threads are deadlocked and cannot be joined.
    LOG(FATAL)
        << "Deadlock: capture entry under lock did not finish within 30s";
  }
  EXPECT_THAT(Guard::TryAcquire(&executor), IsOk());
}

// While a synchronizer waits, a new outermost capture yields so it cannot
// overtake the waiting synchronizer when the active capture drains.
TEST(CudaDeviceAllocatorCaptureGuardTest,
     WaitingSyncYieldsEntrantAndAcquiresBeforeNextCapture) {
  MockStreamExecutor executor;
  CudaDeviceAllocator::SetCaptureYieldTimeoutForTesting(&executor,
                                                        absl::Seconds(5));
  absl::Cleanup reset_yield = [&] {
    CudaDeviceAllocator::ResetCaptureYieldTimeoutForTesting(&executor);
  };

  absl::Notification hold_entered;
  absl::Notification release_hold;
  absl::Notification sync_done;
  std::atomic<bool> sync_acquired{false};
  std::atomic<bool> entrant_entered_before_sync{false};

  std::unique_ptr<tsl::Thread> holder;
  std::unique_ptr<tsl::Thread> sync_thread;
  std::unique_ptr<tsl::Thread> entrant;
  absl::Cleanup notify_release = [&] { release_hold.Notify(); };

  holder = StartThread("holder", [&] {
    CudaDeviceAllocator::CaptureToken t =
        CudaDeviceAllocator::EnterStreamCapture(&executor);
    hold_entered.Notify();
    release_hold.WaitForNotification();
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
  });
  hold_entered.WaitForNotification();

  sync_thread = StartThread("sync_thread", [&] {
    absl::StatusOr<Guard> guard =
        Guard::AcquireWithTimeout(&executor, absl::Seconds(5));
    EXPECT_THAT(guard, IsOk());
    sync_acquired.store(guard.ok(), std::memory_order_release);
    sync_done.Notify();
  });
  ASSERT_TRUE(CudaDeviceAllocator::WaitForWaitingSyncForTesting(
      &executor, absl::Seconds(5)));

  entrant = StartThread("entrant", [&] {
    CudaDeviceAllocator::CaptureToken t =
        CudaDeviceAllocator::EnterStreamCapture(&executor);
    entrant_entered_before_sync.store(
        !sync_acquired.load(std::memory_order_acquire),
        std::memory_order_relaxed);
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
  });
  ASSERT_TRUE(CudaDeviceAllocator::WaitForYieldingCaptureForTesting(
      &executor, absl::Seconds(5)));

  std::move(notify_release).Cancel();
  release_hold.Notify();
  sync_done.WaitForNotification();
  entrant.reset();
  sync_thread.reset();
  holder.reset();

  EXPECT_TRUE(sync_acquired.load(std::memory_order_relaxed));
  EXPECT_FALSE(entrant_entered_before_sync.load(std::memory_order_relaxed));
}

// Under concurrent capture churn across multiple threads, waiting
// synchronizers still make forward progress without starvation.
TEST(CudaDeviceAllocatorCaptureGuardTest,
     WaitingSyncIsNotStarvedByConcurrentCaptures) {
  MockStreamExecutor executor;
  std::atomic<bool> stop{false};
  std::vector<std::unique_ptr<tsl::Thread>> capture_threads;
  for (int i = 0; i < 4; ++i) {
    capture_threads.push_back(StartThread("capture_stress", [&] {
      while (!stop.load(std::memory_order_relaxed)) {
        CudaDeviceAllocator::CaptureToken token =
            CudaDeviceAllocator::EnterStreamCapture(&executor);
        CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(token));
      }
    }));
  }
  absl::Cleanup stop_and_join = [&] {
    stop.store(true, std::memory_order_relaxed);
    capture_threads.clear();
  };
  for (int i = 0; i < 20; ++i) {
    EXPECT_THAT(Guard::AcquireWithTimeout(&executor, absl::Seconds(10)),
                IsOk());
  }
}

// A cuDNN handle holder is not capturing itself: it may synchronize, and only
// captures held by other threads make it wait.
TEST(CudaDeviceAllocatorCaptureGuardTest,
     CudnnHandleHolderCanAcquireSyncGuard) {
  using Kind = CudaDeviceAllocator::CaptureKind;
  MockStreamExecutor executor;
  CudaDeviceAllocator::CaptureToken cudnn_token =
      CudaDeviceAllocator::EnterStreamCapture(&executor, Kind::kCudnnHandle);
  EXPECT_FALSE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));
  EXPECT_THAT(Guard::TryAcquire(&executor), IsOk());
  EXPECT_THAT(Guard::AcquireWithTimeout(&executor, absl::Seconds(1)), IsOk());

  // A capture on another thread still makes it wait.
  absl::Notification entered;
  absl::Notification release;
  std::unique_ptr<tsl::Thread> other = StartThread("other_capture", [&] {
    CudaDeviceAllocator::CaptureToken other_token =
        CudaDeviceAllocator::EnterStreamCapture(&executor);
    entered.Notify();
    release.WaitForNotification();
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(other_token));
  });
  entered.WaitForNotification();
  EXPECT_THAT(Guard::TryAcquire(&executor),
              StatusIs(absl::StatusCode::kUnavailable));
  EXPECT_THAT(Guard::AcquireWithTimeout(&executor, absl::Milliseconds(10)),
              StatusIs(absl::StatusCode::kDeadlineExceeded));
  release.Notify();
  other.reset();

  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(cudnn_token));
}

// Exiting a kStreamCapture token on another thread unblocks a waiting
// ScopedSyncGuard cleanly.
TEST(CudaDeviceAllocatorCaptureGuardTest,
     CrossThreadStreamCaptureExitUnblocksWaitingSync) {
  MockStreamExecutor executor;
  CudaDeviceAllocator::CaptureToken token =
      CudaDeviceAllocator::EnterStreamCapture(&executor);
  absl::Notification release_exit;
  std::unique_ptr<tsl::Thread> exiter =
      StartThread("cross_thread_exit", [&, t = std::move(token)]() mutable {
        release_exit.WaitForNotification();
        CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
      });
  std::unique_ptr<tsl::Thread> sync_thread = StartThread("sync_thread", [&] {
    EXPECT_THAT(Guard::AcquireWithTimeout(&executor, absl::Seconds(5)), IsOk());
  });
  absl::Cleanup notify_release = [&] { release_exit.Notify(); };
  ASSERT_TRUE(CudaDeviceAllocator::WaitForWaitingSyncForTesting(
      &executor, absl::Seconds(5)));
  std::move(notify_release).Cancel();
  release_exit.Notify();
  sync_thread.reset();
  exiter.reset();
}

// Regression test for cross-thread kCudnnHandle exit during AwaitWithTimeout:
// 1) Safety: exiting this thread's kCudnnHandle token on another thread while
//    a second thread holds kStreamCapture must NOT allow AwaitWithTimeout to
//    succeed while kStreamCapture is active.
// 2) Liveness: exiting this thread's kCudnnHandle token first, then exiting the
//    blocking kStreamCapture, must unblock AwaitWithTimeout immediately (0 ==
//    0) rather than timing out under a stale snapshot (0 == 1).
TEST(CudaDeviceAllocatorCaptureGuardTest,
     CrossThreadCudnnHandleExitRespectsOtherCapturesAndUnblocksSync) {
  using Kind = CudaDeviceAllocator::CaptureKind;
  MockStreamExecutor executor;

  // Phase 1 (Safety): kCudnnHandle exits cross-thread while kStreamCapture is
  // still held by another thread.
  {
    CudaDeviceAllocator::CaptureToken cudnn_token =
        CudaDeviceAllocator::EnterStreamCapture(&executor, Kind::kCudnnHandle);
    absl::Notification stream_entered;
    absl::Notification release_stream;
    std::unique_ptr<tsl::Thread> stream_holder =
        StartThread("stream_holder", [&] {
          CudaDeviceAllocator::CaptureToken stream_token =
              CudaDeviceAllocator::EnterStreamCapture(&executor,
                                                      Kind::kStreamCapture);
          stream_entered.Notify();
          release_stream.WaitForNotification();
          CudaDeviceAllocator::ExitStreamCapture(&executor,
                                                 std::move(stream_token));
        });
    stream_entered.WaitForNotification();

    absl::Notification exit_cudnn;
    absl::Notification cudnn_exited;
    std::unique_ptr<tsl::Thread> cudnn_exiter =
        StartThread("cudnn_exiter", [&, t = std::move(cudnn_token)]() mutable {
          exit_cudnn.WaitForNotification();
          CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
          cudnn_exited.Notify();
        });
    std::unique_ptr<tsl::Thread> trigger = StartThread("trigger", [&] {
      absl::Cleanup notify_exit = [&] { exit_cudnn.Notify(); };
      ASSERT_TRUE(CudaDeviceAllocator::WaitForWaitingSyncForTesting(
          &executor, absl::Seconds(5)));
      std::move(notify_exit).Cancel();
      exit_cudnn.Notify();
      cudnn_exited.WaitForNotification();
    });

    EXPECT_THAT(Guard::AcquireWithTimeout(&executor, absl::Milliseconds(500)),
                StatusIs(absl::StatusCode::kDeadlineExceeded));
    trigger.reset();
    cudnn_exiter.reset();
    EXPECT_TRUE(cudnn_exited.HasBeenNotified());
    release_stream.Notify();
    stream_holder.reset();
  }

  // Phase 2 (Liveness): kCudnnHandle exits cross-thread while kStreamCapture is
  // held, then kStreamCapture exits; AwaitWithTimeout(10s) must succeed.
  {
    CudaDeviceAllocator::CaptureToken cudnn_token =
        CudaDeviceAllocator::EnterStreamCapture(&executor, Kind::kCudnnHandle);
    absl::Notification stream_entered;
    absl::Notification release_stream;
    std::unique_ptr<tsl::Thread> stream_holder =
        StartThread("stream_holder_live", [&] {
          CudaDeviceAllocator::CaptureToken stream_token =
              CudaDeviceAllocator::EnterStreamCapture(&executor,
                                                      Kind::kStreamCapture);
          stream_entered.Notify();
          release_stream.WaitForNotification();
          CudaDeviceAllocator::ExitStreamCapture(&executor,
                                                 std::move(stream_token));
        });
    stream_entered.WaitForNotification();

    absl::Notification exit_cudnn;
    absl::Notification cudnn_exited;
    std::unique_ptr<tsl::Thread> cudnn_exiter = StartThread(
        "cudnn_exiter_live", [&, t = std::move(cudnn_token)]() mutable {
          exit_cudnn.WaitForNotification();
          CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
          cudnn_exited.Notify();
        });
    std::unique_ptr<tsl::Thread> trigger = StartThread("trigger_live", [&] {
      absl::Cleanup notify_release = [&] { release_stream.Notify(); };
      absl::Cleanup notify_exit = [&] { exit_cudnn.Notify(); };
      ASSERT_TRUE(CudaDeviceAllocator::WaitForWaitingSyncForTesting(
          &executor, absl::Seconds(5)));
      std::move(notify_exit).Cancel();
      exit_cudnn.Notify();
      cudnn_exited.WaitForNotification();
    });

    EXPECT_THAT(Guard::AcquireWithTimeout(&executor, absl::Seconds(10)),
                IsOk());
    trigger.reset();
    cudnn_exiter.reset();
    stream_holder.reset();
  }
}

TEST(CudaDeviceAllocatorCaptureGuardTest,
     NestedCaptureDoesNotDeadlockWithAcquireWithTimeout) {
  MockStreamExecutor executor;
  CudaDeviceAllocator::CaptureToken outer_token =
      CudaDeviceAllocator::EnterStreamCapture(&executor);
  EXPECT_TRUE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));

  std::unique_ptr<tsl::Thread> sync_thread = StartThread("sync_thread", [&]() {
    EXPECT_THAT(Guard::AcquireWithTimeout(&executor, absl::Seconds(5)), IsOk());
  });
  absl::Cleanup exit_outer = [&] {
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(outer_token));
  };

  ASSERT_TRUE(CudaDeviceAllocator::WaitForWaitingSyncForTesting(
      &executor, absl::Seconds(5)));

  // Nested capture on the capturing thread must proceed immediately without
  // blocking behind the waiting synchronizer.
  CudaDeviceAllocator::CaptureToken inner_token =
      CudaDeviceAllocator::EnterStreamCapture(&executor);
  EXPECT_TRUE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));
  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(inner_token));
  EXPECT_TRUE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));

  std::move(exit_outer).Cancel();
  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(outer_token));
  EXPECT_FALSE(
      CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(&executor));
}

TEST(CudaDeviceAllocatorCaptureGuardTest,
     SyncGuardsFailFastOnCapturingThreadAndRespectTimeout) {
  MockStreamExecutor executor;
  CudaDeviceAllocator::CaptureToken token =
      CudaDeviceAllocator::EnterStreamCapture(&executor);

  EXPECT_THAT(Guard::TryAcquire(&executor),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(Guard::AcquireWithTimeout(&executor, absl::Seconds(5)),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  StartThread("other_thread", [&]() {
    EXPECT_THAT(Guard::TryAcquire(&executor),
                StatusIs(absl::StatusCode::kUnavailable));
    EXPECT_THAT(Guard::AcquireWithTimeout(&executor, absl::Milliseconds(10)),
                StatusIs(absl::StatusCode::kDeadlineExceeded));
  }).reset();

  CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(token));
  EXPECT_THAT(Guard::TryAcquire(&executor), IsOk());
}

TEST(CudaDeviceAllocatorCaptureGuardTest,
     BfcGcAndCaptureGuardLockHierarchyTsanStress) {
  MockStreamExecutor executor;
  constexpr size_t kUnit = 2 << 20;
  constexpr size_t kTotalMemory = 20 * kUnit;

  for (int round = 0; round < 5; ++round) {
    auto sub_allocator = std::make_unique<SyncingSubAllocator>(&executor);
    const SyncingSubAllocator* sub_ptr = sub_allocator.get();
    tsl::BFCAllocator::Options opts;
    opts.allow_growth = true;
    opts.garbage_collection = true;
    opts.allow_retry_on_failure = false;
    tsl::BFCAllocator bfc(std::move(sub_allocator), kTotalMemory,
                          "tsan_gc_stress", opts);

    // Pin Region 1 (2 MiB) with p_keep so capture_thread's 1 KiB scratch
    // allocations always fit inside Region 1 without creating extra regions.
    void* p_keep = bfc.AllocateRaw(256, 1024);
    ASSERT_NE(p_keep, nullptr);

    std::atomic<bool> stop{false};
    std::unique_ptr<tsl::Thread> capture_thread =
        StartThread("capture_thread", [&]() {
          while (!stop.load(std::memory_order_relaxed)) {
            CudaDeviceAllocator::CaptureToken t1 =
                CudaDeviceAllocator::EnterStreamCapture(&executor);
            CudaDeviceAllocator::CaptureToken t2 =
                CudaDeviceAllocator::EnterStreamCapture(&executor);
            void* scratch = bfc.AllocateRaw(256, 1024);
            if (scratch != nullptr) {
              bfc.DeallocateRaw(scratch);
            }
            CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t2));
            CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t1));
          }
        });
    std::unique_ptr<tsl::Thread> sync_thread =
        StartThread("sync_thread", [&]() {
          while (!stop.load(std::memory_order_relaxed)) {
            EXPECT_THAT(Guard::AcquireWithTimeout(&executor, absl::Seconds(5)),
                        IsOk());
          }
        });
    absl::Cleanup stop_and_join = [&] {
      stop.store(true, std::memory_order_relaxed);
      capture_thread.reset();
      sync_thread.reset();
    };

    void* p1 = bfc.AllocateRaw(256, 4 * kUnit);
    void* p2 = bfc.AllocateRaw(256, 6 * kUnit);
    void* p3 = bfc.AllocateRaw(256, 6 * kUnit);
    ASSERT_NE(p1, nullptr);
    ASSERT_NE(p2, nullptr);
    ASSERT_NE(p3, nullptr);
    bfc.DeallocateRaw(p1);
    bfc.DeallocateRaw(p2);
    bfc.DeallocateRaw(p3);

    // Regions 2..4 (4 + 8 + 7 = 19 units) are free; 12*kUnit exceeds the
    // largest free chunk (8*kUnit) and triggers DeallocateFreeRegions().
    void* p_big = bfc.AllocateRaw(256, 12 * kUnit);
    ASSERT_NE(p_big, nullptr);
    EXPECT_GT(sub_ptr->acquired() + sub_ptr->timed_out(), 0);
    bfc.DeallocateRaw(p_big);
    bfc.DeallocateRaw(p_keep);
  }
}

TEST(CudaDeviceAllocatorCaptureGuardTest,
     WaitingSyncDoesNotTaxCudnnHandleEnter) {
  using Kind = CudaDeviceAllocator::CaptureKind;
  MockStreamExecutor executor;
  absl::Notification long_entered;
  absl::Notification release_long;
  std::unique_ptr<tsl::Thread> long_holder = StartThread("long_holder", [&] {
    CudaDeviceAllocator::CaptureToken t =
        CudaDeviceAllocator::EnterStreamCapture(&executor, Kind::kCudnnHandle);
    long_entered.Notify();
    release_long.WaitForNotification();
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
  });
  long_entered.WaitForNotification();
  const uint64_t before_long_yields =
      CudaDeviceAllocator::LongYieldCountForTesting(&executor);
  std::unique_ptr<tsl::Thread> sync_thread = StartThread("sync_thread", [&] {
    (void)Guard::AcquireWithTimeout(&executor, absl::Seconds(5));
  });
  absl::Cleanup notify_release = [&] { release_long.Notify(); };
  ASSERT_TRUE(CudaDeviceAllocator::WaitForWaitingSyncForTesting(
      &executor, absl::Seconds(5)));
  constexpr int kEnters = 20;
  absl::Time start = absl::Now();
  for (int i = 0; i < kEnters; ++i) {
    CudaDeviceAllocator::CaptureToken t =
        CudaDeviceAllocator::EnterStreamCapture(&executor, Kind::kCudnnHandle);
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
  }
  absl::Duration total_elapsed = absl::Now() - start;
  std::move(notify_release).Cancel();
  release_long.Notify();
  sync_thread.reset();
  long_holder.reset();
  EXPECT_EQ(CudaDeviceAllocator::LongYieldCountForTesting(&executor),
            before_long_yields);
  EXPECT_LT(total_elapsed, absl::Seconds(2));
}

TEST(CudaDeviceAllocatorCaptureGuardTest,
     WaitingSyncYieldBudgetIsCappedPerWaitEpisode) {
  std::optional<EpisodeYieldStats> stats =
      MeasureEpisodeYieldBudget(absl::Milliseconds(250), /*later_enters=*/50);
  ASSERT_TRUE(stats.has_value());
  EXPECT_LT(stats->first_stall, absl::Seconds(5));
  EXPECT_GE(stats->after_first_long_yields, stats->before_long_yields + 1);
  EXPECT_EQ(stats->after_later_long_yields, stats->after_first_long_yields);
  EXPECT_LT(stats->later_stall, absl::Seconds(5));
}

TEST(CudaDeviceAllocatorCaptureGuardTest, FirstEnterStallBoundedPerEpisode) {
  std::optional<EpisodeYieldStats> stats =
      MeasureEpisodeYieldBudget(/*yield_timeout=*/std::nullopt,
                                /*later_enters=*/1);
  ASSERT_TRUE(stats.has_value());
  EXPECT_LT(stats->first_stall, absl::Seconds(2));
  EXPECT_EQ(stats->after_later_long_yields, stats->after_first_long_yields);
  EXPECT_LT(stats->later_stall, absl::Seconds(2));
}

TEST(CudaDeviceAllocatorCaptureGuardTest,
     YieldForPendingSyncPreLockYieldsCudnnHandleTrafficToSync) {
  using Kind = CudaDeviceAllocator::CaptureKind;
  MockStreamExecutor executor;
  CudaDeviceAllocator::SetCaptureYieldTimeoutForTesting(&executor,
                                                        absl::Seconds(5));
  absl::Cleanup reset_yield = [&] {
    CudaDeviceAllocator::ResetCaptureYieldTimeoutForTesting(&executor);
  };

  absl::Mutex dnn_mu;
  absl::Notification hold_entered;
  absl::Notification release_hold;
  absl::Notification sync_done;
  std::atomic<bool> sync_acquired{false};
  std::atomic<bool> cudnn_entered_before_sync{false};

  std::unique_ptr<tsl::Thread> holder;
  std::unique_ptr<tsl::Thread> sync_thread;
  std::unique_ptr<tsl::Thread> cudnn_thread;
  absl::Cleanup notify_release = [&] { release_hold.Notify(); };

  holder = StartThread("holder", [&] {
    CudaDeviceAllocator::CaptureToken t =
        CudaDeviceAllocator::EnterStreamCapture(&executor);
    hold_entered.Notify();
    release_hold.WaitForNotification();
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
  });
  hold_entered.WaitForNotification();

  sync_thread = StartThread("sync_thread", [&] {
    absl::StatusOr<Guard> guard =
        Guard::AcquireWithTimeout(&executor, absl::Seconds(5));
    EXPECT_THAT(guard, IsOk());
    sync_acquired.store(guard.ok(), std::memory_order_release);
    sync_done.Notify();
  });
  ASSERT_TRUE(CudaDeviceAllocator::WaitForWaitingSyncForTesting(
      &executor, absl::Seconds(5)));

  cudnn_thread = StartThread("cudnn_thread", [&] {
    // Mirrors CudnnAccess::GetHandle() / GetCompilationHandle(): yield before
    // acquiring the cuDNN mutex so cuDNN traffic respects the sync-wait
    // episode without sleeping under the mutex.
    CudaDeviceAllocator::YieldForPendingSync(&executor);
    cudnn_entered_before_sync.store(
        !sync_acquired.load(std::memory_order_acquire),
        std::memory_order_relaxed);
    auto lock = std::make_unique<absl::MutexLock>(dnn_mu);
    CudaDeviceAllocator::CaptureToken t =
        CudaDeviceAllocator::EnterStreamCapture(&executor, Kind::kCudnnHandle);
    lock.reset();
    CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
  });
  ASSERT_TRUE(CudaDeviceAllocator::WaitForYieldingCaptureForTesting(
      &executor, absl::Seconds(5)));

  std::move(notify_release).Cancel();
  release_hold.Notify();
  sync_done.WaitForNotification();
  cudnn_thread.reset();
  sync_thread.reset();
  holder.reset();

  EXPECT_TRUE(sync_acquired.load(std::memory_order_relaxed));
  EXPECT_FALSE(cudnn_entered_before_sync.load(std::memory_order_relaxed));
}

TEST(CudaDeviceAllocatorCaptureGuardTest,
     SyncVsCudnnHandleTrafficDoesNotStarve) {
  using Kind = CudaDeviceAllocator::CaptureKind;
  for (int variant = 0; variant < 2; ++variant) {
    MockStreamExecutor executor;
    absl::Mutex mu[2];
    std::atomic<bool> stop{false};
    std::vector<std::unique_ptr<tsl::Thread>> threads;
    for (int i = 0; i < 4; ++i) {
      absl::Mutex* m = variant == 0 ? &mu[0] : &mu[i % 2];
      threads.push_back(StartThread("cudnn_stress", [&, m] {
        while (!stop.load(std::memory_order_relaxed)) {
          CudaDeviceAllocator::YieldForPendingSync(&executor);
          auto lock = std::make_unique<absl::MutexLock>(*m);
          CudaDeviceAllocator::CaptureToken t =
              CudaDeviceAllocator::EnterStreamCapture(&executor,
                                                      Kind::kCudnnHandle);
          lock.reset();
          CudaDeviceAllocator::ExitStreamCapture(&executor, std::move(t));
        }
      }));
    }
    absl::Cleanup stop_and_join = [&] {
      stop.store(true, std::memory_order_relaxed);
      threads.clear();
    };
    for (int i = 0; i < 5; ++i) {
      EXPECT_THAT(Guard::AcquireWithTimeout(&executor, absl::Seconds(5)),
                  IsOk())
          << "variant=" << variant;
    }
  }
}

}  // namespace
}  // namespace stream_executor::gpu
