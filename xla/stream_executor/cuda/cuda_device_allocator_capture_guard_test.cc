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

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

#include "absl/functional/any_invocable.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "xla/stream_executor/cuda/cuda_device_allocator.h"
#include "xla/stream_executor/mock_stream_executor.h"
#include "xla/tsl/platform/env.h"

namespace stream_executor::gpu {
namespace {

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

}  // namespace
}  // namespace stream_executor::gpu
