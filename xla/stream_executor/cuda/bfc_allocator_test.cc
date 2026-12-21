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

#include "xla/tsl/framework/bfc_allocator.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/cuda/cuda_device_allocator.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/integrations/device_mem_allocator.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/trace_command_buffer_factory.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/framework/device_id.h"
#include "xla/tsl/platform/env.h"

namespace stream_executor::gpu {
namespace {

using ::absl_testing::IsOk;

constexpr size_t kGcTestAlignment = 256;

struct FragmentedGcAllocator {
  std::unique_ptr<tsl::BFCAllocator> allocator;
  size_t capacity = 0;
};

// Creates a growing VMM-backed BFC allocator with GC enabled and leaves one
// free region smaller than `capacity`, so a subsequent `capacity`-sized
// allocation must garbage-collect that region.
absl::StatusOr<FragmentedGcAllocator> CreateFragmentedReservedGcAllocator(
    StreamExecutor* executor, absl::string_view name,
    tsl::SubAllocator::Visitor free_visitor = nullptr) {
  std::vector<tsl::SubAllocator::Visitor> free_visitors;
  if (free_visitor) {
    free_visitors.push_back(std::move(free_visitor));
  }
  auto sub = std::make_unique<DeviceMemAllocator>(
      executor, tsl::PlatformDeviceId(0),
      std::vector<tsl::SubAllocator::Visitor>{}, std::move(free_visitors));
  ABSL_ASSIGN_OR_RETURN(uint64_t page,
                        executor->GetCollectiveMemoryGranularity());
  const size_t capacity = 4 * page;
  ABSL_RETURN_IF_ERROR(sub->ReserveMemory(capacity));
  tsl::BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  opts.garbage_collection = true;
  auto allocator = std::make_unique<tsl::BFCAllocator>(std::move(sub), capacity,
                                                       std::string(name), opts);
  void* small = allocator->AllocateRaw(kGcTestAlignment, kGcTestAlignment);
  if (small == nullptr) {
    return absl::InternalError("Initial small allocation failed");
  }
  allocator->DeallocateRaw(small);
  if (allocator->GetStats()->pool_bytes.value() >= capacity) {
    return absl::InternalError("Expected pool bytes to stay below capacity");
  }
  return FragmentedGcAllocator{std::move(allocator), capacity};
}

TEST(CudaBfcGrowthTest, FirstRequestCanSpanInitialBackingAndExtensionAtCap) {
  ASSERT_OK_AND_ASSIGN(auto* platform,
                       PlatformManager::PlatformWithId(cuda::kCudaPlatformId));
  if (platform->VisibleDeviceCount() < 1) {
    GTEST_SKIP() << "Requires CUDA";
  }
  ASSERT_OK_AND_ASSIGN(auto* executor, platform->ExecutorForDevice(0));
  auto sub =
      std::make_unique<DeviceMemAllocator>(executor, tsl::PlatformDeviceId(0));
  ASSERT_OK_AND_ASSIGN(uint64_t page,
                       executor->GetCollectiveMemoryGranularity());
  ASSERT_OK(sub->ReserveMemory(8 * page));
  tsl::BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  opts.enable_spatial_partitioning = true;
  opts.initial_region_bytes = 4 * page;
  tsl::BFCAllocator allocator(std::move(sub), 8 * page, "first_growth", opts);
  const tsl::AllocationAttributes upper{false, false, nullptr,
                                        tsl::AllocationEnd::kUpper};
  void* ptr = allocator.AllocateRaw(page, 8 * page, upper);
  ASSERT_NE(ptr, nullptr);
  EXPECT_EQ(allocator.GetStats()->pool_bytes.value(), 8 * page);
  auto activation = executor->Activate();
  const CUdeviceptr boundary = reinterpret_cast<CUdeviceptr>(ptr) + 4 * page;
  ASSERT_EQ(cuMemsetD32(boundary - sizeof(uint32_t), 42, 2), CUDA_SUCCESS);
  std::array<uint32_t, 2> values;
  ASSERT_EQ(
      cuMemcpyDtoH(values.data(), boundary - sizeof(uint32_t), sizeof(values)),
      CUDA_SUCCESS);
  EXPECT_EQ(values[0], 42);
  EXPECT_EQ(values[1], 42);
  EXPECT_EQ(allocator.AllocateRaw(page, page, upper), nullptr);
  allocator.DeallocateRaw(ptr);
}

// A growing VMM-backed arena (non-spatial) must still satisfy a request that
// only fits once an entirely free region is garbage-collected and re-mapped.
TEST(CudaBfcGrowthTest, GarbageCollectionReturnsFreeRegionForLargerRequest) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithId(cuda::kCudaPlatformId));
  if (platform->VisibleDeviceCount() < 1) {
    GTEST_SKIP() << "Requires CUDA";
  }
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(
      FragmentedGcAllocator arena,
      CreateFragmentedReservedGcAllocator(executor, "gc_full_capacity"));

  void* large = arena.allocator->AllocateRaw(kGcTestAlignment, arena.capacity);
  EXPECT_NE(large, nullptr);
  if (large != nullptr) {
    arena.allocator->DeallocateRaw(large);
  }
}

// A thread with an active stream capture allocates from a growing VMM-backed
// BFC arena while another thread garbage-collects that arena:
// `BFCAllocator::AllocateRawInternal` holds `mutex_` across
// `DeallocateFreeRegions` -> `DeviceMemAllocator::Free` ->
// `SynchronizeAllActivity`. This must not hang; on capture-wait timeout
// `SynchronizeAllActivity` returns false and this PJRT-only path unmaps
// without draining (same behavior as before the guard).
// TODO(wcui): Skip GC on reserved arenas while captures are active or defer
// region release.
TEST(CudaBfcGrowthTest, GarbageCollectionDuringStreamCaptureDoesNotHang) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithId(cuda::kCudaPlatformId));
  if (platform->VisibleDeviceCount() < 1) {
    GTEST_SKIP() << "Requires CUDA";
  }
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  if (executor->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 3, 0}) {
    GTEST_SKIP() << "Stream capture to graph requires CUDA driver 12.3+";
  }
  CudaDeviceAllocator::SetCaptureWaitTimeoutForTesting(executor,
                                                       absl::Milliseconds(100));
  absl::Cleanup reset_timeout = [executor] {
    CudaDeviceAllocator::ResetCaptureWaitTimeoutForTesting(executor);
  };
  const uint64_t before_timeouts =
      CudaDeviceAllocator::SyncTimeoutCountForTesting(executor);

  absl::Notification gc_freed_region;
  std::atomic<bool> notified{false};
  ASSERT_OK_AND_ASSIGN(
      FragmentedGcAllocator arena,
      CreateFragmentedReservedGcAllocator(
          executor, "gc_during_capture",
          [&](void* /*ptr*/, int /*index*/, size_t /*num_bytes*/) {
            if (!notified.exchange(true, std::memory_order_acq_rel)) {
              gc_freed_region.Notify();
            }
          }));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Stream> stream,
                       executor->CreateStream());
  absl::Notification done;
  void* large = nullptr;
  void* captured = nullptr;
  const absl::Time start = absl::Now();
  std::unique_ptr<tsl::Thread> scenario(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions(), "gc_scenario", [&] {
        absl::Notification capture_started;
        std::unique_ptr<tsl::Thread> capture_thread(
            tsl::Env::Default()->StartThread(
                tsl::ThreadOptions(), "capture_thread", [&] {
                  // The capture must neither hang nor be invalidated by a
                  // context synchronize from the garbage-collecting thread.
                  absl::StatusOr<std::unique_ptr<CommandBuffer>> traced =
                      TraceCommandBufferFactory::Create(
                          executor, stream.get(), [&](Stream*) -> absl::Status {
                            capture_started.Notify();
                            // Hold the capture until GC times out the 100 ms
                            // sync wait and invokes the free visitor before
                            // requesting `BFCAllocator::mutex_`.
                            if (!gc_freed_region.WaitForNotificationWithTimeout(
                                    absl::Seconds(10))) {
                              return absl::DeadlineExceededError(
                                  "Timed out waiting for GC to free region");
                            }
                            captured = arena.allocator->AllocateRaw(
                                kGcTestAlignment, kGcTestAlignment);
                            return absl::OkStatus();
                          });
                  EXPECT_THAT(traced, IsOk());
                }));
        capture_started.WaitForNotification();
        large = arena.allocator->AllocateRaw(kGcTestAlignment, arena.capacity);
        capture_thread.reset();
        done.Notify();
      }));
  if (!done.WaitForNotificationWithTimeout(absl::Seconds(30))) {
    // Crash OK: the threads are deadlocked and cannot be joined.
    LOG(FATAL) << "Deadlock: BFC garbage collection during stream capture";
  }
  scenario.reset();
  EXPECT_LT(absl::Now() - start, absl::Seconds(2));
  EXPECT_EQ(CudaDeviceAllocator::SyncTimeoutCountForTesting(executor),
            before_timeouts + 1);
  EXPECT_NE(large, nullptr);
  if (large != nullptr) {
    arena.allocator->DeallocateRaw(large);
  }
  if (captured != nullptr) {
    arena.allocator->DeallocateRaw(captured);
  }
}

}  // namespace
}  // namespace stream_executor::gpu
