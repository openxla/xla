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

#include "xla/stream_executor/cuda/cuda_host_allocator.h"

#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/strings/ascii.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "xla/stream_executor/cuda/cuda_device_allocator.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "tsl/platform/numa.h"

namespace stream_executor::gpu {
namespace {

class CudaHostAllocatorTest : public ::testing::TestWithParam<int32_t> {};

TEST_P(CudaHostAllocatorTest, AllocateAndFree) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  CudaHostAllocator allocator(executor, GetParam());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocation> allocation,
                       allocator.Allocate(1024));
  ASSERT_NE(allocation, nullptr);
  EXPECT_NE(allocation->address().opaque(), nullptr);
  EXPECT_EQ(allocation->address().size(), 1024);

  // Verify the host memory is accessible.
  std::memset(allocation->address().opaque(), 0xAB, 1024);
}

TEST_P(CudaHostAllocatorTest, AllocateZeroBytes) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));

  CudaHostAllocator allocator(executor, GetParam());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocation> allocation,
                       allocator.Allocate(0));
  ASSERT_NE(allocation, nullptr);
  EXPECT_EQ(allocation->address().opaque(), nullptr);
}

TEST_P(CudaHostAllocatorTest, MemcpyRoundTrip) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Stream> stream,
                       executor->CreateStream());

  CudaHostAllocator host_allocator(executor, GetParam());
  CudaDeviceAllocator device_allocator(executor);

  constexpr int kSize = 1024;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocation> host_alloc,
                       host_allocator.Allocate(kSize));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocation> device_alloc,
                       device_allocator.Allocate(kSize));

  // Create a span over pinned host memory and write a pattern.
  absl::Span<uint8_t> host_span(
      static_cast<uint8_t*>(host_alloc->address().opaque()), kSize);
  for (int i = 0; i < kSize; i++) {
    host_span[i] = static_cast<uint8_t>(i);
  }

  // Copy pinned host memory to device.
  DeviceAddressBase device_addr = device_alloc->address();
  ASSERT_OK(stream->Memcpy(&device_addr, host_span.data(), kSize));

  // Zero the host buffer and copy back from device.
  std::memset(host_span.data(), 0, kSize);
  ASSERT_OK(stream->Memcpy(host_span.data(), device_addr, kSize));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Verify the data roundtripped correctly.
  for (int i = 0; i < kSize; i++) {
    EXPECT_EQ(host_span[i], static_cast<uint8_t>(i))
        << "mismatch at byte " << i;
  }
}

// Returns the VmFlags of the mapping that contains `ptr`, from
// /proc/self/smaps.
std::optional<std::string> GetVmFlags(const void* ptr) {
  const auto address = absl::bit_cast<uintptr_t>(ptr);
  std::ifstream smaps("/proc/self/smaps");
  std::string line;
  bool in_mapping = false;
  while (std::getline(smaps, line)) {
    absl::string_view rest = line;
    if (absl::ConsumePrefix(&rest, "VmFlags:")) {
      if (in_mapping) {
        return std::string(absl::StripLeadingAsciiWhitespace(rest));
      }
      continue;
    }
    // Each mapping starts with "<begin>-<end> <perms> ...", in hex.
    std::pair<absl::string_view, absl::string_view> range =
        absl::StrSplit(absl::string_view(line).substr(0, line.find(' ')), '-');
    uintptr_t begin = 0;
    uintptr_t end = 0;
    if (absl::SimpleHexAtoi(range.first, &begin) &&
        absl::SimpleHexAtoi(range.second, &end)) {
      in_mapping = begin <= address && address < end;
    }
  }
  return std::nullopt;
}

TEST(CudaHostAllocatorNumaTest, ForkedChildrenDoNotGetNumaMemory) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("CUDA"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  if (executor->GetDeviceDescription().confidential_computing_enabled()) {
    GTEST_SKIP() << "Confidential computing uses cuMemHostAlloc";
  }
  CudaHostAllocator allocator(executor, /*numa_node=*/0);
  // Two pages always include a whole page, the first one that starts in them.
  const size_t page_size = sysconf(_SC_PAGESIZE);
  size_t space = 2 * page_size;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryAllocation> allocation,
                       allocator.Allocate(space));
  void* page = allocation->address().opaque();
  ASSERT_NE(std::align(page_size, page_size, page, space), nullptr);
  // Flags of the first page entirely inside the allocation.
  std::optional<std::string> vm_flags = GetVmFlags(page);
  if (!vm_flags.has_value()) {
    GTEST_SKIP() << "No VmFlags in /proc/self/smaps";
  }
  // "dc": do not copy this area on fork (MADV_DONTFORK).
  EXPECT_THAT(absl::StrSplit(*vm_flags, ' ', absl::SkipEmpty()),
              ::testing::Contains("dc"))
      << *vm_flags;
}

INSTANTIATE_TEST_SUITE_P(NumaAffinity, CudaHostAllocatorTest,
                         ::testing::Values(tsl::port::kNUMANoAffinity, 0),
                         [](const auto& info) {
                           return info.param == tsl::port::kNUMANoAffinity
                                      ? "NoAffinity"
                                      : "Numa0";
                         });

}  // namespace
}  // namespace stream_executor::gpu
