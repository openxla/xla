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

#include "xla/stream_executor/gpu/buffer_debug_xor_checksum_kernel.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/runtime/buffer_debug_log_structs.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/buffer_debug_log.h"
#include "xla/stream_executor/gpu/gpu_kernel_registry.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/stream_executor/typed_kernel_factory.h"  // IWYU pragma: keep, required for KernelType::FactoryType::Create
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"

namespace se = stream_executor;

namespace stream_executor {
namespace {

using xla::gpu::BufferDebugLogEntry;
using xla::gpu::BufferDebugLogEntryId;
using xla::gpu::BufferDebugLogHeader;

class ChecksumKernelTest : public ::testing::Test {
 protected:
  void SetUp() override {
    std::string name = absl::AsciiStrToUpper(
        xla::PlatformUtil::CanonicalPlatformName("gpu").value());
    ASSERT_OK_AND_ASSIGN(platform_,
                         se::PlatformManager::PlatformWithName(name));
    ASSERT_OK_AND_ASSIGN(executor_, platform_->ExecutorForDevice(0));
    ASSERT_OK_AND_ASSIGN(stream_, executor_->CreateStream(std::nullopt));
    allocator_ =
        std::make_unique<StreamExecutorAddressAllocator>(stream_->parent());

    if (const auto* cc = executor_->GetDeviceDescription()
                             .gpu_compute_capability()
                             .cuda_compute_capability();
        cc != nullptr && !cc->IsAtLeastPascal()) {
      GTEST_SKIP()
          << "Buffer checksumming is not supported on CUDA architectures older "
             "than Pascal due to missing atomic fetch_add with system scope";
    }
  }

  template <typename T>
  absl::StatusOr<se::DeviceAddress<T>> CheckNotNull(
      se::DeviceAddress<T> device_memory, absl::string_view name) {
    if (device_memory.is_null()) {
      return absl::InternalError(
          absl::StrFormat("Device memory for %s is null", name));
    }
    return device_memory;
  }

  template <typename T>
  absl::Status AppendChecksumOnDevice(
      BufferDebugLogEntryId entry_id, const T& input,
      se::gpu::BufferDebugLog<BufferDebugLogEntry>& buffer_debug_log,
      stream_executor::ThreadDim dim = stream_executor::ThreadDim(1, 1, 1)) {
    // Load kernel
    gpu::GpuKernelRegistry registry =
        gpu::GpuKernelRegistry::GetGlobalRegistry();
    ABSL_ASSIGN_OR_RETURN(
        auto kernel,
        registry.LoadKernel<gpu::BufferDebugXorChecksumKernel>(executor_));

    // Setup device buffers
    ABSL_ASSIGN_OR_RETURN(se::DeviceAddress<uint8_t> device_input,
                          CheckNotNull(executor_->AllocateArray<uint8_t>(
                                           input.size() * sizeof(input[0])),
                                       "input"));
    auto cleanup_input =
        absl::MakeCleanup([&]() { executor_->Deallocate(&device_input); });

    // Call kernel
    ABSL_RETURN_IF_ERROR(stream_->Memcpy(&device_input, input.data(),
                                         input.size() * sizeof(input[0])));
    ABSL_RETURN_IF_ERROR(kernel.Launch(dim, stream_executor::BlockDim(1, 1, 1),
                                       stream_.get(), entry_id, device_input,
                                       device_input.ElementCount(),
                                       buffer_debug_log.GetDeviceHeader(),
                                       buffer_debug_log.GetDeviceEntries()));
    ABSL_RETURN_IF_ERROR(stream_->BlockHostUntilDone());

    // The result gets stored in `buffer_debug_log`.
    return absl::OkStatus();
  }

  se::Platform* platform_;
  se::StreamExecutor* executor_;
  std::unique_ptr<se::Stream> stream_;
  std::unique_ptr<StreamExecutorAddressAllocator> allocator_;
};

TEST_F(ChecksumKernelTest, ComputesCorrectChecksumForMultipleOf32Bit) {
  se::DeviceAddress<uint8_t> mem = executor_->AllocateArray<uint8_t>(1024);
  std::vector<uint8_t> input = std::vector<uint8_t>(1024, 0x55);
  // Xor with the expected checksum value.
  // Assumes the device uses little-endian byte order.
  input[1000] ^= 0x78;
  input[1001] ^= 0x56;
  input[1002] ^= 0x34;
  input[1003] ^= 0x12;
  constexpr uint32_t kExpectedChecksum = 0x12345678;

  ASSERT_OK_AND_ASSIGN(
      auto device_log,
      se::gpu::BufferDebugLog<BufferDebugLogEntry>::CreateOnDevice(*stream_,
                                                                   mem));

  EXPECT_OK(
      AppendChecksumOnDevice(BufferDebugLogEntryId{0}, input, device_log));

  ASSERT_OK_AND_ASSIGN(auto host_log, device_log.ReadFromDevice(*stream_));
  ASSERT_GE(host_log.size(), 1);
  EXPECT_EQ(host_log[0].value, kExpectedChecksum);
}

TEST_F(ChecksumKernelTest,
       PadsMostSignifantBitsOfIncomplete32BitInputWordWithZeros) {
  se::DeviceAddress<uint8_t> mem = executor_->AllocateArray<uint8_t>(1024);
  const std::vector<uint8_t> kInput = std::vector<uint8_t>(1023, 0x55);
  ASSERT_OK_AND_ASSIGN(
      auto device_log,
      se::gpu::BufferDebugLog<BufferDebugLogEntry>::CreateOnDevice(*stream_,
                                                                   mem));

  EXPECT_OK(
      AppendChecksumOnDevice(BufferDebugLogEntryId{0}, kInput, device_log));

  ASSERT_OK_AND_ASSIGN(auto host_log, device_log.ReadFromDevice(*stream_));
  ASSERT_GE(host_log.size(), 1);
  // Assumes the device uses little-endian byte order.
  EXPECT_EQ(host_log[0].value, 0x55000000);
}

TEST_F(ChecksumKernelTest, ComputesCorrectChecksumInParallel) {
  se::DeviceAddress<uint8_t> mem = executor_->AllocateArray<uint8_t>(1024);
  std::vector<uint32_t> input =
      std::vector<uint32_t>(64 * 1024 / sizeof(uint32_t), 0x55aa55aa);
  // Xor with the expected checksum value.
  input[1000] ^= 0x12345678;
  constexpr uint32_t kExpectedChecksum = 0x12345678;
  ASSERT_OK_AND_ASSIGN(
      auto device_log,
      se::gpu::BufferDebugLog<BufferDebugLogEntry>::CreateOnDevice(*stream_,
                                                                   mem));

  EXPECT_OK(AppendChecksumOnDevice(BufferDebugLogEntryId{0}, input, device_log,
                                   se::ThreadDim(2, 4, 8)));

  ASSERT_OK_AND_ASSIGN(auto host_log, device_log.ReadFromDevice(*stream_));
  ASSERT_GE(host_log.size(), 1);
  EXPECT_EQ(host_log[0].value, kExpectedChecksum);
}

TEST_F(ChecksumKernelTest, ComputesCorrectChecksumInParallelWithMaxThreads) {
  se::DeviceAddress<uint8_t> mem = executor_->AllocateArray<uint8_t>(1024);
  std::vector<uint32_t> input =
      std::vector<uint32_t>(64 * 1024 / sizeof(uint32_t), 0x55aa55aa);
  // Xor with the expected checksum value.
  input[1000] ^= 0x12345678;
  constexpr uint32_t kExpectedChecksum = 0x12345678;
  ASSERT_OK_AND_ASSIGN(
      auto device_log,
      se::gpu::BufferDebugLog<BufferDebugLogEntry>::CreateOnDevice(*stream_,
                                                                   mem));

  EXPECT_OK(AppendChecksumOnDevice(BufferDebugLogEntryId{0}, input, device_log,
                                   se::ThreadDim(128, 4, 2)));

  ASSERT_OK_AND_ASSIGN(auto host_log, device_log.ReadFromDevice(*stream_));
  ASSERT_GE(host_log.size(), 1);
  EXPECT_EQ(host_log[0].value, kExpectedChecksum);
}

TEST_F(ChecksumKernelTest, AppendsChecksumsToLog) {
  se::DeviceAddress<uint8_t> mem = executor_->AllocateArray<uint8_t>(1024);
  constexpr std::array<uint32_t, 1> kInput123 = {0x01230123};
  constexpr std::array<uint32_t, 1> kInput456 = {0x04560456};
  constexpr std::array<uint32_t, 1> kInput789 = {0x07890789};
  ASSERT_OK_AND_ASSIGN(
      auto device_log,
      se::gpu::BufferDebugLog<BufferDebugLogEntry>::CreateOnDevice(*stream_,
                                                                   mem));

  EXPECT_OK(AppendChecksumOnDevice(BufferDebugLogEntryId{123}, kInput123,
                                   device_log));
  EXPECT_OK(AppendChecksumOnDevice(BufferDebugLogEntryId{456}, kInput456,
                                   device_log));
  EXPECT_OK(AppendChecksumOnDevice(BufferDebugLogEntryId{789}, kInput789,
                                   device_log));

  ASSERT_OK_AND_ASSIGN(auto host_log, device_log.ReadFromDevice(*stream_));
  ASSERT_GE(host_log.size(), 3);
  EXPECT_EQ(host_log[0].entry_id, 123);
  EXPECT_EQ(host_log[0].value, 0x01230123);
  EXPECT_EQ(host_log[1].entry_id, 456);
  EXPECT_EQ(host_log[1].value, 0x04560456);
  EXPECT_EQ(host_log[2].entry_id, 789);
  EXPECT_EQ(host_log[2].value, 0x07890789);
}

TEST_F(ChecksumKernelTest, DiscardsOverflowingChecksums) {
  se::DeviceAddress<uint8_t> mem = executor_->AllocateArray<uint8_t>(
      sizeof(BufferDebugLogHeader) + sizeof(BufferDebugLogEntry) * 2);
  constexpr std::array<uint32_t, 1> kInput123 = {0x01230123};
  constexpr std::array<uint32_t, 1> kInput456 = {0x04560456};
  constexpr std::array<uint32_t, 1> kInput789 = {0x07890789};
  ASSERT_OK_AND_ASSIGN(
      auto device_log,
      se::gpu::BufferDebugLog<BufferDebugLogEntry>::CreateOnDevice(*stream_,
                                                                   mem));

  EXPECT_OK(AppendChecksumOnDevice(BufferDebugLogEntryId{123}, kInput123,
                                   device_log));
  EXPECT_OK(AppendChecksumOnDevice(BufferDebugLogEntryId{456}, kInput456,
                                   device_log));
  // This entry will be discarded.
  EXPECT_OK(AppendChecksumOnDevice(BufferDebugLogEntryId{789}, kInput789,
                                   device_log));

  ASSERT_OK_AND_ASSIGN(auto host_log, device_log.ReadFromDevice(*stream_));
  ASSERT_GE(host_log.size(), 2);
  EXPECT_EQ(host_log[0].entry_id, 123);
  EXPECT_EQ(host_log[0].value, 0x01230123);
  EXPECT_EQ(host_log[1].entry_id, 456);
  EXPECT_EQ(host_log[1].value, 0x04560456);
}

TEST_F(ChecksumKernelTest, ComputesCorrectChecksumAcrossAllBlockSizes) {
  constexpr std::array<se::ThreadDim, 11> kBlockDims = {
      se::ThreadDim(1, 1, 1),   se::ThreadDim(2, 1, 1),
      se::ThreadDim(4, 1, 1),   se::ThreadDim(2, 2, 2),
      se::ThreadDim(16, 1, 1),  se::ThreadDim(4, 2, 4),
      se::ThreadDim(64, 1, 1),  se::ThreadDim(128, 1, 1),
      se::ThreadDim(256, 1, 1), se::ThreadDim(512, 1, 1),
      se::ThreadDim(128, 4, 2),
  };

  // Use a non-uniform input whose length is not a multiple of 1024 so every
  // active lane contributes distinct bits to the reduction.
  std::vector<uint32_t> input(4099);
  uint32_t expected_checksum = 0;
  for (uint32_t i = 0; i < input.size(); ++i) {
    input[i] = (i * i * i) ^ (i << 16);
    expected_checksum ^= input[i];
  }

  se::DeviceAddress<uint8_t> mem = executor_->AllocateArray<uint8_t>(1024);
  ASSERT_FALSE(mem.is_null());
  auto cleanup_mem = absl::MakeCleanup([&]() { executor_->Deallocate(&mem); });

  for (const se::ThreadDim& dim : kBlockDims) {
    SCOPED_TRACE(absl::StrFormat("ThreadDim(%u, %u, %u)", dim.x, dim.y, dim.z));
    ASSERT_OK_AND_ASSIGN(
        auto device_log,
        se::gpu::BufferDebugLog<BufferDebugLogEntry>::CreateOnDevice(*stream_,
                                                                     mem));
    ASSERT_OK(AppendChecksumOnDevice(BufferDebugLogEntryId{0}, input,
                                     device_log, dim));
    ASSERT_OK_AND_ASSIGN(auto host_log, device_log.ReadFromDevice(*stream_));
    ASSERT_EQ(host_log.size(), 1);
    EXPECT_EQ(host_log[0].value, expected_checksum);
  }
}

TEST_F(ChecksumKernelTest, ComputesCorrectChecksumForBufferLargerThan16GiB) {
  // 16 GiB + 64 bytes has (2^32 + 16) uint32_t elements, exceeding UINT32_MAX.
  constexpr uint64_t kLargeInputBytes = (uint64_t{1} << 34) + 64;
  constexpr int64_t kMinFreeBytes = int64_t{20} << 30;
  int64_t free_bytes = 0;
  int64_t total_bytes = 0;
  if (!executor_->DeviceMemoryUsage(&free_bytes, &total_bytes) ||
      free_bytes < kMinFreeBytes) {
    GTEST_SKIP() << "Requires >= 20 GiB free device memory (available: "
                 << free_bytes << " bytes).";
  }

  se::DeviceAddress<uint8_t> mem = executor_->AllocateArray<uint8_t>(1024);
  ASSERT_FALSE(mem.is_null());
  auto cleanup_mem = absl::MakeCleanup([&]() { executor_->Deallocate(&mem); });

  se::DeviceAddress<uint8_t> device_input =
      executor_->AllocateArray<uint8_t>(kLargeInputBytes);
  ASSERT_FALSE(device_input.is_null());
  auto cleanup_input =
      absl::MakeCleanup([&]() { executor_->Deallocate(&device_input); });

  ASSERT_OK(stream_->MemZero(&device_input, kLargeInputBytes));
  constexpr uint32_t kHeadWord = 0x12345678u;
  constexpr uint32_t kTailWord = 0x0f0f0f0fu;
  se::DeviceAddress<uint8_t> head_slice =
      device_input.GetSlice(0, sizeof(uint32_t));
  se::DeviceAddress<uint8_t> tail_slice =
      device_input.GetSlice((uint64_t{1} << 34) + 16, sizeof(uint32_t));
  ASSERT_OK(stream_->Memcpy(&head_slice, &kHeadWord, sizeof(uint32_t)));
  ASSERT_OK(stream_->Memcpy(&tail_slice, &kTailWord, sizeof(uint32_t)));

  ASSERT_OK_AND_ASSIGN(
      auto device_log,
      se::gpu::BufferDebugLog<BufferDebugLogEntry>::CreateOnDevice(*stream_,
                                                                   mem));
  gpu::GpuKernelRegistry registry = gpu::GpuKernelRegistry::GetGlobalRegistry();
  ASSERT_OK_AND_ASSIGN(
      auto kernel,
      registry.LoadKernel<gpu::BufferDebugXorChecksumKernel>(executor_));
  ASSERT_OK(kernel.Launch(
      se::ThreadDim(1024, 1, 1), se::BlockDim(1, 1, 1), stream_.get(),
      BufferDebugLogEntryId{0}, device_input, device_input.ElementCount(),
      device_log.GetDeviceHeader(), device_log.GetDeviceEntries()));
  ASSERT_OK(stream_->BlockHostUntilDone());

  ASSERT_OK_AND_ASSIGN(auto host_log, device_log.ReadFromDevice(*stream_));
  ASSERT_EQ(host_log.size(), 1);
  EXPECT_EQ(host_log[0].value, kHeadWord ^ kTailWord);
}

}  // namespace
}  // namespace stream_executor
