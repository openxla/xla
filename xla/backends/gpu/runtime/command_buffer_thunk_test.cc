/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/runtime/command_buffer_thunk.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <thread>  // NOLINT
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/types/span.h"
#include "tsl/profiler/lib/profiler_lock.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/codegen/kernels/custom_kernel.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/libraries/cublas/gemm_config.h"
#include "xla/backends/gpu/runtime/annotation.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_memory.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/command_buffer_cmd_emitter.h"
#include "xla/backends/gpu/runtime/command_executor.h"
#include "xla/backends/gpu/runtime/conditional_thunk.h"
#include "xla/backends/gpu/runtime/device_to_device_copy_thunk.h"
#include "xla/backends/gpu/runtime/gpublas_lt_matmul_thunk.h"
#include "xla/backends/gpu/runtime/kernel_thunk.h"
#include "xla/backends/gpu/runtime/memset_thunk.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk_test_utils.h"
#include "xla/backends/gpu/runtime/while_loop.h"
#include "xla/backends/gpu/runtime/while_thunk.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/core/collectives/symmetric_memory.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/runtime/buffer_use.h"
#include "xla/runtime/device_id.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/platform_util.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/cuda/cuda_graph_annotation_registry.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/gpu_test_kernels.h"
#include "xla/stream_executor/gpu/gpu_test_kernels_fatbin.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/stream_executor/stream_executor_memory_allocator.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::MatchesRegex;

using MemoryAccess = BufferUse::MemoryAccess;
using KernelArgsPacking = se::KernelLoaderSpec::KernelArgsPacking;

namespace {

se::StreamExecutor* GpuExecutor() {
  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  auto* platform = se::PlatformManager::PlatformWithName(name).value();
  return platform->ExecutorForDevice(0).value();
}

struct OwningExecutableSource {
  std::string text;
  std::vector<uint8_t> binary;

  explicit operator Thunk::ExecutableSource() const { return {text, binary}; }
};

absl::StatusOr<OwningExecutableSource> ExecutableSource() {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<uint8_t> fatbin,
      se::gpu::GetGpuTestKernelsFatbin(GpuExecutor()->GetPlatform()->Name()));
  return OwningExecutableSource{/*text=*/{},
                                /*binary=*/fatbin};
}

KernelArgsPacking CreateDefaultArgsPacking() {
  using Packed = absl::StatusOr<std::unique_ptr<se::KernelArgsPackedArrayBase>>;

  return [=](const se::Kernel& kernel, const se::KernelArgs& args) -> Packed {
    auto* mem_args = se::Cast<se::KernelArgsDeviceAddressArray>(&args);

    return se::PackKernelArgs(mem_args->device_addr_args(),
                              args.number_of_shared_bytes());
  };
}

// Some of the tests rely on CUDA 12.3+ features.
bool IsAtLeastCuda12300(const se::StreamExecutor* stream_executor) {
  const auto& device_description = stream_executor->GetDeviceDescription();
  const auto* cuda_cc =
      device_description.gpu_compute_capability().cuda_compute_capability();
  if (cuda_cc != nullptr) {
    // We need a recent driver to support the feature at runtime and we need a
    // recent version of the toolkit at compile time, so that we have access to
    // the driver's headers.
    if (std::min(device_description.driver_version(),
                 device_description.compile_time_toolkit_version()) >=
        stream_executor::SemanticVersion(12, 3, 0)) {
      return true;
    }
  }

  return false;
}

// Give a short alias to synchronization mode.
static constexpr auto serialize =
    CommandExecutor::SynchronizationMode::kSerialize;

class RequiresUpdateOnExecuteMemsetThunk : public Memset32BitValueThunk {
 public:
  RequiresUpdateOnExecuteMemsetThunk(Thunk::ThunkInfo thunk_info,
                                     uint32_t value,
                                     const BufferAllocation::Slice& destination,
                                     int* record_count)
      : Memset32BitValueThunk(std::move(thunk_info), value, destination),
        record_count_(record_count) {}

  absl::StatusOr<const se::CommandBuffer::Command*> Record(
      const Thunk::ExecuteParams& execute_params,
      const RecordParams& record_params, RecordAction record_action,
      se::CommandBuffer* command_buffer) override {
    ++*record_count_;
    return Memset32BitValueThunk::Record(execute_params, record_params,
                                         std::move(record_action),
                                         command_buffer);
  }

  bool requires_update_on_execute() const override { return true; }

 private:
  int* record_count_;
};

class CountingDeviceToDeviceCopyThunk : public DeviceToDeviceCopyThunk {
 public:
  CountingDeviceToDeviceCopyThunk(Thunk::ThunkInfo thunk_info,
                                  const ShapedSlice& source_buffer,
                                  const ShapedSlice& destination_buffer,
                                  int64_t mem_size, int* record_count)
      : DeviceToDeviceCopyThunk(std::move(thunk_info), source_buffer,
                                destination_buffer, mem_size),
        record_count_(record_count) {}

  absl::StatusOr<const se::CommandBuffer::Command*> Record(
      const Thunk::ExecuteParams& execute_params,
      const RecordParams& record_params, RecordAction record_action,
      se::CommandBuffer* command_buffer) override {
    ++*record_count_;
    return DeviceToDeviceCopyThunk::Record(execute_params, record_params,
                                           std::move(record_action),
                                           command_buffer);
  }

 private:
  int* record_count_;
};

}  // namespace

TEST(CommandBufferThunkTest, DeviceToDeviceCopy) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;
  Shape shape = ShapeUtil::MakeShape(S32, {length});
  // Prepare arguments: a=42, b=0
  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(length, 0);
  se::DeviceAddress<int32_t> b =
      stream_executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 42, byte_length));
  ASSERT_OK(stream->MemZero(&b, byte_length));

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc_a(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation alloc_b(/*index=*/1, byte_length, /*color=*/0);

  BufferAllocation::Slice slice_a(&alloc_a, 0, byte_length);
  BufferAllocation::Slice slice_b(&alloc_b, 0, byte_length);

  // Prepare commands sequence for constructing command buffer.
  CommandSequence commands;
  commands.Emplace<DeviceToDeviceCopyThunk>(
      Thunk::ThunkInfo(), ShapedSlice{slice_a, shape},
      ShapedSlice{slice_b, shape}, byte_length);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  // Construct a thunk with command sequence.
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a, b}, 0, &allocator);

  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  // Execute command buffer thunk and verify that it copied the memory.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `b` data back to host.
  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 42));

  // Try to update the command buffer with the same buffers.
  ASSERT_OK(stream->MemZero(&b, byte_length));

  // Thunk execution should automatically update underlying command buffer.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `b` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 42));
}

TEST(CommandBufferThunkTest, UpdatePolicyIgnoresVaRemappedAllocations) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;
  Shape shape = ShapeUtil::MakeShape(S32, {length});

  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(length, 0);
  se::DeviceAddress<int32_t> c =
      stream_executor->AllocateArray<int32_t>(length, 0);
  se::DeviceAddress<int32_t> b =
      stream_executor->AllocateArray<int32_t>(length, 0);
  se::DeviceAddress<int32_t> d =
      stream_executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 42, byte_length));
  ASSERT_OK(stream->Memset32(&c, 7, byte_length));
  ASSERT_OK(stream->MemZero(&b, byte_length));
  ASSERT_OK(stream->MemZero(&d, byte_length));

  BufferAllocation alloc_src(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation alloc_dst(/*index=*/1, byte_length, /*color=*/0);

  BufferAllocation::Slice slice_src(&alloc_src, 0, byte_length);
  BufferAllocation::Slice slice_dst(&alloc_dst, 0, byte_length);

  CommandSequence commands;
  commands.Emplace<DeviceToDeviceCopyThunk>(
      Thunk::ThunkInfo(), ShapedSlice{slice_src, shape},
      ShapedSlice{slice_dst, shape}, byte_length);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  std::vector<BufferAllocation::Index> persistent_alloc_indices = {0};

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a, b}, 0, &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices(persistent_alloc_indices);
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));
  ASSERT_EQ(dst, std::vector<int32_t>(4, 42));

  ASSERT_OK(stream->MemZero(&b, byte_length));
  BufferAllocations source_changed_allocations({c, b}, 0, &allocator);
  params = thunk_params.WithBufferAllocations(&source_changed_allocations)
               .ExecuteParams();

  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));
  ASSERT_EQ(dst, std::vector<int32_t>(4, 42));

  BufferAllocations dynamic_changed_allocations({c, d}, 0, &allocator);
  params = thunk_params.WithBufferAllocations(&dynamic_changed_allocations)
               .ExecuteParams();

  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), d, byte_length));
  ASSERT_EQ(dst, std::vector<int32_t>(4, 7));
}

TEST(CommandBufferThunkTest, CachedDynamicAllocationsTrackAddressChanges) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());
  constexpr int64_t kLength = 4;
  constexpr int64_t kBytes = sizeof(int32_t) * kLength;
  Shape shape = ShapeUtil::MakeShape(S32, {kLength});
  auto a = stream_executor->AllocateArray<int32_t>(kLength, 0);
  auto b = stream_executor->AllocateArray<int32_t>(kLength, 0);
  auto c = stream_executor->AllocateArray<int32_t>(kLength, 0);
  ASSERT_OK(stream->Memset32(&a, 42, kBytes));
  ASSERT_OK(stream->Memset32(&c, 7, kBytes));

  BufferAllocation source(0, kBytes, 0);
  BufferAllocation destination(1, kBytes, 0);
  int record_count = 0;
  CommandSequence commands;
  commands.Emplace<CountingDeviceToDeviceCopyThunk>(
      Thunk::ThunkInfo(),
      ShapedSlice{BufferAllocation::Slice(&source, 0, kBytes), shape},
      ShapedSlice{BufferAllocation::Slice(&destination, 0, kBytes), shape},
      kBytes, &record_count);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);
  se::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations ab({a, b}, 0, &allocator);
  BufferAllocations cb({c, b}, 0, &allocator);

  // The destination is persistent and the source is dynamic. The persistent
  // allocation indices stay the same for the lifetime of the thunk.
  TestThunkParams params(stream_executor, &ab, stream.get());
  params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({1});
  auto execute = [&](BufferAllocations& allocations) {
    return thunk.ExecuteOnStream(
        params.WithBufferAllocations(&allocations).ExecuteParams());
  };
  std::vector<int32_t> result(kLength);

  // Unchanged addresses replay without recording.
  ASSERT_OK(execute(ab));
  ASSERT_OK(execute(ab));
  ASSERT_OK(stream->BlockHostUntilDone());
  ASSERT_OK(stream->Memcpy(result.data(), b, kBytes));
  EXPECT_THAT(result, ElementsAre(42, 42, 42, 42));
  EXPECT_EQ(record_count, 1);

  // The cached dynamic allocation indices must still be checked for address
  // changes on every execution.
  ASSERT_OK(execute(cb));
  ASSERT_OK(stream->BlockHostUntilDone());
  ASSERT_OK(stream->Memcpy(result.data(), b, kBytes));
  EXPECT_THAT(result, ElementsAre(7, 7, 7, 7));
  EXPECT_EQ(record_count, 2);

  ASSERT_OK(execute(ab));
  ASSERT_OK(execute(ab));
  ASSERT_OK(stream->BlockHostUntilDone());
  ASSERT_OK(stream->Memcpy(result.data(), b, kBytes));
  EXPECT_THAT(result, ElementsAre(42, 42, 42, 42));
  EXPECT_EQ(record_count, 3);
}

TEST(CommandBufferThunkTest, AbsentPersistentAllocIndicesFallsBackToThunks) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kLength = 4;
  constexpr int64_t kByteLength = sizeof(int32_t) * kLength;
  Shape shape = ShapeUtil::MakeShape(S32, {kLength});

  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(kLength, 0);
  se::DeviceAddress<int32_t> b =
      stream_executor->AllocateArray<int32_t>(kLength, 0);
  ASSERT_OK(stream->Memset32(&a, 42, kByteLength));
  ASSERT_OK(stream->MemZero(&b, kByteLength));

  BufferAllocation source(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation destination(/*index=*/1, kByteLength, /*color=*/0);
  BufferAllocation::Slice source_slice(&source, 0, kByteLength);
  BufferAllocation::Slice destination_slice(&destination, 0, kByteLength);

  // Command sequence that counts how many times commands are recorded into a
  // command buffer.
  int record_count = 0;
  CommandSequence commands;
  commands.Emplace<CountingDeviceToDeviceCopyThunk>(
      Thunk::ThunkInfo(), ShapedSlice{source_slice, shape},
      ShapedSlice{destination_slice, shape}, kByteLength, &record_count);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  // Fallback thunk sequence that executes the same copy in op-by-op mode.
  ThunkSequence fallback_thunks;
  fallback_thunks.push_back(std::make_unique<DeviceToDeviceCopyThunk>(
      Thunk::ThunkInfo(), ShapedSlice{source_slice, shape},
      ShapedSlice{destination_slice, shape}, kByteLength));

  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1,
                           std::make_unique<SequentialThunk>(
                               Thunk::ThunkInfo(), std::move(fallback_thunks)));

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a, b}, /*device_ordinal=*/0, &allocator);

  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get());

  // With absent persistent allocation indices, initialization skips command
  // buffer creation and execution falls back to the thunk sequence.
  ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));
  EXPECT_EQ(record_count, 0);

  Thunk::ExecuteParams absent_params = thunk_params.ExecuteParams();

  std::vector<int32_t> result(kLength, 0);
  for (int i = 0; i < 3; ++i) {
    ASSERT_OK(stream->MemZero(&b, kByteLength));
    ASSERT_OK(thunk.ExecuteOnStream(absent_params));
    ASSERT_OK(stream->BlockHostUntilDone());

    std::fill(result.begin(), result.end(), 0);
    ASSERT_OK(stream->Memcpy(result.data(), b, kByteLength));
    EXPECT_EQ(result, std::vector<int32_t>(kLength, 42));
    EXPECT_EQ(record_count, 0);
  }

  // Once persistent allocation indices become available, the thunk records
  // and executes the command buffer.
  std::vector<BufferAllocation::Index> persistent_alloc_indices = {0, 1};
  thunk_params.WithPersistentAllocIndices(persistent_alloc_indices);
  ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));
  EXPECT_EQ(record_count, 1);

  Thunk::ExecuteParams present_params = thunk_params.ExecuteParams();

  ASSERT_OK(stream->MemZero(&b, kByteLength));
  ASSERT_OK(thunk.ExecuteOnStream(present_params));
  ASSERT_OK(stream->BlockHostUntilDone());

  std::fill(result.begin(), result.end(), 0);
  ASSERT_OK(stream->Memcpy(result.data(), b, kByteLength));
  EXPECT_EQ(result, std::vector<int32_t>(kLength, 42));
  EXPECT_EQ(record_count, 1);

  // Executing again with unchanged buffers must not trigger an update.
  ASSERT_OK(stream->MemZero(&b, kByteLength));
  ASSERT_OK(thunk.ExecuteOnStream(present_params));
  ASSERT_OK(stream->BlockHostUntilDone());

  std::fill(result.begin(), result.end(), 0);
  ASSERT_OK(stream->Memcpy(result.data(), b, kByteLength));
  EXPECT_EQ(result, std::vector<int32_t>(kLength, 42));
  EXPECT_EQ(record_count, 1);
}

TEST(CommandBufferThunkTest,
     AbsentPersistentAllocIndicesWithoutFallbackThunksIsError) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kByteLength = sizeof(uint32_t);
  se::DeviceAddress<uint32_t> destination =
      stream_executor->AllocateArray<uint32_t>(1, 0);
  BufferAllocation allocation(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&allocation, /*offset=*/0, kByteLength);

  CommandSequence commands;
  commands.Emplace<Memset32BitValueThunk>(Thunk::ThunkInfo(), /*value=*/42,
                                          slice);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({destination}, /*device_ordinal=*/0,
                                &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get());
  Thunk::ExecuteParams absent_params = thunk_params.ExecuteParams();

  EXPECT_THAT(thunk.ExecuteOnStream(absent_params),
              ::absl_testing::StatusIs(absl::StatusCode::kInternal));
}

TEST(CommandBufferThunkTest,
     RequiresUpdateOnExecuteWithAllAllocationsPersistent) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kByteLength = sizeof(uint32_t);
  se::DeviceAddress<uint32_t> destination =
      stream_executor->AllocateArray<uint32_t>(1, 0);
  BufferAllocation allocation(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&allocation, /*offset=*/0, kByteLength);

  int record_count = 0;
  CommandSequence commands;
  commands.Emplace<RequiresUpdateOnExecuteMemsetThunk>(
      Thunk::ThunkInfo(), /*value=*/42, slice, &record_count);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  std::vector<BufferAllocation::Index> persistent_alloc_indices = {0};
  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({destination}, /*device_ordinal=*/0,
                                &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices(persistent_alloc_indices);
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(record_count, 1);

  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(record_count, 2);
}

TEST(CommandBufferThunkTest, MemzeroThunk) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;
  Shape shape = ShapeUtil::MakeShape(S32, {length});

  // Prepare arguments: a=42
  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(length, 0);
  ASSERT_OK(stream->Memset32(&a, 42, byte_length));

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc_a(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation::Slice slice_a(&alloc_a, 0, byte_length);

  // Prepare commands sequence for constructing command buffer.
  CommandSequence commands;
  commands.Emplace<MemzeroThunk>(Thunk::ThunkInfo(),
                                 ShapedSlice{slice_a, shape});
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  // Construct a thunk with command sequence.
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a}, 0, &allocator);

  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  // Execute command buffer thunk and verify that it zeroes the memory.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `a` data back to host.
  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), a, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 0));
}

TEST(CommandBufferThunkTest, Memset32Cmd) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  // Prepare arguments: a=42
  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 42, byte_length));

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc_a(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation::Slice slice_a(&alloc_a, 0, byte_length);

  // Prepare commands sequence for constructing command buffer.
  Memset32BitValueThunk memset_thunk(Thunk::ThunkInfo(), /*value=*/84, slice_a);
  CommandSequence commands;
  commands.Append(&memset_thunk);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  // Construct a thunk with command sequence.
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a}, 0, &allocator);

  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  // Execute command buffer thunk and verify that it set the memory.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `a` data back to host.
  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), a, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 84));
}

TEST(CommandBufferThunkTest, Memset32CmdCommandBuffersDisabledDuringProfiling) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  // Prepare arguments: a=42
  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 42, byte_length));

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc_a(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation::Slice slice_a(&alloc_a, 0, byte_length);

  // Memset32BitValueThunk implements Command directly, so the same thunk is
  // used for both the fallback ThunkSequence and the CommandSequence.
  auto memset_thunk =
      std::make_unique<Memset32BitValueThunk>(Thunk::ThunkInfo(), 84, slice_a);
  Memset32BitValueThunk* memset_thunk_ptr = memset_thunk.get();
  ThunkSequence thunks;
  thunks.push_back(std::move(memset_thunk));
  auto seq_thunks =
      std::make_unique<SequentialThunk>(Thunk::ThunkInfo(), std::move(thunks));
  CommandSequence commands;
  commands.Append(memset_thunk_ptr);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  constexpr bool kProfileCommandBuffersEnabled = false;
  CommandBufferThunkOptions options;
  options.enable_command_buffers_during_profiling =
      kProfileCommandBuffersEnabled;
  // Construct a thunk with command sequence.
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1, std::move(seq_thunks),
                           options);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a}, 0, &allocator);

  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  ASSERT_OK_AND_ASSIGN(auto profiler_lock,
                       tsl::profiler::ProfilerLock::Acquire());
  // Execute command buffer thunk and verify that it set the memory.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `a` data back to host.
  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), a, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 84));
}

TEST(CommandBufferThunkTest, Memset32CmdCommandBuffersEnabledDuringProfiling) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;

  // Prepare arguments: a=42
  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 42, byte_length));

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc_a(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation::Slice slice_a(&alloc_a, 0, byte_length);

  // Memset32BitValueThunk implements Command directly, so the same thunk is
  // used for both the fallback ThunkSequence and the CommandSequence.
  auto memset_thunk =
      std::make_unique<Memset32BitValueThunk>(Thunk::ThunkInfo(), 84, slice_a);
  Memset32BitValueThunk* memset_thunk_ptr = memset_thunk.get();
  ThunkSequence thunks;
  thunks.push_back(std::move(memset_thunk));
  auto seq_thunks =
      std::make_unique<SequentialThunk>(Thunk::ThunkInfo(), std::move(thunks));
  CommandSequence commands;
  commands.Append(memset_thunk_ptr);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  constexpr bool kProfileCommandBuffersEnabled = true;
  CommandBufferThunkOptions options;
  options.enable_command_buffers_during_profiling =
      kProfileCommandBuffersEnabled;
  // Construct a thunk with command sequence.
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1, std::move(seq_thunks),
                           options);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a}, 0, &allocator);

  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  ASSERT_OK_AND_ASSIGN(auto profiler_lock,
                       tsl::profiler::ProfilerLock::Acquire());

  // skip warm up iteration
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Execute command buffer thunk and verify that it set the memory.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `a` data back to host.
  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), a, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 84));
}

TEST(CommandBufferThunkTest, Memset32CmdOnDifferentStreams) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  se::DeviceAddress<int32_t> a = stream_executor->AllocateArray<int32_t>(2, 0);
  ASSERT_OK(stream->MemZero(&a, 2 * sizeof(int32_t)));

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc(/*index=*/0, a.size(), /*color=*/0);
  BufferAllocation::Slice slice0(&alloc, 0 * sizeof(int32_t), sizeof(int32_t));
  BufferAllocation::Slice slice1(&alloc, 1 * sizeof(int32_t), sizeof(int32_t));

  // Prepare commands sequence for constructing command buffer.
  Memset32BitValueThunk memset_thunk0(Thunk::ThunkInfo(), /*value=*/12, slice0);
  Memset32BitValueThunk memset_thunk1(Thunk::ThunkInfo(), /*value=*/34, slice1);
  CommandSequence commands;
  commands.Append(&memset_thunk0);
  commands.Append(&memset_thunk1);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  // Construct a thunk with command sequence.
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a}, 0, &allocator);

  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  // Execute command buffer thunk and verify that it set the memory.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `a` data back to host.
  std::vector<int32_t> dst(2, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), a, a.size()));

  ASSERT_EQ(dst, std::vector<int32_t>({12, 34}));
}

TEST(CommandBufferThunkTest, LaunchCmd) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;
  Shape shape = ShapeUtil::MakeShape(S32, {length});

  // Prepare arguments: a=42, b=0
  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(length, 0);
  se::DeviceAddress<int32_t> b =
      stream_executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 42, byte_length));
  ASSERT_OK(stream->MemZero(&b, byte_length));

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc_a(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation alloc_b(/*index=*/1, byte_length, /*color=*/0);

  BufferAllocation::Slice slice_a(&alloc_a, 0, byte_length);
  BufferAllocation::Slice slice_b(&alloc_b, 0, byte_length);

  std::vector<ShapedSlice> args = {
      {slice_a, shape}, {slice_a, shape}, {slice_b, shape}};  // b = a + a
  auto args_access = {MemoryAccess::kRead, MemoryAccess::kRead,
                      MemoryAccess::kWrite};

  // Prepare commands sequence for constructing command buffer.
  CommandSequence commands;
  commands.Append(KernelThunk::MakeKernelThunk("AddI32", args, args_access,
                                               LaunchDimensions(1, 4),
                                               /*shmem_bytes=*/0,
                                               /*devices_per_host=*/1));
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  // Construct a thunk with command sequence.
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a, b}, 0, &allocator);

  ASSERT_OK_AND_ASSIGN(OwningExecutableSource source, ExecutableSource());
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithExecutableSource(
      static_cast<Thunk::ExecutableSource>(source));
  ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));

  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  // Execute command buffer thunk and verify that it added the value.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `b` data back to host.
  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 42 + 42));

  // Prepare buffer allocation for updating command buffer: c=0
  se::DeviceAddress<int32_t> c =
      stream_executor->AllocateArray<int32_t>(length, 0);
  ASSERT_OK(stream->MemZero(&c, byte_length));

  // Update buffer allocation #1 to buffer `c`.
  allocations = BufferAllocations({a, c}, 0, &allocator);

  // Thunk execution should automatically update underlying command buffer.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `c` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 42 + 42));

  // Try to update the command buffer with the same buffers.
  ASSERT_OK(stream->MemZero(&c, byte_length));

  // Thunk execution should automatically update underlying command buffer.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `c` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 42 + 42));
}

TEST(CommandBufferThunkTest, CustomAddKernelLaunchCmd) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  auto packing = CreateDefaultArgsPacking();

  ASSERT_OK_AND_ASSIGN(stream_executor::KernelLoaderSpec spec,
                       stream_executor::gpu::GetAddI32TestKernelSpec(
                           stream_executor->GetPlatform()->id()));

  GpuKernelSpec kernel_spec{
      "AddI32", LaunchDimensions{se::BlockDim(), se::ThreadDim(4, 1, 1)},
      emitters::KernelArguments(std::vector<emitters::KernelArgument>{
          emitters::KernelArgument{Shape{S32, {}}},
          emitters::KernelArgument{Shape{S32, {}}},
          emitters::KernelArgument{Shape{S32, {}}}})};
  CustomKernel custom_kernel = CustomKernel(kernel_spec, std::move(spec));

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;
  Shape shape = ShapeUtil::MakeShape(S32, {length});

  // Prepare arguments: a=42, b=0
  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(length, 0);
  se::DeviceAddress<int32_t> b =
      stream_executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 42, byte_length));
  ASSERT_OK(stream->MemZero(&b, byte_length));

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc_a(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation alloc_b(/*index=*/1, byte_length, /*color=*/0);

  BufferAllocation::Slice slice_a(&alloc_a, 0, byte_length);
  BufferAllocation::Slice slice_b(&alloc_b, 0, byte_length);

  std::vector<ShapedSlice> args{
      {slice_a, shape}, {slice_a, shape}, {slice_b, shape}};  // b = a + a
  auto args_access = {MemoryAccess::kRead, MemoryAccess::kRead,
                      MemoryAccess::kWrite};

  // Prepare commands sequence for constructing command buffer.
  CommandSequence commands;
  commands.Append(KernelThunk::MakeKernelThunk("AddI32", args, args_access,
                                               LaunchDimensions(1, 4),
                                               /*shmem_bytes=*/0,
                                               /*devices_per_host=*/1));
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  // Construct a thunk with command sequence.
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a, b}, 0, &allocator);

  ASSERT_OK_AND_ASSIGN(OwningExecutableSource source, ExecutableSource());
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithExecutableSource(
      static_cast<Thunk::ExecutableSource>(source));
  ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));

  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  // Execute command buffer thunk and verify that it added the value.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `b` data back to host.
  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 42 + 42));

  // Prepare buffer allocation for updating command buffer: c=0
  se::DeviceAddress<int32_t> c =
      stream_executor->AllocateArray<int32_t>(length, 0);
  ASSERT_OK(stream->MemZero(&c, byte_length));

  // Update buffer allocation #1 to buffer `c`.
  allocations = BufferAllocations({a, c}, 0, &allocator);

  // Thunk execution should automatically update underlying command buffer.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `c` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 42 + 42));

  // Try to update the command buffer with the same buffers.
  ASSERT_OK(stream->MemZero(&c, byte_length));

  // Thunk execution should automatically update underlying command buffer.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `c` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), c, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 42 + 42));
}

TEST(CommandBufferThunkTest, GemmCmd) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  if (!IsAtLeastCuda12300(stream_executor)) {
    GTEST_SKIP() << "CUDA graph tracing is not supported";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  int64_t lhs_length = sizeof(float) * 2 * 4;
  int64_t rhs_length = sizeof(float) * 4 * 3;
  int64_t out_length = sizeof(float) * 2 * 3;

  // Prepare arguments:
  // lhs = [1.0, 2.0, 3.0, 4.0
  //        5.0, 6.0, 7.0, 8.0]
  // rhs = [1.0, 1.0, 1.0
  //        1.0, 1.0, 1.0
  //        1.0, 1.0, 1.0
  //        1.0, 1.0, 1.0]
  se::DeviceAddress<float> lhs = stream_executor->AllocateArray<float>(2 * 4);
  std::vector<float> lhs_arr{1, 2, 3, 4, 5, 6, 7, 8};
  ASSERT_OK(stream->Memcpy(&lhs, lhs_arr.data(), lhs_length));

  se::DeviceAddress<float> rhs = stream_executor->AllocateArray<float>(4 * 3);
  std::vector<float> rhs_arr(12, 1);
  ASSERT_OK(stream->Memcpy(&rhs, rhs_arr.data(), rhs_length));

  se::DeviceAddress<float> out = stream_executor->AllocateArray<float>(2 * 3);
  ASSERT_OK(stream->MemZero(&out, out_length));

  se::DeviceAddress<float> workspace =
      stream_executor->AllocateArray<float>(1024 * 1024);
  ASSERT_OK(stream->MemZero(&workspace, 1024 * 1024));

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc_lhs(/*index=*/0, lhs_length, /*color=*/0);
  BufferAllocation alloc_rhs(/*index=*/1, rhs_length, /*color=*/0);
  BufferAllocation alloc_out(/*index=*/2, out_length, /*color=*/0);
  BufferAllocation alloc_workspace(/*index=*/3, 1024 * 1024, /*color=*/0);

  BufferAllocation::Slice slice_lhs(&alloc_lhs, 0, lhs_length);
  BufferAllocation::Slice slice_rhs(&alloc_rhs, 0, rhs_length);
  BufferAllocation::Slice slice_out(&alloc_out, 0, out_length);
  BufferAllocation::Slice slice_workspace(&alloc_workspace, 0, 1024 * 1024);

  auto config = GemmConfig::For(
      ShapeUtil::MakeShape(PrimitiveType::F32, {2, 4}), {}, {1},
      ShapeUtil::MakeShape(PrimitiveType::F32, {4, 3}), {}, {0},
      ShapeUtil::MakeShape(PrimitiveType::F32, {2, 3}), 1.0, 0.0, 0.0,
      PrecisionConfig::ALG_UNSET, std::nullopt,
      se::blas::kDefaultComputePrecision, false, false,
      /*scale_mode=*/se::gpu::ScaleMode::kNone,
      stream_executor->GetDeviceDescription().gpu_compute_capability());
  ASSERT_TRUE(config.ok());

  // Prepare commands sequence for constructing command buffer.
  CommandSequence commands;
  Shape lhs_shape = ShapeUtil::MakeShape(PrimitiveType::F32, {2, 4});
  Shape rhs_shape = ShapeUtil::MakeShape(PrimitiveType::F32, {4, 3});
  Shape output_shape = ShapeUtil::MakeShape(PrimitiveType::F32, {2, 3});
  commands.Append(std::make_unique<CublasLtMatmulThunk>(
      Thunk::ThunkInfo(), "canonical_hlo", config.value(),
      se::gpu::BlasLt::Epilogue::kDefault, 0, 0,
      ShapedSlice{slice_lhs, lhs_shape}, ShapedSlice{slice_rhs, rhs_shape},
      ShapedSlice{slice_out, output_shape},
      ShapedSlice{slice_out, output_shape}, std::nullopt, std::nullopt,
      std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
      std::nullopt, std::nullopt));
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  // Construct a thunk with command sequence.
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({lhs, rhs, out, workspace}, 0, &allocator);

  Thunk::ExecutableSource source = {/*text=*/"", /*binary=*/{}};
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithExecutableSource(source);
  ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));

  thunk_params.WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  // Execute command buffer thunk and verify that it executed a GEMM.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `out` data back to host.
  std::vector<float> dst(6, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), out, out_length));

  ASSERT_EQ(dst, std::vector<float>({10, 10, 10, 26, 26, 26}));

  // Prepare buffer allocation for updating command buffer.
  se::DeviceAddress<float> updated_out =
      stream_executor->AllocateArray<float>(2 * 3);
  ASSERT_OK(stream->MemZero(&updated_out, out_length));

  // Update buffer allocation to updated `out` buffer.
  allocations =
      BufferAllocations({lhs, rhs, updated_out, workspace}, 0, &allocator);

  // Thunk execution should automatically update underlying command buffer.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `updated_out` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), updated_out, out_length));

  ASSERT_EQ(dst, std::vector<float>({10, 10, 10, 26, 26, 26}));

  // Try to update the command buffer with the same buffers.
  ASSERT_OK(stream->MemZero(&updated_out, out_length));

  // Thunk execution should automatically update underlying command buffer.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `updated_out` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), updated_out, out_length));

  ASSERT_EQ(dst, std::vector<float>({10, 10, 10, 26, 26, 26}));
}

TEST(CommandBufferThunkTest, CublasLtCmd) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  if (!IsAtLeastCuda12300(stream_executor)) {
    GTEST_SKIP() << "CUDA graph tracing is not supported";
  }

  ASSERT_OK_AND_ASSIGN(auto stream1, stream_executor->CreateStream());
  ASSERT_OK_AND_ASSIGN(auto stream2, stream_executor->CreateStream());

  // CublasLt formula: D = alpha*(A*B) + beta*(C),

  Shape a_shape = ShapeUtil::MakeShape(F32, {2, 4});
  int64_t a_length = sizeof(float) * 2 * 4;
  Shape b_shape = ShapeUtil::MakeShape(F32, {4, 3});
  int64_t b_length = sizeof(float) * 4 * 3;
  Shape c_shape = ShapeUtil::MakeShape(F32, {2, 3});
  int64_t c_length = sizeof(float) * 2 * 3;
  Shape d_shape = ShapeUtil::MakeShape(F32, {2, 3});
  int64_t d_length = sizeof(float) * 2 * 3;

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc_a(/*index=*/0, a_length, /*color=*/0);
  BufferAllocation alloc_b(/*index=*/1, b_length, /*color=*/0);
  BufferAllocation alloc_c(/*index=*/2, c_length, /*color=*/0);
  BufferAllocation alloc_d(/*index=*/3, d_length, /*color=*/0);
  BufferAllocation alloc_workspace(/*index=*/4, 1024 * 1024, /*color=*/0);

  ShapedSlice slice_a{BufferAllocation::Slice{&alloc_a, 0, a_length}, a_shape};
  ShapedSlice slice_b{BufferAllocation::Slice(&alloc_b, 0, b_length), b_shape};
  ShapedSlice slice_c{BufferAllocation::Slice(&alloc_c, 0, c_length), c_shape};
  ShapedSlice slice_d{BufferAllocation::Slice(&alloc_d, 0, d_length), d_shape};
  ShapedSlice slice_workspace{
      BufferAllocation::Slice(&alloc_workspace, 0, 1024 * 1024),
      ShapeUtil::MakeShape(U8, {1024, 1024})};

  auto config = GemmConfig::For(
      /*lhs_shape*/ ShapeUtil::MakeShape(PrimitiveType::F32, {2, 4}),
      /*lhs_batch_dims*/ {}, /*lhs_contracting_dims*/ {1},
      /*rhs_shape*/ ShapeUtil::MakeShape(PrimitiveType::F32, {4, 3}),
      /*rhs_batch_dims*/ {}, /*rhs_contracting_dims*/ {0},
      /*c_shape*/ ShapeUtil::MakeShape(PrimitiveType::F32, {2, 3}),
      /*bias_shape_ptr*/ nullptr,
      /*output_shape*/ ShapeUtil::MakeShape(PrimitiveType::F32, {2, 3}),
      /*alpha_real*/ 1.0, /*alpha_imag*/ 0,
      /*beta*/ 1.0,
      /*precision_algorithm*/ PrecisionConfig::ALG_UNSET,
      /*algorithm*/ std::nullopt,
      /*compute_precision*/ se::blas::kDefaultComputePrecision,
      /*grad_x*/ false, /*grad_y*/ false,
      /*scale_mode=*/se::gpu::ScaleMode::kNone,
      stream_executor->GetDeviceDescription().gpu_compute_capability());
  ASSERT_TRUE(config.ok());

  // Prepare commands sequence for constructing command buffer.
  CommandSequence commands;
  commands.Emplace<CublasLtMatmulThunk>(
      Thunk::ThunkInfo(), /*canonical_hlo=*/"", config.value(),
      se::gpu::BlasLt::Epilogue::kDefault, /*algorithm_idx=*/0,
      /*autotune_workspace_size=*/0, slice_a, slice_b, slice_c, slice_d,
      std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
      std::nullopt, std::nullopt, std::nullopt, slice_workspace);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  // Construct a thunk with command sequence.
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  std::vector<float> a_arr_1{1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<float> a_arr_2{2, 3, 4, 5, 6, 7, 8, 9};
  std::vector<float> result_1{11, 11, 11, 27, 27, 27};
  std::vector<float> result_2{15, 15, 15, 31, 31, 31};

  auto run_cublaslt_test = [&](std::unique_ptr<se::Stream>& stream,
                               std::vector<float> a_arr,
                               std::vector<float> result) {
    se::DeviceAddress<float> a = stream_executor->AllocateArray<float>(2 * 4);
    ASSERT_OK(stream->Memcpy(&a, a_arr.data(), a_length));

    se::DeviceAddress<float> b = stream_executor->AllocateArray<float>(4 * 3);
    std::vector<float> b_arr(12, 1);
    ASSERT_OK(stream->Memcpy(&b, b_arr.data(), b_length));

    se::DeviceAddress<float> c = stream_executor->AllocateArray<float>(2 * 3);
    std::vector<float> c_arr(6, 1);
    ASSERT_OK(stream->Memcpy(&c, c_arr.data(), c_length));

    se::DeviceAddress<float> d = stream_executor->AllocateArray<float>(2 * 3);
    ASSERT_OK(stream->MemZero(&d, d_length));

    se::DeviceAddress<float> workspace =
        stream_executor->AllocateArray<float>(1024 * 1024);
    ASSERT_OK(stream->MemZero(&workspace, 1024 * 1024));

    stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
    BufferAllocations allocations({a, b, c, d, workspace}, 0, &allocator);

    Thunk::ExecutableSource source = {/*text=*/"", /*binary=*/{}};
    TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
    thunk_params.WithCommandBufferTraceStream(stream.get())
        .WithExecutableSource(source);
    ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));

    thunk_params.WithPersistentAllocIndices({});
    Thunk::ExecuteParams params = thunk_params.ExecuteParams();

    // Execute command buffer thunk and verify that it executed a GEMM.
    ASSERT_OK(thunk.ExecuteOnStream(params));
    ASSERT_OK(stream->BlockHostUntilDone());

    // Copy `out` data back to host.
    std::vector<float> dst(6, 0);
    ASSERT_OK(stream->Memcpy(dst.data(), d, d_length));

    ASSERT_EQ(dst, result);

    // Prepare buffer allocation for updating command buffer.
    se::DeviceAddress<float> updated_d =
        stream_executor->AllocateArray<float>(2 * 3);
    ASSERT_OK(stream->MemZero(&updated_d, d_length));

    // Update buffer allocation to updated `d` buffer.
    allocations =
        BufferAllocations({a, b, c, updated_d, workspace}, 0, &allocator);

    // Thunk execution should automatically update underlying command
    // buffer.
    ASSERT_OK(thunk.ExecuteOnStream(params));
    ASSERT_OK(stream->BlockHostUntilDone());

    // Copy `updated_out` data back to host.
    std::fill(dst.begin(), dst.end(), 0);
    ASSERT_OK(stream->Memcpy(dst.data(), updated_d, d_length));

    ASSERT_EQ(dst, result);

    // Try to update the command buffer with the same buffers.
    ASSERT_OK(stream->MemZero(&updated_d, d_length));

    // Thunk execution should automatically update underlying command
    // buffer.
    ASSERT_OK(thunk.ExecuteOnStream(params));
    ASSERT_OK(stream->BlockHostUntilDone());

    // Copy `updated_out` data back to host.
    std::fill(dst.begin(), dst.end(), 0);
    ASSERT_OK(stream->Memcpy(dst.data(), updated_d, d_length));

    ASSERT_EQ(dst, result);
  };
  std::thread t1(run_cublaslt_test, std::ref(stream1), a_arr_1, result_1);
  std::thread t2(run_cublaslt_test, std::ref(stream2), a_arr_2, result_2);
  t1.join();
  t2.join();
}

TEST(CommandBufferThunkTest, MultipleLaunchCmd) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;
  Shape shape = ShapeUtil::MakeShape(S32, {length});

  // Prepare arguments: a=42, b=0
  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(length, 0);
  se::DeviceAddress<int32_t> b =
      stream_executor->AllocateArray<int32_t>(length, 0);
  se::DeviceAddress<int32_t> c =
      stream_executor->AllocateArray<int32_t>(length, 0);
  se::DeviceAddress<int32_t> d =
      stream_executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&a, 42, byte_length));
  ASSERT_OK(stream->MemZero(&b, byte_length));
  ASSERT_OK(stream->Memset32(&c, 21, byte_length));
  ASSERT_OK(stream->MemZero(&d, byte_length));

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc_a(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation alloc_b(/*index=*/1, byte_length, /*color=*/0);
  BufferAllocation alloc_c(/*index=*/2, byte_length, /*color=*/0);
  BufferAllocation alloc_d(/*index=*/3, byte_length, /*color=*/0);

  BufferAllocation::Slice slice_a(&alloc_a, 0, byte_length);
  BufferAllocation::Slice slice_b(&alloc_b, 0, byte_length);
  BufferAllocation::Slice slice_c(&alloc_c, 0, byte_length);
  BufferAllocation::Slice slice_d(&alloc_d, 0, byte_length);

  std::vector<ShapedSlice> args{
      {slice_a, shape}, {slice_a, shape}, {slice_b, shape}};  // b = a + a
  std::vector<ShapedSlice> args_1{
      {slice_c, shape}, {slice_c, shape}, {slice_d, shape}};  // d = c + c
  auto args_access = {MemoryAccess::kRead, MemoryAccess::kRead,
                      MemoryAccess::kWrite};

  // Prepare commands sequence for constructing command buffer.
  CommandSequence commands;
  commands.Append(KernelThunk::MakeKernelThunk("AddI32", args, args_access,
                                               LaunchDimensions(1, 4),
                                               /*shmem_bytes=*/0,
                                               /*devices_per_host=*/1));
  commands.Append(KernelThunk::MakeKernelThunk("AddI32", args_1, args_access,
                                               LaunchDimensions(1, 4),
                                               /*shmem_bytes=*/0,
                                               /*devices_per_host=*/1));
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  // Construct a thunk with command sequence.
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a, b, c, d}, 0, &allocator);

  ASSERT_OK_AND_ASSIGN(OwningExecutableSource source, ExecutableSource());
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithExecutableSource(
      static_cast<Thunk::ExecutableSource>(source));
  ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));

  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  // Execute command buffer thunk and verify that it added the value.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `b` data back to host.
  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));
  ASSERT_EQ(dst, std::vector<int32_t>(4, 42 + 42));

  // Copy `d` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), d, byte_length));
  ASSERT_EQ(dst, std::vector<int32_t>(4, 21 + 21));

  BufferAllocation alloc_e(/*index=*/3, byte_length, /*color=*/0);
  BufferAllocation::Slice slice_e(&alloc_e, 0, byte_length);

  // Prepare buffer allocation for updating command buffer: e=0
  se::DeviceAddress<int32_t> e =
      stream_executor->AllocateArray<int32_t>(length, 0);
  ASSERT_OK(stream->MemZero(&e, byte_length));

  // Update buffer allocation #1 to buffer `c`.
  allocations = BufferAllocations({a, b, c, e}, 0, &allocator);

  // Thunk execution should automatically update underlying command buffer.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `b` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));
  ASSERT_EQ(dst, std::vector<int32_t>(4, 42 + 42));

  // Copy `e` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), e, byte_length));
  ASSERT_EQ(dst, std::vector<int32_t>(4, 21 + 21));

  // Try to update the command buffer with the same buffers.
  ASSERT_OK(stream->MemZero(&e, byte_length));

  // Thunk execution should automatically update underlying command buffer.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `b` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));
  ASSERT_EQ(dst, std::vector<int32_t>(4, 42 + 42));

  // Copy `e` data back to host.
  std::fill(dst.begin(), dst.end(), 0);
  ASSERT_OK(stream->Memcpy(dst.data(), e, byte_length));
  ASSERT_EQ(dst, std::vector<int32_t>(4, 21 + 21));
}

TEST(CommandBufferThunkTest, ConditionalThunkCaseCommand) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  if (!IsAtLeastCuda12300(stream_executor)) {
    GTEST_SKIP() << "CUDA graph conditionals are not supported";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;
  Shape shape = ShapeUtil::MakeShape(S32, {length});

  // Prepare arguments: index=0, a=42, b=0
  se::DeviceAddress<int32_t> index =
      stream_executor->AllocateArray<int32_t>(1, 0);
  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(length, 0);
  se::DeviceAddress<int32_t> b =
      stream_executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&index, 0, sizeof(int32_t)));
  ASSERT_OK(stream->Memset32(&a, 42, byte_length));
  ASSERT_OK(stream->MemZero(&b, byte_length));

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc_i(/*index=*/0, 1, /*color=*/0);
  BufferAllocation alloc_a(/*index=*/1, byte_length, /*color=*/0);
  BufferAllocation alloc_b(/*index=*/2, byte_length, /*color=*/0);

  BufferAllocation::Slice slice_i(&alloc_i, 0, sizeof(int32_t));
  Shape i_shape = ShapeUtil::MakeShape(S32, {});

  BufferAllocation::Slice slice_a(&alloc_a, 0, byte_length);
  BufferAllocation::Slice slice_b(&alloc_b, 0, byte_length);

  // Prepare thunk sequences for branches.
  std::vector<ThunkSequence> branch_thunks(2);

  auto args_access = {MemoryAccess::kRead, MemoryAccess::kRead,
                      MemoryAccess::kWrite};

  {  // Case 0: b = a + a
    std::vector<ShapedSlice> args{
        {slice_a, shape}, {slice_a, shape}, {slice_b, shape}};
    branch_thunks[0].push_back(KernelThunk::MakeKernelThunk(
        "AddI32", args, args_access, LaunchDimensions(1, 4),
        /*shmem_bytes=*/0,
        /*devices_per_host=*/1));
  }

  {  // Case 1: b = b + b
    std::vector<ShapedSlice> args{
        {slice_b, shape}, {slice_b, shape}, {slice_b, shape}};
    branch_thunks[1].push_back(KernelThunk::MakeKernelThunk(
        "AddI32", args, args_access, LaunchDimensions(1, 4),
        /*shmem_bytes=*/0,
        /*devices_per_host=*/1));
  }

  // Prepare thunk sequence for command buffer conversion.
  ThunkSequence thunks = ThunkSequence::Of<ConditionalThunk>(
      Thunk::ThunkInfo(), ShapedSlice{slice_i, i_shape},
      std::move(branch_thunks), /*devices_per_host=*/1);

  ConvertToCommandsOptions options;
  options.synchronization_mode = serialize;
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       ConvertToCommands(thunks, options));

  // Construct a command buffer thunk with command sequence and fallback thunks.
  CommandBufferThunk thunk(
      std::move(executor), Thunk::ThunkInfo(), /*devices_in_process=*/1,
      std::make_unique<SequentialThunk>(Thunk::ThunkInfo(), std::move(thunks)));

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({index, a, b}, 0, &allocator);

  ASSERT_OK_AND_ASSIGN(OwningExecutableSource source, ExecutableSource());
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithExecutableSource(
      static_cast<Thunk::ExecutableSource>(source));
  ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));

  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  // Execute command buffer thunk and verify that it added the value.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `b` data back to host.
  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 42 + 42));

  // Change `index` to `1` and check that it updated the `b` buffer.
  ASSERT_OK(stream->Memset32(&index, 1, sizeof(int32_t)));

  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));
  ASSERT_EQ(dst, std::vector<int32_t>(4, 2 * (42 + 42)));
}

TEST(CommandBufferThunkTest, WhileThunk) {
  se::StreamExecutor* stream_executor = GpuExecutor();

  if (!IsAtLeastCuda12300(stream_executor)) {
    GTEST_SKIP() << "CUDA graph conditionals are not supported";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(int32_t) * length;
  Shape shape = ShapeUtil::MakeShape(S32, {length});

  // Prepare arguments: loop_cnt=0, num_iters=10, a=1, b=0
  se::DeviceAddress<bool> pred = stream_executor->AllocateArray<bool>(1, 0);
  se::DeviceAddress<int32_t> loop_cnt =
      stream_executor->AllocateArray<int32_t>(1, 0);
  se::DeviceAddress<int32_t> num_iters =
      stream_executor->AllocateArray<int32_t>(1, 0);
  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(length, 0);
  se::DeviceAddress<int32_t> b =
      stream_executor->AllocateArray<int32_t>(length, 0);

  ASSERT_OK(stream->Memset32(&loop_cnt, 0, sizeof(int32_t)));
  ASSERT_OK(stream->Memset32(&num_iters, 10, sizeof(int32_t)));
  ASSERT_OK(stream->Memset32(&a, 1, byte_length));
  ASSERT_OK(stream->MemZero(&b, byte_length));

  // Prepare buffer allocations for recording command buffer.
  BufferAllocation alloc_pred(/*index=*/0, sizeof(bool), /*color=*/0);
  BufferAllocation alloc_loop_cnt(/*index=*/1, sizeof(int32_t), /*color=*/0);
  BufferAllocation alloc_num_iters(/*index=*/2, sizeof(int32_t), /*color=*/0);
  BufferAllocation alloc_a(/*index=*/3, byte_length, /*color=*/0);
  BufferAllocation alloc_b(/*index=*/4, byte_length, /*color=*/0);

  BufferAllocation::Slice slice_pred(&alloc_pred, 0, sizeof(bool));
  BufferAllocation::Slice slice_loop_cnt(&alloc_loop_cnt, 0, sizeof(int32_t));
  BufferAllocation::Slice slice_num_iters(&alloc_num_iters, 0, sizeof(int32_t));
  BufferAllocation::Slice slice_a(&alloc_a, 0, byte_length);
  BufferAllocation::Slice slice_b(&alloc_b, 0, byte_length);

  std::vector<ShapedSlice> cond_args{
      {slice_loop_cnt, shape}, {slice_pred, shape}, {slice_num_iters, shape}};
  auto cond_args_access = {MemoryAccess::kWrite, MemoryAccess::kWrite,
                           MemoryAccess::kRead};

  std::vector<ShapedSlice> body_args{
      {slice_a, shape}, {slice_b, shape}, {slice_b, shape}};  // b = a + b
  auto body_args_access = {MemoryAccess::kRead, MemoryAccess::kRead,
                           MemoryAccess::kWrite};

  // Prepare thunk sequence for loop `cond`.
  ThunkSequence cond_thunks;
  cond_thunks.push_back(KernelThunk::MakeKernelThunk(
      "IncAndCmp", cond_args, cond_args_access, LaunchDimensions(1, 1),
      /*shmem_bytes=*/0,
      /*devices_per_host=*/1));

  // Prepare thunk sequence for loop `body`.
  ThunkSequence body_thunks;
  body_thunks.push_back(KernelThunk::MakeKernelThunk(
      "AddI32", body_args, body_args_access, LaunchDimensions(1, 4),
      /*shmem_bytes=*/0,
      /*devices_per_host=*/1));

  // Prepare thunk sequence for command buffer conversion.
  ThunkSequence thunks = ThunkSequence::Of<WhileThunk>(
      Thunk::ThunkInfo(), slice_pred, std::move(cond_thunks),
      std::move(body_thunks), /*trip_count=*/std::nullopt,
      /*devices_per_host=*/1);

  ConvertToCommandsOptions options;
  options.synchronization_mode = serialize;
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       ConvertToCommands(thunks, options));

  // Construct a command buffer thunk with command sequence and fallback thunks.
  CommandBufferThunk thunk(
      std::move(executor), Thunk::ThunkInfo(), /*devices_in_process=*/1,
      std::make_unique<SequentialThunk>(Thunk::ThunkInfo(), std::move(thunks)));

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({pred, loop_cnt, num_iters, a, b}, 0,
                                &allocator);

  ASSERT_OK_AND_ASSIGN(OwningExecutableSource source, ExecutableSource());
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithExecutableSource(
      static_cast<Thunk::ExecutableSource>(source));
  ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));

  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  // Execute command buffer thunk and verify that it added the value 10 times.
  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  // Copy `b` data back to host.
  std::vector<int32_t> dst(4, 0);
  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));

  ASSERT_EQ(dst, std::vector<int32_t>(4, 10));

  // Initialize `loop_cnt` to `5` and check that we run only 5 iterations.
  ASSERT_OK(stream->Memset32(&loop_cnt, 5, sizeof(int32_t)));

  ASSERT_OK(thunk.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());

  ASSERT_OK(stream->Memcpy(dst.data(), b, byte_length));
  ASSERT_EQ(dst, std::vector<int32_t>(4, 15));
}

TEST(CommandBufferThunkTest, ToStringPrintsNestedThunks) {
  BufferAllocation alloc_a(/*index=*/0, /*size=*/4, /*color=*/0);
  BufferAllocation::Slice slice_a(&alloc_a, /*offset=*/0, /*size=*/4);
  auto memset_thunk =
      std::make_unique<Memset32BitValueThunk>(Thunk::ThunkInfo(), 42, slice_a);
  Memset32BitValueThunk* memset_thunk_ptr = memset_thunk.get();
  CommandSequence commands;
  commands.Append(memset_thunk_ptr);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  ThunkSequence thunks;
  thunks.push_back(std::move(memset_thunk));
  CommandBufferThunk thunk(
      std::move(executor), Thunk::ThunkInfo(), /*devices_in_process=*/1,
      std::make_unique<SequentialThunk>(Thunk::ThunkInfo(), std::move(thunks)));
  EXPECT_THAT(thunk.ToString(/*indent=*/1),
              HasSubstr("    000: kMemset32BitValue"));
}

TEST(CommandBufferThunkTest, EvictsAndReRecordsCommandBuffer) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kLength = 4;
  constexpr int64_t kByteLength = sizeof(int32_t) * kLength;
  Shape shape = ShapeUtil::MakeShape(S32, {kLength});

  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(kLength, 0);
  se::DeviceAddress<int32_t> b =
      stream_executor->AllocateArray<int32_t>(kLength, 0);
  ASSERT_OK(stream->Memset32(&a, 42, kByteLength));
  ASSERT_OK(stream->MemZero(&b, kByteLength));

  BufferAllocation source(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation destination(/*index=*/1, kByteLength, /*color=*/0);
  BufferAllocation::Slice source_slice(&source, 0, kByteLength);
  BufferAllocation::Slice destination_slice(&destination, 0, kByteLength);

  int record_count = 0;
  CommandSequence commands;
  commands.Emplace<CountingDeviceToDeviceCopyThunk>(
      Thunk::ThunkInfo(), ShapedSlice{source_slice, shape},
      ShapedSlice{destination_slice, shape}, kByteLength, &record_count);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));

  CommandBufferThunk thunk1(std::move(executor), Thunk::ThunkInfo(),
                            /*devices_in_process=*/2);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a, b}, /*device_ordinal=*/0, &allocator);
  std::vector<BufferAllocation::Index> persistent_alloc_indices = {0, 1};
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices(persistent_alloc_indices);
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  ASSERT_OK(thunk1.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(record_count, 1);

  // Executing again without eviction does not re-record.
  ASSERT_OK(thunk1.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(record_count, 1);

  // Constructing a new CommandBufferThunk evicts thunk1's command buffer.
  CommandBufferThunk thunk2(CommandExecutor{}, Thunk::ThunkInfo{},
                            /*devices_in_process=*/2);

  // Re-executing thunk1 recreates and re-records its command buffer.
  ASSERT_OK(stream->MemZero(&b, kByteLength));
  ASSERT_OK(thunk1.ExecuteOnStream(params));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(record_count, 2);

  std::vector<int32_t> result(kLength, 0);
  ASSERT_OK(stream->Memcpy(result.data(), b, kByteLength));
  EXPECT_EQ(result, std::vector<int32_t>(kLength, 42));
}

namespace {

// Tests of command buffer telemetry: a single device-to-device copy for HLO
// instruction `copy.1` of module `telemetry_module`, whose module annotations
// are installed as `GpuExecutable` does.
class CommandBufferThunkTelemetryTest : public ::testing::Test {
 protected:
  using Registry = se::gpu::CudaGraphAnnotationRegistry;

  static constexpr int64_t kLength = 4;
  static constexpr int64_t kByteLength = sizeof(int32_t) * kLength;

  void SetUp() override {
    executor_ = GpuExecutor();
    // Mirrors `CommandBufferThunk::ShouldRecordTelemetry`: telemetry records
    // only into command buffers that support node annotations (CUDA 13.2+).
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<se::CommandBuffer> cmd_buffer,
        executor_->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary));
    supports_node_annotations_ = cmd_buffer->SupportsNodeAnnotations();
    registry().ClearForTesting();

    ASSERT_OK_AND_ASSIGN(module_, ParseAndReturnUnverifiedModule(R"hlo(
      HloModule telemetry_module

      ENTRY main {
        p0 = s32[4] parameter(0)
        ROOT copy.1 = s32[4] copy(p0)
      }
    )hlo"));
    module_annotations_.emplace(*module_);
    scoped_module_annotations_.emplace(&*module_annotations_);

    ASSERT_OK_AND_ASSIGN(stream_, executor_->CreateStream());
    ASSERT_OK_AND_ASSIGN(source_, ExecutableSource());
    a_ = executor_->AllocateArray<int32_t>(kLength, 0);
    b_ = executor_->AllocateArray<int32_t>(kLength, 0);
    c_ = executor_->AllocateArray<int32_t>(kLength, 0);
    allocator_.emplace(executor_);
    allocations_.emplace(std::vector<se::DeviceAddressBase>{a_, b_}, 0,
                         &*allocator_);
  }

  void TearDown() override {
    for (se::DeviceAddress<int32_t>* buffer : {&a_, &b_, &c_}) {
      if (!buffer->is_null()) {
        executor_->Deallocate(buffer);
      }
    }
  }

  static Registry& registry() { return Registry::Default(); }

  absl::StatusOr<std::unique_ptr<CommandBufferThunk>> MakeThunk(
      bool telemetry_enabled) {
    CommandSequence commands;
    Thunk::ThunkInfo info;
    info.profile_annotation = "copy.1";
    commands.Emplace<DeviceToDeviceCopyThunk>(
        info,
        ShapedSlice{BufferAllocation::Slice(&alloc_a_, 0, kByteLength),
                    ShapeUtil::MakeShape(S32, {kLength})},
        ShapedSlice{BufferAllocation::Slice(&alloc_b_, 0, kByteLength),
                    ShapeUtil::MakeShape(S32, {kLength})},
        kByteLength);
    ABSL_ASSIGN_OR_RETURN(
        CommandExecutor executor,
        CommandExecutor::Create(std::move(commands), serialize));
    CommandBufferThunkOptions options;
    options.enable_command_buffer_telemetry = telemetry_enabled;
    return std::make_unique<CommandBufferThunk>(
        std::move(executor), Thunk::ThunkInfo{}, /*devices_in_process=*/1,
        /*thunks=*/nullptr, options);
  }

  // Records the command buffer in `Initialize`.
  absl::Status Initialize(CommandBufferThunk& thunk) {
    *allocations_ = BufferAllocations({a_, b_}, 0, &*allocator_);
    TestThunkParams thunk_params(executor_, &*allocations_, stream_.get());
    thunk_params
        .WithExecutableSource(static_cast<Thunk::ExecutableSource>(source_))
        .WithPersistentAllocIndices({});
    return thunk.Initialize(thunk_params.InitializeParams());
  }

  // Executes the command buffer, recording it first if it wasn't recorded yet,
  // then forces an update by moving allocation #1 to another buffer.
  absl::Status ExecuteAndUpdate(CommandBufferThunk& thunk) {
    TestThunkParams thunk_params(executor_, &*allocations_, stream_.get());
    thunk_params.WithCommandBufferTraceStream(stream_.get())
        .WithPersistentAllocIndices({});
    Thunk::ExecuteParams params = thunk_params.ExecuteParams();
    *allocations_ = BufferAllocations({a_, b_}, 0, &*allocator_);
    ABSL_RETURN_IF_ERROR(thunk.ExecuteOnStream(params));
    *allocations_ = BufferAllocations({a_, c_}, 0, &*allocator_);
    ABSL_RETURN_IF_ERROR(thunk.ExecuteOnStream(params));
    return stream_->BlockHostUntilDone();
  }

  // The annotation recorded for the copy: the module's top-level annotation
  // and the instruction's pre-built annotation, joined by "::". The fallback
  // `Thunk:#hlo_op=copy.1#` would not match.
  static constexpr char kCopyAnnotationRegex[] =
      "XlaModule:#hlo_module=telemetry_module,program_id=[0-9]+#::"
      "Thunk:#hlo_op=copy\\.1,unique_hlo_op_id=[0-9]+#";

  // Checks the executable-graph annotations in `KeySpace::kPre134ExecGraph`:
  // only CUDA 13.2-13.3 registers them, while the recording root spans
  // `Finalize`.
  void ExpectPre134ExecGraphAnnotations(
      const std::vector<std::string>& recorded) {
    const se::DeviceDescription& desc = executor_->GetDeviceDescription();
    const std::vector<std::string> exec_annotations =
        registry().GetNodeAnnotationsForTesting(
            Registry::KeySpace::kPre134ExecGraph);
    switch (Registry::SelectTelemetryStrategy(
        desc.compile_time_toolkit_version(), desc.driver_version(),
        desc.runtime_version())) {
      case Registry::TelemetryStrategy::kPre134ExecGraph:
        EXPECT_THAT(exec_annotations, ElementsAreArray(recorded));
        break;
      case Registry::TelemetryStrategy::kCuda134SourceGraph:
        EXPECT_THAT(exec_annotations, IsEmpty());
        break;
      case Registry::TelemetryStrategy::kDisabled:
        ADD_FAILURE() << "Node annotations are supported, but the telemetry "
                         "strategy is disabled";
        break;
    }
  }

  se::StreamExecutor* executor_ = nullptr;
  bool supports_node_annotations_ = false;
  std::unique_ptr<HloModule> module_;
  std::optional<ModuleAnnotations> module_annotations_;
  std::optional<ScopedModuleAnnotations> scoped_module_annotations_;
  std::unique_ptr<se::Stream> stream_;
  OwningExecutableSource source_;
  BufferAllocation alloc_a_{/*index=*/0, kByteLength, /*color=*/0};
  BufferAllocation alloc_b_{/*index=*/1, kByteLength, /*color=*/0};
  se::DeviceAddress<int32_t> a_;
  se::DeviceAddress<int32_t> b_;
  se::DeviceAddress<int32_t> c_;
  std::optional<se::StreamExecutorAddressAllocator> allocator_;
  std::optional<BufferAllocations> allocations_;
};

}  // namespace

TEST_F(CommandBufferThunkTelemetryTest, TelemetryDisabledRegistersNothing) {
  for (bool enabled : {false, true}) {
    if (enabled && supports_node_annotations_) {
      continue;
    }
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommandBufferThunk> thunk,
                         MakeThunk(/*telemetry_enabled=*/enabled));
    ASSERT_OK(Initialize(*thunk));
    ASSERT_OK(ExecuteAndUpdate(*thunk));
    EXPECT_TRUE(registry().empty());
  }
}

TEST_F(CommandBufferThunkTelemetryTest, TelemetryRegistersAnnotations) {
  if (!supports_node_annotations_) {
    GTEST_SKIP() << "Command buffers don't support node annotations";
  }
  for (bool initialize_first : {true, false}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<CommandBufferThunk> thunk,
                         MakeThunk(/*telemetry_enabled=*/true));
    if (initialize_first) {
      ASSERT_OK(Initialize(*thunk));
    }
    ASSERT_OK(ExecuteAndUpdate(*thunk));
    const std::vector<std::string> recorded =
        registry().GetNodeAnnotationsForTesting(
            Registry::KeySpace::kTemplateGraph);
    EXPECT_THAT(recorded, ElementsAre(MatchesRegex(kCopyAnnotationRegex)));
    ExpectPre134ExecGraphAnnotations(recorded);

    thunk.reset();
    EXPECT_TRUE(registry().empty());
  }
}

namespace {

class DynamicWarmupCopyThunk : public CountingDeviceToDeviceCopyThunk {
 public:
  DynamicWarmupCopyThunk(Thunk::ThunkInfo thunk_info,
                         const ShapedSlice& source_buffer,
                         const ShapedSlice& destination_buffer,
                         int64_t mem_size, int* record_count, int* exec_count,
                         bool requires_warmup_in_prepare)
      : CountingDeviceToDeviceCopyThunk(std::move(thunk_info), source_buffer,
                                        destination_buffer, mem_size,
                                        record_count),
        exec_count_(exec_count),
        requires_warmup_in_prepare_(requires_warmup_in_prepare) {}

  absl::Status Prepare(const PrepareParams& params) override {
    if (params.command_buffer_requests != nullptr) {
      params.command_buffer_requests->SetRequiresWarmup(
          this, requires_warmup_in_prepare_);
    }
    return absl::OkStatus();
  }

  absl::Status ExecuteOnStream(const ExecuteParams& params) override {
    ++*exec_count_;
    requires_warmup_in_prepare_ = false;
    return CountingDeviceToDeviceCopyThunk::ExecuteOnStream(params);
  }

 private:
  int* exec_count_;
  bool requires_warmup_in_prepare_;
};

}  // namespace

TEST(CommandBufferThunkTest, DynamicWarmupRequestInPrepare) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kLength = 4;
  constexpr int64_t kByteLength = sizeof(int32_t) * kLength;
  Shape shape = ShapeUtil::MakeShape(S32, {kLength});

  se::DeviceAddress<int32_t> a =
      stream_executor->AllocateArray<int32_t>(kLength, 0);
  se::DeviceAddress<int32_t> b =
      stream_executor->AllocateArray<int32_t>(kLength, 0);
  ASSERT_OK(stream->Memset32(&a, 42, kByteLength));
  ASSERT_OK(stream->MemZero(&b, kByteLength));

  BufferAllocation source(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation destination(/*index=*/1, kByteLength, /*color=*/0);
  BufferAllocation::Slice source_slice(&source, 0, kByteLength);
  BufferAllocation::Slice destination_slice(&destination, 0, kByteLength);

  int record_count = 0;
  int exec_count = 0;
  auto copy_thunk = std::make_unique<DynamicWarmupCopyThunk>(
      Thunk::ThunkInfo(), ShapedSlice{source_slice, shape},
      ShapedSlice{destination_slice, shape}, kByteLength, &record_count,
      &exec_count, /*requires_warmup_in_prepare=*/true);

  CommandSequence commands;
  commands.Append(copy_thunk.get());
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  EXPECT_FALSE(executor.requires_warmup({}));

  ThunkSequence fallback_thunks;
  fallback_thunks.push_back(std::move(copy_thunk));
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1,
                           std::make_unique<SequentialThunk>(
                               Thunk::ThunkInfo(), std::move(fallback_thunks)));

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({a, b}, /*device_ordinal=*/0, &allocator);
  std::vector<BufferAllocation::Index> persistent_alloc_indices = {0, 1};

  // Step 1: Prepare requests warmup -> Initialize skips recording ->
  // ExecuteOnStream runs fallback thunk sequence.
  {
    TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
    thunk_params.WithCommandBufferTraceStream(stream.get())
        .WithPersistentAllocIndices(persistent_alloc_indices);
    ASSERT_OK(thunk.Prepare(thunk_params.PrepareParams()));
    ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));
    EXPECT_EQ(record_count, 0);

    ASSERT_OK(thunk.ExecuteOnStream(thunk_params.ExecuteParams()));
    ASSERT_OK(stream->BlockHostUntilDone());
    EXPECT_EQ(exec_count, 1);
    EXPECT_EQ(record_count, 0);
  }

  // Step 2: Now warmup_done is true -> Initialize records command buffer ->
  // ExecuteOnStream submits command buffer without calling fallback thunks.
  {
    TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
    thunk_params.WithCommandBufferTraceStream(stream.get())
        .WithPersistentAllocIndices(persistent_alloc_indices);
    ASSERT_OK(thunk.Prepare(thunk_params.PrepareParams()));
    ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));
    EXPECT_EQ(record_count, 1);

    Thunk::ExecuteParams exec_params = thunk_params.ExecuteParams();
    ASSERT_OK(thunk.ExecuteOnStream(exec_params));
    ASSERT_OK(stream->BlockHostUntilDone());
    EXPECT_EQ(exec_count, 1);
    EXPECT_EQ(record_count, 1);
  }
}

namespace {

// A test command whose recorded memset writes `(loop_iteration + 1)` into
// `destination[loop_iteration]`, counting every `Record()` create/update call.
class LoopIterationMemsetCommand : public Command {
 public:
  LoopIterationMemsetCommand(BufferAllocation::Slice destination,
                             int* create_count, int* update_count)
      : destination_(destination),
        create_count_(create_count),
        update_count_(update_count) {}

  absl::StatusOr<const se::CommandBuffer::Command*> Record(
      const Thunk::ExecuteParams& execute_params,
      const RecordParams& record_params, RecordAction record_action,
      se::CommandBuffer* command_buffer) override {
    const WhileLoopState* loop = IsInsideWhileLoop();
    const uint32_t iter =
        loop != nullptr ? static_cast<uint32_t>(loop->loop_iteration) : 0;
    se::DeviceAddressBase base =
        execute_params.buffer_allocations->GetDeviceAddress(destination_);
    se::DeviceAddressBase slice =
        base.GetByteSlice(iter * sizeof(uint32_t), sizeof(uint32_t));
    uint32_t pattern = iter + 1;
    if (auto* create = std::get_if<RecordCreate>(&record_action)) {
      ++*create_count_;
      return command_buffer->CreateMemset(&slice, pattern, 1,
                                          create->dependencies);
    }
    if (auto* update = std::get_if<RecordUpdate>(&record_action)) {
      ++*update_count_;
      ABSL_RETURN_IF_ERROR(
          command_buffer->UpdateMemset(update->command, &slice, pattern, 1));
      return update->command;
    }
    return absl::InternalError("Invalid record action");
  }

  bool requires_update_on_execute() const override { return true; }
  bool requires_update_only_for_loop_iteration() const override { return true; }

  BufferUses buffer_uses() const override {
    return {BufferUse::Write(
        destination_,
        ShapeUtil::MakeShape(U32, {static_cast<int64_t>(destination_.size() /
                                                        sizeof(uint32_t))}))};
  }

 private:
  BufferAllocation::Slice destination_;
  int* create_count_;
  int* update_count_;
};

}  // namespace

TEST(CommandBufferThunkTest, LoopIterationCachedCommandBufferSkipsUpdates) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kTripCount = 4;
  constexpr int64_t kByteLength = kTripCount * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst_a =
      stream_executor->AllocateArray<uint32_t>(kTripCount, 0);
  se::DeviceAddress<uint32_t> dst_b =
      stream_executor->AllocateArray<uint32_t>(kTripCount, 0);
  ASSERT_OK(stream->MemZero(&dst_a, kByteLength));
  ASSERT_OK(stream->MemZero(&dst_b, kByteLength));

  BufferAllocation alloc(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kByteLength);

  int create_count = 0;
  int update_count = 0;
  CommandSequence commands;
  commands.Emplace<LoopIterationMemsetCommand>(slice, &create_count,
                                               &update_count);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  CommandBufferThunkOptions options;
  options.max_cached_loop_iterations = 64;
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1, /*thunks=*/nullptr,
                           options);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);

  auto run_loop = [&](se::DeviceAddress<uint32_t> target) -> absl::Status {
    BufferAllocations allocations({target}, /*device_ordinal=*/0, &allocator);
    TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
    thunk_params.WithCommandBufferTraceStream(stream.get())
        .WithPersistentAllocIndices({});
    Thunk::ExecuteParams params = thunk_params.ExecuteParams();
    ScopedWhileLoop loop("cached_loop", kTripCount);
    for (int64_t i = 0; i < kTripCount; loop.IncLoopIteration(), ++i) {
      ABSL_RETURN_IF_ERROR(thunk.ExecuteOnStream(params));
    }
    return stream->BlockHostUntilDone();
  };

  // Pass 0: records one command buffer per iteration, zero updates.
  ASSERT_OK(run_loop(dst_a));
  EXPECT_EQ(create_count, kTripCount);
  EXPECT_EQ(update_count, 0);

  std::vector<uint32_t> host(kTripCount, 0);
  ASSERT_OK(stream->Memcpy(host.data(), dst_a, kByteLength));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(host, (std::vector<uint32_t>{1, 2, 3, 4}));

  // Pass 1 (same buffer address): zero creates and zero updates.
  ASSERT_OK(stream->MemZero(&dst_a, kByteLength));
  ASSERT_OK(run_loop(dst_a));
  EXPECT_EQ(create_count, kTripCount);
  EXPECT_EQ(update_count, 0);
  ASSERT_OK(stream->Memcpy(host.data(), dst_a, kByteLength));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(host, (std::vector<uint32_t>{1, 2, 3, 4}));

  // Pass 2 (new base address): updates each cached iteration once.
  ASSERT_OK(run_loop(dst_b));
  EXPECT_EQ(create_count, kTripCount);
  EXPECT_EQ(update_count, kTripCount);
  ASSERT_OK(stream->Memcpy(host.data(), dst_b, kByteLength));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(host, (std::vector<uint32_t>{1, 2, 3, 4}));

  // Pass 3 (same new base address): zero additional updates.
  ASSERT_OK(stream->MemZero(&dst_b, kByteLength));
  ASSERT_OK(run_loop(dst_b));
  EXPECT_EQ(create_count, kTripCount);
  EXPECT_EQ(update_count, kTripCount);
  ASSERT_OK(stream->Memcpy(host.data(), dst_b, kByteLength));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(host, (std::vector<uint32_t>{1, 2, 3, 4}));
}

TEST(CommandBufferThunkTest, DynamicTripCountLoopUpdatesCommandBuffer) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kIters = 3;
  constexpr int64_t kByteLength = kIters * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst =
      stream_executor->AllocateArray<uint32_t>(kIters, 0);
  ASSERT_OK(stream->MemZero(&dst, kByteLength));

  BufferAllocation alloc(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kByteLength);

  int create_count = 0;
  int update_count = 0;
  CommandSequence commands;
  commands.Emplace<LoopIterationMemsetCommand>(slice, &create_count,
                                               &update_count);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  CommandBufferThunkOptions options;
  options.max_cached_loop_iterations = 64;
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1, /*thunks=*/nullptr,
                           options);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({dst}, /*device_ordinal=*/0, &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  {
    ScopedWhileLoop loop("dynamic_loop", /*trip_count=*/std::nullopt);
    for (int64_t i = 0; i < kIters; loop.IncLoopIteration(), ++i) {
      ASSERT_OK(thunk.ExecuteOnStream(params));
    }
    ASSERT_OK(stream->BlockHostUntilDone());
  }
  EXPECT_EQ(create_count, 1);
  EXPECT_EQ(update_count, kIters - 1);

  std::vector<uint32_t> host(kIters, 0);
  ASSERT_OK(stream->Memcpy(host.data(), dst, kByteLength));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(host, (std::vector<uint32_t>{1, 2, 3}));

  // Re-entering iteration 0 after slot 0 recorded iter=2 must still update.
  ASSERT_OK(stream->MemZero(&dst, kByteLength));
  {
    ScopedWhileLoop loop("static_after_dynamic", /*trip_count=*/kIters);
    ASSERT_OK(thunk.ExecuteOnStream(params));
    ASSERT_OK(stream->BlockHostUntilDone());
  }
  EXPECT_EQ(update_count, kIters);
  ASSERT_OK(stream->Memcpy(host.data(), dst, kByteLength));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(host, (std::vector<uint32_t>{1, 0, 0}));
}

TEST(CommandBufferThunkTest, MixedLoopAndNonLoopUpdateSkipsOnlyLoopCommand) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kTripCount = 2;
  constexpr int64_t kByteLength = kTripCount * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> loop_dst =
      stream_executor->AllocateArray<uint32_t>(kTripCount, 0);
  se::DeviceAddress<uint32_t> other_dst =
      stream_executor->AllocateArray<uint32_t>(1, 0);
  ASSERT_OK(stream->MemZero(&loop_dst, kByteLength));
  ASSERT_OK(stream->MemZero(&other_dst, sizeof(uint32_t)));

  BufferAllocation alloc0(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation alloc1(/*index=*/1, sizeof(uint32_t), /*color=*/0);
  BufferAllocation::Slice slice0(&alloc0, 0, kByteLength);
  BufferAllocation::Slice slice1(&alloc1, 0, sizeof(uint32_t));

  int loop_creates = 0;
  int loop_updates = 0;
  int non_loop_records = 0;
  CommandSequence commands;
  commands.Emplace<LoopIterationMemsetCommand>(slice0, &loop_creates,
                                               &loop_updates);
  commands.Emplace<RequiresUpdateOnExecuteMemsetThunk>(
      Thunk::ThunkInfo(), /*value=*/99, slice1, &non_loop_records);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  CommandBufferThunkOptions options;
  options.max_cached_loop_iterations = 64;
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1, /*thunks=*/nullptr,
                           options);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({loop_dst, other_dst}, /*device_ordinal=*/0,
                                &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0, 1});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  for (int pass = 0; pass < 2; ++pass) {
    ScopedWhileLoop loop("mixed_loop", kTripCount);
    for (int64_t i = 0; i < kTripCount; loop.IncLoopIteration(), ++i) {
      ASSERT_OK(thunk.ExecuteOnStream(params));
    }
    ASSERT_OK(stream->BlockHostUntilDone());
  }
  EXPECT_EQ(loop_creates, kTripCount);
  EXPECT_EQ(loop_updates, 0);
  EXPECT_EQ(non_loop_records, 2 * kTripCount);
}

TEST(CommandBufferThunkTest, InitializeReusesSlotZeroInsideLoop) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kTripCount = 3;
  constexpr int64_t kByteLength = kTripCount * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst =
      stream_executor->AllocateArray<uint32_t>(kTripCount, 0);
  ASSERT_OK(stream->MemZero(&dst, kByteLength));

  BufferAllocation alloc(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kByteLength);

  int create_count = 0;
  int update_count = 0;
  CommandSequence commands;
  commands.Emplace<LoopIterationMemsetCommand>(slice, &create_count,
                                               &update_count);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  CommandBufferThunkOptions options;
  options.max_cached_loop_iterations = 64;
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1, /*thunks=*/nullptr,
                           options);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({dst}, /*device_ordinal=*/0, &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0});
  ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));
  EXPECT_EQ(create_count, 1);
  EXPECT_EQ(update_count, 0);

  Thunk::ExecuteParams params = thunk_params.ExecuteParams();
  for (int pass = 0; pass < 2; ++pass) {
    ASSERT_OK(stream->MemZero(&dst, kByteLength));
    ScopedWhileLoop loop("init_loop", kTripCount);
    for (int64_t i = 0; i < kTripCount; loop.IncLoopIteration(), ++i) {
      ASSERT_OK(thunk.ExecuteOnStream(params));
    }
    ASSERT_OK(stream->BlockHostUntilDone());
    std::vector<uint32_t> host(kTripCount, 0);
    ASSERT_OK(stream->Memcpy(host.data(), dst, kByteLength));
    ASSERT_OK(stream->BlockHostUntilDone());
    EXPECT_EQ(host, (std::vector<uint32_t>{1, 2, 3}));
  }
  EXPECT_EQ(create_count, kTripCount);
  EXPECT_EQ(update_count, 0);
}

TEST(CommandBufferThunkTest, WhileThunkInitializePreInstantiatesAllLoopSlots) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kTripCount = 4;
  constexpr int64_t kByteLength = kTripCount * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst =
      stream_executor->AllocateArray<uint32_t>(kTripCount, 0);
  se::DeviceAddress<bool> cond_buf = stream_executor->AllocateArray<bool>(1, 0);
  ASSERT_OK(stream->MemZero(&dst, kByteLength));

  BufferAllocation alloc0(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation alloc1(/*index=*/1, sizeof(bool), /*color=*/0);
  BufferAllocation::Slice slice(&alloc0, 0, kByteLength);
  BufferAllocation::Slice cond_slice(&alloc1, 0, sizeof(bool));

  int create_count = 0;
  int update_count = 0;
  CommandSequence commands;
  commands.Emplace<LoopIterationMemsetCommand>(slice, &create_count,
                                               &update_count);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  CommandBufferThunkOptions options;
  options.max_cached_loop_iterations = 64;
  ThunkSequence body_thunks;
  body_thunks.push_back(std::make_unique<CommandBufferThunk>(
      std::move(executor), Thunk::ThunkInfo(), /*devices_in_process=*/1,
      /*thunks=*/nullptr, options));
  WhileThunk while_thunk(Thunk::ThunkInfo(), cond_slice,
                         /*condition_thunks=*/{}, std::move(body_thunks),
                         kTripCount, /*devices_per_host=*/1);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({dst, cond_buf}, /*device_ordinal=*/0,
                                &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0, 1});

  // Initialize inside WhileThunk pre-instantiates every slot up front.
  ASSERT_OK(while_thunk.Initialize(thunk_params.InitializeParams()));
  EXPECT_EQ(create_count, kTripCount);
  EXPECT_EQ(update_count, 0);

  // ExecuteOnStream performs zero graph creations or updates.
  ASSERT_OK(while_thunk.ExecuteOnStream(thunk_params.ExecuteParams()));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(create_count, kTripCount);
  EXPECT_EQ(update_count, 0);

  std::vector<uint32_t> host(kTripCount, 0);
  ASSERT_OK(stream->Memcpy(host.data(), dst, kByteLength));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(host, (std::vector<uint32_t>{1, 2, 3, 4}));
}

TEST(CommandBufferThunkTest, LoopCacheOverflowAndMaxCapFallBackToSlotZero) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kTripCount = 4;
  constexpr int64_t kByteLength = kTripCount * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst =
      stream_executor->AllocateArray<uint32_t>(kTripCount, 0);
  ASSERT_OK(stream->MemZero(&dst, kByteLength));

  BufferAllocation alloc(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kByteLength);

  int create_count = 0;
  int update_count = 0;
  CommandSequence commands;
  commands.Emplace<LoopIterationMemsetCommand>(slice, &create_count,
                                               &update_count);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  CommandBufferThunkOptions options;
  options.max_cached_loop_iterations = 2;  // Smaller than kTripCount=4.
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1, /*thunks=*/nullptr,
                           options);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({dst}, /*device_ordinal=*/0, &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  {
    ScopedWhileLoop loop("capped_loop", kTripCount);
    for (int64_t i = 0; i < kTripCount; loop.IncLoopIteration(), ++i) {
      ASSERT_OK(thunk.ExecuteOnStream(params));
    }
    ASSERT_OK(stream->BlockHostUntilDone());
  }
  // Exceeds max_cached_loop_iterations -> falls back to slot 0 updates.
  EXPECT_EQ(create_count, 1);
  EXPECT_EQ(update_count, kTripCount - 1);

  std::vector<uint32_t> host(kTripCount, 0);
  ASSERT_OK(stream->Memcpy(host.data(), dst, kByteLength));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(host, (std::vector<uint32_t>{1, 2, 3, 4}));
}

TEST(CommandBufferThunkTest, DeviceLevelWarmupAppliesAcrossAllLoopSlots) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kTripCount = 3;
  constexpr int64_t kByteLength = kTripCount * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst =
      stream_executor->AllocateArray<uint32_t>(kTripCount, 0);
  ASSERT_OK(stream->MemZero(&dst, kByteLength));

  BufferAllocation alloc(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kByteLength);

  class WarmupLoopMemsetThunk : public LoopIterationMemsetCommand {
   public:
    WarmupLoopMemsetThunk(BufferAllocation::Slice destination,
                          int* create_count, int* update_count,
                          int* fallback_exec_count, bool requires_warmup)
        : LoopIterationMemsetCommand(destination, create_count, update_count),
          fallback_exec_count_(fallback_exec_count),
          requires_warmup_(requires_warmup) {}

    bool requires_warmup() const override { return requires_warmup_; }

    absl::Status ExecuteOnStream(const ExecuteParams& params) override {
      ++*fallback_exec_count_;
      return absl::OkStatus();
    }

   private:
    int* fallback_exec_count_;
    bool requires_warmup_;
  };

  int create_count = 0;
  int update_count = 0;
  int fallback_exec_count = 0;
  auto cmd_thunk = std::make_unique<WarmupLoopMemsetThunk>(
      slice, &create_count, &update_count, &fallback_exec_count,
      /*requires_warmup=*/true);
  CommandSequence commands;
  commands.Append(cmd_thunk.get());
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  ThunkSequence fallback_thunks;
  fallback_thunks.push_back(std::move(cmd_thunk));
  CommandBufferThunkOptions options;
  options.max_cached_loop_iterations = 64;
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1,
                           std::make_unique<SequentialThunk>(
                               Thunk::ThunkInfo(), std::move(fallback_thunks)),
                           options);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({dst}, /*device_ordinal=*/0, &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0});

  // Step 0 Initialize sees requires_warmup=true and skips recording.
  ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));
  EXPECT_EQ(create_count, 0);

  // Step 0 ExecuteOnStream runs fallback warmup ONCE (iter 0), then records
  // command buffers for iters 1 and 2 without repeating warmup.
  {
    ScopedWhileLoop loop("warmup_loop", kTripCount);
    for (int64_t i = 0; i < kTripCount; loop.IncLoopIteration(), ++i) {
      ASSERT_OK(thunk.ExecuteOnStream(thunk_params.ExecuteParams()));
    }
    ASSERT_OK(stream->BlockHostUntilDone());
  }
  EXPECT_EQ(fallback_exec_count, 1);
  EXPECT_EQ(create_count, kTripCount - 1);

  // Step 1 Initialize preserves warmup_done=true and records slot 0.
  ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));
  EXPECT_EQ(create_count, kTripCount);
  EXPECT_EQ(fallback_exec_count, 1);
}

TEST(CommandBufferThunkTest, NestedLoopRespectsMaxReferencedLoopDepth) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kOuterTrips = 2;
  constexpr int64_t kInnerTrips = 3;
  constexpr int64_t kByteLength = kInnerTrips * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst =
      stream_executor->AllocateArray<uint32_t>(kInnerTrips, 0);
  ASSERT_OK(stream->MemZero(&dst, kByteLength));

  BufferAllocation alloc(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kByteLength);

  class InnerOnlyMemsetCommand : public LoopIterationMemsetCommand {
   public:
    using LoopIterationMemsetCommand::LoopIterationMemsetCommand;
    std::optional<size_t> max_referenced_loop_depth() const override {
      return 1;
    }
  };

  int create_count = 0;
  int update_count = 0;
  CommandSequence commands;
  commands.Emplace<InnerOnlyMemsetCommand>(slice, &create_count, &update_count);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  CommandBufferThunkOptions options;
  options.max_cached_loop_iterations = kInnerTrips;  // Would overflow 2*3=6!
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1, /*thunks=*/nullptr,
                           options);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({dst}, /*device_ordinal=*/0, &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0});

  {
    ScopedWhileLoop outer("outer", kOuterTrips);
    ScopedWhileLoop inner("inner", kInnerTrips);
    ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));
  }
  // Only the 3 inner slots are created (not 2*3=6).
  EXPECT_EQ(create_count, kInnerTrips);
  EXPECT_EQ(update_count, 0);

  // Executing both outer iterations reuses those 3 slots with zero updates.
  {
    ScopedWhileLoop outer("outer", kOuterTrips);
    for (int64_t o = 0; o < kOuterTrips; outer.IncLoopIteration(), ++o) {
      ScopedWhileLoop inner("inner", kInnerTrips);
      for (int64_t i = 0; i < kInnerTrips; inner.IncLoopIteration(), ++i) {
        ASSERT_OK(thunk.ExecuteOnStream(thunk_params.ExecuteParams()));
      }
    }
    ASSERT_OK(stream->BlockHostUntilDone());
  }
  EXPECT_EQ(create_count, kInnerTrips);
  EXPECT_EQ(update_count, 0);
}

TEST(CommandBufferThunkTest, MaxCachedZeroAndZeroTripCountFallBackToSlotZero) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kCount = 2;
  constexpr int64_t kByteLength = kCount * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst =
      stream_executor->AllocateArray<uint32_t>(kCount, 0);
  ASSERT_OK(stream->MemZero(&dst, kByteLength));
  BufferAllocation alloc(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kByteLength);
  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({dst}, /*device_ordinal=*/0, &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0});

  for (size_t cap : {size_t{0}, size_t{1}}) {
    int create_count = 0;
    int update_count = 0;
    CommandSequence commands;
    commands.Emplace<LoopIterationMemsetCommand>(slice, &create_count,
                                                 &update_count);
    ASSERT_OK_AND_ASSIGN(
        CommandExecutor executor,
        CommandExecutor::Create(std::move(commands), serialize));
    CommandBufferThunkOptions options;
    options.max_cached_loop_iterations = cap;
    CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                             /*devices_in_process=*/1, /*thunks=*/nullptr,
                             options);
    ScopedWhileLoop loop("loop", kCount);
    for (int64_t i = 0; i < kCount; loop.IncLoopIteration(), ++i) {
      ASSERT_OK(thunk.ExecuteOnStream(thunk_params.ExecuteParams()));
    }
    ASSERT_OK(stream->BlockHostUntilDone());
    EXPECT_EQ(create_count, 1);
    EXPECT_EQ(update_count, 1);
  }
}

TEST(CommandBufferThunkTest, DefaultOptionsDisableMultiIterationCaching) {
  EXPECT_EQ(CommandBufferThunkOptions::kDefaultMaxCachedLoopIterations, 0);

  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kTripCount = 4;
  constexpr int64_t kByteLength = kTripCount * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst =
      stream_executor->AllocateArray<uint32_t>(kTripCount, 0);
  ASSERT_OK(stream->MemZero(&dst, kByteLength));

  BufferAllocation alloc(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kByteLength);

  int create_count = 0;
  int update_count = 0;
  CommandSequence commands;
  commands.Emplace<LoopIterationMemsetCommand>(slice, &create_count,
                                               &update_count);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({dst}, /*device_ordinal=*/0, &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0});

  // With default options (max_cached_loop_iterations == 0), Initialize inside
  // a bounded loop only creates slot 0 (no eager per-iteration graphs).
  {
    ScopedWhileLoop loop("default_loop", kTripCount);
    ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));
  }
  EXPECT_EQ(create_count, 1);
  EXPECT_EQ(update_count, 0);

  {
    ScopedWhileLoop loop("default_loop", kTripCount);
    for (int64_t i = 0; i < kTripCount; loop.IncLoopIteration(), ++i) {
      ASSERT_OK(thunk.ExecuteOnStream(thunk_params.ExecuteParams()));
    }
    ASSERT_OK(stream->BlockHostUntilDone());
  }
  EXPECT_EQ(create_count, 1);
  EXPECT_EQ(update_count, kTripCount - 1);

  std::vector<uint32_t> host(kTripCount, 0);
  ASSERT_OK(stream->Memcpy(host.data(), dst, kByteLength));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(host, (std::vector<uint32_t>{1, 2, 3, 4}));
}

TEST(CommandBufferThunkTest, NonUnrolledWhileThunkSkipsMultiSlotCaching) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  constexpr int64_t kOuterTrips = 4;
  constexpr int64_t kInnerTrips = 2;
  constexpr int64_t kByteLength = kOuterTrips * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst =
      stream_executor->AllocateArray<uint32_t>(kOuterTrips, 0);
  se::DeviceAddress<bool> cond_buf = stream_executor->AllocateArray<bool>(1, 0);
  ASSERT_OK(stream->MemZero(&dst, kByteLength));
  bool init_cond = false;
  ASSERT_OK(stream->Memcpy(&cond_buf, &init_cond, sizeof(bool)));
  ASSERT_OK(stream->BlockHostUntilDone());

  BufferAllocation alloc0(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation alloc1(/*index=*/1, sizeof(bool), /*color=*/0);
  BufferAllocation::Slice slice(&alloc0, 0, kByteLength);
  BufferAllocation::Slice cond_slice(&alloc1, 0, sizeof(bool));

  int inner_create_count = 0;
  int inner_update_count = 0;
  CommandSequence inner_body_cmds;
  inner_body_cmds.Emplace<LoopIterationMemsetCommand>(
      slice, &inner_create_count, &inner_update_count);
  ASSERT_OK_AND_ASSIGN(CommandExecutor inner_cond_exec,
                       CommandExecutor::Create({}, serialize));
  ASSERT_OK_AND_ASSIGN(
      CommandExecutor inner_body_exec,
      CommandExecutor::Create(std::move(inner_body_cmds), serialize));

  auto inner_while = std::make_unique<WhileThunk>(
      Thunk::ThunkInfo(), cond_slice, /*condition_thunks=*/ThunkSequence{},
      /*body_thunks=*/ThunkSequence{}, /*trip_count=*/kInnerTrips,
      /*devices_per_host=*/1);
  ASSERT_OK(inner_while->SetOrUpdateCommandBufferExecutors(
      std::move(inner_cond_exec), std::move(inner_body_exec),
      /*enable_loop_unroll=*/false));

  CommandSequence outer_cmds;
  outer_cmds.Append(std::move(inner_while));
  ASSERT_OK_AND_ASSIGN(
      CommandExecutor outer_exec,
      CommandExecutor::Create(std::move(outer_cmds), serialize));
  EXPECT_TRUE(outer_exec.has_loop_dependent_update_on_execute());
  EXPECT_FALSE(outer_exec.has_skippable_loop_dependent_update_on_execute());

  CommandBufferThunkOptions options;
  options.max_cached_loop_iterations = 64;
  CommandBufferThunk thunk(std::move(outer_exec), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1, /*thunks=*/nullptr,
                           options);

  stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({dst, cond_buf}, /*device_ordinal=*/0,
                                &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0, 1});

  // Even with max_cached_loop_iterations == 64, a non-unrolled WhileThunk
  // cannot skip updates on execute, so Initialize must only create slot 0.
  {
    ScopedWhileLoop outer("outer", kOuterTrips);
    ASSERT_OK(thunk.Initialize(thunk_params.InitializeParams()));
  }
  EXPECT_EQ(inner_create_count, 1);
  EXPECT_EQ(inner_update_count, 0);
}

TEST(CommandBufferThunkTest,
     NestedUnrolledWhileThunkInsideOuterWhileLoopDoesNotDangleLoopSpan) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  // Command embedded inside an unrolled inner `WhileThunk` that reads BOTH the
  // inner (`loop_index=0`) and enclosing outer (`loop_index=1`) loop iteration
  // counts (`max_referenced_loop_depth() == 2`). The enclosing `WhileThunk`
  // consumes 1 level, leaving `outer_exec.max_referenced_loop_depth() == 1`.
  class NestedPairMemsetCommand : public Command {
   public:
    NestedPairMemsetCommand(BufferAllocation::Slice destination,
                            int64_t inner_trips)
        : destination_(destination), inner_trips_(inner_trips) {}

    absl::StatusOr<const se::CommandBuffer::Command*> Record(
        const Thunk::ExecuteParams& execute_params, const RecordParams&,
        RecordAction record_action,
        se::CommandBuffer* command_buffer) override {
      absl::Span<const WhileLoopState> nest = IsInsideWhileLoopNest();
      const size_t inner = nest.empty() ? 0 : nest.back().loop_iteration;
      const size_t outer =
          nest.size() >= 2 ? nest[nest.size() - 2].loop_iteration : 0;
      const size_t slot = outer * inner_trips_ + inner;
      se::DeviceAddressBase base =
          execute_params.buffer_allocations->GetDeviceAddress(destination_);
      se::DeviceAddressBase slice =
          base.GetByteSlice(slot * sizeof(uint32_t), sizeof(uint32_t));
      const uint32_t value = static_cast<uint32_t>(outer * 10 + inner + 1);
      if (auto* create = std::get_if<RecordCreate>(&record_action)) {
        return command_buffer->CreateMemset(&slice, value, 1,
                                            create->dependencies);
      }
      if (auto* update = std::get_if<RecordUpdate>(&record_action)) {
        ABSL_RETURN_IF_ERROR(
            command_buffer->UpdateMemset(update->command, &slice, value, 1));
        return update->command;
      }
      return absl::InternalError("Invalid record action");
    }

    bool requires_update_on_execute() const override { return true; }
    bool requires_update_only_for_loop_iteration() const override {
      return true;
    }
    std::optional<size_t> max_referenced_loop_depth() const override {
      return 2;
    }
    BufferUses buffer_uses() const override {
      return {BufferUse::Write(
          destination_,
          ShapeUtil::MakeShape(U32, {static_cast<int64_t>(destination_.size() /
                                                          sizeof(uint32_t))}))};
    }

   private:
    BufferAllocation::Slice destination_;
    int64_t inner_trips_;
  };

  constexpr int64_t kOuterTrips = 3;
  constexpr int64_t kInnerTrips = 2;
  constexpr int64_t kTotalElems = kOuterTrips * kInnerTrips;
  constexpr int64_t kByteLength = kTotalElems * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst =
      stream_executor->AllocateArray<uint32_t>(kTotalElems, 0);
  se::DeviceAddress<bool> cond_buf = stream_executor->AllocateArray<bool>(1, 0);

  BufferAllocation alloc0(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation alloc1(/*index=*/1, sizeof(bool), /*color=*/0);
  BufferAllocation::Slice slice(&alloc0, 0, kByteLength);
  BufferAllocation::Slice cond_slice(&alloc1, 0, sizeof(bool));

  for (size_t max_cached : {size_t{0}, size_t{4}}) {
    SCOPED_TRACE(max_cached);
    ASSERT_OK(stream->MemZero(&dst, kByteLength));
    ASSERT_OK(stream->BlockHostUntilDone());

    CommandSequence inner_body_cmds;
    inner_body_cmds.Emplace<NestedPairMemsetCommand>(slice, kInnerTrips);
    ASSERT_OK_AND_ASSIGN(CommandExecutor inner_cond_exec,
                         CommandExecutor::Create({}, serialize));
    ASSERT_OK_AND_ASSIGN(
        CommandExecutor inner_body_exec,
        CommandExecutor::Create(std::move(inner_body_cmds), serialize));

    auto inner_while = std::make_unique<WhileThunk>(
        Thunk::ThunkInfo(), cond_slice, /*condition_thunks=*/ThunkSequence{},
        /*body_thunks=*/ThunkSequence{}, /*trip_count=*/kInnerTrips,
        /*devices_per_host=*/1);
    ASSERT_OK(inner_while->SetOrUpdateCommandBufferExecutors(
        std::move(inner_cond_exec), std::move(inner_body_exec),
        /*enable_loop_unroll=*/true));
    ASSERT_EQ(inner_while->max_referenced_loop_depth(), 1);

    CommandSequence outer_cmds;
    outer_cmds.Append(std::move(inner_while));
    ASSERT_OK_AND_ASSIGN(
        CommandExecutor outer_exec,
        CommandExecutor::Create(std::move(outer_cmds), serialize));
    ASSERT_EQ(outer_exec.max_referenced_loop_depth(), 1);

    CommandBufferThunkOptions options;
    options.max_cached_loop_iterations = max_cached;
    CommandBufferThunk thunk(std::move(outer_exec), Thunk::ThunkInfo(),
                             /*devices_in_process=*/1, /*thunks=*/nullptr,
                             options);

    stream_executor::StreamExecutorAddressAllocator allocator(stream_executor);
    BufferAllocations allocations({dst, cond_buf}, /*device_ordinal=*/0,
                                  &allocator);
    TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
    thunk_params.WithCommandBufferTraceStream(stream.get())
        .WithPersistentAllocIndices({0, 1});

    // Run on a brand-new thread so `thread_local while_loop_stack` starts at
    // capacity 0 -> outer `ScopedWhileLoop` reserves capacity 1 -> inner
    // unrolled `WhileThunk::Record()` pushes element 2, triggering vector
    // reallocation and freeing the old backing buffer across `RecordCommands`.
    absl::Status thread_status;
    std::thread worker([&]() {
      ScopedWhileLoop outer("outer_uaf_test", kOuterTrips);
      thread_status = thunk.Initialize(thunk_params.InitializeParams());
      if (!thread_status.ok()) {
        return;
      }
      for (int64_t i = 0; i < kOuterTrips; outer.IncLoopIteration(), ++i) {
        thread_status = thunk.ExecuteOnStream(thunk_params.ExecuteParams());
        if (!thread_status.ok()) {
          return;
        }
      }
    });
    worker.join();
    ASSERT_OK(thread_status);

    // Also run ExecuteOnStream on a second fresh thread (triggers `size 1 -> 2`
    // reallocation directly inside `ExecuteOnStream::RecordCommands` for
    // `max_cached == 0`).
    std::vector<uint32_t> expected = {1, 2, 11, 12, 21, 22};
    std::vector<uint32_t> host(kTotalElems, 0);
    ASSERT_OK(stream->BlockHostUntilDone());
    ASSERT_OK(stream->Memcpy(host.data(), dst, kByteLength));
    ASSERT_OK(stream->BlockHostUntilDone());
    EXPECT_EQ(host, expected);

    ASSERT_OK(stream->MemZero(&dst, kByteLength));
    ASSERT_OK(stream->BlockHostUntilDone());
    std::thread worker2([&]() {
      ScopedWhileLoop outer("outer_uaf_test_exec", kOuterTrips);
      for (int64_t i = 0; i < kOuterTrips; outer.IncLoopIteration(), ++i) {
        thread_status = thunk.ExecuteOnStream(thunk_params.ExecuteParams());
        if (!thread_status.ok()) {
          return;
        }
      }
    });
    worker2.join();
    ASSERT_OK(thread_status);
    ASSERT_OK(stream->BlockHostUntilDone());
    ASSERT_OK(stream->Memcpy(host.data(), dst, kByteLength));
    ASSERT_OK(stream->BlockHostUntilDone());
    EXPECT_EQ(host, expected);
  }
}

TEST(CommandBufferThunkTest, SymmetricMemoryEvictionResetsWarmup) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  class FakeSymmetricMemory : public SymmetricMemory {
   public:
    explicit FakeSymmetricMemory(se::DeviceAddressBase addr) : addr_(addr) {}
    se::DeviceAddressBase addr() const override { return addr_; }
    std::string ToString() const override { return "fake_sym_mem"; }
    PackedKernelArg PackKernelArg() const override { return addr_.opaque(); }

   private:
    se::DeviceAddressBase addr_;
  };

  class WarmupSpyCommand : public Command {
   public:
    WarmupSpyCommand(BufferAllocation::Slice slice, int* record_count,
                     int* fallback_exec_count)
        : Command(Thunk::kMemset32BitValue, Thunk::ThunkInfo()),
          slice_(slice),
          record_count_(record_count),
          fallback_exec_count_(fallback_exec_count) {}

    bool requires_warmup() const override { return true; }

    BufferUses buffer_uses() const override {
      return {BufferUse::Write(slice_, ShapeUtil::MakeShape(U32, {1}))};
    }

    absl::Status ExecuteOnStream(const ExecuteParams&) override {
      ++*fallback_exec_count_;
      return absl::OkStatus();
    }

    absl::StatusOr<const se::CommandBuffer::Command*> Record(
        const Thunk::ExecuteParams& execute_params, const RecordParams&,
        RecordAction record_action,
        se::CommandBuffer* command_buffer) override {
      ++*record_count_;
      se::DeviceAddressBase dst =
          execute_params.buffer_allocations->GetDeviceAddress(slice_);
      if (auto* create = std::get_if<RecordCreate>(&record_action)) {
        return command_buffer->CreateMemset(&dst, uint32_t{0}, 1,
                                            create->dependencies);
      }
      if (auto* update = std::get_if<RecordUpdate>(&record_action)) {
        ABSL_RETURN_IF_ERROR(command_buffer->UpdateMemset(update->command, &dst,
                                                          uint32_t{0}, 1));
        return update->command;
      }
      return absl::InternalError("unexpected record action");
    }

   private:
    BufferAllocation::Slice slice_;
    int* record_count_;
    int* fallback_exec_count_;
  };

  constexpr int64_t kByteLength = sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst = stream_executor->AllocateArray<uint32_t>(1);
  ASSERT_OK(stream->MemZero(&dst, kByteLength));

  BufferAllocation alloc(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kByteLength);
  int record_count = 0;
  int fallback_exec_count = 0;
  auto cmd = std::make_unique<WarmupSpyCommand>(slice, &record_count,
                                                &fallback_exec_count);
  CommandSequence commands;
  commands.Append(cmd.get());
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  ThunkSequence fallback_thunks;
  fallback_thunks.push_back(std::move(cmd));

  // Verify symmetric-memory eviction resets `warmup_done` even on the
  // default-OFF single-slot path (`max_cached_loop_iterations == 0`).
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1,
                           std::make_unique<SequentialThunk>(
                               Thunk::ThunkInfo(), std::move(fallback_thunks)));

  se::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({dst}, /*device_ordinal=*/0, &allocator);
  GpuCliqueKey clique_key({GlobalDeviceId(0)}, /*num_local_participants=*/1);
  auto make_collective_memory = [&]() {
    absl::flat_hash_map<CollectiveMemory::Key, std::shared_ptr<SymmetricMemory>>
        sym_mems;
    sym_mems.emplace(std::make_pair(clique_key, 0),
                     std::make_shared<FakeSymmetricMemory>(dst));
    return CollectiveMemory(allocations, std::move(sym_mems), {});
  };

  CollectiveMemory sym_mem_1 = make_collective_memory();
  TestThunkParams p1(stream_executor, &allocations, stream.get());
  p1.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0})
      .WithCollectiveMemory(&sym_mem_1);

  // Initial Initialize defers capture until after warmup; ExecuteOnStream runs
  // the fallback thunk once, then Initialize records the graph with
  // `sym_mem_1`.
  ASSERT_OK(thunk.Initialize(p1.InitializeParams()));
  EXPECT_EQ(record_count, 0);
  ASSERT_OK(thunk.ExecuteOnStream(p1.ExecuteParams()));
  EXPECT_EQ(fallback_exec_count, 1);
  EXPECT_EQ(record_count, 0);
  ASSERT_OK(thunk.Initialize(p1.InitializeParams()));
  EXPECT_EQ(record_count, 1);
  ASSERT_OK(thunk.ExecuteOnStream(p1.ExecuteParams()));
  EXPECT_EQ(fallback_exec_count, 1);
  ASSERT_OK(stream->BlockHostUntilDone());

  // Path A: Symmetric memory changes, `Initialize()` called first. Must evict
  // stale graph, reset `warmup_done`, defer capture, and re-run fallback
  // warmup.
  CollectiveMemory sym_mem_2 = make_collective_memory();
  TestThunkParams p2(stream_executor, &allocations, stream.get());
  p2.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0})
      .WithCollectiveMemory(&sym_mem_2);
  ASSERT_OK(thunk.Initialize(p2.InitializeParams()));
  EXPECT_EQ(record_count, 1);
  ASSERT_OK(thunk.ExecuteOnStream(p2.ExecuteParams()));
  EXPECT_EQ(fallback_exec_count, 2);
  EXPECT_EQ(record_count, 1);
  ASSERT_OK(thunk.Initialize(p2.InitializeParams()));
  EXPECT_EQ(record_count, 2);
  ASSERT_OK(stream->BlockHostUntilDone());

  // Path B: Symmetric memory changes, `ExecuteOnStream()` called directly
  // without a preceding `Initialize()`. Must also evict and re-run warmup.
  CollectiveMemory sym_mem_3 = make_collective_memory();
  TestThunkParams p3(stream_executor, &allocations, stream.get());
  p3.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({0})
      .WithCollectiveMemory(&sym_mem_3);
  ASSERT_OK(thunk.ExecuteOnStream(p3.ExecuteParams()));
  EXPECT_EQ(fallback_exec_count, 3);
  EXPECT_EQ(record_count, 2);
  ASSERT_OK(thunk.ExecuteOnStream(p3.ExecuteParams()));
  EXPECT_EQ(record_count, 3);
  ASSERT_OK(stream->BlockHostUntilDone());
}

TEST(CommandBufferThunkTest, WhileThunkInitializeConditionPushesLoopFrame) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  struct CapturedFrame {
    size_t depth = 0;
    std::optional<int64_t> outer_trip_count;
    std::optional<int64_t> inner_trip_count;
  };
  class LoopNestSpyThunk : public Thunk {
   public:
    LoopNestSpyThunk(ThunkInfo info, CapturedFrame* captured)
        : Thunk(Thunk::kKernel, std::move(info)), captured_(captured) {}
    absl::Status Initialize(const InitializeParams&) override {
      absl::Span<const WhileLoopState> nest = IsInsideWhileLoopNest();
      captured_->depth = nest.size();
      if (!nest.empty()) {
        captured_->outer_trip_count = nest[0].loop_trip_count;
      }
      if (nest.size() >= 2) {
        captured_->inner_trip_count = nest[1].loop_trip_count;
      }
      return absl::OkStatus();
    }
    BufferUses buffer_uses() const override { return {}; }
    absl::StatusOr<ThunkProto> ToProto() const override {
      return absl::UnimplementedError("unused");
    }
    absl::Status ExecuteOnStream(const ExecuteParams&) override {
      return absl::OkStatus();
    }

   private:
    CapturedFrame* captured_;
  };

  BufferAllocation pred_alloc(/*index=*/0, sizeof(bool), /*color=*/0);
  BufferAllocation::Slice pred_slice(&pred_alloc, 0, sizeof(bool));
  CapturedFrame cond_captured;
  CapturedFrame body_captured;
  ThunkSequence cond_thunks;
  cond_thunks.Emplace<LoopNestSpyThunk>(Thunk::ThunkInfo(), &cond_captured);
  ThunkSequence body_thunks;
  body_thunks.Emplace<LoopNestSpyThunk>(Thunk::ThunkInfo(), &body_captured);
  WhileThunk inner_while(Thunk::ThunkInfo(), pred_slice, std::move(cond_thunks),
                         std::move(body_thunks),
                         /*trip_count=*/2, /*devices_per_host=*/1);

  se::DeviceAddress<uint8_t> pred_buf =
      stream_executor->AllocateArray<uint8_t>(1);
  se::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({pred_buf}, /*device_ordinal=*/0, &allocator);
  TestThunkParams params(stream_executor, &allocations, stream.get());

  ScopedWhileLoop outer("outer_loop", /*trip_count=*/4);
  ASSERT_OK(inner_while.Initialize(params.InitializeParams()));

  // Condition executor must see depth 2 with `std::nullopt` inner trip count so
  // nested thunks do not shift loop indices onto `outer_loop` or speculatively
  // pre-instantiate multi-slot graphs for the condition.
  EXPECT_EQ(cond_captured.depth, 2);
  EXPECT_EQ(cond_captured.outer_trip_count, 4);
  EXPECT_EQ(cond_captured.inner_trip_count, std::nullopt);

  EXPECT_EQ(body_captured.depth, 2);
  EXPECT_EQ(body_captured.outer_trip_count, 4);
  EXPECT_EQ(body_captured.inner_trip_count, 2);
}

TEST(CommandBufferThunkTest, FailedUpdateInvalidatesRecordedLoopIterations) {
  se::StreamExecutor* stream_executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, stream_executor->CreateStream());

  class FailOnUpdateCommand : public Command {
   public:
    explicit FailOnUpdateCommand(bool* should_fail)
        : should_fail_(should_fail) {}

    absl::StatusOr<const se::CommandBuffer::Command*> Record(
        const Thunk::ExecuteParams&, const RecordParams&,
        RecordAction record_action,
        se::CommandBuffer* command_buffer) override {
      if (auto* create = std::get_if<RecordCreate>(&record_action)) {
        return command_buffer->CreateEmptyCmd(create->dependencies);
      }
      if (auto* update = std::get_if<RecordUpdate>(&record_action)) {
        if (*should_fail_) {
          return absl::InternalError("injected update failure");
        }
        return update->command;
      }
      return absl::InternalError("Invalid record action");
    }

    bool requires_update_on_execute() const override { return true; }
    bool requires_update_only_for_loop_iteration() const override {
      return true;
    }
    std::optional<size_t> max_referenced_loop_depth() const override {
      return 1;
    }
    BufferUses buffer_uses() const override { return {}; }

   private:
    bool* should_fail_;
  };

  constexpr int64_t kIters = 2;
  constexpr int64_t kByteLength = kIters * sizeof(uint32_t);
  se::DeviceAddress<uint32_t> dst =
      stream_executor->AllocateArray<uint32_t>(kIters, 0);
  ASSERT_OK(stream->MemZero(&dst, kByteLength));

  BufferAllocation alloc(/*index=*/0, kByteLength, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kByteLength);

  int create_count = 0;
  int update_count = 0;
  bool should_fail = false;
  CommandSequence commands;
  commands.Emplace<LoopIterationMemsetCommand>(slice, &create_count,
                                               &update_count);
  commands.Emplace<FailOnUpdateCommand>(&should_fail);
  ASSERT_OK_AND_ASSIGN(CommandExecutor executor,
                       CommandExecutor::Create(std::move(commands), serialize));
  CommandBufferThunk thunk(std::move(executor), Thunk::ThunkInfo(),
                           /*devices_in_process=*/1);

  se::StreamExecutorAddressAllocator allocator(stream_executor);
  BufferAllocations allocations({dst}, /*device_ordinal=*/0, &allocator);
  TestThunkParams thunk_params(stream_executor, &allocations, stream.get());
  thunk_params.WithCommandBufferTraceStream(stream.get())
      .WithPersistentAllocIndices({});
  Thunk::ExecuteParams params = thunk_params.ExecuteParams();

  // Iteration 0 records cleanly into slot 0.
  {
    ScopedWhileLoop loop("dyn_loop");
    ASSERT_OK(thunk.ExecuteOnStream(params));
    ASSERT_OK(stream->BlockHostUntilDone());
    EXPECT_EQ(create_count, 1);
    EXPECT_EQ(update_count, 0);

    // Iteration 1 updates the first command to `iter=1`, then fails before
    // finalizing the command buffer.
    loop.IncLoopIteration();
    should_fail = true;
    absl::Status status = thunk.ExecuteOnStream(params);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(update_count, 1);
  }

  // Re-entering at iteration 0 must NOT assume the prior `recorded_loop` `[0]`
  // is still valid; it must re-update back to `iter=0` and write `dst[0] = 1`.
  ASSERT_OK(stream->MemZero(&dst, kByteLength));
  should_fail = false;
  {
    ScopedWhileLoop loop("dyn_loop");
    ASSERT_OK(thunk.ExecuteOnStream(params));
    ASSERT_OK(stream->BlockHostUntilDone());
  }
  EXPECT_EQ(update_count, 2);

  std::vector<uint32_t> host(kIters, 0);
  ASSERT_OK(stream->Memcpy(host.data(), dst, kByteLength));
  ASSERT_OK(stream->BlockHostUntilDone());
  EXPECT_EQ(host, (std::vector<uint32_t>{1, 0}));
}

}  // namespace xla::gpu
