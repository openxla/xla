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

// Multi-GPU integration tests for AllToAllThunk through NCCL. Requires at
// least kNumDevices GPUs. Command-buffer tests additionally require CUDA 12.9+
// driver/toolkit for CreateChildCommand / UpdateChildCommand support.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/runtime/all_to_all_thunk.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_memory.h"
#include "xla/backends/gpu/runtime/collective_memory_cache.h"
#include "xla/backends/gpu/runtime/collective_memory_requests.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/collective_thunk_multigpu_test_utils.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk_test_utils.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/device_assignment.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/stream.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

static constexpr int kNumDevices = 2;
static constexpr int kNumBuffers = kNumDevices;

static AllToAllConfig MakeAllToAllConfig() {
  ReplicaGroup replica_group;
  for (int i = 0; i < kNumDevices; ++i) {
    replica_group.add_replica_ids(i);
  }

  AllToAllConfig config;
  config.config.operand_element_type =
      std::vector<PrimitiveType>(kNumBuffers, F32);
  config.config.replica_groups = {replica_group};
  config.config.group_mode = COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;
  config.has_split_dimension = false;
  return config;
}

static std::vector<BufferAllocation> MakeThunkBufferAllocations() {
  std::vector<BufferAllocation> allocations;
  allocations.reserve(2 * kNumBuffers);
  for (int i = 0; i < 2 * kNumBuffers; ++i) {
    allocations.emplace_back(/*index=*/i, kFloatByteLength, /*color=*/0);
  }
  return allocations;
}

static AllToAllThunk MakeThunk(absl::Span<const BufferAllocation> allocations,
                               bool p2p_memcpy_enabled = false,
                               bool skip_self_copy = false) {
  std::vector<CollectiveThunk::Buffer> buffers;
  buffers.reserve(kNumBuffers);
  for (int i = 0; i < kNumBuffers; ++i) {
    ShapedSlice src_slice{
        BufferAllocation::Slice(&allocations[i], 0, kFloatByteLength),
        ShapeUtil::MakeShape(F32, {kNumElements})};
    ShapedSlice dst_slice{BufferAllocation::Slice(&allocations[kNumBuffers + i],
                                                  0, kFloatByteLength),
                          ShapeUtil::MakeShape(F32, {kNumElements})};
    buffers.push_back(CollectiveThunk::Buffer{.element_count = kNumElements,
                                              .source_buffer = src_slice,
                                              .destination_buffer = dst_slice,
                                              .source_memory_space = 0,
                                              .destination_memory_space = 0});
  }

  AllToAllConfig config = MakeAllToAllConfig();
  config.skip_self_copy = skip_self_copy;
  return AllToAllThunk(Thunk::ThunkInfo(), config, std::move(buffers),
                       p2p_memcpy_enabled, /*devices_per_host=*/kNumDevices);
}

using DeviceTestSlot = CollectiveThunkMultiGpuTestState;

static std::vector<int64_t> DeviceBufferSizes() {
  return std::vector<int64_t>(2 * kNumBuffers, kFloatByteLength);
}

static std::vector<BufferAllocation::Index> AllAllocationIndices() {
  std::vector<BufferAllocation::Index> indices;
  indices.reserve(2 * kNumBuffers);
  for (int i = 0; i < 2 * kNumBuffers; ++i) {
    indices.push_back(i);
  }
  return indices;
}

static absl::Span<const se::DeviceAddressBase> SourceBuffers(
    absl::Span<const se::DeviceAddressBase> buffers) {
  return buffers.subspan(0, kNumBuffers);
}

static absl::Span<const se::DeviceAddressBase> DestinationBuffers(
    absl::Span<const se::DeviceAddressBase> buffers) {
  return buffers.subspan(kNumBuffers, kNumBuffers);
}

static float SourceValue(int source_rank, int target_rank, int phase) {
  return static_cast<float>(phase * 100 + source_rank * 10 + target_rank);
}

static absl::Status FillDeviceBufferWithValue(se::Stream& stream,
                                              se::DeviceAddressBase buffer,
                                              float value) {
  std::vector<float> data(kNumElements, value);
  return FillDeviceBuffer(stream, buffer, data);
}

static absl::Status FillSourceBuffers(
    se::Stream& stream, absl::Span<const se::DeviceAddressBase> src,
    int device_ordinal, int phase) {
  for (int target_rank = 0; target_rank < kNumBuffers; ++target_rank) {
    ABSL_RETURN_IF_ERROR(FillDeviceBufferWithValue(
        stream, src[target_rank],
        SourceValue(/*source_rank=*/device_ordinal, target_rank, phase)));
  }
  return absl::OkStatus();
}

static absl::Status FillDestinationBuffers(
    se::Stream& stream, absl::Span<const se::DeviceAddressBase> dst,
    float value) {
  for (se::DeviceAddressBase buffer : dst) {
    ABSL_RETURN_IF_ERROR(FillDeviceBufferWithValue(stream, buffer, value));
  }
  return absl::OkStatus();
}

static absl::Status PrepareInputs(
    se::Stream& stream, absl::Span<const se::DeviceAddressBase> buffers,
    int device_ordinal, int phase) {
  ABSL_RETURN_IF_ERROR(
      FillSourceBuffers(stream, SourceBuffers(buffers), device_ordinal, phase));
  return FillDestinationBuffers(stream, DestinationBuffers(buffers), -1.0f);
}

static absl::Status VerifyOutput(se::Stream& stream,
                                 absl::Span<const se::DeviceAddressBase> dst,
                                 int device_ordinal, int phase) {
  for (int source_rank = 0; source_rank < kNumBuffers; ++source_rank) {
    float expected =
        SourceValue(source_rank, /*target_rank=*/device_ordinal, phase);
    ABSL_ASSIGN_OR_RETURN(
        std::vector<float> output,
        ReadDeviceBuffer(stream, dst[source_rank], kNumElements));
    for (int i = 0; i < kNumElements; ++i) {
      if (output[i] != expected) {
        return absl::InternalError(absl::StrFormat(
            "dst[%d][%d] on device %d = %g, expected %g", source_rank, i,
            device_ordinal, output[i], expected));
      }
    }
  }
  return absl::OkStatus();
}

static absl::Status SetupDeviceSlot(int device_ordinal, DeviceTestSlot& slot,
                                    AllToAllThunk& thunk,
                                    const DeviceAssignment& device_assignment) {
  std::vector<int64_t> buffer_sizes = DeviceBufferSizes();
  return SetupCollectiveThunkDevice(device_ordinal, kNumDevices, buffer_sizes,
                                    thunk, device_assignment, slot);
}

static absl::Status RunExecuteOnStreamPhase(DeviceTestSlot& slot,
                                            AllToAllThunk& thunk,
                                            int device_ordinal, int phase) {
  ABSL_RETURN_IF_ERROR(
      PrepareInputs(*slot.stream, slot.create_buffers, device_ordinal, phase));

  BufferAllocations allocations =
      MakeBufferAllocations(slot, slot.create_buffers);
  Thunk::ExecuteParams execute_params = MakeExecuteParams(slot, allocations);

  ABSL_RETURN_IF_ERROR(ExecuteOnStreamAndBlock(thunk, execute_params));
  return VerifyOutput(*slot.stream, DestinationBuffers(slot.create_buffers),
                      device_ordinal, phase);
}

static absl::Status RunCreatePhase(DeviceTestSlot& slot, AllToAllThunk& thunk,
                                   int device_ordinal, int phase) {
  ABSL_RETURN_IF_ERROR(
      PrepareInputs(*slot.stream, slot.create_buffers, device_ordinal, phase));

  BufferAllocations allocations =
      MakeBufferAllocations(slot, slot.create_buffers);
  Thunk::ExecuteParams execute_params = MakeExecuteParams(slot, allocations);

  // Warm up NCCL outside stream capture. Reset destination buffers afterward so
  // correctness is verified from command-buffer execution, not from warm-up.
  Thunk::ExecuteParams warmup_params = execute_params;
  warmup_params.is_warming_up_command_buffer = true;
  ABSL_RETURN_IF_ERROR(ExecuteOnStreamAndBlock(thunk, warmup_params));
  ABSL_RETURN_IF_ERROR(FillDestinationBuffers(
      *slot.stream, DestinationBuffers(slot.create_buffers), -1.0f));

  ABSL_RETURN_IF_ERROR(RecordCommandBufferCreate(slot, thunk, execute_params));
  ABSL_RETURN_IF_ERROR(SubmitCommandBuffer(slot));
  return VerifyOutput(*slot.stream, DestinationBuffers(slot.create_buffers),
                      device_ordinal, phase);
}

static absl::Status RunUpdatePhase(DeviceTestSlot& slot, AllToAllThunk& thunk,
                                   int device_ordinal, int phase) {
  ABSL_RETURN_IF_ERROR(
      PrepareInputs(*slot.stream, slot.update_buffers, device_ordinal, phase));

  BufferAllocations allocations =
      MakeBufferAllocations(slot, slot.update_buffers);
  Thunk::ExecuteParams execute_params = MakeExecuteParams(slot, allocations);

  ABSL_RETURN_IF_ERROR(RecordCommandBufferUpdate(slot, thunk, execute_params,
                                                 AllAllocationIndices()));
  ABSL_RETURN_IF_ERROR(SubmitCommandBuffer(slot));
  return VerifyOutput(*slot.stream, DestinationBuffers(slot.update_buffers),
                      device_ordinal, phase);
}

TEST(AllToAllThunkMultiGpuTest, ExecuteOnStream) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk thunk = MakeThunk(buffer_allocations);
  std::vector<DeviceTestSlot> slots(kNumDevices);

  ASSERT_OK(
      RunOnDevices(kNumDevices, "alltoall_execute", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunExecuteOnStreamPhase(slots[d], thunk, d,
                                       /*phase=*/1);
      }));
}

TEST(AllToAllThunkMultiGpuTest, ExecuteOnStreamP2PMemcpy) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*p2p_memcpy_enabled=*/true);
  std::vector<DeviceTestSlot> slots(kNumDevices);

  ASSERT_OK(RunOnDevices(
      kNumDevices, "alltoall_p2p_execute", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        ABSL_RETURN_IF_ERROR(
            RunExecuteOnStreamPhase(slots[d], thunk, d, /*phase=*/1));

        BufferAllocations allocations =
            MakeBufferAllocations(slots[d], slots[d].create_buffers);
        TestThunkParams thunk_params(slots[d].executor, &allocations,
                                     slots[d].stream.get());
        thunk_params.WithCommandBufferTraceStream(slots[d].stream.get())
            .WithCollectiveParams(&*slots[d].collective_params)
            .WithCollectiveCliques(&slots[d].collective_cliques)
            .WithLocalDeviceCount(kNumDevices);
        ABSL_RETURN_IF_ERROR(thunk.Initialize(thunk_params.InitializeParams()));

        return RunExecuteOnStreamPhase(slots[d], thunk, d, /*phase=*/2);
      }));
}

TEST(AllToAllThunkMultiGpuTest, ExecuteOnStreamP2PMemcpySkipSelfCopy) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk base_thunk = MakeThunk(buffer_allocations,
                                       /*p2p_memcpy_enabled=*/true,
                                       /*skip_self_copy=*/true);
  ASSERT_OK_AND_ASSIGN(ThunkProto proto, base_thunk.ToProto());
  EXPECT_TRUE(proto.all_to_all_thunk().skip_self_copy());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AllToAllThunk> thunk,
      AllToAllThunk::FromProto(base_thunk.thunk_info(),
                               proto.all_to_all_thunk(), buffer_allocations,
                               /*devices_per_host=*/kNumDevices));
  EXPECT_TRUE(thunk->skip_self_copy());

  std::vector<DeviceTestSlot> slots(kNumDevices);
  ASSERT_OK(RunOnDevices(
      kNumDevices, "alltoall_p2p_skip_self", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], *thunk, device_assignment));
        ABSL_RETURN_IF_ERROR(PrepareInputs(*slots[d].stream,
                                           slots[d].create_buffers, d,
                                           /*phase=*/1));
        BufferAllocations allocations =
            MakeBufferAllocations(slots[d], slots[d].create_buffers);
        TestThunkParams thunk_params(slots[d].executor, &allocations,
                                     slots[d].stream.get());
        thunk_params.WithCommandBufferTraceStream(slots[d].stream.get())
            .WithCollectiveParams(&*slots[d].collective_params)
            .WithCollectiveCliques(&slots[d].collective_cliques)
            .WithLocalDeviceCount(kNumDevices);
        ABSL_RETURN_IF_ERROR(
            thunk->ExecuteOnStream(thunk_params.ExecuteParams()));
        ABSL_RETURN_IF_ERROR(slots[d].stream->BlockHostUntilDone());

        absl::Span<const se::DeviceAddressBase> dst =
            DestinationBuffers(slots[d].create_buffers);
        for (int source_rank = 0; source_rank < kNumBuffers; ++source_rank) {
          float expected =
              source_rank == d ? -1.0f : SourceValue(source_rank, d, 1);
          ABSL_ASSIGN_OR_RETURN(
              std::vector<float> output,
              ReadDeviceBuffer(*slots[d].stream, dst[source_rank],
                               kNumElements));
          for (int i = 0; i < kNumElements; ++i) {
            if (output[i] != expected) {
              return absl::InternalError(
                  absl::StrFormat("dst[%d][%d] on device %d = %g, expected %g",
                                  source_rank, i, d, output[i], expected));
            }
          }
        }
        return absl::OkStatus();
      }));
}

TEST(AllToAllThunkMultiGpuTest, RecordCommandBufferCreate) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }
  if (!IsAtLeastCuda12900(GetGpuExecutor(0))) {
    GTEST_SKIP() << "Child command nodes require CUDA 12.9+";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk thunk = MakeThunk(buffer_allocations);
  std::vector<DeviceTestSlot> slots(kNumDevices);

  ASSERT_OK(
      RunOnDevices(kNumDevices, "alltoall_create", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunCreatePhase(slots[d], thunk, d,
                              /*phase=*/2);
      }));
}

TEST(AllToAllThunkMultiGpuTest, RecordCommandBufferUpdate) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }
  if (!IsAtLeastCuda12900(GetGpuExecutor(0))) {
    GTEST_SKIP() << "Child command nodes require CUDA 12.9+";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk thunk = MakeThunk(buffer_allocations);
  std::vector<DeviceTestSlot> slots(kNumDevices);

  ASSERT_OK(
      RunOnDevices(kNumDevices, "alltoall_create", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunCreatePhase(slots[d], thunk, d,
                              /*phase=*/2);
      }));

  ASSERT_OK(RunOnDevices(kNumDevices, "alltoall_update", [&](int d) {
    return RunUpdatePhase(slots[d], thunk, d, /*phase=*/3);
  }));
}

TEST(AllToAllThunkMultiGpuTest, ExecuteOnStreamP2PMemcpyMovedBuffers) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*p2p_memcpy_enabled=*/true);
  std::vector<DeviceTestSlot> slots(kNumDevices);

  ASSERT_OK(RunOnDevices(
      kNumDevices, "alltoall_p2p_moved", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        ABSL_RETURN_IF_ERROR(
            RunExecuteOnStreamPhase(slots[d], thunk, d, /*phase=*/1));

        // Execute directly on a brand-new set of destination buffers without
        // re-calling Initialize(), verifying peer addresses are not stale.
        ABSL_RETURN_IF_ERROR(PrepareInputs(
            *slots[d].stream, slots[d].update_buffers, d, /*phase=*/2));
        BufferAllocations update_allocs =
            MakeBufferAllocations(slots[d], slots[d].update_buffers);
        Thunk::ExecuteParams update_params =
            MakeExecuteParams(slots[d], update_allocs);
        ABSL_RETURN_IF_ERROR(ExecuteOnStreamAndBlock(thunk, update_params));
        return VerifyOutput(*slots[d].stream,
                            DestinationBuffers(slots[d].update_buffers), d,
                            /*phase=*/2);
      }));
}

TEST(AllToAllThunkMultiGpuTest, ExecuteOnStreamP2PMemcpySplitDimension) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  constexpr int64_t kSplitElements = kNumElements * kNumDevices;
  constexpr int64_t kSplitBytes = sizeof(float) * kSplitElements;

  ReplicaGroup rg;
  for (int i = 0; i < kNumDevices; ++i) {
    rg.add_replica_ids(i);
  }
  AllToAllConfig config;
  config.config.operand_element_type = {F32};
  config.config.replica_groups = {rg};
  config.config.group_mode = COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;
  config.has_split_dimension = true;

  std::vector<BufferAllocation> allocs;
  allocs.emplace_back(/*index=*/0, kSplitBytes, /*color=*/0);
  allocs.emplace_back(/*index=*/1, kSplitBytes, /*color=*/0);
  CollectiveThunk::Buffer buf{
      .element_count = kSplitElements,
      .source_buffer = {BufferAllocation::Slice(&allocs[0], 0, kSplitBytes),
                        ShapeUtil::MakeShape(F32, {kNumDevices, kNumElements})},
      .destination_buffer = {
          BufferAllocation::Slice(&allocs[1], 0, kSplitBytes),
          ShapeUtil::MakeShape(F32, {kNumDevices, kNumElements})},
      .source_memory_space = 0,
      .destination_memory_space = 0};
  AllToAllThunk thunk(Thunk::ThunkInfo(), config, {buf},
                      /*p2p_memcpy_enabled=*/true,
                      /*devices_per_host=*/kNumDevices);

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<DeviceTestSlot> slots(kNumDevices);
  CollectiveMemoryCache mem_cache(kNumDevices);
  std::vector<int64_t> buf_sizes = {kSplitBytes, kSplitBytes};
  ASSERT_OK(RunOnDevices(
      kNumDevices, "alltoall_p2p_split", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(SetupCollectiveThunkDevice(
            d, kNumDevices, buf_sizes, thunk, device_assignment, slots[d]));
        std::vector<float> src_data(kSplitElements);
        for (int target = 0; target < kNumDevices; ++target) {
          for (int i = 0; i < kNumElements; ++i) {
            src_data[target * kNumElements + i] = SourceValue(d, target, 1);
          }
        }
        ABSL_RETURN_IF_ERROR(FillDeviceBuffer(
            *slots[d].stream, slots[d].create_buffers[0], src_data));
        std::vector<float> sentinel(kSplitElements, -1.0f);
        ABSL_RETURN_IF_ERROR(FillDeviceBuffer(
            *slots[d].stream, slots[d].create_buffers[1], sentinel));

        BufferAllocations allocations =
            MakeBufferAllocations(slots[d], slots[d].create_buffers);
        CollectiveMemoryRequests mem_requests(allocations);
        TestThunkParams prep_params(slots[d].executor, &allocations,
                                    slots[d].stream.get());
        prep_params.WithCollectiveParams(&*slots[d].collective_params)
            .WithCollectiveMemoryRequests(&mem_requests)
            .WithLocalDeviceCount(kNumDevices);
        ABSL_RETURN_IF_ERROR(thunk.Prepare(prep_params.PrepareParams()));
        ABSL_ASSIGN_OR_RETURN(
            CollectiveMemory collective_memory,
            AcquireCollectiveMemory(*slots[d].collective_params,
                                    slots[d].collective_cliques, mem_requests,
                                    mem_cache));

        TestThunkParams exec_params(slots[d].executor, &allocations,
                                    slots[d].stream.get());
        exec_params.WithCommandBufferTraceStream(slots[d].stream.get())
            .WithCollectiveParams(&*slots[d].collective_params)
            .WithCollectiveCliques(&slots[d].collective_cliques)
            .WithCollectiveMemory(&collective_memory)
            .WithLocalDeviceCount(kNumDevices);
        ABSL_RETURN_IF_ERROR(
            thunk.ExecuteOnStream(exec_params.ExecuteParams()));
        ABSL_RETURN_IF_ERROR(slots[d].stream->BlockHostUntilDone());

        ABSL_ASSIGN_OR_RETURN(
            std::vector<float> dst_data,
            ReadDeviceBuffer(*slots[d].stream, slots[d].create_buffers[1],
                             kSplitElements));
        for (int src_rank = 0; src_rank < kNumDevices; ++src_rank) {
          float expected = SourceValue(src_rank, d, 1);
          for (int i = 0; i < kNumElements; ++i) {
            if (dst_data[src_rank * kNumElements + i] != expected) {
              return absl::InternalError(absl::StrFormat(
                  "dst[%d][%d] on device %d = %g, expected %g", src_rank, i, d,
                  dst_data[src_rank * kNumElements + i], expected));
            }
          }
        }
        return absl::OkStatus();
      }));
}

TEST(AllToAllThunkMultiGpuTest, ExecuteOnStreamP2PMemcpySingleRank) {
  if (!HasEnoughGpus(1)) {
    GTEST_SKIP() << "Test requires at least 1 GPU";
  }
  ReplicaGroup rg;
  rg.add_replica_ids(0);
  AllToAllConfig config;
  config.config.operand_element_type = {F32};
  config.config.replica_groups = {rg};
  config.config.group_mode = COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;
  config.has_split_dimension = true;

  std::vector<BufferAllocation> allocs;
  allocs.emplace_back(/*index=*/0, kFloatByteLength, /*color=*/0);
  allocs.emplace_back(/*index=*/1, kFloatByteLength, /*color=*/0);
  CollectiveThunk::Buffer buf{
      .element_count = kNumElements,
      .source_buffer = {
          BufferAllocation::Slice(&allocs[0], 0, kFloatByteLength),
          ShapeUtil::MakeShape(F32, {kNumElements})},
      .destination_buffer = {
          BufferAllocation::Slice(&allocs[1], 0, kFloatByteLength),
          ShapeUtil::MakeShape(F32, {kNumElements})},
      .source_memory_space = 0,
      .destination_memory_space = 0};
  AllToAllThunk thunk(Thunk::ThunkInfo(), config, {buf},
                      /*p2p_memcpy_enabled=*/true, /*devices_per_host=*/1);
  DeviceAssignment device_assignment = MakeDeviceAssignment(1);
  DeviceTestSlot slot;
  std::vector<int64_t> buf_sizes = {kFloatByteLength, kFloatByteLength};
  ASSERT_OK(SetupCollectiveThunkDevice(0, 1, buf_sizes, thunk,
                                       device_assignment, slot));
  ASSERT_OK(
      FillDeviceBufferWithValue(*slot.stream, slot.create_buffers[0], 42.0f));
  ASSERT_OK(
      FillDeviceBufferWithValue(*slot.stream, slot.create_buffers[1], -1.0f));
  BufferAllocations allocations =
      MakeBufferAllocations(slot, slot.create_buffers);
  ASSERT_OK(
      ExecuteOnStreamAndBlock(thunk, MakeExecuteParams(slot, allocations)));
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> out,
      ReadDeviceBuffer(*slot.stream, slot.create_buffers[1], kNumElements));
  EXPECT_THAT(out, ::testing::Each(42.0f));
}

TEST(AllToAllThunkMultiGpuTest,
     ExecuteOnStreamP2PMemcpySingleRankRejectsPartialSelfOverlap) {
  if (!HasEnoughGpus(1)) {
    GTEST_SKIP() << "Test requires at least 1 GPU";
  }
  constexpr int64_t kHalfBytes = sizeof(float) * (kNumElements / 2);
  ReplicaGroup rg;
  rg.add_replica_ids(0);
  AllToAllConfig config;
  config.config.operand_element_type = {F32};
  config.config.replica_groups = {rg};
  config.config.group_mode = COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;
  config.has_split_dimension = true;

  std::vector<BufferAllocation> allocs;
  allocs.emplace_back(/*index=*/0, kFloatByteLength + kHalfBytes, /*color=*/0);
  CollectiveThunk::Buffer buf{
      .element_count = kNumElements,
      .source_buffer = {
          BufferAllocation::Slice(&allocs[0], 0, kFloatByteLength),
          ShapeUtil::MakeShape(F32, {kNumElements})},
      .destination_buffer = {
          BufferAllocation::Slice(&allocs[0], kHalfBytes, kFloatByteLength),
          ShapeUtil::MakeShape(F32, {kNumElements})},
      .source_memory_space = 0,
      .destination_memory_space = 0};
  AllToAllThunk thunk(Thunk::ThunkInfo(), config, {buf},
                      /*p2p_memcpy_enabled=*/true, /*devices_per_host=*/1);
  DeviceAssignment device_assignment = MakeDeviceAssignment(1);
  DeviceTestSlot slot;
  std::vector<int64_t> buf_sizes = {kFloatByteLength + kHalfBytes};
  ASSERT_OK(SetupCollectiveThunkDevice(0, 1, buf_sizes, thunk,
                                       device_assignment, slot));
  BufferAllocations allocations =
      MakeBufferAllocations(slot, slot.create_buffers);
  EXPECT_THAT(thunk.ExecuteOnStream(MakeExecuteParams(slot, allocations)),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(AllToAllThunkMultiGpuTest, ExecuteOnStreamP2PMemcpyNonLocalFallback) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*p2p_memcpy_enabled=*/true);
  std::vector<DeviceTestSlot> slots(kNumDevices);

  ASSERT_OK(RunOnDevices(
      kNumDevices, "alltoall_non_local_fallback", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        // Simulate a cross-process clique where `local_device_count == 1` while
        // `replica_groups == {{0, 1}}`, forcing NCCL `RunAllToAll` fallback.
        slots[d].collective_params->local_device_count = 1;
        return RunExecuteOnStreamPhase(slots[d], thunk, d, /*phase=*/1);
      }));
}

TEST(AllToAllThunkMultiGpuTest,
     ExecuteOnStreamP2PMemcpyRejectsAliasedBuffersWithoutHanging) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*p2p_memcpy_enabled=*/true);
  std::vector<DeviceTestSlot> slots(kNumDevices);

  absl::Status status = RunOnDevices(
      kNumDevices, "alltoall_p2p_alias", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        // Alias rank 0's source and destination buffers only, verifying both
        // ranks abort cleanly after joining the rendezvous instead of hanging.
        std::vector<se::DeviceAddressBase> buffers = slots[d].create_buffers;
        if (d == 0) {
          for (int i = 0; i < kNumBuffers; ++i) {
            buffers[kNumBuffers + i] = buffers[i];
          }
        }
        BufferAllocations allocations =
            MakeBufferAllocations(slots[d], buffers);
        Thunk::ExecuteParams params = MakeExecuteParams(slots[d], allocations);
        return thunk.ExecuteOnStream(params);
      });
  EXPECT_THAT(status,
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(AllToAllThunkMultiGpuTest, RecordCommandBufferCreateP2PMemcpy) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }
  if (!IsAtLeastCuda12900(GetGpuExecutor(0))) {
    GTEST_SKIP() << "Child command nodes require CUDA 12.9+";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*p2p_memcpy_enabled=*/true);
  std::vector<DeviceTestSlot> slots(kNumDevices);

  ASSERT_OK(RunOnDevices(
      kNumDevices, "alltoall_p2p_cmdbuf_create", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunCreatePhase(slots[d], thunk, d, /*phase=*/2);
      }));
}

TEST(AllToAllThunkMultiGpuTest,
     ExecuteOnStreamP2PMemcpyIgnoresStaleCollectiveMemory) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*p2p_memcpy_enabled=*/true);
  std::vector<DeviceTestSlot> slots(kNumDevices);
  CollectiveMemoryCache mem_cache(kNumDevices);

  ASSERT_OK(RunOnDevices(
      kNumDevices, "alltoall_p2p_stale_mem", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        ABSL_RETURN_IF_ERROR(FillDestinationBuffers(
            *slots[d].stream, DestinationBuffers(slots[d].create_buffers),
            -1.0f));

        // Populate a CollectiveMemory bound to the old `create_buffers`.
        BufferAllocations old_allocs =
            MakeBufferAllocations(slots[d], slots[d].create_buffers);
        CollectiveMemoryRequests mem_requests(old_allocs);
        Thunk::ExecuteParams old_exec = MakeExecuteParams(slots[d], old_allocs);
        ABSL_ASSIGN_OR_RETURN(GpuCliqueKey clique_key,
                              thunk.GetCliqueKey(old_exec));
        for (int i = 0; i < kNumBuffers; ++i) {
          ABSL_RETURN_IF_ERROR(
              mem_requests.RequestPeerAllocation(clique_key, kNumBuffers + i));
        }
        ABSL_ASSIGN_OR_RETURN(
            CollectiveMemory stale_collective_memory,
            AcquireCollectiveMemory(*slots[d].collective_params,
                                    slots[d].collective_cliques, mem_requests,
                                    mem_cache));

        // Run with relocated `update_buffers` while retaining the stale
        // `CollectiveMemory` pointer (as `CloneWithNewAllocations` does).
        ABSL_RETURN_IF_ERROR(PrepareInputs(
            *slots[d].stream, slots[d].update_buffers, d, /*phase=*/2));
        BufferAllocations new_allocs =
            MakeBufferAllocations(slots[d], slots[d].update_buffers);
        TestThunkParams base_params(slots[d].executor, &old_allocs,
                                    slots[d].stream.get());
        base_params.WithCommandBufferTraceStream(slots[d].stream.get())
            .WithCollectiveParams(&*slots[d].collective_params)
            .WithCollectiveCliques(&slots[d].collective_cliques)
            .WithCollectiveMemory(&stale_collective_memory)
            .WithLocalDeviceCount(kNumDevices);
        Thunk::ExecuteParams cloned =
            Thunk::ExecuteParams::CloneWithNewAllocations(
                base_params.ExecuteParams(), new_allocs);
        ABSL_RETURN_IF_ERROR(ExecuteOnStreamAndBlock(thunk, cloned));

        // New buffers must have the transferred values, and old destination
        // buffers must remain completely untouched (-1.0f sentinel).
        ABSL_RETURN_IF_ERROR(VerifyOutput(
            *slots[d].stream, DestinationBuffers(slots[d].update_buffers), d,
            /*phase=*/2));
        for (int s = 0; s < kNumBuffers; ++s) {
          ABSL_ASSIGN_OR_RETURN(
              std::vector<float> old_dst,
              ReadDeviceBuffer(*slots[d].stream,
                               DestinationBuffers(slots[d].create_buffers)[s],
                               kNumElements));
          for (int i = 0; i < kNumElements; ++i) {
            if (old_dst[i] != -1.0f) {
              return absl::InternalError(absl::StrFormat(
                  "Stale old dst[%d][%d] on device %d overwritten with %g", s,
                  i, d, old_dst[i]));
            }
          }
        }
        return absl::OkStatus();
      }));
}

TEST(AllToAllThunkMultiGpuTest,
     ExecuteOnStreamP2PMemcpyThreeRanksNoPartialCopyOnError) {
  constexpr int kThreeDevices = 3;
  if (!HasEnoughGpus(kThreeDevices)) {
    GTEST_SKIP() << "Test requires at least " << kThreeDevices << " GPUs";
  }

  ReplicaGroup rg;
  for (int i = 0; i < kThreeDevices; ++i) {
    rg.add_replica_ids(i);
  }
  AllToAllConfig config;
  config.config.operand_element_type =
      std::vector<PrimitiveType>(kThreeDevices, F32);
  config.config.replica_groups = {rg};
  config.config.group_mode = COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;
  config.has_split_dimension = false;

  std::vector<BufferAllocation> allocs;
  for (int i = 0; i < 2 * kThreeDevices; ++i) {
    allocs.emplace_back(/*index=*/i, kFloatByteLength, /*color=*/0);
  }
  std::vector<CollectiveThunk::Buffer> bufs;
  for (int i = 0; i < kThreeDevices; ++i) {
    bufs.push_back(CollectiveThunk::Buffer{
        .element_count = kNumElements,
        .source_buffer = {
            BufferAllocation::Slice(&allocs[i], 0, kFloatByteLength),
            ShapeUtil::MakeShape(F32, {kNumElements})},
        .destination_buffer = {
            BufferAllocation::Slice(&allocs[kThreeDevices + i], 0,
                                    kFloatByteLength),
            ShapeUtil::MakeShape(F32, {kNumElements})},
        .source_memory_space = 0,
        .destination_memory_space = 0});
  }
  AllToAllThunk thunk(Thunk::ThunkInfo(), config, std::move(bufs),
                      /*p2p_memcpy_enabled=*/true,
                      /*devices_per_host=*/kThreeDevices);

  DeviceAssignment device_assignment = MakeDeviceAssignment(kThreeDevices);
  std::vector<DeviceTestSlot> slots(kThreeDevices);
  std::vector<int64_t> buf_sizes(2 * kThreeDevices, kFloatByteLength);

  absl::Status status = RunOnDevices(
      kThreeDevices, "alltoall_p2p_3rank_alias", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(SetupCollectiveThunkDevice(
            d, kThreeDevices, buf_sizes, thunk, device_assignment, slots[d]));
        for (int i = 0; i < kThreeDevices; ++i) {
          ABSL_RETURN_IF_ERROR(FillDeviceBufferWithValue(
              *slots[d].stream, slots[d].create_buffers[i],
              SourceValue(d, i, /*phase=*/1)));
          ABSL_RETURN_IF_ERROR(FillDeviceBufferWithValue(
              *slots[d].stream, slots[d].create_buffers[kThreeDevices + i],
              -1.0f));
        }
        ABSL_RETURN_IF_ERROR(slots[d].stream->BlockHostUntilDone());

        std::vector<se::DeviceAddressBase> buffers = slots[d].create_buffers;
        if (d == 0) {
          for (int i = 0; i < kThreeDevices; ++i) {
            buffers[kThreeDevices + i] = buffers[i];
          }
        }
        BufferAllocations allocations =
            MakeBufferAllocations(slots[d], buffers);
        absl::Status exec_status =
            thunk.ExecuteOnStream(MakeExecuteParams(slots[d], allocations));
        ABSL_RETURN_IF_ERROR(slots[d].stream->BlockHostUntilDone());
        if (d != 0) {
          // Verify no cross-GPU peer DMA overwrote off-diagonal destination
          // slots on non-failing ranks before checking rank 0's ready_status.
          for (int src = 0; src < kThreeDevices; ++src) {
            if (src == d) {
              continue;
            }
            ABSL_ASSIGN_OR_RETURN(
                std::vector<float> dst_vals,
                ReadDeviceBuffer(*slots[d].stream,
                                 slots[d].create_buffers[kThreeDevices + src],
                                 kNumElements));
            for (float v : dst_vals) {
              if (v != -1.0f) {
                return absl::InternalError(absl::StrFormat(
                    "Peer DMA leaked into rank %d dst[%d]: got %g", d, src, v));
              }
            }
          }
        }
        return exec_status;
      });
  EXPECT_THAT(status,
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace xla::gpu
