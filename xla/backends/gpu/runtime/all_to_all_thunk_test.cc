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

#include "xla/backends/gpu/runtime/all_to_all_thunk.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/btree_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/cancellation_token.h"
#include "xla/backends/gpu/collectives/gpu_clique.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_cliques.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/collectives/mock_gpu_collectives.h"
#include "xla/backends/gpu/collectives/mock_gpu_communicator.h"
#include "xla/backends/gpu/runtime/all_gather_thunk.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_execution.h"
#include "xla/backends/gpu/runtime/collective_group_thunk.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/command_state.h"
#include "xla/backends/gpu/runtime/launch_ordering.h"
#include "xla/backends/gpu/runtime/p2p_thunk_common.h"
#include "xla/backends/gpu/runtime/recv_thunk.h"
#include "xla/backends/gpu/runtime/send_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk_test_utils.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/runtime/device_id.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/device_assignment.h"
#include "xla/service/platform_util.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_handle.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::tsl::proto_testing::EqualsProto;

static se::StreamExecutor* GpuExecutor() {
  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  auto* platform = se::PlatformManager::PlatformWithName(name).value();
  return platform->ExecutorForDevice(0).value();
}

// Child command nodes (CreateChildCommand / UpdateChildCommand) require
// CUDA 12.9+ driver and toolkit.
static bool IsAtLeastCuda12900(const se::StreamExecutor* executor) {
  const auto& desc = executor->GetDeviceDescription();
  const auto* cuda_cc = desc.gpu_compute_capability().cuda_compute_capability();
  if (cuda_cc == nullptr) {
    return false;
  }
  return std::min(desc.driver_version(), desc.compile_time_toolkit_version()) >=
         se::SemanticVersion(12, 9, 0);
}

class FakeGpuCommunicator : public GpuCommunicator {
 public:
  absl::Status LaunchAllReduce(se::DeviceAddressBase, se::DeviceAddressBase,
                               PrimitiveType, size_t, ReductionKind,
                               const Executor&, bool) override {
    return absl::UnimplementedError("unused");
  }

  absl::Status LaunchBroadcast(se::DeviceAddressBase, se::DeviceAddressBase,
                               PrimitiveType, size_t, RankId, const Executor&,
                               bool) override {
    return absl::UnimplementedError("unused");
  }

  absl::Status LaunchReduceScatter(se::DeviceAddressBase, se::DeviceAddressBase,
                                   PrimitiveType, size_t, ReductionKind,
                                   const Executor&, bool) override {
    return absl::UnimplementedError("unused");
  }

  absl::Status LaunchAllGather(se::DeviceAddressBase, se::DeviceAddressBase,
                               PrimitiveType, size_t, const Executor&,
                               bool) override {
    return absl::UnimplementedError("unused");
  }

  absl::Status LaunchAllToAll(absl::InlinedVector<se::DeviceAddressBase, 4>,
                              absl::InlinedVector<se::DeviceAddressBase, 4>,
                              PrimitiveType, size_t, const Executor&,
                              bool is_rma) override {
    last_is_rma_ = is_rma;
    return absl::OkStatus();
  }

  std::optional<bool> last_is_rma() const { return last_is_rma_; }

  absl::Status LaunchCollectivePermute(se::DeviceAddressBase,
                                       se::DeviceAddressBase, PrimitiveType,
                                       size_t, std::optional<RankId>,
                                       absl::Span<const RankId>,
                                       const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  absl::Status LaunchSend(se::DeviceAddressBase, PrimitiveType, size_t, RankId,
                          const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  absl::Status LaunchRecv(se::DeviceAddressBase, PrimitiveType, size_t, RankId,
                          const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> AllReduce(se::DeviceAddressBase, se::DeviceAddressBase,
                     PrimitiveType, size_t, ReductionKind,
                     const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> Broadcast(se::DeviceAddressBase, se::DeviceAddressBase,
                     PrimitiveType, size_t, RankId, const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> ReduceScatter(se::DeviceAddressBase, se::DeviceAddressBase,
                         PrimitiveType, size_t, ReductionKind,
                         const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> AllGather(se::DeviceAddressBase, se::DeviceAddressBase,
                     PrimitiveType, size_t, const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> CollectivePermute(se::DeviceAddressBase, se::DeviceAddressBase,
                             PrimitiveType, size_t, std::optional<RankId>,
                             absl::Span<const RankId>,
                             const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> AllToAll(absl::InlinedVector<se::DeviceAddressBase, 4>,
                    absl::InlinedVector<se::DeviceAddressBase, 4>,
                    PrimitiveType, size_t, const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> Send(se::DeviceAddressBase, PrimitiveType, size_t, RankId,
                const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  Future<> Recv(se::DeviceAddressBase, PrimitiveType, size_t, RankId,
                const Executor&) override {
    return absl::UnimplementedError("unused");
  }

  absl::StatusOr<size_t> NumRanks() const override { return size_t{1}; }
  absl::StatusOr<size_t> CurrentRank() override { return size_t{0}; }
  std::string ToString() const override { return "fake gpu communicator"; }

 private:
  std::optional<bool> last_is_rma_;
};

// Test-only subclass that bypasses NCCL in RunCollective only. The command
// buffer tests still exercise the production CollectiveThunk::Record path.
class MemzeroAllToAllThunk : public AllToAllThunk {
 public:
  MemzeroAllToAllThunk(Thunk::ThunkInfo thunk_info, AllToAllConfig config,
                       std::vector<CollectiveThunk::Buffer> buffers)
      : AllToAllThunk(std::move(thunk_info), config, std::move(buffers),
                      /*p2p_memcpy_enabled=*/false, /*devices_per_host=*/1) {}

 protected:
  absl::Status RunCollective(const ExecuteParams& params, const GpuCliqueKey&,
                             se::Stream& stream, Communicator&) override {
    const BufferAllocation::Slice& dst_slice =
        buffers()[0].destination_buffer.slice;
    se::DeviceAddressBase dst =
        params.buffer_allocations->GetDeviceAddress(dst_slice);
    return stream.MemZero(&dst, dst_slice.size());
  }
};

struct CollectiveTestState {
  DeviceAssignment device_assignment;
  ServiceExecutableRunOptions run_options;
  std::optional<CollectiveParams> collective_params;
  std::shared_ptr<LockableGpuClique> clique;
  CollectiveCliques collective_cliques;
};

TEST(CollectiveThunkTest, ProtoRoundTrip) {
  ThunkProto proto = tsl::proto_testing::ParseTextProtoOrDie<ThunkProto>(
      R"pb(
        thunk_info { profile_annotation: "partition_id_profile_annotation" }
        all_to_all_thunk {
          collective_config {}
          has_split_dimension: false
          p2p_memcpy_enabled: true
        }
      )pb");

  Thunk::ThunkInfo thunk_info;
  thunk_info.profile_annotation = proto.thunk_info().profile_annotation();

  std::vector<BufferAllocation> buffer_allocations = {
      BufferAllocation(/*index=*/0, /*size=*/4, /*color=*/0)};

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<AllToAllThunk> thunk,
      AllToAllThunk::FromProto(thunk_info, proto.all_to_all_thunk(),
                               buffer_allocations, /*devices_per_host=*/1));

  ASSERT_OK_AND_ASSIGN(ThunkProto round_trip_proto, thunk->ToProto());

  EXPECT_THAT(round_trip_proto, EqualsProto(proto));
}

// Builds a MemzeroAllToAllThunk with one F32[length] src->dst buffer pair.
static MemzeroAllToAllThunk MakeThunk(const BufferAllocation& alloc_src,
                                      const BufferAllocation& alloc_dst,
                                      int64_t length) {
  int64_t byte_length = sizeof(float) * length;
  ShapedSlice src_slice{BufferAllocation::Slice(&alloc_src, 0, byte_length),
                        ShapeUtil::MakeShape(F32, {length})};
  ShapedSlice dst_slice{BufferAllocation::Slice(&alloc_dst, 0, byte_length),
                        ShapeUtil::MakeShape(F32, {length})};
  CollectiveThunk::Buffer buffer{.element_count = length,
                                 .source_buffer = src_slice,
                                 .destination_buffer = dst_slice,
                                 .source_memory_space = 0,
                                 .destination_memory_space = 0};

  AllToAllConfig config;
  config.config.operand_element_type = {F32};
  config.has_split_dimension = false;

  return MemzeroAllToAllThunk(Thunk::ThunkInfo(), config, {buffer});
}

static absl::Status InitCollectiveTestState(se::Stream* stream,
                                            const AllToAllThunk& thunk,
                                            CollectiveTestState* state) {
  state->device_assignment = DeviceAssignment(/*replica_count=*/1,
                                              /*computation_count=*/1);
  state->device_assignment(0, 0) = 0;
  state->run_options.mutable_run_options()->set_stream(stream);
  state->run_options.mutable_run_options()->set_device_assignment(
      &state->device_assignment);

  ABSL_ASSIGN_OR_RETURN(
      CollectiveParams collective_params,
      CollectiveParams::Create(state->run_options,
                               /*async_streams=*/{}, LocalDeviceId(0)));
  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(collective_params, thunk.config().replica_groups,
                      thunk.config().group_mode, thunk.communication_id()));

  absl::btree_map<RankId, std::unique_ptr<Communicator>> communicators;
  communicators.emplace(RankId(0), std::make_unique<FakeGpuCommunicator>());
  state->clique = std::make_shared<LockableGpuClique>(
      clique_key, std::nullopt, std::move(communicators),
      /*peer_access_enabled=*/true, std::make_shared<CancellationToken>());

  AcquiredCliquesMap cliques_map;
  cliques_map.emplace(clique_key, std::make_shared<LockableGpuClique::Lock>(
                                      state->clique->Acquire()));
  state->collective_cliques = CollectiveCliques(std::move(cliques_map));
  state->collective_params.emplace(std::move(collective_params));
  return absl::OkStatus();
}

static absl::Status FillDeviceBuffer(se::Stream& stream,
                                     se::DeviceAddressBase buffer,
                                     int64_t length, float value) {
  std::vector<float> data(length, value);
  ABSL_RETURN_IF_ERROR(
      stream.Memcpy(&buffer, data.data(), sizeof(float) * length));
  return stream.BlockHostUntilDone();
}

static absl::StatusOr<std::vector<float>> ReadDeviceBuffer(
    se::Stream& stream, se::DeviceAddressBase buffer, int64_t length) {
  std::vector<float> data(length);
  ABSL_RETURN_IF_ERROR(
      stream.Memcpy(data.data(), buffer, sizeof(float) * length));
  ABSL_RETURN_IF_ERROR(stream.BlockHostUntilDone());
  return data;
}

// Records AllToAllThunk into a primary command buffer (create phase) and
// verifies that a non-null command node is returned.
TEST(AllToAllThunkTest, RecordCommandBufferCreate) {
  se::StreamExecutor* executor = GpuExecutor();
  if (!IsAtLeastCuda12900(executor)) {
    GTEST_SKIP() << "Child command nodes require CUDA 12.9+";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(float) * length;

  se::DeviceAddress<float> src = executor->AllocateArray<float>(length, 0);
  se::DeviceAddress<float> dst = executor->AllocateArray<float>(length, 0);

  BufferAllocation alloc_src(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation alloc_dst(/*index=*/1, byte_length, /*color=*/0);

  MemzeroAllToAllThunk thunk = MakeThunk(alloc_src, alloc_dst, length);
  CollectiveTestState collective_state;
  ASSERT_OK(InitCollectiveTestState(stream.get(), thunk, &collective_state));

  se::StreamExecutorAddressAllocator allocator(executor);
  BufferAllocations allocations({src, dst}, 0, &allocator);

  ASSERT_OK(FillDeviceBuffer(*stream, dst, length, 1.0f));
  TestThunkParams thunk_params(executor, &allocations, stream.get());
  thunk_params.WithRunOptions(&collective_state.run_options)
      .WithCommandBufferTraceStream(stream.get())
      .WithCollectiveParams(&*collective_state.collective_params)
      .WithCollectiveCliques(&collective_state.collective_cliques);
  Thunk::ExecuteParams execute_params = thunk_params.ExecuteParams();

  CommandStateManager state;
  Command::RecordParams record_params = {state};

  ASSERT_OK_AND_ASSIGN(
      auto command_buffer,
      executor->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary));
  ASSERT_OK_AND_ASSIGN(const se::CommandBuffer::Command* cmd,
                       thunk.Record(execute_params, record_params,
                                    Command::RecordCreate{/*dependencies=*/{}},
                                    command_buffer.get()));
  EXPECT_NE(cmd, nullptr);

  ASSERT_OK(command_buffer->Finalize());
  ASSERT_OK(command_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());

  ASSERT_OK_AND_ASSIGN(std::vector<float> output,
                       ReadDeviceBuffer(*stream, dst, length));
  EXPECT_THAT(output, ::testing::Each(0.0f));
}

// Records AllToAllThunk twice into the same command buffer: first as a create,
// then as an update with different buffer allocations. Verifies that the same
// command node pointer is returned on update.
TEST(AllToAllThunkTest, RecordCommandBufferUpdate) {
  se::StreamExecutor* executor = GpuExecutor();
  if (!IsAtLeastCuda12900(executor)) {
    GTEST_SKIP() << "Child command nodes require CUDA 12.9+";
  }

  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  int64_t length = 4;
  int64_t byte_length = sizeof(float) * length;

  se::DeviceAddress<float> src1 = executor->AllocateArray<float>(length, 0);
  se::DeviceAddress<float> dst1 = executor->AllocateArray<float>(length, 0);

  se::DeviceAddress<float> src2 = executor->AllocateArray<float>(length, 0);
  se::DeviceAddress<float> dst2 = executor->AllocateArray<float>(length, 0);

  BufferAllocation alloc_src(/*index=*/0, byte_length, /*color=*/0);
  BufferAllocation alloc_dst(/*index=*/1, byte_length, /*color=*/0);

  MemzeroAllToAllThunk thunk = MakeThunk(alloc_src, alloc_dst, length);
  CollectiveTestState collective_state;
  ASSERT_OK(InitCollectiveTestState(stream.get(), thunk, &collective_state));

  se::StreamExecutorAddressAllocator allocator(executor);

  ASSERT_OK(FillDeviceBuffer(*stream, dst1, length, 1.0f));
  BufferAllocations allocations1({src1, dst1}, 0, &allocator);
  TestThunkParams thunk_params(executor, &allocations1, stream.get());
  thunk_params.WithRunOptions(&collective_state.run_options)
      .WithCommandBufferTraceStream(stream.get())
      .WithCollectiveParams(&*collective_state.collective_params)
      .WithCollectiveCliques(&collective_state.collective_cliques);
  Thunk::ExecuteParams params1 = thunk_params.ExecuteParams();

  CommandStateManager state;
  Command::RecordParams record_params = {state};

  ASSERT_OK_AND_ASSIGN(
      auto command_buffer,
      executor->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary));
  ASSERT_OK_AND_ASSIGN(const se::CommandBuffer::Command* cmd,
                       thunk.Record(params1, record_params,
                                    Command::RecordCreate{/*dependencies=*/{}},
                                    command_buffer.get()));
  ASSERT_NE(cmd, nullptr);

  ASSERT_OK(command_buffer->Finalize());
  ASSERT_OK(command_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());
  ASSERT_OK_AND_ASSIGN(std::vector<float> output1,
                       ReadDeviceBuffer(*stream, dst1, length));
  EXPECT_THAT(output1, ::testing::Each(0.0f));

  ASSERT_OK(FillDeviceBuffer(*stream, dst2, length, 2.0f));
  BufferAllocations allocations2({src2, dst2}, 0, &allocator);
  Thunk::ExecuteParams params2 =
      thunk_params.WithBufferAllocations(&allocations2).ExecuteParams();

  std::vector<BufferAllocation::Index> updated_allocs = {0, 1};
  Command::RecordParams record_params2 = {state, std::move(updated_allocs)};

  ASSERT_OK(command_buffer->Update());
  ASSERT_OK_AND_ASSIGN(
      const se::CommandBuffer::Command* updated_cmd,
      thunk.Record(params2, record_params2, Command::RecordUpdate{cmd},
                   command_buffer.get()));
  EXPECT_EQ(updated_cmd, cmd);

  ASSERT_OK(command_buffer->Finalize());
  ASSERT_OK(command_buffer->Submit(stream.get()));
  ASSERT_OK(stream->BlockHostUntilDone());
  ASSERT_OK_AND_ASSIGN(std::vector<float> output2,
                       ReadDeviceBuffer(*stream, dst2, length));
  EXPECT_THAT(output2, ::testing::Each(0.0f));
}

TEST(AllToAllThunkTest, RunAllToAllSetsIsRmaFromBufferMemorySpace) {
  se::StreamExecutor* executor = GpuExecutor();
  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  constexpr int64_t kElementCount = 4;
  se::DeviceAddressHandle src_buffer(
      executor, executor->AllocateArray<float>(kElementCount));
  se::DeviceAddressHandle dst_buffer(
      executor, executor->AllocateArray<float>(kElementCount));
  ASSERT_FALSE(src_buffer.address().is_null());
  ASSERT_FALSE(dst_buffer.address().is_null());

  auto make_pair = [&](int64_t src_space, int64_t dst_space) {
    return DeviceBufferPair{
        /*element_type=*/F32,
        /*element_count=*/kElementCount,
        /*source_buffer=*/src_buffer.address(),
        /*destination_buffer=*/dst_buffer.address(),
        /*source_memory_space=*/src_space,
        /*destination_memory_space=*/dst_space,
    };
  };

  FakeGpuCommunicator comm;

  // Default memory space buffers must pass `is_rma = false`.
  std::vector<DeviceBufferPair> default_space_buffers = {
      make_pair(Layout::kDefaultMemorySpace, Layout::kDefaultMemorySpace)};
  EXPECT_OK(RunAllToAll(/*has_split_dimension=*/true, default_space_buffers,
                        *stream, comm));
  EXPECT_EQ(comm.last_is_rma(), false);

  // Mixed memory spaces must pass `is_rma = false`.
  std::vector<DeviceBufferPair> mixed_buffers = {
      make_pair(Layout::kCollectiveMemorySpace, Layout::kCollectiveMemorySpace),
      make_pair(Layout::kCollectiveMemorySpace, Layout::kDefaultMemorySpace),
  };
  EXPECT_OK(
      RunAllToAll(/*has_split_dimension=*/false, mixed_buffers, *stream, comm));
  EXPECT_EQ(comm.last_is_rma(), false);

  // Only when all buffers have both source and destination in S(7) should
  // `is_rma` be `true`.
  std::vector<DeviceBufferPair> collective_space_buffers = {make_pair(
      Layout::kCollectiveMemorySpace, Layout::kCollectiveMemorySpace)};
  EXPECT_OK(RunAllToAll(/*has_split_dimension=*/true, collective_space_buffers,
                        *stream, comm));
  EXPECT_EQ(comm.last_is_rma(), true);
  EXPECT_OK(RunAllToAll(/*has_split_dimension=*/false, collective_space_buffers,
                        *stream, comm));
  EXPECT_EQ(comm.last_is_rma(), true);
}

// With launch ordering the largest collective that is not a send or a receive
// launches alone after the group of the others, and it alone has the event.
struct LaunchOrderingTestContext {
  LaunchOrderingTestContext() { device_assignment(0, 0) = 0; }
  LaunchOrderingTestContext(const LaunchOrderingTestContext&) = delete;
  LaunchOrderingTestContext& operator=(const LaunchOrderingTestContext&) =
      delete;

  static absl::StatusOr<std::unique_ptr<LaunchOrderingTestContext>> Create(
      int num_communicators = 2) {
    using ::testing::_;
    auto ctx = std::make_unique<LaunchOrderingTestContext>();
    ctx->executor = GpuExecutor();
    ABSL_ASSIGN_OR_RETURN(ctx->stream, ctx->executor->CreateStream());
    ctx->run_options.mutable_run_options()->set_stream(ctx->stream.get());
    ctx->run_options.mutable_run_options()->set_local_device_count(1);
    ctx->run_options.mutable_run_options()->set_device_assignment(
        &ctx->device_assignment);
    ABSL_ASSIGN_OR_RETURN(
        ctx->collective_params,
        CollectiveParams::Create(ctx->run_options, /*async_streams=*/{},
                                 LocalDeviceId(0)));
    ON_CALL(ctx->collectives, GroupLaunch(_, _))
        .WillByDefault(
            [ctx_ptr = ctx.get()](absl::Span<const GpuCommunicator* const>,
                                  absl::FunctionRef<absl::Status()> calls) {
              return ctx_ptr->InGroup(calls);
            });
    ctx->collective_params->collectives = &ctx->collectives;

    ReplicaGroup replica_group;
    replica_group.add_replica_ids(0);
    ctx->p2p_config.config.operand_element_type = {F32};
    ctx->p2p_config.config.replica_groups = {replica_group};
    ctx->p2p_config.config.group_mode = COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;
    ctx->p2p_config.id_to_source_target[0] = {.source = 0, .target = 0};

    AcquiredCliquesMap cliques_map;
    for (int id = 0; id < num_communicators; ++id) {
      auto communicator =
          std::make_unique<::testing::NiceMock<MockGpuCommunicator>>();
      ON_CALL(*communicator, NumRanks())
          .WillByDefault(::testing::Return(size_t{2}));
      ON_CALL(*communicator, GroupExecute(_))
          .WillByDefault(
              [ctx_ptr = ctx.get()](
                  absl::AnyInvocable<absl::Status() &&> calls) -> Future<> {
                return ctx_ptr->InGroup([&] { return std::move(calls)(); });
              });
      ON_CALL(*communicator, Send(_, _, _, _, _))
          .WillByDefault([ctx_ptr = ctx.get()]() -> Future<> {
            ctx_ptr->launches.push_back("send");
            return absl::OkStatus();
          });
      ON_CALL(*communicator, Recv(_, _, _, _, _))
          .WillByDefault([ctx_ptr = ctx.get()]() -> Future<> {
            ctx_ptr->launches.push_back("recv");
            return absl::OkStatus();
          });
      ON_CALL(*communicator, LaunchAllGather(_, _, _, _, _, _))
          .WillByDefault([ctx_ptr = ctx.get()](
                             se::DeviceAddressBase, se::DeviceAddressBase,
                             PrimitiveType, size_t count,
                             const Communicator::Executor& on, bool) {
            bool event = absl::down_cast<const GpuCollectives::Executor&>(on)
                             .launch_event() != nullptr;
            ctx_ptr->launches.push_back(
                absl::StrCat("all-gather ", count, event ? " with event" : ""));
            return absl::OkStatus();
          });
      ON_CALL(*communicator, LaunchAllToAll(_, _, _, _, _, _))
          .WillByDefault([ctx_ptr = ctx.get()](
                             absl::InlinedVector<se::DeviceAddressBase, 4>,
                             absl::InlinedVector<se::DeviceAddressBase, 4>,
                             PrimitiveType, size_t,
                             const Communicator::Executor& on, bool) {
            ctx_ptr->all_to_all_with_event.push_back(
                absl::down_cast<const GpuCollectives::Executor&>(on)
                    .launch_event() != nullptr);
            return absl::OkStatus();
          });
      ABSL_ASSIGN_OR_RETURN(
          GpuCliqueKey clique_key,
          GetGpuCliqueKey(
              *ctx->collective_params, ctx->p2p_config.config.replica_groups,
              ctx->p2p_config.config.group_mode, CommunicationId(id)));
      absl::btree_map<RankId, std::unique_ptr<Communicator>> communicators;
      communicators.emplace(RankId(0), std::move(communicator));
      ctx->cliques.push_back(std::make_shared<LockableGpuClique>(
          clique_key, std::nullopt, std::move(communicators),
          /*peer_access_enabled=*/true, std::make_shared<CancellationToken>()));
      cliques_map.emplace(clique_key, std::make_shared<LockableGpuClique::Lock>(
                                          ctx->cliques.back()->Acquire()));
    }
    ctx->collective_cliques =
        std::make_unique<CollectiveCliques>(std::move(cliques_map));
    ctx->memory = ctx->executor->AllocateArray<float>(16, 0);
    ctx->allocator =
        std::make_unique<se::StreamExecutorAddressAllocator>(ctx->executor);
    ctx->allocations = std::make_unique<BufferAllocations>(
        std::vector<se::DeviceAddressBase>{ctx->memory}, 0,
        ctx->allocator.get());
    ctx->ordering = std::make_unique<LaunchOrdering>(
        ctx->executor->GetOrConstructResource<LaunchEventPool>(ctx->executor));
    return ctx;
  }

  absl::Status InGroup(absl::FunctionRef<absl::Status()> calls) {
    if (depth++ == 0) {
      launches.push_back("group");
    }
    absl::Status status = calls();
    if (--depth == 0) {
      launches.push_back("end");
    }
    return status;
  }

  Thunk::ExecuteParams MakeParams() {
    Thunk::ExecuteParams params = Thunk::ExecuteParams::Create(
        run_options, *allocations, stream.get(),
        /*command_buffer_trace_stream=*/stream.get(), &*collective_params,
        collective_cliques.get(), /*collective_memory=*/nullptr);
    params.launch_ordering = ordering.get();
    return params;
  }

  CollectiveThunk::Buffer MakeBuffer(int64_t elements,
                                     int64_t src_offset_elements = 0,
                                     int64_t dst_offset_elements = 0) {
    ShapedSlice src_slice{BufferAllocation::Slice(
                              &allocation, src_offset_elements * sizeof(float),
                              elements * sizeof(float)),
                          ShapeUtil::MakeShape(F32, {elements})};
    ShapedSlice dst_slice{BufferAllocation::Slice(
                              &allocation, dst_offset_elements * sizeof(float),
                              elements * sizeof(float)),
                          ShapeUtil::MakeShape(F32, {elements})};
    return CollectiveThunk::Buffer{.element_count = elements,
                                   .source_buffer = src_slice,
                                   .destination_buffer = dst_slice,
                                   .source_memory_space = 0,
                                   .destination_memory_space = 0};
  }

  se::StreamExecutor* executor = nullptr;
  std::unique_ptr<se::Stream> stream;
  DeviceAssignment device_assignment{/*replica_count=*/1,
                                     /*computation_count=*/1};
  ServiceExecutableRunOptions run_options;
  std::optional<CollectiveParams> collective_params;
  ::testing::NiceMock<MockGpuCollectives> collectives;
  P2PConfig p2p_config;
  std::vector<std::shared_ptr<LockableGpuClique>> cliques;
  std::unique_ptr<CollectiveCliques> collective_cliques;
  BufferAllocation allocation{/*index=*/0, 16 * sizeof(float), /*color=*/0};
  se::DeviceAddress<float> memory;
  std::unique_ptr<se::StreamExecutorAddressAllocator> allocator;
  std::unique_ptr<BufferAllocations> allocations;
  std::unique_ptr<LaunchOrdering> ordering;
  int depth = 0;
  std::vector<std::string> launches;
  std::vector<bool> all_to_all_with_event;
};

TEST(CollectiveGroupThunkTest, LaunchOrderingLaunchesLargestCollectiveAlone) {
  using ::testing::ElementsAre;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LaunchOrderingTestContext> ctx,
                       LaunchOrderingTestContext::Create());

  // The send and the receive hold the largest buffers of the group.
  ThunkSequence thunks;
  thunks.Emplace<AllGatherThunk>(
      Thunk::ThunkInfo(), ctx->p2p_config.config,
      std::vector<CollectiveThunk::Buffer>{ctx->MakeBuffer(8)});
  thunks.Emplace<SendThunk>(Thunk::ThunkInfo(), ctx->p2p_config,
                            ctx->MakeBuffer(16), "send");
  thunks.Emplace<RecvThunk>(Thunk::ThunkInfo(), ctx->p2p_config,
                            ctx->MakeBuffer(16), "recv");
  thunks.Emplace<AllGatherThunk>(
      Thunk::ThunkInfo(), ctx->p2p_config.config,
      std::vector<CollectiveThunk::Buffer>{ctx->MakeBuffer(4)});
  CollectiveGroupThunk group(Thunk::ThunkInfo(), Thunk::kGroup,
                             std::move(thunks));

  Thunk::ExecuteParams params = ctx->MakeParams();
  ASSERT_OK(group.ExecuteOnStream(params));
  EXPECT_THAT(ctx->launches,
              ElementsAre("group", "send", "recv", "all-gather 4", "end",
                          "group", "all-gather 8 with event", "end"));
}

TEST(CollectiveGroupThunkTest,
     LaunchOrderingSplitsMultiBufferAloneCollectiveIntoTwoGroups) {
  using ::testing::ElementsAre;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<LaunchOrderingTestContext> ctx,
                       LaunchOrderingTestContext::Create());

  CollectiveConfig multi_buffer_config = ctx->p2p_config.config;
  multi_buffer_config.operand_element_type = {F32, F32};

  ThunkSequence thunks;
  thunks.Emplace<SendThunk>(Thunk::ThunkInfo(), ctx->p2p_config,
                            ctx->MakeBuffer(16), "send");
  thunks.Emplace<RecvThunk>(Thunk::ThunkInfo(), ctx->p2p_config,
                            ctx->MakeBuffer(16), "recv");
  thunks.Emplace<AllGatherThunk>(Thunk::ThunkInfo(), multi_buffer_config,
                                 std::vector<CollectiveThunk::Buffer>{
                                     ctx->MakeBuffer(4), ctx->MakeBuffer(8)});
  CollectiveGroupThunk group(Thunk::ThunkInfo(), Thunk::kGroup,
                             std::move(thunks));

  Thunk::ExecuteParams params = ctx->MakeParams();
  ASSERT_OK(group.ExecuteOnStream(params));
  EXPECT_THAT(
      ctx->launches,
      ElementsAre("group", "send", "recv", "end", "group", "all-gather 4",
                  "end", "group", "all-gather 8 with event", "end"));
}

TEST(AllToAllThunkTest, NonContiguousAllToAllSkipsLaunchEvent) {
  using ::testing::ElementsAre;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<LaunchOrderingTestContext> ctx,
      LaunchOrderingTestContext::Create(/*num_communicators=*/1));

  AllToAllConfig config;
  config.config = ctx->p2p_config.config;
  config.config.operand_element_type = {F32, F32};
  config.has_split_dimension = false;

  CollectiveThunk::Buffer buf0 = ctx->MakeBuffer(4, 0, 0);
  CollectiveThunk::Buffer buf1_non_contiguous = ctx->MakeBuffer(4, 8, 8);
  CollectiveThunk::Buffer buf1_dst_non_contiguous = ctx->MakeBuffer(4, 4, 8);
  CollectiveThunk::Buffer buf1_contiguous = ctx->MakeBuffer(4, 4, 4);

  Thunk::ExecuteParams params = ctx->MakeParams();
  for (const CollectiveThunk::Buffer& second_buffer :
       {buf1_non_contiguous, buf1_dst_non_contiguous, buf1_contiguous}) {
    AllToAllThunk thunk(Thunk::ThunkInfo(), config, {buf0, second_buffer},
                        /*p2p_memcpy_enabled=*/false, /*devices_per_host=*/1);
    ASSERT_OK(thunk.ExecuteOnStream(params));
  }

  EXPECT_THAT(ctx->all_to_all_with_event, ElementsAre(false, false, true));
}

}  // namespace
}  // namespace xla::gpu
