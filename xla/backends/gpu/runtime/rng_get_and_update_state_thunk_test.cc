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

#include "xla/backends/gpu/runtime/rng_get_and_update_state_thunk.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/cleanup/cleanup.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/notification.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk_id.h"
#include "xla/backends/gpu/runtime/thunk_test_utils.h"
#include "xla/runtime/buffer_use.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/platform_util.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/mock_stream.h"
#include "xla/stream_executor/mock_stream_executor.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::NiceMock;
using ::testing::Return;

constexpr absl::uint128 SignExtend(int64_t delta) {
  return absl::MakeUint128(delta < 0 ? ~uint64_t{0} : uint64_t{0},
                           static_cast<uint64_t>(delta));
}

absl::StatusOr<se::StreamExecutor*> GpuExecutor() {
  ABSL_ASSIGN_OR_RETURN(std::string name,
                        PlatformUtil::CanonicalPlatformName("gpu"));
  ABSL_ASSIGN_OR_RETURN(
      se::Platform * platform,
      se::PlatformManager::PlatformWithName(absl::AsciiStrToUpper(name)));
  return platform->ExecutorForDevice(0);
}

absl::Status ExecuteThunk(RngGetAndUpdateStateThunk& thunk,
                          se::StreamExecutor* executor,
                          const BufferAllocations* allocations,
                          se::Stream* stream) {
  TestThunkParams thunk_params(executor, allocations, stream);
  return thunk.ExecuteOnStream(thunk_params.ExecuteParams());
}

absl::StatusOr<absl::uint128> RunAndReadState(RngGetAndUpdateStateThunk& thunk,
                                              se::StreamExecutor* executor,
                                              se::Stream* stream,
                                              se::DeviceAddressBase alloc_mem,
                                              se::DeviceAddressBase slice_mem) {
  // Poison the slice first so every byte must be overwritten by the thunk.
  ABSL_RETURN_IF_ERROR(
      stream->Memset32(&slice_mem, 0xa5a5a5a5U, kRngStateSizeBytes));
  se::StreamExecutorAddressAllocator allocator(executor);
  BufferAllocations allocations({alloc_mem}, executor->device_ordinal(),
                                &allocator);
  ABSL_RETURN_IF_ERROR(ExecuteThunk(thunk, executor, &allocations, stream));

  std::array<uint64_t, 2> words = {};
  ABSL_RETURN_IF_ERROR(stream->Memcpy(words.data(), slice_mem, sizeof(words)));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
  return absl::MakeUint128(words[1], words[0]);
}

TEST(RngGetAndUpdateStateThunkTest, DeltasCarryAnd128BitWraparound) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  // Place the 16 byte slice at a non zero offset guarded by canary bytes.
  constexpr int64_t kAllocBytes = 48;
  constexpr int64_t kSliceOffset = 16;
  constexpr uint32_t kCanary = 0x5a5a5a5aU;
  se::DeviceAddressBase alloc_mem = executor->Allocate(kAllocBytes, 0);
  ASSERT_FALSE(alloc_mem.is_null());
  absl::Cleanup free_mem = [&]() { executor->Deallocate(&alloc_mem); };
  ASSERT_OK(stream->Memset32(&alloc_mem, kCanary, kAllocBytes));

  BufferAllocation alloc(/*index=*/0, kAllocBytes, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, kSliceOffset, kRngStateSizeBytes);
  se::DeviceAddressBase slice_mem =
      alloc_mem.GetByteSlice(kSliceOffset, kRngStateSizeBytes);

  auto run_delta = [&](const std::shared_ptr<RngState>& state,
                       int64_t delta) -> absl::StatusOr<absl::uint128> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<RngGetAndUpdateStateThunk> thunk,
                          RngGetAndUpdateStateThunk::Create(
                              Thunk::ThunkInfo{}, slice, delta, state));
    return RunAndReadState(*thunk, executor, stream.get(), alloc_mem,
                           slice_mem);
  };

  // Positive, zero, negative, extreme int64, 64 to 128 bit carry, and interior
  // zero 32 bit word with non zero upper words.
  auto state = std::make_shared<RngState>(/*num_devices=*/1);
  absl::uint128 expected = kRngStateInitialValue;
  for (int64_t delta :
       {int64_t{131072}, int64_t{0}, int64_t{-65536},
        std::numeric_limits<int64_t>::max(),
        std::numeric_limits<int64_t>::min(), int64_t{0x7000000000000000LL},
        int64_t{0x7000000000000000LL}, int64_t{0x7000000000000000LL}}) {
    EXPECT_THAT(run_delta(state, delta), IsOkAndHolds(expected));
    expected += SignExtend(delta);
  }
  EXPECT_EQ(absl::Uint128High64(expected), 1ULL);
  const int64_t clear_low32 =
      -static_cast<int64_t>(absl::Uint128Low64(expected) & 0xffffffffULL);
  EXPECT_THAT(run_delta(state, clear_low32), IsOkAndHolds(expected));
  expected += SignExtend(clear_low32);
  EXPECT_THAT(run_delta(state, 0), IsOkAndHolds(expected));

  // All zero state, downward wrap to four distinct non zero 32 bit words, and
  // upward wrap across 2^128 back to zero.
  auto wrap_state = std::make_shared<RngState>(/*num_devices=*/1);
  constexpr int64_t kDistinctLow = -0x2233445566778899LL;
  EXPECT_THAT(run_delta(wrap_state, -static_cast<int64_t>(0x7012395LL)),
              IsOkAndHolds(kRngStateInitialValue));
  EXPECT_THAT(run_delta(wrap_state, -1), IsOkAndHolds(absl::uint128{0}));
  EXPECT_THAT(run_delta(wrap_state, kDistinctLow),
              IsOkAndHolds(absl::Uint128Max()));
  EXPECT_THAT(
      run_delta(wrap_state, -kDistinctLow),
      IsOkAndHolds(absl::MakeUint128(~uint64_t{0}, 0xddccbbaa99887766ULL)));
  EXPECT_THAT(run_delta(wrap_state, 1), IsOkAndHolds(absl::Uint128Max()));
  EXPECT_THAT(run_delta(wrap_state, 0), IsOkAndHolds(absl::uint128{0}));

  std::array<uint32_t, kAllocBytes / sizeof(uint32_t)> full = {};
  ASSERT_OK(stream->Memcpy(full.data(), alloc_mem, kAllocBytes));
  ASSERT_OK(stream->BlockHostUntilDone());
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(full[i], kCanary);
    EXPECT_EQ(full[8 + i], kCanary);
  }
}

TEST(RngGetAndUpdateStateThunkTest, SharedAndIsolatedRngState) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Stream> stream,
                       executor->CreateStream());

  se::DeviceAddressBase mem = executor->Allocate(kRngStateSizeBytes, 0);
  ASSERT_FALSE(mem.is_null());
  absl::Cleanup free_mem = [&]() { executor->Deallocate(&mem); };

  BufferAllocation alloc(/*index=*/0, kRngStateSizeBytes, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kRngStateSizeBytes);

  auto shared_state = std::make_shared<RngState>(/*num_devices=*/1);
  auto other_state = std::make_shared<RngState>(/*num_devices=*/1);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<RngGetAndUpdateStateThunk> thunk_a,
      RngGetAndUpdateStateThunk::Create(Thunk::ThunkInfo{}, slice, /*delta=*/16,
                                        shared_state));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<RngGetAndUpdateStateThunk> thunk_b,
      RngGetAndUpdateStateThunk::Create(Thunk::ThunkInfo{}, slice, /*delta=*/64,
                                        shared_state));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<RngGetAndUpdateStateThunk> thunk_other,
      RngGetAndUpdateStateThunk::Create(Thunk::ThunkInfo{}, slice,
                                        /*delta=*/256, other_state));

  EXPECT_THAT(RunAndReadState(*thunk_a, executor, stream.get(), mem, mem),
              IsOkAndHolds(kRngStateInitialValue));
  EXPECT_THAT(RunAndReadState(*thunk_b, executor, stream.get(), mem, mem),
              IsOkAndHolds(kRngStateInitialValue + 16ULL));
  EXPECT_THAT(RunAndReadState(*thunk_a, executor, stream.get(), mem, mem),
              IsOkAndHolds(kRngStateInitialValue + 80ULL));
  EXPECT_THAT(RunAndReadState(*thunk_other, executor, stream.get(), mem, mem),
              IsOkAndHolds(kRngStateInitialValue));
  EXPECT_THAT(RunAndReadState(*thunk_b, executor, stream.get(), mem, mem),
              IsOkAndHolds(kRngStateInitialValue + 96ULL));
}

TEST(RngGetAndUpdateStateThunkTest, PerDeviceOrdinalIsolation) {
  alignas(16) std::array<uint64_t, 2> host_words = {};
  se::DeviceAddressBase base(host_words.data(), sizeof(host_words));
  BufferAllocation alloc(/*index=*/0, kRngStateSizeBytes, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kRngStateSizeBytes);

  auto bind_stream = [](NiceMock<se::MockStreamExecutor>& exec,
                        NiceMock<se::MockStream>& stream, int ordinal) {
    ON_CALL(exec, device_ordinal()).WillByDefault(Return(ordinal));
    ON_CALL(stream, parent()).WillByDefault(Return(&exec));
    ON_CALL(stream, Memset32(_, _, _))
        .WillByDefault([](se::DeviceAddressBase* loc, uint32_t v, uint64_t sz) {
          for (uint64_t off = 0; off < sz; off += sizeof(v)) {
            std::memcpy(static_cast<uint8_t*>(loc->opaque()) + off, &v,
                        sizeof(v));
          }
          return absl::OkStatus();
        });
    ON_CALL(stream, MemZero(_, _))
        .WillByDefault([](se::DeviceAddressBase* loc, uint64_t sz) {
          std::memset(loc->opaque(), 0, sz);
          return absl::OkStatus();
        });
  };

  for (int num_devices : {0, 1}) {
    SCOPED_TRACE(num_devices);
    auto state = std::make_shared<RngState>(num_devices);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<RngGetAndUpdateStateThunk> thunk,
        RngGetAndUpdateStateThunk::Create(Thunk::ThunkInfo{}, slice,
                                          /*delta=*/100, state));

    NiceMock<se::MockStreamExecutor> exec0;
    NiceMock<se::MockStream> stream0;
    NiceMock<se::MockStreamExecutor> exec1;
    NiceMock<se::MockStream> stream1;
    bind_stream(exec0, stream0, /*ordinal=*/0);
    bind_stream(exec1, stream1, /*ordinal=*/1);

    // State is keyed by physical executor ordinal, not BufferAllocations'
    // logical device ordinal.
    BufferAllocations allocs0({base}, /*device_ordinal=*/0, nullptr);
    BufferAllocations allocs_virtual({base}, /*device_ordinal=*/3, nullptr);
    BufferAllocations allocs1({base}, /*device_ordinal=*/1, nullptr);

    ASSERT_OK(ExecuteThunk(*thunk, &exec0, &allocs0, &stream0));
    EXPECT_EQ(absl::MakeUint128(host_words[1], host_words[0]),
              kRngStateInitialValue);

    ASSERT_OK(ExecuteThunk(*thunk, &exec0, &allocs_virtual, &stream0));
    EXPECT_EQ(absl::MakeUint128(host_words[1], host_words[0]),
              kRngStateInitialValue + 100ULL);

    ASSERT_OK(ExecuteThunk(*thunk, &exec1, &allocs1, &stream1));
    EXPECT_EQ(absl::MakeUint128(host_words[1], host_words[0]),
              kRngStateInitialValue);
  }
}

TEST(RngGetAndUpdateStateThunkTest, ConcurrentStreamsAdvanceWithoutStalling) {
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor, GpuExecutor());
  se::StreamExecutorAddressAllocator allocator(executor);

  BufferAllocation alloc(/*index=*/0, kRngStateSizeBytes, /*color=*/0);
  BufferAllocation::Slice slice(&alloc, 0, kRngStateSizeBytes);
  constexpr int64_t kDelta = 4096;
  auto state = std::make_shared<RngState>(/*num_devices=*/1);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<RngGetAndUpdateStateThunk> thunk,
                       RngGetAndUpdateStateThunk::Create(Thunk::ThunkInfo{},
                                                         slice, kDelta, state));

  // Verify stream_b executes and completes while stream_a is held behind a
  // host callback, and both observe disjoint counter steps.
  constexpr int kNumStreams = 4;
  std::vector<std::unique_ptr<se::Stream>> streams(kNumStreams);
  for (int i = 0; i < kNumStreams; ++i) {
    ASSERT_OK_AND_ASSIGN(streams[i], executor->CreateStream());
  }
  constexpr int kCallsPerThread = 32;
  constexpr int kTotalSlots = 2 + kNumStreams * kCallsPerThread;
  se::DeviceAddressBase pool_mem =
      executor->Allocate(kTotalSlots * kRngStateSizeBytes, 0);
  ASSERT_FALSE(pool_mem.is_null());
  absl::Cleanup free_pool = [&]() { executor->Deallocate(&pool_mem); };
  auto slot_mem = [&](int slot) {
    return pool_mem.GetByteSlice(slot * kRngStateSizeBytes, kRngStateSizeBytes);
  };

  absl::Notification entered;
  absl::Notification release;
  absl::Cleanup release_guard = [&]() {
    if (!release.HasBeenNotified()) {
      release.Notify();
    }
    streams[0]->BlockHostUntilDone().IgnoreError();
  };
  ASSERT_OK(streams[0]->DoHostCallback([&]() {
    entered.Notify();
    release.WaitForNotification();
  }));

  BufferAllocations allocs_a({slot_mem(0)}, executor->device_ordinal(),
                             &allocator);
  ASSERT_OK(ExecuteThunk(*thunk, executor, &allocs_a, streams[0].get()));
  entered.WaitForNotification();

  BufferAllocations allocs_b({slot_mem(1)}, executor->device_ordinal(),
                             &allocator);
  ASSERT_OK(ExecuteThunk(*thunk, executor, &allocs_b, streams[1].get()));
  ASSERT_OK(streams[1]->BlockHostUntilDone());
  release.Notify();
  ASSERT_OK(streams[0]->BlockHostUntilDone());

  // Concurrent host threads invoking ExecuteOnStream on distinct streams.
  std::vector<absl::Status> statuses(kNumStreams, absl::OkStatus());
  absl::BlockingCounter ready(kNumStreams);
  absl::Notification go;
  {
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "rng_thunk_workers",
                                 kNumStreams);
    for (int t = 0; t < kNumStreams; ++t) {
      pool.Schedule([&, t]() {
        ready.DecrementCount();
        go.WaitForNotification();
        for (int i = 0; i < kCallsPerThread; ++i) {
          BufferAllocations slot_allocs({slot_mem(2 + t * kCallsPerThread + i)},
                                        executor->device_ordinal(), &allocator);
          absl::Status s =
              ExecuteThunk(*thunk, executor, &slot_allocs, streams[t].get());
          if (!s.ok()) {
            statuses[t] = s;
            return;
          }
        }
      });
    }
    ready.Wait();
    go.Notify();
  }
  for (int t = 0; t < kNumStreams; ++t) {
    ASSERT_OK(statuses[t]);
    ASSERT_OK(streams[t]->BlockHostUntilDone());
  }

  std::vector<std::array<uint64_t, 2>> words(kTotalSlots);
  ASSERT_OK(streams[0]->Memcpy(words.data(), pool_mem,
                               kTotalSlots * kRngStateSizeBytes));
  ASSERT_OK(streams[0]->BlockHostUntilDone());
  EXPECT_EQ(absl::MakeUint128(words[0][1], words[0][0]), kRngStateInitialValue);
  EXPECT_EQ(absl::MakeUint128(words[1][1], words[1][0]),
            kRngStateInitialValue + static_cast<uint64_t>(kDelta));

  std::vector<absl::uint128> observed;
  observed.reserve(kTotalSlots);
  for (const auto& w : words) {
    observed.push_back(absl::MakeUint128(w[1], w[0]));
  }
  absl::c_sort(observed);
  for (int k = 0; k < kTotalSlots; ++k) {
    EXPECT_EQ(observed[k],
              kRngStateInitialValue +
                  static_cast<uint64_t>(k) * static_cast<uint64_t>(kDelta));
  }
}

TEST(RngGetAndUpdateStateThunkTest, BufferUsesKindAndProtoRoundTrip) {
  std::vector<BufferAllocation> allocations = {
      BufferAllocation(/*index=*/0, /*size=*/32, /*color=*/0)};
  BufferAllocation::Slice slice(&allocations[0], 16, kRngStateSizeBytes);
  auto state = std::make_shared<RngState>(/*num_devices=*/1);

  Thunk::ThunkInfo info;
  info.thunk_id = ThunkId(42);
  info.profile_annotation = "rng_get_and_update_state.1";
  info.concurrent_region_id = 7;

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<RngGetAndUpdateStateThunk> thunk,
      RngGetAndUpdateStateThunk::Create(info, slice, /*delta=*/-32, state));
  EXPECT_EQ(thunk->kind(), Thunk::kRngGetAndUpdateState);
  EXPECT_EQ(dynamic_cast<Command*>(static_cast<Thunk*>(thunk.get())), nullptr);
  EXPECT_THAT(
      thunk->buffer_uses(),
      ElementsAre(BufferUse::Write(slice, ShapeUtil::MakeShape(U64, {2}))));

  ASSERT_OK_AND_ASSIGN(ThunkProto proto, thunk->ToProto());
  ASSERT_TRUE(proto.has_rng_get_and_update_state_thunk());
  ASSERT_OK_AND_ASSIGN(Thunk::ThunkInfo reloaded_info,
                       Thunk::ThunkInfo::FromProto(proto.thunk_info()));
  auto reloaded_state = std::make_shared<RngState>(/*num_devices=*/1);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<RngGetAndUpdateStateThunk> reloaded,
      RngGetAndUpdateStateThunk::FromProto(
          std::move(reloaded_info), proto.rng_get_and_update_state_thunk(),
          allocations, reloaded_state));
  EXPECT_EQ(reloaded->thunk_info().thunk_id, ThunkId(42));
  EXPECT_EQ(reloaded->profile_annotation(), "rng_get_and_update_state.1");
  EXPECT_EQ(reloaded->concurrent_region_id(), 7);
  EXPECT_EQ(reloaded->dest(), slice);
  EXPECT_EQ(reloaded->delta(), -32);
  EXPECT_EQ(reloaded->rng_state(), reloaded_state);
}

TEST(RngGetAndUpdateStateThunkTest, ValidationErrorsDoNotAdvanceState) {
  BufferAllocation alloc(/*index=*/0, 32, /*color=*/0);
  BufferAllocation::Slice valid_slice(&alloc, 0, kRngStateSizeBytes);
  auto state = std::make_shared<RngState>(/*num_devices=*/1);

  EXPECT_THAT(
      RngGetAndUpdateStateThunk::Create(Thunk::ThunkInfo{}, valid_slice, 1,
                                        /*rng_state=*/nullptr),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("non null RngState")));
  EXPECT_THAT(
      RngGetAndUpdateStateThunk::Create(
          Thunk::ThunkInfo{}, BufferAllocation::Slice(&alloc, 0, 8), 1, state),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("must be 16 bytes")));
  EXPECT_THAT(
      RngGetAndUpdateStateThunk::Create(
          Thunk::ThunkInfo{},
          BufferAllocation::Slice(&alloc, 20, kRngStateSizeBytes), 1, state),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("out of bounds")));
  EXPECT_THAT(
      RngGetAndUpdateStateThunk::FromProto(
          Thunk::ThunkInfo{}, RngGetAndUpdateStateThunkProto{}, {alloc}, state),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("missing dest_buffer")));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<RngGetAndUpdateStateThunk> thunk,
      RngGetAndUpdateStateThunk::Create(Thunk::ThunkInfo{}, valid_slice,
                                        /*delta=*/77, state));
  alignas(16) std::array<uint8_t, 32> storage = {};
  NiceMock<se::MockStreamExecutor> mock_exec;
  NiceMock<se::MockStream> mock_stream;
  ON_CALL(mock_exec, device_ordinal()).WillByDefault(Return(0));
  ON_CALL(mock_stream, parent()).WillByDefault(Return(&mock_exec));

  auto run_with = [&](const BufferAllocations& allocs,
                      se::Stream* s) -> absl::Status {
    return ExecuteThunk(*thunk, &mock_exec, &allocs, s);
  };
  EXPECT_THAT(
      run_with(BufferAllocations({}, 0, nullptr), &mock_stream),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("out of range")));
  EXPECT_THAT(run_with(BufferAllocations({se::DeviceAddressBase()}, 0, nullptr),
                       &mock_stream),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("address is null")));
  EXPECT_THAT(
      run_with(BufferAllocations({se::DeviceAddressBase(storage.data(), 8)}, 0,
                                 nullptr),
               &mock_stream),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("too small")));
  EXPECT_THAT(
      run_with(BufferAllocations(
                   {se::DeviceAddressBase(storage.data() + 2, 24)}, 0, nullptr),
               &mock_stream),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("4 byte aligned")));

  NiceMock<se::MockStreamExecutor> neg_exec;
  NiceMock<se::MockStream> neg_stream;
  ON_CALL(neg_exec, device_ordinal()).WillByDefault(Return(-1));
  ON_CALL(neg_stream, parent()).WillByDefault(Return(&neg_exec));
  EXPECT_THAT(
      run_with(BufferAllocations({se::DeviceAddressBase(storage.data(), 32)}, 0,
                                 nullptr),
               &neg_stream),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Negative device ordinal")));

  EXPECT_THAT(state->GetAndUpdateState(/*device_ordinal=*/0, /*delta=*/0),
              IsOkAndHolds(kRngStateInitialValue));
}

}  // namespace
}  // namespace xla::gpu
