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

#include "xla/stream_executor/cuda/cuda_command_buffer_device_updater.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/command_buffer_device_updater.h"
#include "xla/stream_executor/cuda/cuda_command_buffer_device_updater_test_kernels.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_handle.h"
#include "xla/stream_executor/gpu/gpu_test_kernels.h"
#include "xla/stream_executor/gpu/tma_metadata.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace stream_executor::cuda {
namespace {

using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::HasSubstr;
using ParamMeta = CommandBufferDeviceUpdater::KernelParamMetadata;

class DeviceUpdateTest : public ::testing::Test {
 protected:
  static constexpr int64_t kLen = 4;

  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(Platform * platform,
                         PlatformManager::PlatformWithId(kCudaPlatformId));
    ASSERT_OK_AND_ASSIGN(executor_, platform->ExecutorForDevice(0));
    if (!gpu::CudaCommandBufferDeviceUpdater::IsSupported(
            CommandBuffer::Mode::kPrimary, executor_->GetDeviceDescription())) {
      GTEST_SKIP()
          << "Device-side CUDA graph updates require CUDA >= 12.4 and Hopper+.";
    }
    ASSERT_OK_AND_ASSIGN(stream_, executor_->CreateStream());
    ASSERT_OK_AND_ASSIGN(KernelLoaderSpec add_spec,
                         gpu::GetAddI32TestKernelSpec(platform->id()));
    ASSERT_OK_AND_ASSIGN(add_kernel_, executor_->LoadKernel(add_spec));
  }

  DeviceAddress<int32_t> AllocInt32(int32_t fill = 0) {
    DeviceAddress<int32_t> buf = executor_->AllocateArray<int32_t>(kLen);
    allocs_.emplace_back(executor_, buf);
    if (fill == 0) {
      EXPECT_OK(stream_->MemZero(&buf, kLen * sizeof(int32_t)));
    } else {
      EXPECT_OK(stream_->Memset32(&buf, static_cast<uint32_t>(fill),
                                  kLen * sizeof(int32_t)));
    }
    return buf;
  }

  DeviceAddressBase AllocArena(int64_t bytes) {
    DeviceAddressBase buf = executor_->Allocate(bytes);
    allocs_.emplace_back(executor_, buf);
    EXPECT_OK(stream_->MemZero(&buf, bytes));
    return buf;
  }

  void WriteInt32(DeviceAddressBase dst, absl::Span<const int32_t> vals) {
    EXPECT_OK(
        stream_->Memcpy(&dst, vals.data(), vals.size() * sizeof(int32_t)));
  }

  std::vector<int32_t> ReadInt32(DeviceAddressBase src, int64_t len = kLen) {
    std::vector<int32_t> out(len, 0);
    EXPECT_OK(stream_->Memcpy(out.data(), src, len * sizeof(int32_t)));
    EXPECT_OK(stream_->BlockHostUntilDone());
    return out;
  }

  absl::StatusOr<std::unique_ptr<CommandBuffer>> CreateEnabledCommandBuffer() {
    return executor_->CreateCommandBuffer(CommandBuffer::Mode::kPrimary);
  }

  absl::StatusOr<const CommandBuffer::Command*> RecordAddLaunch(
      CommandBuffer* cb, DeviceAddress<int32_t> a, DeviceAddress<int32_t> b,
      DeviceAddress<int32_t> c,
      absl::Span<const CommandBuffer::Command* const> deps,
      absl::Span<const ParamMeta> metadata) {
    return CommandBufferDeviceUpdater::Get(cb)->CreateLaunch(
        ThreadDim(kLen, 1, 1), BlockDim(1, 1, 1), std::nullopt, *add_kernel_,
        *PackKernelArgs(0, a, b, c), deps, StreamPriority::Default, metadata);
  }

  absl::Status UpdateAndSubmit(CommandBuffer* cb,
                               absl::Span<const DeviceAddressBase> bases) {
    ABSL_RETURN_IF_ERROR(
        CommandBufferDeviceUpdater::Get(cb)->UpdateBaseAddresses(stream_.get(),
                                                                 bases));
    return cb->Submit(stream_.get());
  }

  static std::array<ParamMeta, 3> AddPtrMeta(uint32_t a_id, uint32_t b_id,
                                             uint32_t c_id) {
    return {
        ParamMeta{0, 0, a_id, 0},
        ParamMeta{1, 0, b_id, 0},
        ParamMeta{2, 0, c_id, 0},
    };
  }

  StreamExecutor* executor_ = nullptr;
  std::unique_ptr<Stream> stream_;
  std::unique_ptr<Kernel> add_kernel_;
  std::vector<DeviceAddressHandle> allocs_;
};

TEST_F(DeviceUpdateTest, PointerShiftUpdatesDependencyChain) {
  // Two independent roots (r0 = a + b, r1 = c + d) feeding out = r0 + r1.
  auto a0 = AllocInt32(1), b0 = AllocInt32(2);
  auto c0 = AllocInt32(3), d0 = AllocInt32(4);
  auto r0_0 = AllocInt32(), r1_0 = AllocInt32(), out0 = AllocInt32();
  auto a1 = AllocInt32(10), b1 = AllocInt32(20);
  auto c1 = AllocInt32(30), d1 = AllocInt32(40);
  auto r0_1 = AllocInt32(), r1_1 = AllocInt32(), out1 = AllocInt32();

  ASSERT_OK_AND_ASSIGN(auto cb, CreateEnabledCommandBuffer());
  ASSERT_OK_AND_ASSIGN(
      const CommandBuffer::Command* root0,
      RecordAddLaunch(cb.get(), a0, b0, r0_0, {}, AddPtrMeta(0, 1, 4)));
  ASSERT_OK_AND_ASSIGN(
      const CommandBuffer::Command* root1,
      RecordAddLaunch(cb.get(), c0, d0, r1_0, {}, AddPtrMeta(2, 3, 5)));
  ASSERT_OK(RecordAddLaunch(cb.get(), r0_0, r1_0, out0, {root0, root1},
                            AddPtrMeta(4, 5, 6))
                .status());
  ASSERT_OK(cb->Finalize());
  ASSERT_OK(cb->Submit(stream_.get()));
  ASSERT_OK(UpdateAndSubmit(cb.get(), {a1, b1, c1, d1, r0_1, r1_1, out1}));

  EXPECT_THAT(ReadInt32(out1), Each(100));
  EXPECT_THAT(ReadInt32(out0), Each(10));
}

TEST_F(DeviceUpdateTest, AsyncPipelinedShiftsExecuteInOrder) {
  auto a0 = AllocInt32(1), b0 = AllocInt32(2), c0 = AllocInt32();
  auto a1 = AllocInt32(10), b1 = AllocInt32(20), c1 = AllocInt32();
  auto a2 = AllocInt32(100), b2 = AllocInt32(200), c2 = AllocInt32();
  ASSERT_OK_AND_ASSIGN(auto cb, CreateEnabledCommandBuffer());
  ASSERT_OK(
      RecordAddLaunch(cb.get(), a0, b0, c0, {}, AddPtrMeta(0, 1, 2)).status());
  ASSERT_OK(cb->Finalize());

  // Back-to-back async shifts without host synchronization.
  ASSERT_OK(UpdateAndSubmit(cb.get(), {a1, b1, c1}));
  ASSERT_OK(UpdateAndSubmit(cb.get(), {a2, b2, c2}));

  EXPECT_THAT(ReadInt32(c1), Each(30));
  EXPECT_THAT(ReadInt32(c2), Each(300));
}

TEST_F(DeviceUpdateTest, MixedDeviceAndHostNodesUpdateIndependently) {
  auto a0 = AllocInt32(1), b0 = AllocInt32(2), c0 = AllocInt32();
  auto a1 = AllocInt32(10), b1 = AllocInt32(20), c1 = AllocInt32();
  auto h0 = AllocInt32(5), h_out0 = AllocInt32();
  auto h1 = AllocInt32(50), h_out1 = AllocInt32();
  ASSERT_OK_AND_ASSIGN(auto cb, CreateEnabledCommandBuffer());
  ASSERT_OK(
      RecordAddLaunch(cb.get(), a0, b0, c0, {}, AddPtrMeta(0, 1, 2)).status());
  ASSERT_OK_AND_ASSIGN(
      const CommandBuffer::Command* host_cmd,
      cb->CreateLaunch(ThreadDim(kLen, 1, 1), BlockDim(1, 1, 1), std::nullopt,
                       *add_kernel_, *PackKernelArgs(0, h0, h0, h_out0), {}));
  ASSERT_OK(cb->Finalize());

  ASSERT_OK(cb->Update());
  ASSERT_OK(cb->UpdateLaunch(host_cmd, ThreadDim(kLen, 1, 1), BlockDim(1, 1, 1),
                             std::nullopt, *add_kernel_,
                             *PackKernelArgs(0, h1, h1, h_out1)));
  ASSERT_OK(cb->Finalize());
  ASSERT_OK(UpdateAndSubmit(cb.get(), {a1, b1, c1}));

  EXPECT_THAT(ReadInt32(c1), Each(30));
  EXPECT_THAT(ReadInt32(h_out1), Each(100));
}

TEST_F(DeviceUpdateTest, EnabledOnlyForPrimaryCommandBuffer) {
  ASSERT_OK_AND_ASSIGN(auto primary_cb, executor_->CreateCommandBuffer(
                                            CommandBuffer::Mode::kPrimary));
  ASSERT_OK_AND_ASSIGN(auto nested_cb, executor_->CreateCommandBuffer(
                                           CommandBuffer::Mode::kNested));

  EXPECT_NE(CommandBufferDeviceUpdater::Get(primary_cb.get()), nullptr);
  EXPECT_EQ(CommandBufferDeviceUpdater::Get(nested_cb.get()), nullptr);
}

TEST_F(DeviceUpdateTest, InvalidParamIndexFailsAtomically) {
  auto a = AllocInt32(1), b = AllocInt32(2), c = AllocInt32();
  ASSERT_OK_AND_ASSIGN(auto cb, CreateEnabledCommandBuffer());
  EXPECT_THAT(RecordAddLaunch(cb.get(), a, b, c, {},
                              {ParamMeta{0, 0, 0, 0}, ParamMeta{99, 0, 1, 0}}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid kernel parameter index")));
  ASSERT_OK(cb->Finalize());
  ASSERT_OK(UpdateAndSubmit(cb.get(), {}));

  EXPECT_THAT(ReadInt32(c), Each(0));
}

TEST_F(DeviceUpdateTest, UpdateBaseAddressesRejectsTooFewBases) {
  auto a = AllocInt32(), b = AllocInt32(), c = AllocInt32();
  ASSERT_OK_AND_ASSIGN(auto cb, CreateEnabledCommandBuffer());
  ASSERT_OK(RecordAddLaunch(cb.get(), a, b, c, {},
                            {ParamMeta{0, 0, /*allocation_id=*/2, 0}})
                .status());
  ASSERT_OK(cb->Finalize());

  EXPECT_THAT(CommandBufferDeviceUpdater::Get(cb.get())->UpdateBaseAddresses(
                  stream_.get(), {a, b}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires at least 3")));
}

TEST_F(DeviceUpdateTest, OutOfBoundsParamByteOffsetFails) {
  auto a = AllocInt32(), b = AllocInt32(), c = AllocInt32();
  ASSERT_OK_AND_ASSIGN(auto cb, CreateEnabledCommandBuffer());
  EXPECT_THAT(RecordAddLaunch(cb.get(), a, b, c, {},
                              {ParamMeta{0, /*param_byte_offset=*/4, 0, 0}}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds param size")));
}

TEST_F(DeviceUpdateTest, UpdateBaseAddressesRejectsBeforeFinalize) {
  auto a = AllocInt32(), b = AllocInt32(), c = AllocInt32();
  ASSERT_OK_AND_ASSIGN(auto cb, CreateEnabledCommandBuffer());
  ASSERT_OK(
      RecordAddLaunch(cb.get(), a, b, c, {}, AddPtrMeta(0, 1, 2)).status());

  EXPECT_THAT(
      CommandBufferDeviceUpdater::Get(cb.get())->UpdateBaseAddresses(
          stream_.get(), {a, b, c}),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("finalized")));
}

TEST_F(DeviceUpdateTest, TmaPackedHostArgBundle) {
  // Pack a scalar, dst pointer, and two TMA descriptors into one arg.
  constexpr int64_t kTmaLen = 16;
  constexpr int64_t kVecBytes = kTmaLen * sizeof(int32_t);
  constexpr int64_t kOffA = 64, kOffB = 192, kOffDst = 320;
  ASSERT_OK_AND_ASSIGN(KernelLoaderSpec bundle_spec,
                       GetTmaAddPackedBundleKernelLoaderSpec());
  ASSERT_OK_AND_ASSIGN(auto bundle_kernel, executor_->LoadKernel(bundle_spec));

  DeviceAddressBase arena0 = AllocArena(512);
  DeviceAddressBase arena1 = AllocArena(512);
  std::vector<int32_t> a0(kTmaLen, 2), b0(kTmaLen, 5), a1(kTmaLen), b1(kTmaLen),
      exp1(kTmaLen);
  for (int i = 0; i < kTmaLen; ++i) {
    a1[i] = 10 + i;
    b1[i] = 20 + 2 * i;
    exp1[i] = 3 * (a1[i] + b1[i]);
  }
  WriteInt32(arena0.GetByteSlice(kOffA, kVecBytes), a0);
  WriteInt32(arena0.GetByteSlice(kOffB, kVecBytes), b0);
  WriteInt32(arena1.GetByteSlice(kOffA, kVecBytes), a1);
  WriteInt32(arena1.GetByteSlice(kOffB, kVecBytes), b1);

  ASSERT_OK_AND_ASSIGN(
      gpu::TmaDescriptor tma_desc,
      gpu::TmaDescriptor::Create(/*global_dims=*/{uint64_t{kTmaLen}},
                                 /*global_strides=*/{}, /*box_dims=*/{kTmaLen},
                                 /*element_strides=*/{1},
                                 /*element_byte_width=*/sizeof(int32_t)));
  PackedTmaHostArg init_arg;
  init_arg.scale = 3;
  init_arg.dst_ptr =
      static_cast<int32_t*>(arena0.GetByteSlice(kOffDst, kVecBytes).opaque());
  ASSERT_OK_AND_ASSIGN(
      init_arg.tma_a,
      executor_->CreateTensorMap(
          tma_desc, arena0.GetByteSlice(kOffA, kVecBytes).opaque()));
  ASSERT_OK_AND_ASSIGN(
      init_arg.tma_b,
      executor_->CreateTensorMap(
          tma_desc, arena0.GetByteSlice(kOffB, kVecBytes).opaque()));

  ASSERT_OK_AND_ASSIGN(auto cb, CreateEnabledCommandBuffer());
  std::array<ParamMeta, 3> meta = {
      ParamMeta{0, offsetof(PackedTmaHostArg, dst_ptr), 0, kOffDst},
      ParamMeta{0, offsetof(PackedTmaHostArg, tma_a), 0, kOffA},
      ParamMeta{0, offsetof(PackedTmaHostArg, tma_b), 0, kOffB},
  };
  ASSERT_OK(CommandBufferDeviceUpdater::Get(cb.get())
                ->CreateLaunch(ThreadDim(32, 1, 1), BlockDim(1, 1, 1),
                               std::nullopt, *bundle_kernel,
                               *PackKernelArgs(0, init_arg), {},
                               StreamPriority::Default, meta)
                .status());
  ASSERT_OK(cb->Finalize());
  ASSERT_OK(cb->Submit(stream_.get()));
  ASSERT_OK(UpdateAndSubmit(cb.get(), {arena1}));

  EXPECT_EQ(ReadInt32(arena1.GetByteSlice(kOffDst, kVecBytes), kTmaLen), exp1);
  EXPECT_THAT(ReadInt32(arena0.GetByteSlice(kOffDst, kVecBytes), kTmaLen),
              Each(21));
}

}  // namespace
}  // namespace stream_executor::cuda
