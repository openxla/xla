/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/stream_executor/cuda/cuda_stream.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/cuda/cuda_event.h"
#include "xla/stream_executor/cuda/cuda_executor.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/cuda/cuda_status.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/gpu/gpu_test_kernels.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/typed_kernel_factory.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/statusor.h"

namespace stream_executor {
namespace gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;

class CudaStreamTest : public ::testing::Test {
 public:
  CudaExecutor* executor_;

 private:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(Platform * platform,
                         stream_executor::PlatformManager::PlatformWithId(
                             stream_executor::cuda::kCudaPlatformId));
    ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                         platform->ExecutorForDevice(0));
    executor_ = reinterpret_cast<CudaExecutor*>(executor);
  }
};

TEST_F(CudaStreamTest, Memset32) {
  constexpr int kBufferNumElements = 42;
  DeviceAddress<uint32_t> buffer =
      executor_->AllocateArray<uint32_t>(kBufferNumElements, 0);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  // Should fail due to the invalid size parameter.
  EXPECT_THAT(stream->Memset32(&buffer, 0xDEADBEEF,
                               kBufferNumElements * sizeof(uint32_t) + 1),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Should fail due to the non-4-byte-aligned pointer.
  DeviceAddressBase unaligned_pointer =
      buffer.GetByteSlice(/*offset_bytes=*/1, /*size_bytes=*/0);
  EXPECT_THAT(stream->Memset32(&unaligned_pointer, 0xDEADBEEF,
                               kBufferNumElements * sizeof(uint32_t) + 1),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Correct call. Should succeed.
  EXPECT_THAT(stream->Memset32(&buffer, 0xDEADBEEF,
                               kBufferNumElements * sizeof(uint32_t)),
              IsOk());

  std::array<uint32_t, kBufferNumElements> host_buffer;
  EXPECT_THAT(stream->MemcpyD2H(buffer, absl::MakeSpan(host_buffer)), IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_THAT(host_buffer, Each(0xDEADBEEF));
}

TEST_F(CudaStreamTest, MemZero) {
  constexpr int kBufferNumElements = 42;
  DeviceAddress<uint32_t> buffer =
      executor_->AllocateArray<uint32_t>(kBufferNumElements, 0);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  EXPECT_THAT(stream->Memset32(&buffer, 0xDEADBEEF,
                               kBufferNumElements * sizeof(uint32_t)),
              IsOk());

  // We overwrite half the buffer with zeros.
  EXPECT_THAT(
      stream->MemZero(&buffer, kBufferNumElements / 2 * sizeof(uint32_t)),
      IsOk());

  std::array<uint32_t, kBufferNumElements> host_buffer;
  EXPECT_THAT(stream->MemcpyD2H(buffer, absl::MakeSpan(host_buffer)), IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  // We expect the first half of the buffer to be zeros.
  EXPECT_THAT(
      absl::MakeConstSpan(host_buffer).subspan(0, kBufferNumElements / 2),
      Each(0x0));

  // And it shouldn't have touched the second half.
  EXPECT_THAT(absl::MakeConstSpan(host_buffer).subspan(kBufferNumElements / 2),
              Each(0xDEADBEEF));
}

TEST_F(CudaStreamTest, MemcpyHostToDeviceAndBack) {
  constexpr int kBufferNumElements = 42;
  DeviceAddress<uint32_t> buffer =
      executor_->AllocateArray<uint32_t>(kBufferNumElements, 0);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  std::array<uint32_t, kBufferNumElements> src_buffer;
  std::generate(src_buffer.begin(), src_buffer.end(),
                [i = 0]() mutable { return i++; });

  EXPECT_THAT(stream->MemcpyH2D(absl::MakeConstSpan(src_buffer), &buffer),
              IsOk());

  std::array<uint32_t, kBufferNumElements> host_buffer;
  EXPECT_THAT(stream->MemcpyD2H(buffer, absl::MakeSpan(host_buffer)), IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_THAT(host_buffer, ElementsAreArray(src_buffer));
}

TEST_F(CudaStreamTest, MemcpyDeviceToDevice) {
  constexpr int kBufferNumElements = 42;
  DeviceAddress<uint32_t> buffer1 =
      executor_->AllocateArray<uint32_t>(kBufferNumElements, 0);
  DeviceAddress<uint32_t> buffer2 =
      executor_->AllocateArray<uint32_t>(kBufferNumElements, 0);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  EXPECT_THAT(stream->Memset32(&buffer1, 0xDEADBEEF,
                               kBufferNumElements * sizeof(uint32_t)),
              IsOk());

  EXPECT_THAT(stream->MemcpyD2D(&buffer2, buffer1,
                                kBufferNumElements * sizeof(uint32_t)),
              IsOk());

  std::array<uint32_t, kBufferNumElements> host_buffer;
  EXPECT_THAT(stream->MemcpyD2H(buffer2, absl::MakeSpan(host_buffer)), IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_THAT(host_buffer, Each(0xDEADBEEF));
}

TEST_F(CudaStreamTest, DoHostCallback) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  int callback_call_counter = 0;
  EXPECT_THAT(stream->DoHostCallback(
                  [&callback_call_counter]() { callback_call_counter++; }),
              IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_EQ(callback_call_counter, 1);
}

TEST_F(CudaStreamTest, LaunchKernel) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor_));

  constexpr int64_t kLength = 4;
  constexpr int64_t kByteLength = sizeof(int32_t) * kLength;

  // Prepare arguments: a=1, b=2, c=0
  DeviceAddress<int32_t> a = executor_->AllocateArray<int32_t>(kLength, 0);
  DeviceAddress<int32_t> b = executor_->AllocateArray<int32_t>(kLength, 0);
  DeviceAddress<int32_t> c = executor_->AllocateArray<int32_t>(kLength, 0);

  EXPECT_THAT(stream->Memset32(&a, 1, kByteLength), IsOk());
  EXPECT_THAT(stream->Memset32(&b, 2, kByteLength), IsOk());
  EXPECT_THAT(stream->MemZero(&c, kByteLength), IsOk());
  EXPECT_THAT(add.Launch(ThreadDim(), BlockDim(kLength), stream.get(), a, b, c),
              IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());

  std::array<int32_t, kLength> host_buffer;
  EXPECT_THAT(stream->MemcpyD2H(c, absl::MakeSpan(host_buffer)), IsOk());
  EXPECT_THAT(host_buffer, Each(3));
}

TEST_F(CudaStreamTest, LaunchKernelRecordsLaunchCompletionEvent) {
  if (executor_->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 3, 0}) {
    GTEST_SKIP()
        << "Launch completion events require CUDA driver 12.3 or newer";
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(auto add, LoadAddI32TestKernel(executor_));
  ASSERT_OK_AND_ASSIGN(CudaEvent event,
                       CudaEvent::Create(executor_, /*allow_timing=*/false));
  DeviceAddress<int32_t> buffer = executor_->AllocateArray<int32_t>(1, 0);

  // Hold the stream so the launch is queued but its blocks are not dispatched.
  absl::Notification release;
  EXPECT_THAT(stream->DoHostCallback([&] { release.WaitForNotification(); }),
              IsOk());
  EXPECT_THAT(
      add.LaunchWithCompletionEvent(ThreadDim(), BlockDim(), stream.get(),
                                    &event, buffer, buffer, buffer),
      IsOk());
  EXPECT_EQ(event.PollForStatus(), Event::Status::kPending);

  release.Notify();
  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_EQ(event.PollForStatus(), Event::Status::kComplete);
}

TEST_F(CudaStreamTest, SetName) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  constexpr absl::string_view kStreamName = "Test stream";
  stream->SetName(std::string(kStreamName));
  EXPECT_EQ(stream->GetName(), kStreamName);
}

TEST_F(CudaStreamTest, WaitForEvent) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  ASSERT_OK_AND_ASSIGN(CudaEvent event,
                       CudaEvent::Create(executor_, /*allow_timing=*/false));

  EXPECT_THAT(stream->WaitFor(&event), IsOk());

  bool callback_called = false;
  EXPECT_THAT(
      stream->DoHostCallback([&callback_called]() { callback_called = true; }),
      IsOk());

  EXPECT_THAT(stream->RecordEvent(&event), IsOk());
  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_TRUE(callback_called);
}

TEST_F(CudaStreamTest, WaitForOtherStream) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream1,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream2,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  ASSERT_OK_AND_ASSIGN(CudaEvent event,
                       CudaEvent::Create(executor_, /*allow_timing=*/false));

  enum class ExecutionStage {
    kBeforeWaitForEvent,
    kAfterWaitForEvent,
    kAfterWaitForStream
  };

  // This mutex is needed to make thread sanitizer happy since it can't
  // instrument the barrier in CUDA binary libraries.
  absl::Mutex mutex;
  std::vector<ExecutionStage> execution_order;

  // - stream1 waits for the event to be recorded and
  // - stream2 waits for stream1 to be done.
  // - Afterwards stream2 invokes the host callback.
  EXPECT_THAT(stream1->DoHostCallback([&]() {
    absl::MutexLock lock(mutex);
    execution_order.push_back(ExecutionStage::kBeforeWaitForEvent);
  }),
              IsOk());
  EXPECT_THAT(stream1->WaitFor(&event), IsOk());
  EXPECT_THAT(stream1->DoHostCallback([&]() {
    absl::MutexLock lock(mutex);
    execution_order.push_back(ExecutionStage::kAfterWaitForEvent);
  }),
              IsOk());
  EXPECT_THAT(stream2->WaitFor(stream1.get()), IsOk());
  EXPECT_THAT(stream2->DoHostCallback([&]() {
    absl::MutexLock lock(mutex);
    execution_order.push_back(ExecutionStage::kAfterWaitForStream);
  }),
              IsOk());

  EXPECT_THAT(stream1->RecordEvent(&event), IsOk());
  EXPECT_THAT(stream2->BlockHostUntilDone(), IsOk());
  absl::MutexLock lock(mutex);
  EXPECT_THAT(execution_order,
              ElementsAre(ExecutionStage::kBeforeWaitForEvent,
                          ExecutionStage::kAfterWaitForEvent,
                          ExecutionStage::kAfterWaitForStream));
}

TEST_F(CudaStreamTest, DoHostCallbackWithStatusSuccess) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  bool callback_called = false;
  bool error_callback_called = false;

  EXPECT_THAT(stream->DoHostCallbackWithStatus(
                  [&callback_called]() {
                    callback_called = true;
                    return absl::OkStatus();
                  },
                  [&error_callback_called](absl::Status s) {
                    error_callback_called = true;
                  }),
              IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_TRUE(callback_called);
  EXPECT_FALSE(error_callback_called);
}

TEST_F(CudaStreamTest, DoHostCallbackWithStatusError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  bool error_callback_called = false;
  absl::Status callback_status;

  EXPECT_THAT(stream->DoHostCallbackWithStatus(
                  []() { return absl::InternalError("Test error"); },
                  [&error_callback_called, &callback_status](absl::Status s) {
                    error_callback_called = true;
                    callback_status = s;
                  }),
              IsOk());
  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_TRUE(error_callback_called);
  EXPECT_THAT(callback_status,
              StatusIs(absl::StatusCode::kInternal, "Test error"));
}

TEST_F(CudaStreamTest, CaptureStreamIsolation) {
  if (executor_->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 3, 0}) {
    GTEST_SKIP()
        << "Stream capture to graph requires CUDA driver 12.3 or newer";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  absl::Notification capture_started;
  absl::Notification main_thread_done;
  std::atomic<bool> capture_finished = false;

  std::unique_ptr<tsl::Thread> capture_thread(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions(), "capture_thread", [&]() -> void {
        CUgraph graph = nullptr;
        ASSERT_OK(cuda::ToStatus(cuGraphCreate(&graph, 0)));
        ASSERT_OK_AND_ASSIGN(
            auto handle,
            stream->BeginCapture(graph, /*dependencies=*/nullptr,
                                 /*dependency_data=*/nullptr,
                                 /*num_dependencies=*/0,
                                 CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));

        CudaStream* capture_stream = handle.capturing_stream();
        // BlockHostUntilDone is not allowed on capture streams.
        EXPECT_THAT(capture_stream->BlockHostUntilDone(),
                    StatusIs(absl::StatusCode::kFailedPrecondition));
        EXPECT_THAT(capture_stream->DoHostCallbackWithStatus(
                        []() { return absl::OkStatus(); }),
                    StatusIs(absl::StatusCode::kFailedPrecondition));
        capture_started.Notify();
        main_thread_done.WaitForNotification();
        capture_finished = true;

        ASSERT_OK(handle.EndCapture());
        ASSERT_THAT(cuda::ToStatus(cuGraphDestroy(graph)), IsOk());
      }));

  capture_started.WaitForNotification();

  // 3. Default stream is not capturing, and not blocked by the background
  // capture.
  EXPECT_TRUE(stream->BlockHostUntilDone().ok());
  EXPECT_FALSE(capture_finished);

  main_thread_done.Notify();
}

TEST_F(CudaStreamTest, NestedCaptureFails) {
  if (executor_->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 3, 0}) {
    GTEST_SKIP()
        << "Stream capture to graph requires CUDA driver 12.3 or newer";
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<CudaStream> stream,
                       CudaStream::Create(executor_,
                                          /*priority=*/std::nullopt));

  CUgraph graph;
  std::unique_ptr<ActivateContext> activation = executor_->Activate();
  ASSERT_EQ(cuGraphCreate(&graph, 0), CUDA_SUCCESS);
  absl::Cleanup cleanup_graph = [graph] { cuGraphDestroy(graph); };

  ASSERT_OK_AND_ASSIGN(auto handle1,
                       stream->BeginCapture(graph, /*dependencies=*/nullptr,
                                            /*dependency_data=*/nullptr,
                                            /*num_dependencies=*/0,
                                            CU_STREAM_CAPTURE_MODE_GLOBAL));

  CUgraph graph2;
  ASSERT_EQ(cuGraphCreate(&graph2, 0), CUDA_SUCCESS);
  absl::Cleanup cleanup_graph2 = [graph2] { cuGraphDestroy(graph2); };
  auto handle2_or = stream->BeginCapture(graph2, /*dependencies=*/nullptr,
                                         /*dependency_data=*/nullptr,
                                         /*num_dependencies=*/0,
                                         CU_STREAM_CAPTURE_MODE_GLOBAL);
  // Second capture on the same stream fails-fast
  EXPECT_THAT(handle2_or, StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(handle1.EndCapture(), IsOk());
}

constexpr absl::string_view kNoopKernelPtx = R"(
.version 7.0
.target sm_50
.address_size 64

.visible .entry Noop()
{
  ret;
}
)";

constexpr absl::string_view kDelayedWriteU32KernelPtx = R"(
.version 7.0
.target sm_50
.address_size 64

.visible .entry DelayedWriteU32(
    .param .u64 DelayedWriteU32_param_0,
    .param .u32 DelayedWriteU32_param_1,
    .param .u64 DelayedWriteU32_param_2
)
{
  .reg .pred %p<2>;
  .reg .b32  %r<2>;
  .reg .b64  %rd<7>;

  ld.param.u64 %rd1, [DelayedWriteU32_param_0];
  ld.param.u32 %r1, [DelayedWriteU32_param_1];
  ld.param.u64 %rd2, [DelayedWriteU32_param_2];
  cvta.to.global.u64 %rd3, %rd1;

  mov.u64 %rd4, %globaltimer;
L_spin:
  mov.u64 %rd5, %globaltimer;
  sub.u64 %rd6, %rd5, %rd4;
  setp.lt.u64 %p1, %rd6, %rd2;
  @%p1 bra L_spin;

  st.volatile.global.u32 [%rd3], %r1;
  ret;
}
)";

constexpr absl::string_view kCheckU32KernelPtx = R"(
.version 7.0
.target sm_50
.address_size 64

.visible .entry CheckU32(
    .param .u64 CheckU32_param_0,
    .param .u32 CheckU32_param_1,
    .param .u64 CheckU32_param_2
)
{
  .reg .pred %p<2>;
  .reg .b32  %r<4>;
  .reg .b64  %rd<5>;

  ld.param.u64 %rd1, [CheckU32_param_0];
  ld.param.u32 %r1, [CheckU32_param_1];
  ld.param.u64 %rd2, [CheckU32_param_2];
  cvta.to.global.u64 %rd3, %rd1;
  cvta.to.global.u64 %rd4, %rd2;

  ld.volatile.global.u32 %r2, [%rd3];
  setp.eq.u32 %p1, %r2, %r1;
  @%p1 bra L_ok;
  atom.global.add.u32 %r3, [%rd4], 1;
L_ok:
  ret;
}
)";

enum class WaitRaceMode {
  kWaitForEvent,
  kWaitForStream,
};

void SpinDelayNanos(int64_t delay_ns) {
  if (delay_ns <= 0) {
    return;
  }
  const int64_t deadline = absl::GetCurrentTimeNanos() + delay_ns;
  while (absl::GetCurrentTimeNanos() < deadline) {
  }
}

struct WaitRaceResult {
  int submit_errors = 0;
  uint32_t host_mismatches = 0;
};

// Runs lockstep iterations where a worker thread submits a CUDA graph
// (`cuGraphLaunch`) on `stream` concurrently with the main thread calling
// `WaitFor` (`cuStreamWaitEvent`) after queuing a delayed device write on
// `producer_stream`. In each iteration `iter`, the main thread publishes
// `epoch = iter` (releasing the worker to call `Submit`) and waits for
// `b_done >= iter` before synchronizing both streams. `stop_worker` must be
// declared after `worker` so reverse destruction order stores `epoch = -1`
// to wake the worker before `~unique_ptr<tsl::Thread>()` joins it, even on
// early `ABSL_RETURN_IF_ERROR` exits.
absl::StatusOr<WaitRaceResult> RunConcurrentGraphLaunchAndWaitRace(
    CudaExecutor* executor, WaitRaceMode mode) {
  using DelayedWriteKernel =
      TypedKernel<DeviceAddress<uint32_t>, uint32_t, uint64_t>;
  using CheckU32Kernel =
      TypedKernel<DeviceAddress<uint32_t>, uint32_t, DeviceAddress<uint32_t>>;

  ABSL_ASSIGN_OR_RETURN(
      TypedKernel<> noop,
      TypedKernelFactory<>::Create(executor, "Noop", kNoopKernelPtx));
  ABSL_ASSIGN_OR_RETURN(
      DelayedWriteKernel delayed_write,
      (TypedKernelFactory<DeviceAddress<uint32_t>, uint32_t, uint64_t>::Create(
          executor, "DelayedWriteU32", kDelayedWriteU32KernelPtx)));
  ABSL_ASSIGN_OR_RETURN(
      CheckU32Kernel check_u32,
      (TypedKernelFactory<
          DeviceAddress<uint32_t>, uint32_t,
          DeviceAddress<uint32_t>>::Create(executor, "CheckU32",
                                           kCheckU32KernelPtx)));

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<CudaStream> stream,
      CudaStream::Create(executor, /*priority=*/std::nullopt));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<CudaStream> producer_stream,
      CudaStream::Create(executor, /*priority=*/std::nullopt));
  ABSL_ASSIGN_OR_RETURN(CudaEvent done,
                        CudaEvent::Create(executor, /*allow_timing=*/false));

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<CommandBuffer> cmd_buf,
      executor->CreateCommandBuffer(CommandBuffer::Mode::kPrimary));
  ABSL_RETURN_IF_ERROR(
      cmd_buf->CreateLaunch(noop, ThreadDim(1), BlockDim(1), std::nullopt, {})
          .status());
  ABSL_RETURN_IF_ERROR(cmd_buf->Finalize());

  DeviceAddress<uint32_t> flag = executor->AllocateArray<uint32_t>(1, 0);
  DeviceAddress<uint32_t> mismatches = executor->AllocateArray<uint32_t>(1, 0);
  absl::Cleanup free_buffers = [&] {
    executor->Deallocate(&flag);
    executor->Deallocate(&mismatches);
  };
  ABSL_RETURN_IF_ERROR(stream->MemZero(&flag, sizeof(uint32_t)));
  ABSL_RETURN_IF_ERROR(stream->MemZero(&mismatches, sizeof(uint32_t)));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());

  constexpr int kIterations = 4000;
  constexpr uint64_t kGpuDelayNs = 100'000;
  std::atomic<int> epoch{0};
  std::atomic<int> b_done{0};
  std::atomic<int> submit_errors{0};

  {
    std::unique_ptr<tsl::Thread> worker(tsl::Env::Default()->StartThread(
        tsl::ThreadOptions(), "graph_launch_worker", [&]() {
          int next_iter = 1;
          while (true) {
            int cur;
            while ((cur = epoch.load(std::memory_order_acquire)) < next_iter) {
              if (cur < 0) {
                return;
              }
            }
            if (!cmd_buf->Submit(stream.get()).ok()) {
              submit_errors.fetch_add(1, std::memory_order_relaxed);
            }
            b_done.store(next_iter, std::memory_order_release);
            ++next_iter;
          }
        }));
    absl::Cleanup stop_worker = [&] {
      epoch.store(-1, std::memory_order_release);
    };

    for (int iter = 1; iter <= kIterations; ++iter) {
      ABSL_RETURN_IF_ERROR(
          delayed_write.Launch(ThreadDim(1), BlockDim(1), producer_stream.get(),
                               flag, static_cast<uint32_t>(iter), kGpuDelayNs));
      if (mode == WaitRaceMode::kWaitForEvent) {
        ABSL_RETURN_IF_ERROR(producer_stream->RecordEvent(&done));
      }

      epoch.store(iter, std::memory_order_release);

      SpinDelayNanos(static_cast<int64_t>(iter % 16) * 500);
      if (mode == WaitRaceMode::kWaitForEvent) {
        ABSL_RETURN_IF_ERROR(stream->WaitFor(&done));
      } else {
        ABSL_RETURN_IF_ERROR(stream->WaitFor(producer_stream.get()));
      }
      ABSL_RETURN_IF_ERROR(
          check_u32.Launch(ThreadDim(1), BlockDim(1), stream.get(), flag,
                           static_cast<uint32_t>(iter), mismatches));

      while (b_done.load(std::memory_order_acquire) < iter) {
      }
      ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
      ABSL_RETURN_IF_ERROR(producer_stream->BlockHostUntilDone());
    }
  }

  uint32_t host_mismatches = 0;
  ABSL_RETURN_IF_ERROR(
      stream->MemcpyD2H(mismatches, absl::MakeSpan(&host_mismatches, 1)));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
  return WaitRaceResult{
      .submit_errors = submit_errors.load(std::memory_order_relaxed),
      .host_mismatches = host_mismatches,
  };
}

// Acquires `stream->wait_and_launch_mutex()`, verifies `action` remains blocked
// on a background thread for 50 ms while the lock is held, then releases the
// mutex and returns `action`'s completion status.
absl::Status CheckBlocksOnMutex(CudaStream* stream,
                                absl::string_view thread_name,
                                absl::FunctionRef<absl::Status()> action) {
  absl::Notification started;
  absl::Notification finished;
  absl::Status status;
  std::unique_ptr<tsl::Thread> thread;
  {
    absl::MutexLock lock(stream->wait_and_launch_mutex());
    thread.reset(tsl::Env::Default()->StartThread(
        tsl::ThreadOptions(), std::string(thread_name), [&]() {
          started.Notify();
          status = action();
          finished.Notify();
        }));
    started.WaitForNotification();
    if (finished.WaitForNotificationWithTimeout(absl::Milliseconds(50))) {
      return absl::InternalError(absl::StrCat(
          thread_name, " completed while wait_and_launch_mutex() was held"));
    }
  }
  finished.WaitForNotification();
  return status;
}

TEST_F(CudaStreamTest, ConcurrentGraphLaunchAndWaitForEventDoesNotDropWait) {
  if (executor_->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 3, 0}) {
    GTEST_SKIP() << "CUDA command buffers require CUDA driver 12.3 or newer";
  }

  ASSERT_OK_AND_ASSIGN(WaitRaceResult result,
                       RunConcurrentGraphLaunchAndWaitRace(
                           executor_, WaitRaceMode::kWaitForEvent));
  EXPECT_EQ(result.submit_errors, 0);
  EXPECT_EQ(result.host_mismatches, 0)
      << "Detected dropped CUDA stream wait under concurrent cuGraphLaunch";
}

TEST_F(CudaStreamTest, ConcurrentGraphLaunchAndWaitForStreamDoesNotDropWait) {
  if (executor_->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 3, 0}) {
    GTEST_SKIP() << "CUDA command buffers require CUDA driver 12.3 or newer";
  }

  ASSERT_OK_AND_ASSIGN(WaitRaceResult result,
                       RunConcurrentGraphLaunchAndWaitRace(
                           executor_, WaitRaceMode::kWaitForStream));
  EXPECT_EQ(result.submit_errors, 0);
  EXPECT_EQ(result.host_mismatches, 0)
      << "Detected dropped CUDA stream wait under concurrent cuGraphLaunch";
}

TEST_F(CudaStreamTest, WaitAndLaunchMutexSerializesWaitAndGraphLaunch) {
  if (executor_->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 3, 0}) {
    GTEST_SKIP() << "CUDA command buffers require CUDA driver 12.3 or newer";
  }

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CudaStream> stream,
      CudaStream::Create(executor_, /*priority=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CudaStream> other_stream,
      CudaStream::Create(executor_, /*priority=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(CudaEvent event,
                       CudaEvent::Create(executor_, /*allow_timing=*/false));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CommandBuffer> cmd_buffer,
      executor_->CreateCommandBuffer(CommandBuffer::Mode::kPrimary));
  ASSERT_THAT(cmd_buffer->CreateEmptyCmd({}).status(), IsOk());
  ASSERT_THAT(cmd_buffer->Finalize(), IsOk());

  // 1. WaitFor(Event*) serializes on stream->wait_and_launch_mutex().
  EXPECT_THAT(CheckBlocksOnMutex(stream.get(), "wait_event_thread",
                                 [&]() { return stream->WaitFor(&event); }),
              IsOk());

  // 2. WaitFor(Stream*) serializes on this->wait_and_launch_mutex() and does
  // not acquire other_stream->wait_and_launch_mutex().
  EXPECT_THAT(
      CheckBlocksOnMutex(stream.get(), "wait_stream_thread",
                         [&]() { return stream->WaitFor(other_stream.get()); }),
      IsOk());
  {
    absl::MutexLock other_lock(other_stream->wait_and_launch_mutex());
    EXPECT_THAT(stream->WaitFor(other_stream.get()), IsOk());
  }

  // 3. CommandBuffer::Submit(stream) / LaunchGraph serializes on
  // stream->wait_and_launch_mutex().
  EXPECT_THAT(
      CheckBlocksOnMutex(stream.get(), "launch_graph_thread",
                         [&]() { return cmd_buffer->Submit(stream.get()); }),
      IsOk());

  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
}

TEST_F(CudaStreamTest, ConcurrentWaitForAndGraphLaunchStress) {
  if (executor_->GetDeviceDescription().driver_version() <
      SemanticVersion{12, 3, 0}) {
    GTEST_SKIP() << "CUDA command buffers require CUDA driver 12.3 or newer";
  }

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CudaStream> stream,
      CudaStream::Create(executor_, /*priority=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CudaStream> other_stream,
      CudaStream::Create(executor_, /*priority=*/std::nullopt));
  ASSERT_OK_AND_ASSIGN(CudaEvent event,
                       CudaEvent::Create(executor_, /*allow_timing=*/false));
  using AddI32Kernel =
      TypedKernel<DeviceAddress<int32_t>, DeviceAddress<int32_t>,
                  DeviceAddress<int32_t>>;
  ASSERT_OK_AND_ASSIGN(AddI32Kernel add, LoadAddI32TestKernel(executor_));

  constexpr int64_t kLength = 64;
  constexpr int64_t kByteLength = sizeof(int32_t) * kLength;
  DeviceAddress<int32_t> a = executor_->AllocateArray<int32_t>(kLength, 0);
  DeviceAddress<int32_t> b = executor_->AllocateArray<int32_t>(kLength, 0);
  DeviceAddress<int32_t> c1 = executor_->AllocateArray<int32_t>(kLength, 0);
  DeviceAddress<int32_t> c2 = executor_->AllocateArray<int32_t>(kLength, 0);
  absl::Cleanup free_buffers = [&] {
    executor_->Deallocate(&a);
    executor_->Deallocate(&b);
    executor_->Deallocate(&c1);
    executor_->Deallocate(&c2);
  };

  ASSERT_THAT(stream->Memset32(&a, 1, kByteLength), IsOk());
  ASSERT_THAT(stream->Memset32(&b, 2, kByteLength), IsOk());
  ASSERT_THAT(stream->MemZero(&c1, kByteLength), IsOk());
  ASSERT_THAT(stream->MemZero(&c2, kByteLength), IsOk());
  ASSERT_THAT(stream->BlockHostUntilDone(), IsOk());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CommandBuffer> cmd_buffer1,
      executor_->CreateCommandBuffer(CommandBuffer::Mode::kPrimary));
  ASSERT_THAT(cmd_buffer1
                  ->CreateLaunch(add, ThreadDim(), BlockDim(kLength),
                                 std::nullopt, {}, a, b, c1)
                  .status(),
              IsOk());
  ASSERT_THAT(cmd_buffer1->Finalize(), IsOk());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CommandBuffer> cmd_buffer2,
      executor_->CreateCommandBuffer(CommandBuffer::Mode::kPrimary));
  ASSERT_THAT(cmd_buffer2
                  ->CreateLaunch(add, ThreadDim(), BlockDim(kLength),
                                 std::nullopt, {}, a, b, c2)
                  .status(),
              IsOk());
  ASSERT_THAT(cmd_buffer2->Finalize(), IsOk());

  constexpr int kIterations = 500;
  struct ErrorState {
    absl::Mutex mu;
    int count ABSL_GUARDED_BY(mu) = 0;
    absl::Status first_error ABSL_GUARDED_BY(mu);
  } error_state;
  auto record_if_error = [&](const absl::Status& s) {
    if (!s.ok()) {
      absl::MutexLock lock(error_state.mu);
      if (error_state.first_error.ok()) {
        error_state.first_error = s;
      }
      ++error_state.count;
    }
  };

  {
    std::unique_ptr<tsl::Thread> launch_thread(tsl::Env::Default()->StartThread(
        tsl::ThreadOptions(), "graph_launch_stress", [&]() {
          for (int i = 0; i < kIterations; ++i) {
            record_if_error(cmd_buffer1->Submit(stream.get()));
            record_if_error(stream->WaitFor(&event));
          }
        }));
    std::unique_ptr<tsl::Thread> wait_launch_thread(
        tsl::Env::Default()->StartThread(
            tsl::ThreadOptions(), "wait_and_launch_stress", [&]() {
              for (int i = 0; i < kIterations; ++i) {
                record_if_error(stream->WaitFor(other_stream.get()));
                record_if_error(cmd_buffer2->Submit(stream.get()));
              }
            }));
    std::unique_ptr<tsl::Thread> cross_wait_thread(
        tsl::Env::Default()->StartThread(
            tsl::ThreadOptions(), "cross_wait_stress", [&]() {
              for (int i = 0; i < kIterations; ++i) {
                record_if_error(other_stream->WaitFor(stream.get()));
                record_if_error(other_stream->RecordEvent(&event));
              }
            }));
  }

  {
    absl::MutexLock lock(error_state.mu);
    EXPECT_THAT(error_state.first_error, IsOk());
    EXPECT_EQ(error_state.count, 0);
  }
  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_THAT(other_stream->BlockHostUntilDone(), IsOk());

  std::array<int32_t, kLength> host_c1 = {};
  std::array<int32_t, kLength> host_c2 = {};
  EXPECT_THAT(stream->MemcpyD2H(c1, absl::MakeSpan(host_c1)), IsOk());
  EXPECT_THAT(stream->MemcpyD2H(c2, absl::MakeSpan(host_c2)), IsOk());
  EXPECT_THAT(stream->BlockHostUntilDone(), IsOk());
  EXPECT_THAT(host_c1, Each(3));
  EXPECT_THAT(host_c2, Each(3));
}

}  // namespace
}  // namespace gpu
}  // namespace stream_executor
