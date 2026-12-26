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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/ffi/api/ffi.h"
#include "xla/ffi/execution_context.h"
#include "xla/ffi/type_registry.h"
#include "xla/future.h"
#include "xla/pjrt/host_callback.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/python/ifrt/array.h"
#include "xla/python/ifrt/client.h"
#include "xla/python/ifrt/compiler.h"
#include "xla/python/ifrt/device.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/dtype.h"
#include "xla/python/ifrt/executable.h"
#include "xla/python/ifrt/hlo/hlo_program.h"
#include "xla/python/ifrt/host_callback.h"
#include "xla/python/ifrt/memory.h"
#include "xla/python/ifrt/shape.h"
#include "xla/python/ifrt/sharding.h"
#include "xla/python/pjrt_ifrt/pjrt_client.h"
#include "xla/python/pjrt_ifrt/pjrt_executable.h"
#include "xla/python/pjrt_ifrt/pjrt_host_callback.h"
#include "xla/python/pjrt_ifrt/xla_compiler.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/platform/test.h"

namespace xla {
namespace ifrt {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

// Gate shared between the test thread and the async CPU FFI handler so the
// handler deterministically executes after `PjRtLoadedExecutable::Execute` has
// returned.
struct ExecuteReturnGate {
  absl::Mutex mu;
  std::shared_ptr<absl::Notification> execute_returned ABSL_GUARDED_BY(mu);
  // Records `FfiLoadedHostCallbacks::num_callbacks` observed by the FFI
  // handler, or -1 if `UserData<FfiLoadedHostCallbacks>` returned an error.
  int callback_count ABSL_GUARDED_BY(mu) = -1;
  std::string context_error ABSL_GUARDED_BY(mu);
};

ExecuteReturnGate& GlobalGate() {
  static absl::NoDestructor<ExecuteReturnGate> gate;
  return *gate;
}

int32_t ReturnSeven() { return 7; }

ffi::Error ReadFfiContextAfterExecuteReturns(
    ffi::Context ffi_ctx, ffi::AnyBuffer input,
    ffi::Result<ffi::AnyBuffer> output) {
  std::shared_ptr<absl::Notification> gate_notification;
  {
    absl::MutexLock lock(GlobalGate().mu);
    gate_notification = GlobalGate().execute_returned;
  }
  if (gate_notification == nullptr) {
    return ffi::Error(ffi::ErrorCode::kFailedPrecondition,
                      "Missing execute_returned gate.");
  }
  if (!gate_notification->WaitForNotificationWithTimeout(absl::Seconds(10))) {
    return ffi::Error(ffi::ErrorCode::kDeadlineExceeded,
                      "Timed out waiting for Execute() to return.");
  }

  int32_t delta = 1;
  ffi::ErrorOr<FfiLoadedHostCallbacks*> callbacks =
      ffi_ctx.get<ffi::UserData<FfiLoadedHostCallbacks>>();
  if (callbacks.has_error()) {
    absl::MutexLock lock(GlobalGate().mu);
    GlobalGate().callback_count = -1;
    GlobalGate().context_error = callbacks.error().message();
  } else {
    if (*callbacks == nullptr) {
      return ffi::Error(ffi::ErrorCode::kInternal,
                        "FfiLoadedHostCallbacks pointer is null.");
    }
    if ((*callbacks)->num_callbacks > 0) {
      if ((*callbacks)->callbacks == nullptr) {
        return ffi::Error(ffi::ErrorCode::kInternal,
                          "FfiLoadedHostCallbacks::callbacks is null.");
      }
      auto* fn = reinterpret_cast<int32_t (*)()>((*callbacks)->callbacks[0]);
      delta = fn();
    }
    absl::MutexLock lock(GlobalGate().mu);
    GlobalGate().callback_count = static_cast<int>((*callbacks)->num_callbacks);
    GlobalGate().context_error.clear();
  }

  const auto* src = static_cast<const int32_t*>(input.untyped_data());
  auto* dst = static_cast<int32_t*>(output->untyped_data());
  *dst = *src + delta;
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER(ReadFfiContextAfterExecuteReturnsHandler,
                       ReadFfiContextAfterExecuteReturns,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Context>()
                           .Arg<ffi::AnyBuffer>()
                           .Ret<ffi::AnyBuffer>());

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "xla.ifrt.test_read_ffi_context_after_return", "Host",
                         ReadFfiContextAfterExecuteReturnsHandler);

constexpr absl::string_view kModuleReadFfiContext = R"mlir(
module @read_ffi_context {
  func.func @main(%arg0: tensor<i32>) -> tensor<i32> {
    // Include >= 1000 non-constant FLOPs so XLA:CPU cannot constant-fold the
    // dot away and dispatches asynchronously on the worker runner.
    %f = stablehlo.convert %arg0 : (tensor<i32>) -> tensor<f32>
    %b = stablehlo.broadcast_in_dim %f, dims = [] : (tensor<f32>) -> tensor<16x16xf32>
    %ones = stablehlo.constant dense<1.0> : tensor<16x16xf32>
    %d = stablehlo.dot %b, %ones : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
    %s = stablehlo.slice %d [0:1, 0:1] : (tensor<16x16xf32>) -> tensor<1x1xf32>
    %r = stablehlo.reshape %s : (tensor<1x1xf32>) -> tensor<f32>
    %i = stablehlo.convert %r : (tensor<f32>) -> tensor<i32>
    %a = stablehlo.add %arg0, %i : tensor<i32>
    %0 = stablehlo.custom_call @xla.ifrt.test_read_ffi_context_after_return(%a)
      {api_version = 4 : i32} : (tensor<i32>) -> tensor<i32>
    return %0 : tensor<i32>
  }
})mlir";

constexpr absl::string_view kModuleConstantOutput = R"mlir(
module @constant_output {
  func.func @main() -> tensor<i32> {
    %0 = stablehlo.constant dense<1> : tensor<i32>
    return %0 : tensor<i32>
  }
})mlir";

class ScopedExecuteReturnGate {
 public:
  explicit ScopedExecuteReturnGate(
      std::shared_ptr<absl::Notification> notification)
      : notification_(std::move(notification)) {
    absl::MutexLock lock(GlobalGate().mu);
    GlobalGate().execute_returned = notification_;
    GlobalGate().callback_count = -1;
    GlobalGate().context_error.clear();
  }
  ~ScopedExecuteReturnGate() {
    {
      absl::MutexLock lock(GlobalGate().mu);
      GlobalGate().execute_returned.reset();
    }
    if (notification_ != nullptr && !notification_->HasBeenNotified()) {
      notification_->Notify();
    }
  }

 private:
  std::shared_ptr<absl::Notification> notification_;
};

// Wraps a real CPU `xla::PjRtLoadedExecutable` so tests can observe the
// `ExecuteOptions` / `fill_future` passed by `ifrt::PjRtLoadedExecutable` and
// force asynchronous execution even when IFRT sets `kSynchronous` for CPU host
// callbacks (mirroring async GPU execution).
class AsyncForwardingPjRtLoadedExecutable : public xla::PjRtLoadedExecutable {
 public:
  explicit AsyncForwardingPjRtLoadedExecutable(
      std::shared_ptr<xla::PjRtLoadedExecutable> wrapped)
      : wrapped_(std::move(wrapped)) {}

  xla::PjRtClient* client() const override { return wrapped_->client(); }

  const DeviceAssignment& device_assignment() const override {
    return wrapped_->device_assignment();
  }

  xla::PjRtExecutable* GetExecutable() const override {
    return wrapped_->GetExecutable();
  }

  absl::StatusOr<absl::Span<const LogicalDeviceIds>>
  addressable_device_logical_ids() const override {
    return wrapped_->addressable_device_logical_ids();
  }

  absl::Span<xla::PjRtDevice* const> addressable_devices() const override {
    return wrapped_->addressable_devices();
  }

  absl::StatusOr<std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>> Execute(
      absl::Span<const std::vector<PjRtBuffer*>> argument_handles,
      const xla::ExecuteOptions& options,
      std::optional<std::vector<Future<>>>& returned_futures) const override {
    {
      absl::MutexLock lock(mu_);
      last_opts_context_ = options.context;
      last_fill_future_ = returned_futures.has_value();
    }
    xla::ExecuteOptions async_options = options;
    async_options.execution_mode =
        xla::ExecuteOptions::ExecutionMode::kAsynchronous;
    return wrapped_->Execute(argument_handles, async_options, returned_futures);
  }

  absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>> ExecuteSharded(
      absl::Span<PjRtBuffer* const> argument_handles, xla::PjRtDevice* device,
      const xla::ExecuteOptions& options,
      std::optional<Future<>>& returned_future,
      bool fill_future) const override {
    return wrapped_->ExecuteSharded(argument_handles, device, options,
                                    returned_future, fill_future);
  }

  absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>> ExecutePortable(
      absl::Span<PjRtBuffer* const> argument_handles, xla::PjRtDevice* device,
      const xla::ExecuteOptions& options,
      std::optional<Future<>>& returned_future,
      bool fill_future) const override {
    {
      absl::MutexLock lock(mu_);
      last_opts_context_ = options.context;
      last_fill_future_ = fill_future;
    }
    xla::ExecuteOptions async_options = options;
    async_options.execution_mode =
        xla::ExecuteOptions::ExecutionMode::kAsynchronous;
    return wrapped_->ExecutePortable(argument_handles, device, async_options,
                                     returned_future, fill_future);
  }

  void Delete() override { wrapped_->Delete(); }
  bool IsDeleted() const override { return wrapped_->IsDeleted(); }

  const xla::ExecuteContext* last_opts_context() const {
    absl::MutexLock lock(mu_);
    return last_opts_context_;
  }

  bool last_fill_future() const {
    absl::MutexLock lock(mu_);
    return last_fill_future_;
  }

 protected:
  std::shared_ptr<xla::PjRtLoadedExecutable> wrapped_;

 private:
  mutable absl::Mutex mu_;
  mutable const xla::ExecuteContext* last_opts_context_ ABSL_GUARDED_BY(mu_) =
      nullptr;
  mutable bool last_fill_future_ ABSL_GUARDED_BY(mu_) = false;
};

// Simulates a multi-device `fill_recovery_future` dispatch where shard 0
// launches asynchronously (holding a raw pointer to `options.context`) and
// shard 1 fails synchronously.
class PartialFailRecoveryPjRtLoadedExecutable final
    : public AsyncForwardingPjRtLoadedExecutable {
 public:
  explicit PartialFailRecoveryPjRtLoadedExecutable(
      std::shared_ptr<xla::PjRtLoadedExecutable> wrapped)
      : AsyncForwardingPjRtLoadedExecutable(std::move(wrapped)) {}

  absl::StatusOr<ResultWithDonationRecovery> ExecuteShardedWithDonationRecovery(
      absl::Span<PjRtBuffer* const> argument_handles, xla::PjRtDevice* device,
      const xla::ExecuteOptions& options,
      std::optional<Future<>>& returned_future) const override {
    absl::MutexLock lock(recovery_mu_);
    if (shard_calls_++ == 0) {
      shard0_context_ = options.context;
      auto [promise, future] = tsl::MakePromise<>();
      shard0_promise_.emplace(std::move(promise));
      returned_future = std::move(future);
      ResultWithDonationRecovery res;
      res.recovery_future =
          tsl::Future<std::vector<std::unique_ptr<PjRtBuffer>>>(
              std::vector<std::unique_ptr<PjRtBuffer>>{});
      return res;
    }
    return absl::InternalError("injected shard 1 dispatch failure");
  }

  const xla::ExecuteContext* shard0_context() const {
    absl::MutexLock lock(recovery_mu_);
    return shard0_context_;
  }

  void CompleteShard0() {
    std::optional<tsl::Promise<>> promise;
    {
      absl::MutexLock lock(recovery_mu_);
      promise = std::move(shard0_promise_);
      shard0_promise_.reset();
    }
    if (promise.has_value()) {
      promise->Set();
    }
  }

 private:
  mutable absl::Mutex recovery_mu_;
  mutable int shard_calls_ ABSL_GUARDED_BY(recovery_mu_) = 0;
  mutable const xla::ExecuteContext* shard0_context_
      ABSL_GUARDED_BY(recovery_mu_) = nullptr;
  mutable std::optional<tsl::Promise<>> shard0_promise_
      ABSL_GUARDED_BY(recovery_mu_);
};

PjRtExecutable::CommonMetadata MakeScalarS32Metadata(bool is_portable,
                                                     bool has_input) {
  PjRtExecutable::CommonMetadata metadata;
  metadata.is_portable = is_portable;
  if (has_input) {
    metadata.parameter_dtypes = {DType(DType::kS32)};
    metadata.parameter_shapes = {Shape({})};
  } else {
    metadata.parameter_dtypes = std::vector<DType>{};
    metadata.parameter_shapes = std::vector<Shape>{};
  }
  metadata.output_dtypes = {DType(DType::kS32)};
  metadata.output_shapes = {Shape({})};
  metadata.output_memory_kinds = {MemoryKind()};
  return metadata;
}

struct FfiContextTestParams {
  bool portable_execution = false;
  bool fill_status = true;
};

class PjRtExecutableFfiContextCpuTest
    : public testing::TestWithParam<FfiContextTestParams> {};

TEST_P(PjRtExecutableFfiContextCpuTest,
       AsyncExecuteWithoutHostCallbacksReturnsCleanContextError) {
  const FfiContextTestParams params = GetParam();
  CpuClientOptions options;
  options.cpu_device_count = 1;
  options.asynchronous = true;
  ASSERT_OK_AND_ASSIGN(auto pjrt_client,
                       GetXlaPjrtCpuClient(std::move(options)));
  std::unique_ptr<PjRtClient> client =
      PjRtClient::Create(std::move(pjrt_client));
  ASSERT_NE(client, nullptr);
  Device* device = client->addressable_devices().at(0);
  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList({device}));

  mlir::MLIRContext mlir_context;
  ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      ParseMlirModuleString(kModuleReadFfiContext, mlir_context));
  auto compile_options = std::make_unique<XlaCompileOptions>();
  compile_options->compile_options.compile_portable_executable =
      params.portable_execution;
  if (!params.portable_execution) {
    compile_options->devices = device_list;
  }
  ASSERT_OK_AND_ASSIGN(
      LoadedExecutableRef executable,
      client->GetDefaultCompiler()
          ->CompileAndLoad(std::make_unique<HloProgram>(*module),
                           std::move(compile_options))
          .Await());

  int32_t input_value = 41;
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  ASSERT_OK_AND_ASSIGN(
      ArrayRef input_array,
      client->MakeArrayFromHostBuffer(
          &input_value, DType(DType::kS32), Shape({}),
          /*byte_strides=*/std::nullopt, std::move(sharding),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));

  auto execute_returned = std::make_shared<absl::Notification>();
  ScopedExecuteReturnGate gate(execute_returned);

  ExecuteOptions execute_options;
  execute_options.fill_status = params.fill_status;
  ArrayRef arg = input_array;
  ASSERT_OK_AND_ASSIGN(
      LoadedExecutable::ExecuteResult result,
      executable->Execute(absl::MakeSpan(&arg, 1), execute_options,
                          params.portable_execution
                              ? std::optional<DeviceListRef>(device_list)
                              : std::nullopt));
  // Release the gate only after Execute() has returned so the FFI handler
  // queries UserData asynchronously with zero host callbacks registered.
  execute_returned->Notify();

  if (params.fill_status) {
    ASSERT_THAT(result.status.Await(), IsOk());
  } else {
    EXPECT_FALSE(result.status.IsValid());
  }
  ASSERT_EQ(result.outputs.size(), 1);
  int32_t output_value = 0;
  ASSERT_THAT(
      result.outputs[0]
          ->CopyToHostBuffer(&output_value, /*byte_strides=*/std::nullopt,
                             ArrayCopySemantics::kAlwaysCopy)
          .Await(),
      IsOk());
  // 41 + (41 * 16) + 1 = 698.
  EXPECT_EQ(output_value, 698);
  int observed_callback_count = 0;
  std::string observed_error;
  {
    absl::MutexLock lock(GlobalGate().mu);
    observed_callback_count = GlobalGate().callback_count;
    observed_error = GlobalGate().context_error;
  }
  EXPECT_EQ(observed_callback_count, -1);
  EXPECT_THAT(observed_error, HasSubstr("Execution context must be not null"));
}

TEST_P(PjRtExecutableFfiContextCpuTest,
       AsyncExecuteWithFfiHostCallbacksKeepsContextAlive) {
  const FfiContextTestParams params = GetParam();
  CpuClientOptions options;
  options.cpu_device_count = 1;
  options.asynchronous = true;
  ASSERT_OK_AND_ASSIGN(auto pjrt_client,
                       GetXlaPjrtCpuClient(std::move(options)));
  std::unique_ptr<PjRtClient> client =
      PjRtClient::Create(std::move(pjrt_client));
  ASSERT_NE(client, nullptr);
  Device* device = client->addressable_devices().at(0);
  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList({device}));

  mlir::MLIRContext mlir_context;
  ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      ParseMlirModuleString(kModuleReadFfiContext, mlir_context));
  xla::CompileOptions compile_options;
  compile_options.compile_portable_executable = params.portable_execution;
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<xla::PjRtLoadedExecutable> raw_executable,
      client->pjrt_client()->CompileAndLoad(
          xla::MaybeOwningMlirModule(std::move(module)), compile_options));
  auto wrapped = std::make_shared<AsyncForwardingPjRtLoadedExecutable>(
      std::move(raw_executable));

  std::vector<tsl::RCReference<LoadedHostCallback>> loaded_host_callbacks = {
      tsl::MakeRef<PjRtFfiLoadedHostCallback>(
          client.get(), reinterpret_cast<void*>(&ReturnSeven))};
  ASSERT_OK_AND_ASSIGN(
      LoadedExecutableRef executable,
      PjRtLoadedExecutable::Create(
          client.get(), wrapped, std::move(loaded_host_callbacks),
          params.portable_execution ? DeviceListRef() : device_list,
          MakeScalarS32Metadata(params.portable_execution,
                                /*has_input=*/true)));

  int32_t input_value = 41;
  ShardingRef sharding = SingleDeviceSharding::Create(device, MemoryKind());
  ASSERT_OK_AND_ASSIGN(
      ArrayRef input_array,
      client->MakeArrayFromHostBuffer(
          &input_value, DType(DType::kS32), Shape({}),
          /*byte_strides=*/std::nullopt, std::move(sharding),
          /*layout=*/nullptr,
          Client::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*host_buffer_hold=*/nullptr));

  auto execute_returned = std::make_shared<absl::Notification>();
  ScopedExecuteReturnGate gate(execute_returned);

  ExecuteOptions execute_options;
  execute_options.fill_status = params.fill_status;
  ArrayRef arg = input_array;
  ASSERT_OK_AND_ASSIGN(
      LoadedExecutable::ExecuteResult result,
      executable->Execute(absl::MakeSpan(&arg, 1), execute_options,
                          params.portable_execution
                              ? std::optional<DeviceListRef>(device_list)
                              : std::nullopt));
  // Release the gate strictly after Execute() returns so the FFI handler reads
  // `ExecuteContext` and `FfiLoadedHostCallbacks` via the `OnReady` lifetime
  // extension (including when `fill_status` is false).
  execute_returned->Notify();

  EXPECT_NE(wrapped->last_opts_context(), nullptr);
  EXPECT_TRUE(wrapped->last_fill_future());
  if (params.fill_status) {
    ASSERT_THAT(result.status.Await(), IsOk());
  } else {
    EXPECT_FALSE(result.status.IsValid());
  }
  ASSERT_EQ(result.outputs.size(), 1);
  int32_t output_value = 0;
  ASSERT_THAT(
      result.outputs[0]
          ->CopyToHostBuffer(&output_value, /*byte_strides=*/std::nullopt,
                             ArrayCopySemantics::kAlwaysCopy)
          .Await(),
      IsOk());
  // 41 + (41 * 16) + 7 = 704.
  EXPECT_EQ(output_value, 704);
  int observed_callback_count = -1;
  {
    absl::MutexLock lock(GlobalGate().mu);
    observed_callback_count = GlobalGate().callback_count;
  }
  EXPECT_EQ(observed_callback_count, 1);
}

INSTANTIATE_TEST_SUITE_P(
    ExecutionModes, PjRtExecutableFfiContextCpuTest,
    testing::Values(
        FfiContextTestParams{.portable_execution = false, .fill_status = true},
        FfiContextTestParams{.portable_execution = false, .fill_status = false},
        FfiContextTestParams{.portable_execution = true, .fill_status = true},
        FfiContextTestParams{.portable_execution = true, .fill_status = false}),
    [](const testing::TestParamInfo<FfiContextTestParams>& info) {
      return absl::StrCat(
          info.param.portable_execution ? "Portable" : "NonPortable", "_",
          info.param.fill_status ? "FillStatus" : "DropStatus");
    });

TEST(PjRtExecutableFfiContextCpuStandaloneTest,
     ZeroCallbackDropStatusSkipsContextAndFuture) {
  CpuClientOptions options;
  options.cpu_device_count = 1;
  options.asynchronous = true;
  ASSERT_OK_AND_ASSIGN(auto pjrt_client,
                       GetXlaPjrtCpuClient(std::move(options)));
  std::unique_ptr<PjRtClient> client =
      PjRtClient::Create(std::move(pjrt_client));
  ASSERT_NE(client, nullptr);
  Device* device = client->addressable_devices().at(0);
  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList({device}));

  mlir::MLIRContext mlir_context;
  for (bool portable_execution : {false, true}) {
    ASSERT_OK_AND_ASSIGN(
        mlir::OwningOpRef<mlir::ModuleOp> module,
        ParseMlirModuleString(kModuleConstantOutput, mlir_context));
    xla::CompileOptions compile_options;
    compile_options.compile_portable_executable = portable_execution;
    ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<xla::PjRtLoadedExecutable> raw_executable,
        client->pjrt_client()->CompileAndLoad(
            xla::MaybeOwningMlirModule(std::move(module)), compile_options));
    auto wrapped = std::make_shared<AsyncForwardingPjRtLoadedExecutable>(
        std::move(raw_executable));
    ASSERT_OK_AND_ASSIGN(
        LoadedExecutableRef executable,
        PjRtLoadedExecutable::Create(
            client.get(), wrapped, /*loaded_host_callbacks=*/{},
            portable_execution ? DeviceListRef() : device_list,
            MakeScalarS32Metadata(portable_execution, /*has_input=*/false)));

    ExecuteOptions execute_options;
    execute_options.fill_status = false;
    ASSERT_OK_AND_ASSIGN(
        LoadedExecutable::ExecuteResult result,
        executable->Execute(/*args=*/{}, execute_options,
                            portable_execution
                                ? std::optional<DeviceListRef>(device_list)
                                : std::nullopt));
    EXPECT_EQ(wrapped->last_opts_context(), nullptr);
    EXPECT_FALSE(wrapped->last_fill_future());
    EXPECT_FALSE(result.status.IsValid());
  }
}

TEST(PjRtExecutableFfiContextCpuStandaloneTest,
     FillRecoveryFuturePartialDispatchErrorKeepsContextAlive) {
  CpuClientOptions options;
  options.cpu_device_count = 2;
  options.asynchronous = true;
  ASSERT_OK_AND_ASSIGN(auto pjrt_client,
                       GetXlaPjrtCpuClient(std::move(options)));
  std::unique_ptr<PjRtClient> client =
      PjRtClient::Create(std::move(pjrt_client));
  ASSERT_NE(client, nullptr);
  ASSERT_EQ(client->addressable_devices().size(), 2);
  Device* dev0 = client->addressable_devices().at(0);
  Device* dev1 = client->addressable_devices().at(1);
  ASSERT_OK_AND_ASSIGN(DeviceListRef device_list,
                       client->MakeDeviceList({dev0, dev1}));

  mlir::MLIRContext mlir_context;
  ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      ParseMlirModuleString(kModuleConstantOutput, mlir_context));
  xla::CompileOptions compile_options;
  compile_options.executable_build_options.set_num_replicas(2);
  compile_options.executable_build_options.set_num_partitions(1);
  DeviceAssignment device_assignment(2, 1);
  device_assignment(0, 0) = dev0->Id().value();
  device_assignment(1, 0) = dev1->Id().value();
  compile_options.executable_build_options.set_device_assignment(
      device_assignment);
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<xla::PjRtLoadedExecutable> raw_executable,
      client->pjrt_client()->CompileAndLoad(
          xla::MaybeOwningMlirModule(std::move(module)), compile_options));
  auto wrapped = std::make_shared<PartialFailRecoveryPjRtLoadedExecutable>(
      std::move(raw_executable));

  std::vector<tsl::RCReference<LoadedHostCallback>> loaded_host_callbacks = {
      tsl::MakeRef<PjRtFfiLoadedHostCallback>(
          client.get(), reinterpret_cast<void*>(&ReturnSeven))};
  ASSERT_OK_AND_ASSIGN(
      LoadedExecutableRef executable,
      PjRtLoadedExecutable::Create(
          client.get(), wrapped, std::move(loaded_host_callbacks), device_list,
          MakeScalarS32Metadata(/*is_portable=*/false, /*has_input=*/false)));

  ExecuteOptions execute_options;
  execute_options.fill_recovery_future = true;
  EXPECT_THAT(executable->Execute(/*args=*/{}, execute_options,
                                  /*devices=*/std::nullopt),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("injected shard 1 dispatch failure")));

  // Even after Execute() returned an error on shard 1, shard 0's raw
  // `ExecuteContext` and `FfiLoadedHostCallbacks` must remain alive until
  // shard 0's future completes.
  const xla::ExecuteContext* shard0_context = wrapped->shard0_context();
  ASSERT_NE(shard0_context, nullptr);
  ASSERT_OK_AND_ASSIGN(
      void* raw_callbacks,
      shard0_context->ffi_context().Lookup(
          ffi::TypeRegistry::TypeId(FfiLoadedHostCallbacks::id.type_id)));
  auto* ffi_callbacks = static_cast<FfiLoadedHostCallbacks*>(raw_callbacks);
  ASSERT_NE(ffi_callbacks, nullptr);
  EXPECT_EQ(ffi_callbacks->num_callbacks, 1);
  ASSERT_NE(ffi_callbacks->callbacks, nullptr);
  EXPECT_EQ(ffi_callbacks->callbacks[0], reinterpret_cast<void*>(&ReturnSeven));

  wrapped->CompleteShard0();
}

}  // namespace
}  // namespace ifrt
}  // namespace xla
