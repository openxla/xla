/* Copyright 2022 The OpenXLA Authors.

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
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "riegeli/bytes/string_reader.h"
#include "riegeli/bytes/string_writer.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/runtime/gpu_aot_compilation_result.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/error_spec.h"
#include "xla/executable_run_options.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/service/buffer_assignment.pb.h"
#include "xla/service/compiled_module.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/gpu/gpu_executable.pb.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/service/maybe_owning_device_address.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/service/shaped_slice.pb.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tests/test_utils.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util/split_proto/split_executable_and_options_writer.h"
#include "xla/util/split_proto/split_proto_reader.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
using ::testing::IsEmpty;
using ::testing::Not;

class GpuAotCompilationTest : public HloPjRtGpuTestBase {
 protected:
  void SetUp() override {
    HloPjRtGpuTestBase::SetUp();
    debug_options_ = GetDebugOptionsForTest();
  }

  DebugOptions debug_options_;
};

TEST_F(GpuAotCompilationTest, ExportAndLoadExecutable) {
  const absl::string_view hlo_string = R"hlo(
    HloModule Test

    ENTRY main {
      a = f32[100, 200]parameter(0)
      ROOT b = f32[100, 200] copy(a)
    }
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  // Compile AOT.
  AotCompilationOptions aot_options(stream_executor_platform_id());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology("", gpu_target_config()));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler()->CompileAheadOfTime(std::move(module), aot_options));

  // Serialize-deserialize AOT compilation result.
  ASSERT_OK_AND_ASSIGN(std::string serialized_aot_result,
                       aot_results[0]->SerializeAsString());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CompiledModule> aot_result,
      compiler()->LoadAotCompilationResult(serialized_aot_result));

  // Load Executable from AOT compilation result.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      std::move(*aot_result)
          .LoadExecutable(stream_executor_platform_id(), device_description(),
                          debug_options_));

  auto* gpu_executable = dynamic_cast<GpuExecutable*>(executable.get());
  ASSERT_NE(gpu_executable, nullptr);
  EXPECT_THAT(gpu_executable->buffer_allocations_debug_summary(),
              Not(IsEmpty()));
}

TEST_F(GpuAotCompilationTest, AotCompilationWithoutGpuDevice) {
  const absl::string_view hlo_string = R"hlo(
    HloModule Test

    ENTRY main {
      a = f32[100, 200] parameter(0)
      ROOT b = f32[100, 200] copy(a)
    }
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  // Stream executor is not passed as an option.
  AotCompilationOptions aot_options(stream_executor_platform_id());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology("", gpu_target_config()));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler()->CompileAheadOfTime(std::move(module), aot_options));

  // Serialize-deserialize AOT compilation result.
  ASSERT_OK_AND_ASSIGN(std::string serialized_aot_result,
                       aot_results[0]->SerializeAsString());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<CompiledModule> aot_result,
      compiler()->LoadAotCompilationResult(serialized_aot_result));

  // Load Executable from AOT compilation result.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Executable> executable,
      std::move(*aot_result)
          .LoadExecutable(stream_executor_platform_id(), device_description(),
                          debug_options_));
}

namespace {

using ::mlir::ArrayRef;
using ::mlir::NamedAttribute;

std::string CreateTritonCustomCallBackendConfig() {
  mlir::MLIRContext context_;
  mlir::Builder builder(&context_);

  // Create the backend_config for the triton custom call.
  const std::string kMLIRText = R"mlir(
    module {
      tt.func public @add_one(%arg0: !tt.ptr<f32> {tt.divisibility = 32 : i32}, %arg1: !tt.ptr<f32> {tt.divisibility = 32 : i32}, %arg2: !tt.ptr<f32> {tt.divisibility = 32 : i32}, %arg3: !tt.ptr<f32> {tt.divisibility = 32 : i32}) {
        %0 = tt.get_program_id x : i32
        %1 = tt.load %arg0 {cache = 1 : i32, evict = 1 : i32, isVolatile = false} : !tt.ptr<f32>
        %2 = tt.load %arg1 {cache = 1 : i32, evict = 1 : i32, isVolatile = false} : !tt.ptr<f32>
        %cst = arith.constant 1.000000e+00 : f32
        %3 = arith.addf %1, %cst : f32
        tt.store %arg2, %3 {cache = 1 : i32, evict = 1 : i32} : !tt.ptr<f32>
        tt.store %arg3, %2 {cache = 1 : i32, evict = 1 : i32} : !tt.ptr<f32>
        tt.return
      }
    }
  )mlir";

  NamedAttribute name =
      builder.getNamedAttr("name", builder.getStringAttr("add_one"));
  NamedAttribute ir =
      builder.getNamedAttr("ir", builder.getStringAttr(kMLIRText));
  NamedAttribute num_stages =
      builder.getNamedAttr("num_stages", builder.getI32IntegerAttr(3));
  NamedAttribute num_warps =
      builder.getNamedAttr("num_warps", builder.getI32IntegerAttr(4));
  NamedAttribute grid_x =
      builder.getNamedAttr("grid_x", builder.getI32IntegerAttr(1));
  NamedAttribute grid_y =
      builder.getNamedAttr("grid_y", builder.getI32IntegerAttr(1));
  NamedAttribute grid_z =
      builder.getNamedAttr("grid_z", builder.getI32IntegerAttr(1));
  NamedAttribute debug =
      builder.getNamedAttr("debug", builder.getBoolAttr(false));

  std::vector<NamedAttribute> attributes = {
      name, ir, num_stages, num_warps, grid_x, grid_y, grid_z, debug};
  ArrayRef<NamedAttribute> attributesRef(attributes);
  mlir::DictionaryAttr backend_config =
      mlir::DictionaryAttr::get(&context_, attributesRef);

  // Parse the backend_config into a string.
  std::string backend_config_str;
  llvm::raw_string_ostream(backend_config_str) << backend_config;

  return backend_config_str;
}

}  // namespace

TEST_F(GpuAotCompilationTest, ExportAndLoadExecutableWithTriton) {
  auto triton_support = EnsureTritonSupportsComputeCapability(
      device_description().gpu_compute_capability());
  if (!triton_support.ok()) {
    GTEST_SKIP() << triton_support;
  }

  const absl::string_view hlo_string_template = R"hlo(
    HloModule Test

    ENTRY main {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT c = (f32[],f32[]) custom-call(a, b), custom_call_target="__gpu$xla.gpu.triton", backend_config="%s"
    }
    )hlo";

  std::string hlo_string =
      absl::StrFormat(hlo_string_template,
                      absl::CEscape(CreateTritonCustomCallBackendConfig()));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  // Compile AOT.
  AotCompilationOptions aot_options(stream_executor_platform_id());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology("", gpu_target_config()));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler()->CompileAheadOfTime(std::move(module), aot_options));

  // Serialize-deserialize AOT compilation result.
  ASSERT_OK_AND_ASSIGN(std::string serialized_aot_result,
                       aot_results[0]->SerializeAsString());

  // Load and execute via PjRt test runner.
  ExecutableAndOptionsProto proto;
  *proto.mutable_serialized_executable() = std::move(serialized_aot_result);
  proto.set_pjrt_client_name("PjRtStreamExecutorClient");
  proto.mutable_compile_options()
      ->mutable_executable_build_options()
      ->set_num_replicas(1);
  proto.mutable_compile_options()
      ->mutable_executable_build_options()
      ->set_num_partitions(1);
  std::string serialized_split_proto;
  ASSERT_OK(WriteSplitExecutableAndOptions(
      proto,
      std::make_unique<riegeli::StringWriter<>>(&serialized_split_proto)));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> executable,
      test_runner().DeserializeExecutable(serialized_split_proto));

  const xla::Literal literal_1 = xla::LiteralUtil::CreateR0<float>(1.0f);
  const xla::Literal literal_2 = xla::LiteralUtil::CreateR0<float>(2.0f);
  const xla::Literal literal_3 = xla::LiteralUtil::CreateR0<float>(3.0f);

  ASSERT_OK_AND_ASSIGN(Literal result,
                       test_runner().ExecuteWithExecutable(
                           executable.get(), {&literal_1, &literal_3}));

  EXPECT_TRUE(LiteralTestUtil::Equal(
      LiteralUtil::MakeTuple({&literal_2, &literal_3}), result));
}

TEST_F(GpuAotCompilationTest, ExportAndLoadExecutableWithRngGetAndUpdateState) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule RngAotTest

    ENTRY main {
      first = u64[2]{0} rng-get-and-update-state(), delta=131072
      second = u64[2]{0} rng-get-and-update-state(), delta=65536
      ROOT tuple = (u64[2]{0}, u64[2]{0}) tuple(first, second)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  AotCompilationOptions aot_options(stream_executor_platform_id());
  aot_options.set_gpu_topology(
      GetSingleDeviceGpuTopology("", gpu_target_config()));

  ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<CompiledModule>> aot_results,
      compiler()->CompileAheadOfTime(std::move(module), aot_options));
  ASSERT_OK_AND_ASSIGN(std::string serialized_aot_result,
                       aot_results[0]->SerializeAsString());

  ExecutableAndOptionsProto proto;
  *proto.mutable_serialized_executable() = std::move(serialized_aot_result);
  proto.set_pjrt_client_name("PjRtStreamExecutorClient");
  proto.mutable_compile_options()
      ->mutable_executable_build_options()
      ->set_num_replicas(1);
  proto.mutable_compile_options()
      ->mutable_executable_build_options()
      ->set_num_partitions(1);
  std::string serialized_split_proto;
  ASSERT_OK(WriteSplitExecutableAndOptions(
      proto,
      std::make_unique<riegeli::StringWriter<>>(&serialized_split_proto)));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> executable,
      test_runner().DeserializeExecutable(serialized_split_proto));

  constexpr uint64_t kInit = 0x7012395ULL;
  constexpr uint64_t kDeltaFirst = 131072ULL;
  constexpr uint64_t kDeltaSecond = 65536ULL;

  ASSERT_OK_AND_ASSIGN(Literal result1,
                       test_runner().ExecuteWithExecutable(
                           executable.get(), absl::Span<const Literal>{}));
  std::vector<Literal> outputs1 = result1.DecomposeTuple();
  ASSERT_EQ(outputs1.size(), 2);
  const bool first_ran_first = outputs1[0].Get<uint64_t>({0}) == kInit;
  if (first_ran_first) {
    EXPECT_EQ(outputs1[0].Get<uint64_t>({0}), kInit);
    EXPECT_EQ(outputs1[1].Get<uint64_t>({0}), kInit + kDeltaFirst);
  } else {
    EXPECT_EQ(outputs1[1].Get<uint64_t>({0}), kInit);
    EXPECT_EQ(outputs1[0].Get<uint64_t>({0}), kInit + kDeltaSecond);
  }

  ASSERT_OK_AND_ASSIGN(Literal result2,
                       test_runner().ExecuteWithExecutable(
                           executable.get(), absl::Span<const Literal>{}));
  std::vector<Literal> outputs2 = result2.DecomposeTuple();
  ASSERT_EQ(outputs2.size(), 2);
  const uint64_t run2_start = kInit + kDeltaFirst + kDeltaSecond;
  if (first_ran_first) {
    EXPECT_EQ(outputs2[0].Get<uint64_t>({0}), run2_start);
    EXPECT_EQ(outputs2[1].Get<uint64_t>({0}), run2_start + kDeltaFirst);
  } else {
    EXPECT_EQ(outputs2[1].Get<uint64_t>({0}), run2_start);
    EXPECT_EQ(outputs2[0].Get<uint64_t>({0}), run2_start + kDeltaSecond);
  }
}

namespace {

constexpr absl::string_view kGemmReluHlo = R"hlo(
  HloModule RecompileGemmTest
  ENTRY main {
    lhs = f32[48,96] parameter(0)
    rhs = f32[96,64] parameter(1)
    dot = f32[48,64] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    bias = f32[] constant(-0.5)
    bias_bc = f32[48,64] broadcast(bias), dimensions={}
    sum = f32[48,64] add(dot, bias_bc)
    zero = f32[] constant(0)
    zero_bc = f32[48,64] broadcast(zero), dimensions={}
    ROOT relu = f32[48,64] maximum(sum, zero_bc)
  }
)hlo";

template <typename Fn>
void VisitCudnnThunks(tsl::protobuf::RepeatedPtrField<ThunkProto>* thunks,
                      const Fn& fn) {
  for (ThunkProto& thunk : *thunks) {
    if (thunk.has_cudnn_thunk()) {
      fn(thunk.mutable_cudnn_thunk());
    } else if (thunk.has_sequential_thunk()) {
      VisitCudnnThunks(thunk.mutable_sequential_thunk()->mutable_thunks(), fn);
    }
  }
}

void InjectStaleCudnnState(GpuExecutableProto& proto) {
  ASSERT_FALSE(proto.dnn_compiled_graphs().empty());
  for (auto& [key, value] : *proto.mutable_dnn_compiled_graphs()) {
    // Minimal UBJSON object: {"cudnn_backend_version": "9.0.0"}.
    value =
        "{i\x15"
        "cudnn_backend_versionSi\x05"
        "9.0.0}";
  }
  proto.mutable_executable_abi_version()
      ->mutable_cuda_platform_version()
      ->set_cudnn_version("9.0.0");
  int count = 0;
  VisitCudnnThunks(proto.mutable_thunks(), [&](CudnnThunkProto* cudnn) {
    ++count;
    cudnn->mutable_target_device()->set_core_count(1);
  });
  ASSERT_GT(count, 0);
}

void ConfigureCudnnGemm(DebugOptions& opts, bool enable_cmd_buf = false) {
  opts.set_xla_gpu_autotune_level(0);
  opts.set_xla_gpu_cudnn_gemm_fusion_level(2);
  opts.clear_xla_config_assigner_backends();
  opts.add_xla_config_assigner_backends(autotuner::Backend::CUDNN);
  if (enable_cmd_buf) {
    opts.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
    opts.add_xla_gpu_enable_command_buffer(DebugOptions::CUDNN);
  }
}

}  // namespace

class GpuCudnnRecompileAotTest : public GpuAotCompilationTest {
 protected:
  struct CompiledAot {
    GpuExecutableProto proto;
    std::vector<Literal> args;
    DebugOptions debug_options;
  };

  void SetUp() override {
    GpuAotCompilationTest::SetUp();
    const se::DeviceDescription& desc = device_description();
    if (!desc.gpu_compute_capability().IsCuda() ||
        !desc.cuda_compute_capability().IsAtLeastAmpere() ||
        desc.dnn_version().major_version() < 9) {
      GTEST_SKIP() << "Requires CUDA Ampere+ and cuDNN >= 9.";
    }
    ASSERT_OK_AND_ASSIGN(
        se::Platform * platform,
        se::PlatformManager::PlatformWithId(stream_executor_platform_id()));
    ASSERT_OK_AND_ASSIGN(executor_, platform->ExecutorForDevice(0));
  }

  absl::StatusOr<CompiledAot> CompileAot(absl::string_view hlo,
                                         bool enable_cmd_buf = false) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo));
    DebugOptions& opts = module->mutable_config().mutable_debug_options();
    ConfigureCudnnGemm(opts, enable_cmd_buf);
    DebugOptions saved_opts = opts;
    ABSL_ASSIGN_OR_RETURN(std::vector<Literal> args,
                          MakeFakeArguments(module.get()));
    AotCompilationOptions aot_options(stream_executor_platform_id());
    aot_options.set_gpu_topology(
        GetSingleDeviceGpuTopology("", gpu_target_config()));
    aot_options.set_executor(executor_);
    ABSL_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<CompiledModule>> aot_results,
        compiler()->CompileAheadOfTime(std::move(module), aot_options));
    ABSL_ASSIGN_OR_RETURN(std::string serialized,
                          aot_results[0]->SerializeAsString());
    GpuExecutableProto proto;
    ABSL_RETURN_IF_ERROR(ReadSplitProto(
        std::make_unique<riegeli::StringReader<>>(serialized), proto));
    return CompiledAot{std::move(proto), std::move(args),
                       std::move(saved_opts)};
  }

  absl::StatusOr<std::unique_ptr<GpuExecutable>> LoadProto(
      const GpuExecutableProto& proto, const DebugOptions& opts) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<GpuAotCompilationResult> aot,
                          GpuAotCompilationResult::FromProto(proto));
    ABSL_ASSIGN_OR_RETURN(std::string serialized, aot->SerializeAsString());
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<CompiledModule> loaded,
                          compiler()->LoadAotCompilationResult(serialized));
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Executable> exec,
        std::move(*loaded).LoadExecutable(stream_executor_platform_id(),
                                          device_description(), opts));
    auto* gpu_exec = dynamic_cast<GpuExecutable*>(exec.get());
    if (gpu_exec == nullptr)
      return absl::InternalError("Expected GpuExecutable.");
    exec.release();
    return std::unique_ptr<GpuExecutable>(gpu_exec);
  }

  absl::StatusOr<Literal> Execute(Executable& executable,
                                  absl::Span<const Literal> args) {
    se::StreamExecutorAddressAllocator allocator(executor_);
    ABSL_ASSIGN_OR_RETURN(se::Stream * stream,
                          allocator.GetStream(executor_->device_ordinal()));
    std::vector<se::ScopedDeviceAddress<uint8_t>> owned_inputs;
    std::vector<ExecutionInput> exec_inputs;
    for (const Literal& arg : args) {
      ABSL_ASSIGN_OR_RETURN(
          auto buf,
          allocator.Allocate(executor_->device_ordinal(), arg.size_bytes()));
      ABSL_RETURN_IF_ERROR(
          stream->Memcpy(buf.ptr(), arg.untyped_data(), arg.size_bytes()));
      exec_inputs.emplace_back(arg.shape());
      exec_inputs.back().SetUnownedBuffer({}, MaybeOwningDeviceAddress(*buf));
      owned_inputs.push_back(std::move(buf));
    }
    ExecutableRunOptions run_options;
    run_options.set_device_ordinal(executor_->device_ordinal());
    run_options.set_stream(stream);
    run_options.set_allocator(&allocator);
    ServiceExecutableRunOptions service_run_options(run_options);
    ABSL_ASSIGN_OR_RETURN(ExecutionOutput output,
                          executable.ExecuteAsyncOnStream(
                              &service_run_options, std::move(exec_inputs)));
    Literal result(executable.result_shape());
    ABSL_RETURN_IF_ERROR(stream->Memcpy(result.untyped_data(),
                                        output.Result().root_buffer(),
                                        result.size_bytes()));
    ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
    return result;
  }

  se::StreamExecutor* executor_ = nullptr;
};

TEST_F(GpuCudnnRecompileAotTest, RecompileCudnnGemmFusionFromStaleVersion) {
  ASSERT_OK_AND_ASSIGN(CompiledAot compiled,
                       CompileAot(kGemmReluHlo, /*enable_cmd_buf=*/true));
  ASSERT_FALSE(compiled.proto.dnn_compiled_graphs().empty());
  EXPECT_EQ(compiled.proto.dnn_compiled_graphs_hlo_size(),
            compiled.proto.dnn_compiled_graphs_size());
  for (const auto& [key, unused] : compiled.proto.dnn_compiled_graphs()) {
    EXPECT_TRUE(compiled.proto.dnn_compiled_graphs_hlo().contains(key));
  }
  ASSERT_OK_AND_ASSIGN(auto orig_exec,
                       LoadProto(compiled.proto, compiled.debug_options));
  ASSERT_OK_AND_ASSIGN(Literal expected, Execute(*orig_exec, compiled.args));

  InjectStaleCudnnState(compiled.proto);
  const std::string stale_blob =
      compiled.proto.dnn_compiled_graphs().begin()->second;

  // Snippet-only recompilation succeeds without `hlo_module_with_config`.
  GpuExecutableProto snippet_only = compiled.proto;
  snippet_only.clear_hlo_module_with_config();
  ASSERT_OK_AND_ASSIGN(auto recompiled,
                       LoadProto(snippet_only, compiled.debug_options));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto reloaded, recompiled->ToProto());
  EXPECT_FALSE(reloaded.dnn_compiled_graphs().empty());
  for (const auto& [key, val] : reloaded.dnn_compiled_graphs()) {
    EXPECT_NE(val, stale_blob);
  }
  EXPECT_EQ(
      reloaded.executable_abi_version().cuda_platform_version().cudnn_version(),
      device_description().dnn_version().ToString());
  VisitCudnnThunks(reloaded.mutable_thunks(), [](const CudnnThunkProto* cudnn) {
    EXPECT_FALSE(cudnn->has_target_device());
  });
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(*recompiled, compiled.args));
  EXPECT_TRUE(LiteralTestUtil::Near(expected, result, ErrorSpec{1e-4}));

  // Missing snippets fails even when `hlo_module_with_config` is present.
  compiled.proto.clear_dnn_compiled_graphs_hlo();
  EXPECT_THAT(LoadProto(compiled.proto, compiled.debug_options),
              absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition,
                                     ::testing::HasSubstr("no HLO snippet")));
}

TEST_F(GpuCudnnRecompileAotTest,
       SameVersionCudnnGraphWithStaleAbiStampDoesNotRecompile) {
  ASSERT_OK_AND_ASSIGN(CompiledAot compiled, CompileAot(kGemmReluHlo));
  ASSERT_FALSE(compiled.proto.dnn_compiled_graphs().empty());
  const auto orig_graphs = compiled.proto.dnn_compiled_graphs();
  compiled.proto.mutable_executable_abi_version()
      ->mutable_cuda_platform_version()
      ->set_cudnn_version("9.0.0");
  VisitCudnnThunks(compiled.proto.mutable_thunks(), [](CudnnThunkProto* cudnn) {
    cudnn->mutable_target_device()->set_core_count(1);
  });

  ASSERT_OK_AND_ASSIGN(auto exec,
                       LoadProto(compiled.proto, compiled.debug_options));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto reloaded, exec->ToProto());
  EXPECT_EQ(
      reloaded.executable_abi_version().cuda_platform_version().cudnn_version(),
      "9.0.0");
  EXPECT_EQ(reloaded.dnn_compiled_graphs_size(), orig_graphs.size());
  for (const auto& [key, val] : orig_graphs) {
    EXPECT_EQ(reloaded.dnn_compiled_graphs().at(key), val);
  }
  VisitCudnnThunks(reloaded.mutable_thunks(), [](const CudnnThunkProto* cudnn) {
    EXPECT_EQ(cudnn->target_device().core_count(), 1);
  });
}

TEST_F(GpuCudnnRecompileAotTest,
       RecompileCudnnGemmFusionAndShrinkWorkspaceToZero) {
  ASSERT_OK_AND_ASSIGN(CompiledAot compiled,
                       CompileAot(kGemmReluHlo, /*enable_cmd_buf=*/true));
  ASSERT_OK_AND_ASSIGN(auto orig_exec,
                       LoadProto(compiled.proto, compiled.debug_options));
  ASSERT_OK_AND_ASSIGN(Literal expected, Execute(*orig_exec, compiled.args));

  InjectStaleCudnnState(compiled.proto);
  compiled.proto.clear_hlo_module_with_config();
  for (auto& [fp, snippet_proto] :
       *compiled.proto.mutable_dnn_compiled_graphs_hlo()) {
    ASSERT_OK_AND_ASSIGN(
        HloModuleConfig cfg,
        HloModule::CreateModuleConfigFromProto(snippet_proto, debug_options_));
    ASSERT_OK_AND_ASSIGN(auto snippet_mod,
                         HloModule::CreateFromProto(snippet_proto, cfg));
    HloComputation* fused =
        Cast<HloFusionInstruction>(
            snippet_mod->entry_computation()->root_instruction())
            ->fused_instructions_computation();
    HloInstruction* ws = fused->AddInstruction(HloInstruction::CreateCustomCall(
        ShapeUtil::MakeShape(S8, {256}), {}, "__nop"));
    fused->set_root_instruction(
        fused->AddInstruction(
            HloInstruction::CreateTuple({fused->root_instruction(), ws})),
        /*accept_different_shape=*/true);
    snippet_proto = snippet_mod->ToProto();
  }
  const int64_t ws_idx = compiled.proto.buffer_allocations().values_size();
  BufferAllocationProto* ws_alloc =
      compiled.proto.mutable_buffer_allocations()->add_values();
  ws_alloc->set_index(ws_idx);
  ws_alloc->set_size(256);
  VisitCudnnThunks(
      compiled.proto.mutable_thunks(), [&](CudnnThunkProto* cudnn) {
        ShapedSliceProto* ws = cudnn->add_args();
        ws->mutable_slice()->set_buffer_allocation_index(ws_idx);
        ws->mutable_slice()->set_size(256);
        ws->mutable_shape()->set_element_type(S8);
        ws->mutable_shape()->add_dimensions(256);
        ws->mutable_shape()->mutable_is_dynamic_dimension()->Add(false);
        cudnn->add_output_args(true);
      });

  ASSERT_OK_AND_ASSIGN(auto recompiled,
                       LoadProto(compiled.proto, compiled.debug_options));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto reloaded, recompiled->ToProto());
  VisitCudnnThunks(reloaded.mutable_thunks(), [](const CudnnThunkProto* cudnn) {
    ASSERT_FALSE(cudnn->args().empty());
    EXPECT_EQ(cudnn->args(cudnn->args_size() - 1).slice().size(), 0);
  });
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(*recompiled, compiled.args));
  EXPECT_TRUE(LiteralTestUtil::Near(expected, result, ErrorSpec{1e-4}));
}

TEST_F(GpuCudnnRecompileAotTest,
       RecompileCudnnWorkspaceBudgetSelectsSmallerPlan) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule RecompileSmallerWorkspaceTest
    ENTRY main {
      lhs = f32[32,32] parameter(0)
      rhs = f32[32,32] parameter(1)
      ROOT dot = f32[32,32] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(CompiledAot compiled, CompileAot(kHlo));
  ASSERT_OK_AND_ASSIGN(auto orig_exec,
                       LoadProto(compiled.proto, compiled.debug_options));
  ASSERT_OK_AND_ASSIGN(Literal expected, Execute(*orig_exec, compiled.args));

  InjectStaleCudnnState(compiled.proto);
  bool has_workspace_arg = false;
  int64_t allocated_ws = 0;
  VisitCudnnThunks(compiled.proto.mutable_thunks(),
                   [&](CudnnThunkProto* cudnn) {
                     if (cudnn->args_size() == 4 &&
                         cudnn->args(3).shape().element_type() == S8) {
                       has_workspace_arg = true;
                       allocated_ws = cudnn->args(3).slice().size();
                       if (allocated_ws > 1) {
                         cudnn->mutable_args(3)->mutable_slice()->set_size(1);
                       }
                     }
                   });
  if (!has_workspace_arg || allocated_ws <= 1) {
    GTEST_SKIP() << "Compiled plan 0 has no workspace > 1 byte on this GPU ("
                 << allocated_ws << " bytes).";
  }

  ASSERT_OK_AND_ASSIGN(auto recompiled,
                       LoadProto(compiled.proto, compiled.debug_options));
  ASSERT_OK_AND_ASSIGN(GpuExecutableProto reloaded, recompiled->ToProto());
  VisitCudnnThunks(reloaded.mutable_thunks(), [](const CudnnThunkProto* cudnn) {
    ASSERT_FALSE(cudnn->args().empty());
    EXPECT_LE(cudnn->args(cudnn->args_size() - 1).slice().size(), 1);
  });
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(*recompiled, compiled.args));
  EXPECT_TRUE(LiteralTestUtil::Near(expected, result, ErrorSpec{1e-4}));
}

}  // namespace gpu
}  // namespace xla
