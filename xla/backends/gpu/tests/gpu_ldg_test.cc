/* Copyright 2018 The OpenXLA Authors.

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

// Tests that we emit ld.global.nc (the PTX instruction corresponding to CUDA's
// __ldg builtin) for reads of buffers that don't change during a kernel's
// execution.

#include <gtest/gtest.h>

#include <memory>
#include <utility>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/backends/gpu/tests/gpu_pjrt_codegen_test.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

class GpuLdgTest : public GpuPjRtCodegenTest {
 protected:
  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> ParseWithPdl(
      absl::string_view hlo, bool enable_pdl) {
    DebugOptions debug_options = GetDebugOptionsForTest();
    debug_options.set_xla_gpu_enable_pdl(enable_pdl);
    HloModuleConfig config;
    config.set_debug_options(debug_options);
    return ParseAndReturnVerifiedModule(hlo, config);
  }
};

// A module with one kernel that reads a parameter.
constexpr absl::string_view kParamReadHlo = R"(
HloModule m

ENTRY e {
  x = f32[2,2] parameter(0)
  ROOT add = f32[2,2] add(x, x)
})";

// Without PDL, parameters are never written while a kernel runs, so reading
// them uses ld.global.nc.
//
// On the ROCM platform the "ptx" string is not populated for the compiled
// executable, and hence the call to CompileAdnVerifyPtx does not do the
// "VerifyPtx" part, it merely compiles the executable
//
TEST_F(GpuLdgTest, DoNonCoherentLoadForParamReadWithoutPdl) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseWithPdl(kParamReadHlo,
                                                 /*enable_pdl=*/false));
  CompileAndOptionallyVerifyPtx(std::move(module), R"(
    CHECK-NOT: ld.global.b32
    CHECK: ld.global.nc.b32
  )");
}

// Check that reading a buffer produced by a non-parameter HLO also results in
// ld.global.nc, if that buffer isn't modified within the instruction that reads
// it.
//
// On the ROCM platform the "ptx" string is not populated for the compiled
// executable, and hence the call to CompileAdnVerifyPtx does not do the
// "VerifyPtx" part, it merely compiles the executable
//
TEST_F(GpuLdgTest, LdgForNonParamRead) {
  HloComputation::Builder builder(TestName());

  auto shape = ShapeUtil::MakeShape(F32, {2, 2});
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(0, shape, "x"));
  HloInstruction* add = builder.AddInstruction(
      HloInstruction::CreateBinary(shape, HloOpcode::kAdd, param, param));
  HloInstruction* square = builder.AddInstruction(
      HloInstruction::CreateBinary(shape, HloOpcode::kMultiply, add, add));
  builder.AddInstruction(HloInstruction::CreateTuple({add, square}));
  std::unique_ptr<HloComputation> computation = builder.Build();

  auto hlo_module = CreateNewVerifiedModule();
  // Force the native emitter to verify LLVM ld.global.nc emission.
  DebugOptions& debug_options =
      hlo_module->mutable_config().mutable_debug_options();
  // Without PDL, which makes kernels read parameters and the outputs of the
  // kernel before them with coherent loads.
  debug_options.set_xla_gpu_enable_pdl(false);
  debug_options.clear_xla_config_assigner_backends();
  debug_options.add_xla_config_assigner_backends(
      autotuner::Backend::NATIVE_EMITTER);
  hlo_module->AddEntryComputation(std::move(computation));

  CompileAndOptionallyVerifyPtx(std::move(hlo_module), R"(
    CHECK: {
    CHECK-NOT: ld.global.b32
    CHECK: ld.global.nc.b32
    CHECK: }
  )");
}

// Check that reading a buffer that's modified in-place does not produce
// ld.global.nc.
//
// We skip HLO optimization passes so `reduce` and `negate` remain separate
// kernels and buffer assignment reuses `reduce`'s output buffer in-place for
// `negate`.
//
// On the ROCM platform the "ptx" string is not populated for the compiled
// executable, and hence the call to CompileAndOptionallyVerifyPtx does not do
// the "VerifyPtx" part, it merely compiles the executable.
TEST_F(GpuLdgTest, NoLdgWhenSharingBuffer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> hlo_module,
                       ParseWithPdl(R"(
HloModule NoLdgWhenSharingBuffer

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}

ENTRY main {
  x = f32[32,32] parameter(0)
  zero = f32[] constant(0)
  red = f32[32] reduce(x, zero), dimensions={0}, to_apply=add_f32
  ROOT neg = f32[32] negate(red)
})",
                                    /*enable_pdl=*/false));
  // Allow ROOT neg to reuse reduce's temp buffer in place.
  hlo_module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_temp_buffer_mode(
          DebugOptions::TEMPS_MAY_SHARE_OUTPUTS);

  CompileAndOptionallyVerifyPtx(std::move(hlo_module), R"(
    CHECK-LABEL: .entry wrapped_negate
    CHECK: {
    CHECK-NOT: ld.global.nc.b32
    CHECK: ld.global.b32
    CHECK: }
  )",
                                /*run_optimization_passes=*/false);
}

class NonInvariantLdgTest : public GpuLdgTest {
 protected:
  // Without PDL, so that the annotation alone decides which loads are
  // coherent.
  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> CreateTestModule(
      bool add_non_invariant) {
    return ParseWithPdl(absl::Substitute(R"(
add {
  a = f16[3] parameter(0)
  b = f16[3] parameter(1)
  c = f16[3] add(a, b)
}

e {
  a = f16[3] parameter(0)
  b = f16[3] parameter(1)
  c = f16[3] fusion(a, b), kind=kLoop, calls=add, frontend_attributes={$0}
})",
                                         add_non_invariant ? R"(
xla.no_invariant_operands="0")"
                                                           : ""),
                        /*enable_pdl=*/false);
  }
};

TEST_F(NonInvariantLdgTest, DoNonCoherentLoadsByDefault) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       CreateTestModule(/*add_non_invariant=*/false));
  CompileAndOptionallyVerifyPtx(std::move(module), R"(
     CHECK-NOT: ld.global.b16
     CHECK: ld.global.nc.b16
     CHECK: ld.global.nc.b16
   )");
}

TEST_F(NonInvariantLdgTest, DoSelectiveCoherentLoadWithNoInvariantAnnotation) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       CreateTestModule(/*add_non_invariant=*/true));
  CompileAndOptionallyVerifyPtx(std::move(module), R"(
     CHECK: ld.global.b16
     CHECK: ld.global.nc.b16
   )");
}

class PdlLdgTest : public GpuLdgTest {
 protected:
  void SetUp() override {
    GpuLdgTest::SetUp();
    if (const auto& cc = device_description().cuda_compute_capability();
        !cc.IsAtLeastHopper()) {
      GTEST_SKIP() << "Test requires Hopper or higher";
    }
  }
  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> CreateTestModule(
      bool enable_pdl_launch) {
    DebugOptions debug_options = GetDebugOptionsForTest();
    debug_options.set_xla_gpu_enable_pdl(true);
    debug_options.set_xla_gpu_enable_pdl_launch(enable_pdl_launch);
    HloModuleConfig config;
    config.set_debug_options(debug_options);
    return ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

triton_gemm {
  lhs = f16[15,19] parameter(0)
  rhs = f16[19,17] parameter(1)
  dot = f16[15,17] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={sizes:[64]}
}

add {
  a = f16[15, 17] parameter(0)
  b = f16[15, 17] parameter(1)
  c = f16[15, 17] add(a, b)
}

e {
  lhs = f16[15,19] parameter(0)
  rhs = f16[19,17] parameter(1)
  triton_gemm = f16[15,17] fusion(lhs, rhs), kind=kCustom,
    calls=triton_gemm, backend_config={
      fusion_backend_config:{
        kind:"__triton_nested_gemm_fusion",
        block_level_fusion_config:{
          output_tiles:[{sizes:[64,32]}],
          num_stages:2,
          num_warps:8,
          num_ctas:1
        }
      }
    }
  x = f16[15, 17] parameter(2)
  a = f16[15, 17] fusion(triton_gemm, x), kind=kLoop, calls=add
  t = tuple(triton_gemm, a)
})",
                                        config);
  }
};

// With PDL a kernel may start before the kernel before it has completed and
// its writes are visible, so it reads that kernel's output with coherent loads.
TEST_F(PdlLdgTest, DoCoherentLoadOfPrecedentKernelOutput) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       CreateTestModule(/*enable_pdl_launch=*/false));
  CompileAndOptionallyVerifyPtx(std::move(module),
                                R"(
    CHECK-LABEL: .entry wrapped_add
    CHECK: ld.global.b16
    CHECK: ld.global.nc.b16
  )");
}

// The kernel between the GEMM and the consumer waits for the GEMM to complete
// before it lets the consumer start, so the consumer keeps non-coherent loads.
TEST_F(PdlLdgTest, DoNonCoherentLoadWhenPrecedentKernelDoesNotWriteOperand) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_enable_pdl(true);
  debug_options.set_xla_gpu_enable_pdl_launch(true);
  HloModuleConfig config;
  config.set_debug_options(debug_options);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

triton_gemm {
  lhs = f16[15,19] parameter(0)
  rhs = f16[19,17] parameter(1)
  dot = f16[15,17] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={sizes:[64]}
}

negate {
  a = f16[15,17] parameter(0)
  n = f16[15,17] negate(a)
}

add {
  a = f16[15,17] parameter(0)
  b = f16[15,17] parameter(1)
  c = f16[15,17] add(a, b)
}

e {
  lhs = f16[15,19] parameter(0)
  rhs = f16[19,17] parameter(1)
  x = f16[15,17] parameter(2)
  y = f16[15,17] parameter(3)
  triton_gemm = f16[15,17] fusion(lhs, rhs), kind=kCustom,
    calls=triton_gemm, backend_config={
      fusion_backend_config:{
        kind:"__triton_nested_gemm_fusion",
        block_level_fusion_config:{
          output_tiles:[{sizes:[64,32]}],
          num_stages:2,
          num_warps:8,
          num_ctas:1
        }
      }
    }
  n = f16[15,17] fusion(y), kind=kLoop, calls=negate
  wrapped_add = f16[15,17] fusion(triton_gemm, x), kind=kLoop, calls=add
  t = tuple(n, wrapped_add)
})",
                                                                 config));
  CompileAndOptionallyVerifyPtx(std::move(module),
                                R"(
    CHECK-LABEL: .entry wrapped_add
    CHECK-NOT: ld.global.b16
    CHECK: ld.global.nc.b16
    CHECK: ld.global.nc.b16
  )",
                                /*run_optimization_passes=*/false);
}

TEST_F(PdlLdgTest, DoCoherentLoadWhenPrecedentKernelHasPdlLaunch) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       CreateTestModule(/*enable_pdl_launch=*/true));
  CompileAndOptionallyVerifyPtx(std::move(module),
                                R"(
    CHECK-LABEL: .entry triton_gemm
    CHECK: griddepcontrol.launch_dependents
    CHECK-LABEL: .entry wrapped_add
    CHECK: ld.global.b16
    CHECK: ld.global.nc.b16
  )");
}

// The first kernel of a program may start while the last kernel of the
// previous program on the same stream still runs, and that kernel may write the
// buffers passed in as parameters, so the first kernel reads them with coherent
// loads.
TEST_F(PdlLdgTest, DoCoherentLoadForParamReadInFirstKernel) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseWithPdl(kParamReadHlo,
                                                 /*enable_pdl=*/true));
  CompileAndOptionallyVerifyPtx(std::move(module), R"(
    CHECK-NOT: ld.global.nc.b32
    CHECK: ld.global.b32
    CHECK-NOT: ld.global.nc.b32
  )");
}

// The first kernel waits for the previous program to complete before it lets
// the second kernel start, so the second kernel reads parameters with
// ld.global.nc.
TEST_F(PdlLdgTest, DoNonCoherentLoadForParamReadInSecondKernel) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseWithPdl(R"(
HloModule m, is_scheduled=true

negate {
  a = f32[2,2] parameter(0)
  ROOT n = f32[2,2] negate(a)
}

add {
  a = f32[2,2] parameter(0)
  b = f32[2,2] parameter(1)
  ROOT c = f32[2,2] add(a, b)
}

ENTRY e {
  x = f32[2,2] parameter(0)
  y = f32[2,2] parameter(1)
  first = f32[2,2] fusion(x), kind=kLoop, calls=negate
  second = f32[2,2] fusion(first, y), kind=kLoop, calls=add
  ROOT t = (f32[2,2], f32[2,2]) tuple(first, second)
})",
                                                 /*enable_pdl=*/true));
  // `first` is still in flight, `y` is not.
  CompileAndOptionallyVerifyPtx(std::move(module),
                                R"(
    CHECK-LABEL: .entry second
    CHECK-DAG: ld.global.b32
    CHECK-DAG: ld.global.nc.b32
  )",
                                /*run_optimization_passes=*/false);
}

// Custom calls that XLA compiles to kernels follow the same rule as fusions.
constexpr absl::string_view kPadToStaticHlo = R"(
HloModule m, is_scheduled=true

ENTRY e {
  x = f32[<=64] parameter(0)
  ROOT s = (f32[64], s32[]) custom-call(x), custom_call_target="PadToStatic"
})";

TEST_F(PdlLdgTest, DoCoherentLoadForParamReadInFirstPadToStatic) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseWithPdl(kPadToStaticHlo,
                                                 /*enable_pdl=*/true));
  CompileAndOptionallyVerifyPtx(std::move(module), R"(
    CHECK-NOT: ld.global.nc.b32
    CHECK: ld.global.b32
    CHECK-NOT: ld.global.nc.b32
  )",
                                /*run_optimization_passes=*/false);
}

TEST_F(GpuLdgTest, DoNonCoherentLoadForParamReadInPadToStaticWithoutPdl) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseWithPdl(kPadToStaticHlo,
                                                 /*enable_pdl=*/false));
  CompileAndOptionallyVerifyPtx(std::move(module), R"(
    CHECK: ld.global.nc.b32
  )",
                                /*run_optimization_passes=*/false);
}

}  // namespace
}  // namespace xla::gpu
