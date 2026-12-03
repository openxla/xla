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

#include "xla/backends/cpu/codegen/tiled/tiled_fusion_emitter.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "xla/backends/cpu/codegen/fusion_compiler.h"
#include "xla/codegen/tiling/tiling_space.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/logical_buffer.h"

namespace xla {
namespace cpu {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

class TiledFusionEmitterTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<std::unique_ptr<BufferAssignment>> RunBufferAssignment(
      const HloModule& hlo) {
    return BufferAssigner::Run(
        &hlo, std::make_unique<DependencyHloOrdering>(&hlo),
        [](const BufferValue& buffer) {
          return CpuExecutable::ShapeSizeBytes(buffer.shape());
        },
        &alias_info_, [](LogicalBuffer::Color) { return /*alignment=*/1; },
        BufferAssigner::Options{});
  }

  AliasInfo alias_info_;
};

TEST_F(TiledFusionEmitterTest, EvaluatesMultipleCandidates) {
  constexpr absl::string_view kReshapeHlo = R"(
    res_computation {
      p0 = f32[36] parameter(0)
      ROOT reshape = f32[6,6] bitcast(p0)
    }

    ENTRY main {
      p0 = f32[36] parameter(0)
      ROOT wrapped_reshape = f32[6,6] fusion(p0), kind=kLoop, calls=res_computation
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnVerifiedModule(kReshapeHlo));
  auto& debug_options = hlo_module->mutable_config().mutable_debug_options();
  debug_options.set_xla_cpu_experimental_enable_tiling_propagation(true);

  ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                       RunBufferAssignment(*hlo_module));
  auto fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());

  auto mlir_context = FusionCompiler::CreateContext();

  TiledEmissionResult result =
      EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                            "wrapped_reshape", /*num_work_groups=*/1);

  EXPECT_TRUE(result.tiling_succeeded);
  EXPECT_OK(result.kernel.status());

  // Assert that this fusion has multiple tiling candidates.
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<gpu::TilingSpace> tiling_space,
      gpu::TilingSpace::Create(*fusion_adaptor, mlir_context.get()));
  ASSERT_OK_AND_ASSIGN(auto candidates, tiling_space->GetValidTilings());
  EXPECT_GT(candidates.size(), 1);
}

TEST_F(TiledFusionEmitterTest, EmitsGemvDotsWithPortedTileSizes) {
  // Use f64 so vector register count (4 for 256-bit) differs from tiling
  // factor (8), verifying row-major vs col-major layout selection.
  constexpr absl::string_view kRowMajorF64Gemv = R"(
    gemv_comp {
      p0 = f64[64,32]{1,0} parameter(0)
      p1 = f64[32] parameter(1)
      ROOT dot = f64[64] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f64[64,32]{1,0} parameter(0)
      p1 = f64[32] parameter(1)
      ROOT wrapped = f64[64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kRowMajorF64Gemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemv_row", /*num_work_groups=*/1);
    EXPECT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr("tensor<8x4xf64>"));
  }

  constexpr absl::string_view kColMajorF64Gemv = R"(
    gemv_comp {
      p0 = f64[64,32]{0,1} parameter(0)
      p1 = f64[32] parameter(1)
      ROOT dot = f64[64] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f64[64,32]{0,1} parameter(0)
      p1 = f64[32] parameter(1)
      ROOT wrapped = f64[64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kColMajorF64Gemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemv_col", /*num_work_groups=*/1);
    EXPECT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr("tensor<4x8xf64>"));
  }

  constexpr absl::string_view kLhsVectorF64Gemv = R"(
    gemv_comp {
      p0 = f64[1,32]{1,0} parameter(0)
      p1 = f64[32,64]{1,0} parameter(1)
      ROOT dot = f64[1,64] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f64[1,32]{1,0} parameter(0)
      p1 = f64[32,64]{1,0} parameter(1)
      ROOT wrapped = f64[1,64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kLhsVectorF64Gemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemv_lhs_vec", /*num_work_groups=*/1);
    EXPECT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr("tensor<8x4xf64>"));
  }

  constexpr absl::string_view kBatchedF64Gemv = R"(
    gemv_comp {
      p0 = f64[2,64,32]{2,1,0} parameter(0)
      p1 = f64[2,32]{1,0} parameter(1)
      ROOT dot = f64[2,64] dot(p0, p1),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={1}
    }
    ENTRY main {
      p0 = f64[2,64,32]{2,1,0} parameter(0)
      p1 = f64[2,32]{1,0} parameter(1)
      ROOT wrapped = f64[2,64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kBatchedF64Gemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemv_batched", /*num_work_groups=*/1);
    EXPECT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr("tensor<1x8x4xf64>"));
  }

  // BF16 accumulates in F32, so K-minor GEMV tiles K by 8 (not 16) on 256-bit
  // vectors so `HoistGemvReductionPass` stays within its 8-register cap.
  constexpr absl::string_view kRowMajorBf16Gemv = R"(
    gemv_comp {
      p0 = bf16[64,32]{1,0} parameter(0)
      p1 = bf16[32] parameter(1)
      ROOT dot = bf16[64] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = bf16[64,32]{1,0} parameter(0)
      p1 = bf16[32] parameter(1)
      ROOT wrapped = bf16[64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kRowMajorBf16Gemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemv_bf16_row", /*num_work_groups=*/1);
    EXPECT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr("tensor<8x8xbf16>"));
    EXPECT_THAT(result.kernel->source().ToString(),
                Not(HasSubstr("tensor<8x16xbf16>")));
  }
}

TEST_F(TiledFusionEmitterTest, EmitsGemmDotsWithPortedTileSizes) {
  // Use f64 so vector register count (4 for 256-bit) differs from M/K tiling
  // factor (8), verifying [M=8, N=4, K=8] tile selection.
  constexpr absl::string_view kF64Gemm = R"(
    gemm_comp {
      p0 = f64[64,128]{1,0} parameter(0)
      p1 = f64[128,32]{1,0} parameter(1)
      ROOT dot = f64[64,32]{1,0} dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f64[64,128]{1,0} parameter(0)
      p1 = f64[128,32]{1,0} parameter(1)
      ROOT wrapped = f64[64,32]{1,0} fusion(p0, p1), kind=kLoop, calls=gemm_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kF64Gemm));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemm_f64", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    EXPECT_THAT(kernel_def.source().ToString(), HasSubstr("tensor<8x8xf64>"));
    EXPECT_THAT(kernel_def.source().ToString(), HasSubstr("tensor<8x4xf64>"));
    FusionCompiler compiler(
        mlir_context.get(),
        FusionCompiler::Options{/*vector_width=*/256, /*verification_level=*/1,
                                /*fast_min_max=*/false});
    EXPECT_OK(compiler.Compile(std::move(kernel_def).TakeSource()));
  }

  constexpr absl::string_view kBatchedF64Gemm = R"(
    gemm_comp {
      p0 = f64[2,64,128]{2,1,0} parameter(0)
      p1 = f64[2,128,32]{2,1,0} parameter(1)
      ROOT dot = f64[2,64,32]{2,1,0} dot(p0, p1),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={1}
    }
    ENTRY main {
      p0 = f64[2,64,128]{2,1,0} parameter(0)
      p1 = f64[2,128,32]{2,1,0} parameter(1)
      ROOT wrapped = f64[2,64,32]{2,1,0} fusion(p0, p1), kind=kLoop,
        calls=gemm_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kBatchedF64Gemm));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemm_batched", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr("tensor<1x8x4xf64>"));
  }

  // BF16 accumulates in F32, so tile_n must be sized for 32-bit accumulators
  // (8 for 256-bit vectors rather than 16) to avoid YMM register spills.
  constexpr absl::string_view kBf16Gemm = R"(
    gemm_comp {
      p0 = bf16[64,128]{1,0} parameter(0)
      p1 = bf16[128,32]{1,0} parameter(1)
      ROOT dot = bf16[64,32]{1,0} dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = bf16[64,128]{1,0} parameter(0)
      p1 = bf16[128,32]{1,0} parameter(1)
      ROOT wrapped = bf16[64,32]{1,0} fusion(p0, p1), kind=kLoop,
        calls=gemm_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kBf16Gemm));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemm_bf16", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    EXPECT_THAT(kernel_def.source().ToString(), HasSubstr("tensor<8x8xf32>"));
    EXPECT_THAT(kernel_def.source().ToString(),
                Not(HasSubstr("tensor<8x16xf32>")));
    FusionCompiler compiler(
        mlir_context.get(),
        FusionCompiler::Options{/*vector_width=*/256, /*verification_level=*/1,
                                /*fast_min_max=*/false});
    EXPECT_OK(compiler.Compile(std::move(kernel_def).TakeSource()));
  }

  constexpr absl::string_view kS32Gemm = R"(
    gemm_comp {
      p0 = s32[64,128]{1,0} parameter(0)
      p1 = s32[128,32]{1,0} parameter(1)
      ROOT dot = s32[64,32]{1,0} dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = s32[64,128]{1,0} parameter(0)
      p1 = s32[128,32]{1,0} parameter(1)
      ROOT wrapped = s32[64,32]{1,0} fusion(p0, p1), kind=kLoop,
        calls=gemm_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kS32Gemm));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemm_s32", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    FusionCompiler compiler(
        mlir_context.get(),
        FusionCompiler::Options{/*vector_width=*/256, /*verification_level=*/1,
                                /*fast_min_max=*/false});
    EXPECT_OK(compiler.Compile(std::move(kernel_def).TakeSource()));
  }
}

TEST_F(TiledFusionEmitterTest, ClampsWorkGroupsToParallelTileCount) {
  // 8x16 output with [8, 8] tiles has only 2 parallel tiles, so requesting 4
  // workgroups must clamp to 2 used workgroups.
  constexpr absl::string_view kTwoTileGemm = R"(
    gemm_comp {
      p0 = f32[8,128] parameter(0)
      p1 = f32[128,16] parameter(1)
      ROOT dot = f32[8,16] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f32[8,128] parameter(0)
      p1 = f32[128,16] parameter(1)
      ROOT wrapped = f32[8,16] fusion(p0, p1), kind=kLoop, calls=gemm_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kTwoTileGemm));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "two_tile_gemm", /*num_work_groups=*/4);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    EXPECT_EQ(kernel_def.spec().num_workgroups().x, 2);
  }

  // 8x40 output with [8, 8] tiles has 5 parallel tiles; requesting 4 workgroups
  // schedules 2 tiles per pid across 3 active pids.
  constexpr absl::string_view kFiveTileGemm = R"(
    gemm_comp {
      p0 = f32[8,128] parameter(0)
      p1 = f32[128,40] parameter(1)
      ROOT dot = f32[8,40] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f32[8,128] parameter(0)
      p1 = f32[128,40] parameter(1)
      ROOT wrapped = f32[8,40] fusion(p0, p1), kind=kLoop, calls=gemm_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kFiveTileGemm));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "five_tile_gemm", /*num_work_groups=*/4);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    EXPECT_EQ(kernel_def.spec().num_workgroups().x, 3);
  }
}

TEST_F(TiledFusionEmitterTest, RejectsUnsupportedGemmDotFusions) {
  static constexpr absl::string_view kUnsupportedGemms[] = {
      // Small 2D dot routed to kNaiveLlvmIr.
      R"(
        dot_comp {
          p0 = f32[3,3] parameter(0)
          p1 = f32[3,3] parameter(1)
          ROOT dot = f32[3,3] dot(p0, p1),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}
        }
        ENTRY main {
          p0 = f32[3,3] parameter(0)
          p1 = f32[3,3] parameter(1)
          ROOT wrapped = f32[3,3] fusion(p0, p1), kind=kLoop, calls=dot_comp
        }
      )",
      // Element types routed to kNaiveLlvmIr rather than kTiledLlvmIrGemm.
      R"(
        dot_comp {
          p0 = s8[16,16] parameter(0)
          p1 = s8[16,16] parameter(1)
          ROOT dot = s8[16,16] dot(p0, p1),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}
        }
        ENTRY main {
          p0 = s8[16,16] parameter(0)
          p1 = s8[16,16] parameter(1)
          ROOT wrapped = s8[16,16] fusion(p0, p1), kind=kLoop, calls=dot_comp
        }
      )",
      R"(
        dot_comp {
          p0 = f16[16,16] parameter(0)
          p1 = f16[16,16] parameter(1)
          ROOT dot = f16[16,16] dot(p0, p1),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}
        }
        ENTRY main {
          p0 = f16[16,16] parameter(0)
          p1 = f16[16,16] parameter(1)
          ROOT wrapped = f16[16,16] fusion(p0, p1), kind=kLoop, calls=dot_comp
        }
      )",
      // Non-canonical contracting dimension routed to kNaiveLlvmIr.
      R"(
        dot_comp {
          p0 = f32[16,16] parameter(0)
          p1 = f32[16,16] parameter(1)
          ROOT dot = f32[16,16] dot(p0, p1),
            lhs_contracting_dims={0}, rhs_contracting_dims={0}
        }
        ENTRY main {
          p0 = f32[16,16] parameter(0)
          p1 = f32[16,16] parameter(1)
          ROOT wrapped = f32[16,16] fusion(p0, p1), kind=kLoop, calls=dot_comp
        }
      )",
      // Zero-element GEMM routed to kNaiveLlvmIr.
      R"(
        dot_comp {
          p0 = f32[0,16] parameter(0)
          p1 = f32[16,16] parameter(1)
          ROOT dot = f32[0,16] dot(p0, p1),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}
        }
        ENTRY main {
          p0 = f32[0,16] parameter(0)
          p1 = f32[16,16] parameter(1)
          ROOT wrapped = f32[0,16] fusion(p0, p1), kind=kLoop, calls=dot_comp
        }
      )",
  };
  for (absl::string_view hlo : kUnsupportedGemms) {
    ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "unsupported_gemm", /*num_work_groups=*/1);
    EXPECT_FALSE(result.tiling_succeeded) << hlo;
  }
}

TEST_F(TiledFusionEmitterTest, RejectsPredGemvDotFusion) {
  constexpr absl::string_view kPredGemv = R"(
    gemv_comp {
      p0 = pred[64,32] parameter(0)
      p1 = pred[32] parameter(1)
      ROOT dot = pred[64] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = pred[64,32] parameter(0)
      p1 = pred[32] parameter(1)
      ROOT wrapped = pred[64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnVerifiedModule(kPredGemv));
  ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                       RunBufferAssignment(*hlo_module));
  auto fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  auto mlir_context = FusionCompiler::CreateContext();
  TiledEmissionResult result =
      EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                            "pred_gemv", /*num_work_groups=*/1);
  EXPECT_FALSE(result.tiling_succeeded);
}

TEST_F(TiledFusionEmitterTest, CompilesUnsignedGemvDotFusions) {
  for (absl::string_view type : {"u8", "u16", "u32", "u64"}) {
    std::string hlo = absl::Substitute(
        R"hlo(
          gemv_comp {
            p0 = $0[64,32] parameter(0)
            p1 = $0[32] parameter(1)
            ROOT dot = $0[64] dot(p0, p1),
              lhs_contracting_dims={1}, rhs_contracting_dims={0}
          }
          ENTRY main {
            p0 = $0[64,32] parameter(0)
            p1 = $0[32] parameter(1)
            ROOT wrapped = $0[64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
          }
        )hlo",
        type);
    ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "unsigned_gemv", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    FusionCompiler compiler(
        mlir_context.get(),
        FusionCompiler::Options{/*vector_width=*/256, /*verification_level=*/1,
                                /*fast_min_max=*/false});
    EXPECT_OK(compiler.Compile(std::move(kernel_def).TakeSource()));
  }
}

TEST_F(TiledFusionEmitterTest, StackAllocaModulesDisableMemcpyBuiltins) {
  // Non-K-minor GEMV triggers InterchangeReductionLoopPass (stack alloca),
  // which must suppress memcpy/memmove libcall synthesis only when MSan is
  // enabled.
  constexpr absl::string_view kColMajorGemv = R"(
    gemv_comp {
      p0 = f32[64]{0} parameter(0)
      p1 = f32[64,128]{1,0} parameter(1)
      ROOT dot = f32[128]{0} dot(p0, p1),
        lhs_contracting_dims={0}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f32[64]{0} parameter(0)
      p1 = f32[64,128]{1,0} parameter(1)
      ROOT wrapped = f32[128]{0} fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  for (bool enable_msan : {false, true}) {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kColMajorGemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "col_major_gemv", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    FusionCompiler::Options options{/*vector_width=*/256,
                                    /*verification_level=*/1,
                                    /*fast_min_max=*/false};
    options.enable_msan = enable_msan;
    FusionCompiler compiler(mlir_context.get(), std::move(options));
    ASSERT_OK_AND_ASSIGN(auto llvm_source,
                         compiler.Compile(std::move(kernel_def).TakeSource()));
    std::string ir = llvm_source.ToString();
    if (enable_msan) {
      EXPECT_THAT(ir, HasSubstr("no-builtin-memcpy"));
      EXPECT_THAT(ir, HasSubstr("no-builtin-memmove"));
    } else {
      EXPECT_THAT(ir, Not(HasSubstr("no-builtin-memcpy")));
      EXPECT_THAT(ir, Not(HasSubstr("no-builtin-memmove")));
    }
  }

  // Row-major GEMV uses no stack alloca, so memcpy builtins remain enabled even
  // under MSan.
  constexpr absl::string_view kRowMajorGemv = R"(
    gemv_comp {
      p0 = f32[64,32]{1,0} parameter(0)
      p1 = f32[32,1]{1,0} parameter(1)
      ROOT dot = f32[64,1]{1,0} dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f32[64,32]{1,0} parameter(0)
      p1 = f32[32,1]{1,0} parameter(1)
      ROOT wrapped = f32[64,1]{1,0} fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kRowMajorGemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "row_major_gemv", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    FusionCompiler::Options options{/*vector_width=*/256,
                                    /*verification_level=*/1,
                                    /*fast_min_max=*/false};
    options.enable_msan = true;
    FusionCompiler compiler(mlir_context.get(), std::move(options));
    ASSERT_OK_AND_ASSIGN(auto llvm_source,
                         compiler.Compile(std::move(kernel_def).TakeSource()));
    EXPECT_THAT(llvm_source.ToString(), Not(HasSubstr("no-builtin-memcpy")));
  }
}

TEST_F(TiledFusionEmitterTest, LargeNumTilesPerPidDoesNotTruncateToInt32) {
  // 2^32 tiles per pid previously narrowed to int32 0 (hitting SIGFPE in
  // GetSchedule), and 5 * 2^30 narrowed to 2^30 (truncating the tile loop).
  for (int64_t major : {int64_t{1} << 32, int64_t{5} << 30}) {
    const std::string hlo = absl::StrCat(
        "HloModule m\n"
        "fused_computation {\n"
        "  p0 = f32[",
        major,
        ",8] parameter(0)\n"
        "  ROOT neg = f32[",
        major,
        ",8] negate(p0)\n"
        "}\n"
        "ENTRY main {\n"
        "  p0 = f32[",
        major,
        ",8] parameter(0)\n"
        "  ROOT fusion = f32[",
        major,
        ",8] fusion(p0), kind=kLoop, calls=fused_computation\n"
        "}\n");
    ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(hlo));
    const auto* fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    xtile::BlockLevelParameters params;
    params.output_tile_sizes = {{1, 8}};
    TiledEmissionResult result = EmitTiledFusionKernel(
        *mlir_context, *fusion, /*buffer_assignment=*/nullptr, "large_tiles",
        /*num_work_groups=*/1, params);
    EXPECT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr(absl::StrCat("+ ", major, ", ", major, "))")));
  }
}

TEST_F(TiledFusionEmitterTest,
       PrunedActiveAxisSearchHandlesLargeRank8TransposeAndConflictingReshape) {
  // Rank-8 f32[1024^8] previously attempted to materialize 11^8 = 214M tilings;
  // only the two physical minor axes (dims 0 and 7) are active.
  constexpr absl::string_view kRank8Transpose = R"hlo(
    HloModule m
    fused_computation {
      p0 = f32[64,64,64,64,64,64,64,64] parameter(0)
      ROOT t = f32[64,64,64,64,64,64,64,64] transpose(p0),
        dimensions={7,6,5,4,3,2,1,0}
    }
    ENTRY main {
      p0 = f32[64,64,64,64,64,64,64,64] parameter(0)
      ROOT fusion = f32[64,64,64,64,64,64,64,64] fusion(p0), kind=kLoop,
        calls=fused_computation
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto transpose_mod,
                       ParseAndReturnVerifiedModule(kRank8Transpose));
  auto mlir_context = FusionCompiler::CreateContext();
  TiledEmissionResult transpose_res = EmitTiledFusionKernel(
      *mlir_context,
      *Cast<HloFusionInstruction>(
          transpose_mod->entry_computation()->root_instruction()),
      /*buffer_assignment=*/nullptr, "rank8_transpose", /*num_work_groups=*/64);
  EXPECT_TRUE(transpose_res.tiling_succeeded);
  ASSERT_OK(transpose_res.kernel.status());
  EXPECT_THAT(transpose_res.kernel->source().ToString(),
              HasSubstr("tensor<8x1x1x1x1x1x1x8xf32>"));

  // Rank-8 non-power-of-two collapse->expand prunes directly to [1,...,1]
  // without retrying thousands of invalid candidates.
  constexpr absl::string_view kRank8Reshape = R"hlo(
    HloModule m
    fused_computation {
      p0 = f32[3,5,3,5,3,5,3,5] parameter(0)
      r0 = f32[15,15,15,15] reshape(p0)
      n0 = f32[15,15,15,15] negate(r0)
      ROOT r1 = f32[5,3,5,3,5,3,5,3] reshape(n0)
    }
    ENTRY main {
      p0 = f32[3,5,3,5,3,5,3,5] parameter(0)
      ROOT fusion = f32[5,3,5,3,5,3,5,3] fusion(p0), kind=kLoop,
        calls=fused_computation
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto reshape_mod,
                       ParseAndReturnVerifiedModule(kRank8Reshape));
  TiledEmissionResult reshape_res = EmitTiledFusionKernel(
      *mlir_context,
      *Cast<HloFusionInstruction>(
          reshape_mod->entry_computation()->root_instruction()),
      /*buffer_assignment=*/nullptr, "rank8_reshape", /*num_work_groups=*/8);
  EXPECT_TRUE(reshape_res.tiling_succeeded);
  ASSERT_OK(reshape_res.kernel.status());
  EXPECT_THAT(reshape_res.kernel->source().ToString(),
              HasSubstr("tensor<1x1x1x1x1x1x1x1xf32>"));
}

TEST_F(TiledFusionEmitterTest,
       BatchedDotWithTransposeEpilogueKeepsBatchDimensionsUnitTiled) {
  constexpr absl::string_view kDotTranspose = R"hlo(
    HloModule m
    dot_comp {
      p0 = f32[2,2,2,2,16,32] parameter(0)
      p1 = f32[2,2,2,2,32,64] parameter(1)
      dot = f32[2,2,2,2,16,64] dot(p0, p1),
        lhs_batch_dims={0,1,2,3}, rhs_batch_dims={0,1,2,3},
        lhs_contracting_dims={5}, rhs_contracting_dims={4}
      ROOT t = f32[64,2,2,2,2,16] transpose(dot), dimensions={5,0,1,2,3,4}
    }
    ENTRY main {
      p0 = f32[2,2,2,2,16,32] parameter(0)
      p1 = f32[2,2,2,2,32,64] parameter(1)
      ROOT fusion = f32[64,2,2,2,2,16] fusion(p0, p1), kind=kLoop,
        calls=dot_comp
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto mod, ParseAndReturnVerifiedModule(kDotTranspose));
  auto mlir_context = FusionCompiler::CreateContext();
  // Use 256-bit vectors so tile_m = 8 and tile_n = 4 (f64) or 8 (f32).
  mod->mutable_config().mutable_debug_options().set_xla_cpu_prefer_vector_width(
      256);
  TiledEmissionResult res = EmitTiledFusionKernel(
      *mlir_context,
      *Cast<HloFusionInstruction>(mod->entry_computation()->root_instruction()),
      /*buffer_assignment=*/nullptr, "dot_transpose", /*num_work_groups=*/1);
  EXPECT_TRUE(res.tiling_succeeded);
  ASSERT_OK(res.kernel.status());
  EXPECT_THAT(res.kernel->source().ToString(),
              HasSubstr("tensor<8x1x1x1x1x8xf32>"));
}

TEST_F(TiledFusionEmitterTest,
       HighRankMaskedXTileCompilationProducesRankInvariantCompactLlvmIr) {
  auto compile_and_count_instructions =
      [](int64_t rank, bool mask_all_active_axes) -> absl::StatusOr<int64_t> {
    std::vector<int64_t> memref_shape;
    std::vector<int64_t> tile_shape;
    std::vector<int64_t> strides(rank, 1);
    std::vector<std::string> offsets;
    memref_shape.reserve(rank);
    tile_shape.reserve(rank);
    offsets.reserve(rank);
    std::string maps;
    std::string apply_ops;
    int64_t num_active_masked = mask_all_active_axes ? 9 : 1;
    int64_t num_tiles = int64_t{1} << num_active_masked;
    for (int64_t d = 0; d < rank; ++d) {
      if (d < 9) {
        bool masked = d < num_active_masked;
        memref_shape.push_back(masked ? 3 : 2);
        tile_shape.push_back(2);
        if (masked) {
          int64_t div = int64_t{1} << (num_active_masked - 1 - d);
          absl::StrAppend(&maps, "#map", d,
                          " = #xla.indexing_map<\"(pid) -> (((pid floordiv ",
                          div, ") mod 2) * 2), domain: pid in [0, ",
                          num_tiles - 1, "]\">\n");
          absl::StrAppend(&apply_ops, "  %o", d, " = xla.apply_indexing #map",
                          d, "(%pid)\n");
          offsets.push_back(absl::StrCat("%o", d));
        } else {
          offsets.push_back("%c0");
        }
      } else {
        memref_shape.push_back(1);
        tile_shape.push_back(1);
        offsets.push_back("%c0");
      }
    }
    std::string memref_ty =
        absl::StrCat("memref<", absl::StrJoin(memref_shape, "x"), "xf32>");
    std::string tensor_ty =
        absl::StrCat("tensor<", absl::StrJoin(tile_shape, "x"), "xf32>");
    std::string tile_attr =
        absl::StrCat("[", absl::StrJoin(tile_shape, ", "), "]");
    std::string stride_attr =
        absl::StrCat("[", absl::StrJoin(strides, ", "), "]");
    std::string offset_list = absl::StrJoin(offsets, ", ");
    std::string ir = absl::Substitute(
        R"mlir(
$0
module @masked_rank_test {
  xtile.entry_func @kernel(%lhs: $1, %rhs: $1, %out: $1,
      %pid: index {xla.range = [0 : index, $2 : index]}) {
    %c0 = arith.constant 0 : index
$3
    %a = xtile.extract %lhs[$4] $5 $6 : $1 -> $7
    %b = xtile.extract %rhs[$4] $5 $6 : $1 -> $7
    %c = arith.addf %a, %b : $7
    xtile.insert %c into %out[$4] $5 $6 : $7 -> $1
    xtile.return
  }
}
)mlir",
        maps, memref_ty, num_tiles - 1, apply_ops, offset_list, tile_attr,
        stride_attr, tensor_ty);

    auto mlir_context = FusionCompiler::CreateContext();
    mlir::OwningOpRef<mlir::ModuleOp> module =
        mlir::parseSourceString<mlir::ModuleOp>(ir, mlir_context.get());
    if (!module) {
      return absl::InternalError("Failed to parse XTile module");
    }
    FusionCompiler::Options options;
    options.vector_width = 256;
    options.verification_level = 1;
    options.fast_min_max = false;
    FusionCompiler compiler(mlir_context.get(), std::move(options));
    llvm::LLVMContext llvm_context;
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<llvm::Module> llvm_module,
                          compiler.Compile(llvm_context, *module));
    return static_cast<int64_t>(llvm_module->getInstructionCount());
  };

  // Trailing unit dimensions collapse before unrolling and large masked
  // fallbacks stay rolled, so rank 9, rank 14, and rank 24 emit the same
  // compact kernel body (down from 25,926 instructions at rank 14).
  ASSERT_OK_AND_ASSIGN(int64_t single_masked_r9,
                       compile_and_count_instructions(9, false));
  ASSERT_OK_AND_ASSIGN(int64_t single_masked_r14,
                       compile_and_count_instructions(14, false));
  ASSERT_OK_AND_ASSIGN(int64_t single_masked_r24,
                       compile_and_count_instructions(24, false));
  EXPECT_LT(single_masked_r14, 5500);
  // Only the entry call-frame memref descriptor unpacking scales with rank
  // (3 buffers * (2 * extra_dims) instructions); the kernel body is invariant.
  EXPECT_LE(single_masked_r14 - single_masked_r9, 60);
  EXPECT_LE(single_masked_r24 - single_masked_r14, 100);

  // Rolling large multi-dimensional masked transfers keeps IR compact even when
  // all 9 active dimensions require masking, adding only O(active_rank) loop
  // and bounds instructions over the single-masked case.
  ASSERT_OK_AND_ASSIGN(int64_t all_masked_r14,
                       compile_and_count_instructions(14, true));
  ASSERT_OK_AND_ASSIGN(int64_t all_masked_r24,
                       compile_and_count_instructions(24, true));
  EXPECT_LT(all_masked_r14 - single_masked_r14, 500);
  EXPECT_LE(all_masked_r24 - all_masked_r14, 100);
}

TEST_F(TiledFusionEmitterTest,
       EmitsAndCompilesHighRankTransposeReshapeMaskedAndDotFusions) {
  auto emit_and_compile = [&](absl::string_view hlo, absl::string_view name,
                              int64_t num_work_groups =
                                  8) -> absl::StatusOr<std::string> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo));
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_cpu_prefer_vector_width(256);
    const auto* fusion = Cast<HloFusionInstruction>(
        module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult res =
        EmitTiledFusionKernel(*mlir_context, *fusion,
                              /*buffer_assignment=*/nullptr, name,
                              /*num_work_groups=*/num_work_groups);
    if (!res.tiling_succeeded) {
      return res.kernel.status();
    }
    ABSL_ASSIGN_OR_RETURN(auto kernel_def, std::move(res.kernel));
    std::string xtile_ir = kernel_def.source().ToString();
    FusionCompiler::Options options;
    options.vector_width = 256;
    options.verification_level = 1;
    FusionCompiler compiler(mlir_context.get(), std::move(options));
    ABSL_ASSIGN_OR_RETURN(auto llvm_source,
                          compiler.Compile(std::move(kernel_def).TakeSource()));
    (void)llvm_source;
    return xtile_ir;
  };

  // Rank-12 contraction-preparation bitcast+transpose fusion (JAX #35646 /
  // #35958).
  constexpr absl::string_view kRank12BitcastTranspose = R"hlo(
    HloModule rank12_bitcast_transpose
    fused_computation {
      p0 = f64[64,64] parameter(0)
      b0 = f64[2,2,2,2,2,2,2,2,2,2,2,2] bitcast(p0)
      t0 = f64[2,2,2,2,2,2,2,2,2,2,2,2] transpose(b0),
        dimensions={0,2,4,6,8,10,1,3,5,7,9,11}
      ROOT out = f64[64,64] bitcast(t0)
    }
    ENTRY main {
      p0 = f64[64,64] parameter(0)
      ROOT fusion = f64[64,64] fusion(p0), kind=kLoop, calls=fused_computation
    }
  )hlo";
  ASSERT_OK(emit_and_compile(kRank12BitcastTranspose, "rank12_bitcast"));

  // Rank-24 reverse transpose: picks [2, 1^22, 2] without enumerating 2^24.
  constexpr absl::string_view kRank24Transpose = R"hlo(
    HloModule rank24_transpose
    fused_computation {
      p0 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2] parameter(0)
      ROOT t = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2]
        transpose(p0),
        dimensions={23,22,21,20,19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0}
    }
    ENTRY main {
      p0 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2] parameter(0)
      ROOT fusion = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2]
        fusion(p0), kind=kLoop, calls=fused_computation
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(
      std::string r24_ir,
      emit_and_compile(kRank24Transpose, "rank24_transpose", 64));
  EXPECT_THAT(r24_ir,
              HasSubstr("tensor<2x1x1x1x1x1x1x1x1x1x1x1x1x1x1x1x1x1x1x1x1x1x1x2"
                        "xf32>"));

  // Rank-20 conflicting collapse->expand reshape.
  constexpr absl::string_view kRank20Reshape = R"hlo(
    HloModule rank20_reshape
    fused_computation {
      p0 = f32[2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3] parameter(0)
      r0 = f32[6,6,6,6,6,6,6,6,6,6] reshape(p0)
      n0 = f32[6,6,6,6,6,6,6,6,6,6] negate(r0)
      ROOT r1 = f32[3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2] reshape(n0)
    }
    ENTRY main {
      p0 = f32[2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3] parameter(0)
      ROOT fusion = f32[3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2]
        fusion(p0), kind=kLoop, calls=fused_computation
    }
  )hlo";
  ASSERT_OK(emit_and_compile(kRank20Reshape, "rank20_reshape"));

  // Rank-16 multi-stage chained reshape and transpose.
  constexpr absl::string_view kRank16Chained = R"hlo(
    HloModule rank16_chained
    fused_computation {
      p0 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2] parameter(0)
      r0 = f32[4,4,4,4,4,4,4,4] reshape(p0)
      t0 = f32[4,4,4,4,4,4,4,4] transpose(r0), dimensions={7,0,6,1,5,2,4,3}
      r1 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2] reshape(t0)
      t1 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2] transpose(r1),
        dimensions={15,13,11,9,7,5,3,1,14,12,10,8,6,4,2,0}
      r2 = f32[16,16,16,16] reshape(t1)
      ROOT out = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2] reshape(r2)
    }
    ENTRY main {
      p0 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2] parameter(0)
      ROOT fusion = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2]
        fusion(p0), kind=kLoop, calls=fused_computation
    }
  )hlo";
  ASSERT_OK(emit_and_compile(kRank16Chained, "rank16_chained"));

  // Rank-16 masked elementwise add.
  constexpr absl::string_view kRank16MaskedAdd = R"hlo(
    HloModule rank16_masked_add
    fused_computation {
      p0 = f32[3,2,2,2,2,2,2,2,2,1,1,1,1,1,1,3] parameter(0)
      p1 = f32[3,2,2,2,2,2,2,2,2,1,1,1,1,1,1,3] parameter(1)
      ROOT add = f32[3,2,2,2,2,2,2,2,2,1,1,1,1,1,1,3] add(p0, p1)
    }
    ENTRY main {
      p0 = f32[3,2,2,2,2,2,2,2,2,1,1,1,1,1,1,3] parameter(0)
      p1 = f32[3,2,2,2,2,2,2,2,2,1,1,1,1,1,1,3] parameter(1)
      ROOT fusion = f32[3,2,2,2,2,2,2,2,2,1,1,1,1,1,1,3]
        fusion(p0, p1), kind=kLoop, calls=fused_computation
    }
  )hlo";
  ASSERT_OK(emit_and_compile(kRank16MaskedAdd, "rank16_masked_add"));

  // Rank-16 batched dot (with and without transposed epilogue) and rank-12
  // batched GEMV.
  constexpr absl::string_view kRank16BatchedDot = R"hlo(
    HloModule rank16_batched_dot
    dot_comp {
      p0 = f32[2,1,2,1,1,1,1,1,1,1,1,1,1,2,16,32] parameter(0)
      p1 = f32[2,1,2,1,1,1,1,1,1,1,1,1,1,2,32,64] parameter(1)
      ROOT dot = f32[2,1,2,1,1,1,1,1,1,1,1,1,1,2,16,64] dot(p0, p1),
        lhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13},
        rhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13},
        lhs_contracting_dims={15}, rhs_contracting_dims={14}
    }
    ENTRY main {
      p0 = f32[2,1,2,1,1,1,1,1,1,1,1,1,1,2,16,32] parameter(0)
      p1 = f32[2,1,2,1,1,1,1,1,1,1,1,1,1,2,32,64] parameter(1)
      ROOT fusion = f32[2,1,2,1,1,1,1,1,1,1,1,1,1,2,16,64]
        fusion(p0, p1), kind=kLoop, calls=dot_comp
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::string dot16_ir,
                       emit_and_compile(kRank16BatchedDot, "rank16_dot"));
  EXPECT_THAT(dot16_ir,
              HasSubstr("tensor<1x1x1x1x1x1x1x1x1x1x1x1x1x1x8x8xf32>"));

  constexpr absl::string_view kRank16BatchedDotTranspose = R"hlo(
    HloModule rank16_batched_dot_transpose
    dot_comp {
      p0 = f32[2,1,2,1,1,1,1,1,1,1,1,1,1,2,16,32] parameter(0)
      p1 = f32[2,1,2,1,1,1,1,1,1,1,1,1,1,2,32,64] parameter(1)
      dot = f32[2,1,2,1,1,1,1,1,1,1,1,1,1,2,16,64] dot(p0, p1),
        lhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13},
        rhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13},
        lhs_contracting_dims={15}, rhs_contracting_dims={14}
      ROOT t = f32[64,2,1,2,1,1,1,1,1,1,1,1,1,1,2,16] transpose(dot),
        dimensions={15,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14}
    }
    ENTRY main {
      p0 = f32[2,1,2,1,1,1,1,1,1,1,1,1,1,2,16,32] parameter(0)
      p1 = f32[2,1,2,1,1,1,1,1,1,1,1,1,1,2,32,64] parameter(1)
      ROOT fusion = f32[64,2,1,2,1,1,1,1,1,1,1,1,1,1,2,16]
        fusion(p0, p1), kind=kLoop, calls=dot_comp
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(
      std::string dot16_t_ir,
      emit_and_compile(kRank16BatchedDotTranspose, "rank16_dot_t"));
  EXPECT_THAT(dot16_t_ir,
              HasSubstr("tensor<8x1x1x1x1x1x1x1x1x1x1x1x1x1x1x8xf32>"));

  constexpr absl::string_view kRank12BatchedGemv = R"hlo(
    HloModule rank12_batched_gemv
    gemv_comp {
      p0 = f32[2,1,2,1,1,1,1,1,1,2,32,16] parameter(0)
      p1 = f32[2,1,2,1,1,1,1,1,1,2,16] parameter(1)
      ROOT dot = f32[2,1,2,1,1,1,1,1,1,2,32] dot(p0, p1),
        lhs_batch_dims={0,1,2,3,4,5,6,7,8,9},
        rhs_batch_dims={0,1,2,3,4,5,6,7,8,9},
        lhs_contracting_dims={11}, rhs_contracting_dims={10}
    }
    ENTRY main {
      p0 = f32[2,1,2,1,1,1,1,1,1,2,32,16] parameter(0)
      p1 = f32[2,1,2,1,1,1,1,1,1,2,16] parameter(1)
      ROOT fusion = f32[2,1,2,1,1,1,1,1,1,2,32]
        fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )hlo";
  ASSERT_OK(emit_and_compile(kRank12BatchedGemv, "rank12_gemv"));
}

}  // namespace
}  // namespace cpu
}  // namespace xla
