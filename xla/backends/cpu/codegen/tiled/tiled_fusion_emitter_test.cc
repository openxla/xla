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

#include <memory>
#include <string>
#include <utility>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/codegen/fusion_compiler.h"
#include "xla/codegen/tiling/tiling_space.h"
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
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace cpu {
namespace {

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

struct PackedArithmeticCase {
  absl::string_view shape;
  absl::string_view llvm_type;
};

class PackedArithmeticTest
    : public TiledFusionEmitterTest,
      public ::testing::WithParamInterface<PackedArithmeticCase> {};

TEST_P(PackedArithmeticTest, PreservesContiguousLanesThroughLowering) {
  const auto& [shape, llvm_type] = GetParam();
  std::string hlo = absl::StrReplaceAll(R"hlo(
    fused_computation {
      p = SHAPE parameter(0)
      ROOT square = SHAPE multiply(p, p)
    }

    ENTRY main {
      p = SHAPE parameter(0)
      ROOT f = SHAPE fusion(p), kind=kLoop, calls=fused_computation
    }
  )hlo",
                                        {{"SHAPE", shape}});
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(hlo));
  hlo_module->mutable_config()
      .mutable_debug_options()
      .set_xla_cpu_prefer_vector_width(256);
  ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                       RunBufferAssignment(*hlo_module));
  auto fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  auto mlir_context = FusionCompiler::CreateContext();
  TiledEmissionResult result = EmitTiledFusionKernel(
      *mlir_context, *fusion, buffer_assignment.get(), "f",
      /*num_work_groups=*/1);
  ASSERT_OK(result.kernel.status());
  FusionCompiler compiler(mlir_context.get(), {.vector_width = 256});
  ASSERT_OK_AND_ASSIGN(
      auto kernel, compiler.Compile(std::move(*result.kernel).TakeSource()));
  EXPECT_THAT(kernel.ToString(),
              ::testing::ContainsRegex("fmul " + std::string(llvm_type)));
}

INSTANTIATE_TEST_SUITE_P(
    TileShapes, PackedArithmeticTest,
    ::testing::Values(
        PackedArithmeticCase{"f32[1025,1]{1,0}", "<8 x float>"},
        PackedArithmeticCase{"f64[1025,1]{1,0}", "<(4|8) x double>"},
        PackedArithmeticCase{"f32[1025,1,1]{2,1,0}", "<8 x float>"},
        PackedArithmeticCase{"f32[1,1025]{1,0}", "<8 x float>"},
        PackedArithmeticCase{"f32[1,1]{1,0}", "float"}));

}  // namespace
}  // namespace cpu
}  // namespace xla
