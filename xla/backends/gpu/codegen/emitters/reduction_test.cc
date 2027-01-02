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
#include "xla/backends/gpu/codegen/emitters/reduction.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"

namespace xla::gpu {
namespace {

using ReductionFusionTest = HloHardwareIndependentTestBase;

TEST_F(ReductionFusionTest, SmallColumnReductionUsesBlockIdxYWhenGridIsSplit) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    add {
      lhs = s8[] parameter(0)
      rhs = s8[] parameter(1)
      ROOT out = s8[] add(lhs, rhs)
    }

    fused_computation {
      p0 = s8[33554432,256,8]{2,1,0} parameter(0)
      c0 = s8[] constant(0)
      ROOT r = s8[33554432,8]{1,0} reduce(p0, c0), dimensions={1}, to_apply=add
    }

    ENTRY main {
      p0 = s8[33554432,256,8]{2,1,0} parameter(0)
      ROOT fusion = s8[33554432,8]{1,0} fusion(p0), kind=kInput, calls=fused_computation
    })"));

  se::DeviceDescription device_info = TestGpuDeviceInfo::AMDMI300DeviceInfo();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info);
  std::unique_ptr<ReductionFusion> emitter = CreateReductionFusion(analysis);
  ASSERT_NE(dynamic_cast<const SmallColumnReductionFusion*>(emitter.get()),
            nullptr);

  const auto blocks = emitter->launch_dimensions().block_counts();
  ASSERT_GT(blocks.y, 1);

  SymbolicExprContext ctx;
  auto zero = CreateSymbolicConstant(0, &ctx);
  auto one = CreateSymbolicConstant(1, &ctx);
  // (th_x, th_y, th_z, bl_x, bl_y, bl_z) = (0, 0, 0, 0, 1, 0)
  std::vector<SymbolicExpr> dim_vals = {zero, zero, zero, zero, one, zero};

  std::optional<IndexingMap> output_map =
      emitter->ComputeThreadIdToOutputIndexing(/*root_index=*/0, &ctx);
  ASSERT_TRUE(output_map.has_value());
  std::vector<SymbolicExpr> output_sym_vals(output_map->GetSymbolCount(), zero);
  EXPECT_EQ(output_map->Evaluate(dim_vals, output_sym_vals)[0],
            static_cast<int64_t>(blocks.x));

  std::optional<std::vector<IndexingMap>> input_maps =
      emitter->ComputeThreadIdToInputIndexing(/*root_index=*/0, &ctx);
  ASSERT_TRUE(input_maps.has_value());
  ASSERT_FALSE(input_maps->empty());
  std::vector<SymbolicExpr> input_sym_vals((*input_maps)[0].GetSymbolCount(),
                                           zero);
  EXPECT_EQ((*input_maps)[0].Evaluate(dim_vals, input_sym_vals)[0],
            static_cast<int64_t>(blocks.x));
}

}  // namespace
}  // namespace xla::gpu
