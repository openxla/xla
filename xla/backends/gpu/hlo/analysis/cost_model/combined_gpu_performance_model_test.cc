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

#include "xla/backends/gpu/hlo/analysis/cost_model/combined_gpu_performance_model.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "mlir/IR/MLIRContext.h"
#include "tsl/platform/platform.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/fusion_analysis_cache.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"

namespace xla {
namespace gpu {
namespace {

class CombinedGpuPerformanceModelTest : public HloHardwareIndependentTestBase {
 public:
  CombinedGpuPerformanceModelTest() : analysis_(options_, device_info_) {
    options_.count_multiple_input_accesses = true;
    RegisterSymbolicExprStorage(&mlir_context_);
  }

  mlir::MLIRContext mlir_context_;
  GpuHloCostAnalysis::Options options_;
  se::DeviceDescription device_info_{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  HloFusionAnalysisCache fusion_analysis_cache_{device_info_};
  GpuHloCostAnalysis analysis_;
  CombinedGpuPerformanceModel model_{
      device_info_, fusion_analysis_cache_, mlir_context_,
      [](const Shape& shape) { return ShapeUtil::ByteSizeOf(shape); },
      /*enable_same_shape_multi_output_fusion=*/false};
};

TEST_F(CombinedGpuPerformanceModelTest,
       ReturnsGpuPerformanceModelResultForNonTritonFusion) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module
    ENTRY entry_computation {
      p0 = f32[1024] parameter(0)
      p1 = f32[1024] parameter(1)
      ROOT add = f32[1024] add(p0, p1)
    }
  )")
                    .value();
  HloInstruction* add = module->entry_computation()->root_instruction();
  ASSERT_OK(add->Accept(&analysis_));
  GpuPerformanceModelCache reference_cache;
  GpuPerformanceModel reference_model(device_info_, fusion_analysis_cache_,
                                      reference_cache);
  const EstimateRunTimeData expected_result =
      reference_model.EstimateRunTimeForInstruction(add, &analysis_);

  auto result = model_.EstimateRunTimeForInstruction(add, &analysis_);
  ASSERT_OK(result.status());
  EXPECT_EQ(result->flops, expected_result.flops);
  EXPECT_EQ(result->bytes_read, expected_result.bytes_read);
  EXPECT_EQ(result->bytes_written, expected_result.bytes_written);
  EXPECT_EQ(result->read_time, expected_result.read_time);
  EXPECT_EQ(result->write_time, expected_result.write_time);
  EXPECT_EQ(result->compute_time, expected_result.compute_time);
  EXPECT_EQ(result->exec_time, expected_result.exec_time);
}

// TODO: b/493907020 Remove this after removing from GpuPerformanceModel.
TEST_F(CombinedGpuPerformanceModelTest,
       EstimateRunTimesMatchesGpuPerformanceModel) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module
    ENTRY entry_computation {
      p0 = f32[1024] parameter(0)
      p1 = f32[1024] parameter(1)
      add = f32[1024] add(p0, p1)
      ROOT exp = f32[1024] exponential(add)
    }
  )")
                    .value();
  HloInstruction* add =
      module->entry_computation()->root_instruction()->mutable_operand(0);
  HloInstruction* exp = module->entry_computation()->root_instruction();
  ASSERT_OK(module->entry_computation()->Accept(&analysis_));
  GpuPerformanceModelCache cache;
  GpuPerformanceModel standalone_model(device_info_, fusion_analysis_cache_,
                                       cache);
  standalone_model.EstimateRunTimeForInstruction(add, &analysis_);
  standalone_model.EstimateRunTimeForInstruction(exp, &analysis_);
  auto expected = standalone_model.EstimateRunTimes(add, &analysis_, {exp});

  auto result = model_.EstimateRunTimes(add, &analysis_, {exp});

  ASSERT_OK(result.status());
  EXPECT_EQ(result->time_unfused, expected.time_unfused);
  EXPECT_EQ(result->time_fused, expected.time_fused);
}

// TODO: b/493907020 Remove this after removing from GpuPerformanceModel.
TEST_F(CombinedGpuPerformanceModelTest,
       EstimateRunTimesForMultiOutputMatchesGpuPerformanceModel) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module
    ENTRY entry_computation {
      p0 = f32[1024] parameter(0)
      p1 = f32[1024] parameter(1)
      add = f32[1024] add(p0, p1)
      exp = f32[1024] exponential(add)
      ROOT tuple = (f32[1024], f32[1024]) tuple(add, exp)
    }
  )")
                    .value();
  HloInstruction* add =
      module->entry_computation()->root_instruction()->mutable_operand(0);
  HloInstruction* exp =
      module->entry_computation()->root_instruction()->mutable_operand(1);
  ASSERT_OK(module->entry_computation()->Accept(&analysis_));
  GpuPerformanceModelCache cache;
  GpuPerformanceModel standalone_model(device_info_, fusion_analysis_cache_,
                                       cache);
  auto expected = standalone_model.EstimateRunTimesForMultiOutputFusion(
      add, exp, &analysis_);

  auto result = model_.EstimateRunTimesForMultiOutput(add, exp, &analysis_);

  ASSERT_OK(result.status());
  EXPECT_EQ(result->time_unfused, expected.time_unfused);
  EXPECT_EQ(result->time_fused, expected.time_fused);
}

TEST_F(CombinedGpuPerformanceModelTest, CachesResults) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module
    ENTRY entry_computation {
      p0 = f32[1024] parameter(0)
      p1 = f32[1024] parameter(1)
      ROOT add = f32[1024] add(p0, p1)
    }
  )")
                    .value();
  HloInstruction* add = module->entry_computation()->root_instruction();
  ASSERT_OK(add->Accept(&analysis_));
  EXPECT_FALSE(model_.GetCache().Get(*add).has_value());

  auto result = model_.EstimateRunTimeForInstruction(add, &analysis_);

  ASSERT_OK(result.status());
  EXPECT_TRUE(model_.GetCache().Get(*add).has_value());
  EXPECT_EQ(model_.GetCache().Get(*add)->exec_time, result->exec_time);
}

TEST_F(CombinedGpuPerformanceModelTest, InvalidatesCache) {
  auto module = ParseAndReturnVerifiedModule(R"(
    HloModule test_module
    ENTRY entry_computation {
      p0 = f32[1024] parameter(0)
      p1 = f32[1024] parameter(1)
      ROOT add = f32[1024] add(p0, p1)
    }
  )")
                    .value();
  HloInstruction* add = module->entry_computation()->root_instruction();
  ASSERT_OK(add->Accept(&analysis_));
  ASSERT_OK(model_.EstimateRunTimeForInstruction(add, &analysis_).status());
  EXPECT_TRUE(model_.GetCache().Get(*add).has_value());

  model_.Invalidate(*add);

  EXPECT_FALSE(model_.GetCache().Get(*add).has_value());
}

constexpr absl::string_view kSingleOutputTritonFusionHlo = R"(
  HloModule test_module

  fused_computation {
    p0 = f32[1024] parameter(0)
    p1 = f32[1024] parameter(1)
    ROOT add = f32[1024] add(p0, p1)
  }

  ENTRY entry_computation {
    p0 = f32[1024] parameter(0)
    p1 = f32[1024] parameter(1)
    ROOT fusion = f32[1024] fusion(p0, p1), kind=kCustom,
      calls=fused_computation,
      backend_config={"fusion_backend_config":{"kind":"__triton",
        "block_level_fusion_config":{"output_tiles":[{"sizes":["128"]}],
        "num_warps":"1","num_ctas":"1","num_stages":"1"}}}
  }
)";

TEST_F(CombinedGpuPerformanceModelTest,
       StoreTritonRunTimeIfUnchangedHitsCacheWithoutRecompute) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kSingleOutputTritonFusionHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  ASSERT_OK(module->entry_computation()->Accept(&analysis_));

  CombinedGpuPerformanceModel reference_model(
      device_info_, fusion_analysis_cache_, mlir_context_,
      [](const Shape& shape) { return ShapeUtil::ByteSizeOf(shape); },
      /*enable_same_shape_multi_output_fusion=*/false);
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData expected,
      reference_model.EstimateRunTimeForInstruction(fusion, &analysis_));
  ASSERT_GT(expected.exec_time, absl::ZeroDuration());

  EXPECT_THAT(model_.StoreTritonRunTimeIfUnchanged(
                  *fusion, expected, /*expected_output_count=*/1,
                  fusion->backend_config_content_id()),
              absl_testing::IsOkAndHolds(true));
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData actual,
      model_.EstimateRunTimeForInstruction(fusion, &analysis_));
  EXPECT_EQ(actual, expected);
  EXPECT_EQ(model_.triton_instruction_estimate_count(), 0);
}

TEST_F(CombinedGpuPerformanceModelTest,
       EstimateRunTimeForInstructionCountsCacheMissesAndInvalidation) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kSingleOutputTritonFusionHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  ASSERT_OK(module->entry_computation()->Accept(&analysis_));

  EXPECT_EQ(model_.triton_instruction_estimate_count(), 0);
  ASSERT_OK(model_.EstimateRunTimeForInstruction(fusion, &analysis_));
  EXPECT_EQ(model_.triton_instruction_estimate_count(), 1);

  // Cache hit does not increment the miss counter.
  ASSERT_OK(model_.EstimateRunTimeForInstruction(fusion, &analysis_));
  EXPECT_EQ(model_.triton_instruction_estimate_count(), 1);

  model_.Invalidate(*fusion);
  ASSERT_OK(model_.EstimateRunTimeForInstruction(fusion, &analysis_));
  EXPECT_EQ(model_.triton_instruction_estimate_count(), 2);
}

TEST_F(CombinedGpuPerformanceModelTest,
       StoreTritonRunTimeIfUnchangedRejectsNonTritonAndMismatches) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> loop_module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule loop_module

    fused_computation {
      p0 = f32[1024] parameter(0)
      p1 = f32[1024] parameter(1)
      ROOT add = f32[1024] add(p0, p1)
    }

    ENTRY entry_computation {
      p0 = f32[1024] parameter(0)
      p1 = f32[1024] parameter(1)
      ROOT fusion = f32[1024] fusion(p0, p1), kind=kLoop,
        calls=fused_computation
    }
  )"));
  HloInstruction* loop_fusion =
      loop_module->entry_computation()->root_instruction();
  GpuHloCostAnalysis loop_analysis(options_, device_info_);
  ASSERT_OK(loop_module->entry_computation()->Accept(&loop_analysis));

  EXPECT_THAT(model_.StoreTritonRunTimeIfUnchanged(
                  *loop_fusion, EstimateRunTimeData::Zero(),
                  /*expected_output_count=*/1,
                  loop_fusion->backend_config_content_id()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_FALSE(model_.GetCache().Get(*loop_fusion).has_value());
  ASSERT_OK(model_.EstimateRunTimeForInstruction(loop_fusion, &loop_analysis));
  EXPECT_EQ(model_.triton_instruction_estimate_count(), 0);
  // `HloFusionAnalysisCache` keys on per-module instruction unique IDs, so
  // clear it before parsing a second module in the same test.
  fusion_analysis_cache_.Clear();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> triton_module,
      ParseAndReturnVerifiedModule(kSingleOutputTritonFusionHlo));
  HloInstruction* triton_fusion =
      triton_module->entry_computation()->root_instruction();
  ASSERT_OK(triton_module->entry_computation()->Accept(&analysis_));

  // Mismatched output count returns false before debug verification.
  EXPECT_THAT(model_.StoreTritonRunTimeIfUnchanged(
                  *triton_fusion, EstimateRunTimeData::Zero(),
                  /*expected_output_count=*/2,
                  triton_fusion->backend_config_content_id()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_FALSE(model_.GetCache().Get(*triton_fusion).has_value());
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData computed_after_output_mismatch,
      model_.EstimateRunTimeForInstruction(triton_fusion, &analysis_));
  EXPECT_GT(computed_after_output_mismatch.exec_time, absl::ZeroDuration());
  EXPECT_EQ(model_.triton_instruction_estimate_count(), 1);

  // Mismatched backend config content ID returns false before debug
  // verification.
  CombinedGpuPerformanceModel config_mismatch_model(
      device_info_, fusion_analysis_cache_, mlir_context_,
      [](const Shape& shape) { return ShapeUtil::ByteSizeOf(shape); },
      /*enable_same_shape_multi_output_fusion=*/false);
  EXPECT_THAT(config_mismatch_model.StoreTritonRunTimeIfUnchanged(
                  *triton_fusion, EstimateRunTimeData::Zero(),
                  /*expected_output_count=*/1,
                  triton_fusion->backend_config_content_id() + 1),
              absl_testing::IsOkAndHolds(false));
  EXPECT_FALSE(
      config_mismatch_model.GetCache().Get(*triton_fusion).has_value());
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData computed_after_config_mismatch,
                       config_mismatch_model.EstimateRunTimeForInstruction(
                           triton_fusion, &analysis_));
  EXPECT_GT(computed_after_config_mismatch.exec_time, absl::ZeroDuration());
  EXPECT_EQ(config_mismatch_model.triton_instruction_estimate_count(), 1);
}

TEST_F(CombinedGpuPerformanceModelTest,
       StoreTritonRunTimeIfUnchangedVerifiesAgainstUncachedInDebugBuilds) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kSingleOutputTritonFusionHlo));
  HloInstruction* triton_fusion =
      module->entry_computation()->root_instruction();
  ASSERT_OK(module->entry_computation()->Accept(&analysis_));

  // Pre-populate the cache with the bogus zero estimate to prove that debug
  // verification bypasses `cache_` and checks against an uncached estimate.
  model_.GetCache().Set(*triton_fusion, EstimateRunTimeData::Zero());

  if constexpr (tsl::kIsDebugBuild) {
    EXPECT_DEATH((void)model_.StoreTritonRunTimeIfUnchanged(
                     *triton_fusion, EstimateRunTimeData::Zero(),
                     /*expected_output_count=*/1,
                     triton_fusion->backend_config_content_id()),
                 "Reused Triton EstimateRunTimeData diverged");
  } else {
    EXPECT_THAT(model_.StoreTritonRunTimeIfUnchanged(
                    *triton_fusion, EstimateRunTimeData::Zero(),
                    /*expected_output_count=*/1,
                    triton_fusion->backend_config_content_id()),
                absl_testing::IsOkAndHolds(true));
  }
}

}  // namespace
}  // namespace gpu
}  // namespace xla
