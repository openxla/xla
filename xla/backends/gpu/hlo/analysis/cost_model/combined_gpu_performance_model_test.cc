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

#include <memory>
#include <optional>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/fusion_analysis_cache.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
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

  struct AddExpModule {
    std::unique_ptr<VerifiedHloModule> module;
    HloInstruction* add = nullptr;
    HloInstruction* exp = nullptr;
  };

  struct ExpectedRunTimes {
    CombinedGpuPerformanceModel::RunTimes single;
    CombinedGpuPerformanceModel::RunTimes multi;
    absl::Duration single_fusion;
    absl::Duration multi_fusion;
  };

  static constexpr absl::string_view kAddExpTupleHlo = R"hlo(
HloModule test_module

ENTRY entry_computation {
  p0 = f32[10000000] parameter(0)
  p1 = f32[10000000] parameter(1)
  add = f32[10000000] add(p0, p1)
  exp = f32[10000000] exponential(add)
  ROOT tuple = (f32[10000000], f32[10000000]) tuple(add, exp)
})hlo";

  void InitAddExpModule(AddExpModule& result) {
    ASSERT_OK_AND_ASSIGN(result.module,
                         ParseAndReturnVerifiedModule(kAddExpTupleHlo));
    result.add =
        result.module->entry_computation()->GetInstructionWithName("add");
    result.exp =
        result.module->entry_computation()->GetInstructionWithName("exp");
    ASSERT_NE(result.add, nullptr);
    ASSERT_NE(result.exp, nullptr);
    ASSERT_OK(result.module->entry_computation()->Accept(&analysis_));
  }

  CombinedGpuPerformanceModel MakeFreshModel() {
    return CombinedGpuPerformanceModel(
        device_info_, fusion_analysis_cache_, mlir_context_,
        [](const Shape& shape) { return ShapeUtil::ByteSizeOf(shape); },
        /*enable_same_shape_multi_output_fusion=*/false);
  }

  void ComputeExpectedRunTimes(const AddExpModule& m, ExpectedRunTimes& out) {
    CombinedGpuPerformanceModel fresh_single = MakeFreshModel();
    CombinedGpuPerformanceModel fresh_multi = MakeFreshModel();
    ASSERT_OK_AND_ASSIGN(
        out.single, fresh_single.EstimateRunTimes(m.add, &analysis_, {m.exp}));
    ASSERT_OK_AND_ASSIGN(out.multi, fresh_multi.EstimateRunTimesForMultiOutput(
                                        m.add, m.exp, &analysis_));
    ASSERT_GT(out.multi.time_fused, out.single.time_fused);
    out.single_fusion =
        out.single.time_fused - GpuPerformanceModelBase::kKernelLaunchOverhead;
    out.multi_fusion =
        out.multi.time_fused - GpuPerformanceModelBase::kKernelLaunchOverhead;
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

TEST_F(CombinedGpuPerformanceModelTest,
       SingleOutputThenMultiOutputDoNotCollideInCache) {
  AddExpModule m;
  ASSERT_NO_FATAL_FAILURE(InitAddExpModule(m));
  ExpectedRunTimes expected;
  ASSERT_NO_FATAL_FAILURE(ComputeExpectedRunTimes(m, expected));

  using RunTimes = CombinedGpuPerformanceModel::RunTimes;
  using FusionOutputKind = GpuPerformanceModelCache::FusionOutputKind;

  ASSERT_OK_AND_ASSIGN(RunTimes single_first,
                       model_.EstimateRunTimes(m.add, &analysis_, {m.exp}));
  EXPECT_EQ(single_first.time_fused, expected.single.time_fused);
  EXPECT_EQ(single_first.time_unfused, expected.single.time_unfused);
  EXPECT_EQ(model_.GetCache().Get(*m.add, *m.exp), expected.single_fusion);
  EXPECT_EQ(
      model_.GetCache().Get(*m.add, *m.exp, FusionOutputKind::kMultiOutput),
      std::nullopt);

  ASSERT_OK_AND_ASSIGN(
      RunTimes multi_after_single,
      model_.EstimateRunTimesForMultiOutput(m.add, m.exp, &analysis_));
  EXPECT_EQ(multi_after_single.time_fused, expected.multi.time_fused);
  EXPECT_EQ(multi_after_single.time_unfused, expected.multi.time_unfused);
  EXPECT_EQ(model_.GetCache().Get(*m.add, *m.exp), expected.single_fusion);
  EXPECT_EQ(
      model_.GetCache().Get(*m.add, *m.exp, FusionOutputKind::kMultiOutput),
      expected.multi_fusion);

  ASSERT_OK_AND_ASSIGN(
      RunTimes multi_cached,
      model_.EstimateRunTimesForMultiOutput(m.add, m.exp, &analysis_));
  EXPECT_EQ(multi_cached.time_fused, expected.multi.time_fused);
  ASSERT_OK_AND_ASSIGN(RunTimes single_still_intact,
                       model_.EstimateRunTimes(m.add, &analysis_, {m.exp}));
  EXPECT_EQ(single_still_intact.time_fused, expected.single.time_fused);
}

TEST_F(CombinedGpuPerformanceModelTest,
       InvalidateClearsBothSlotsAndAllowsReverseOrder) {
  AddExpModule m;
  ASSERT_NO_FATAL_FAILURE(InitAddExpModule(m));
  ExpectedRunTimes expected;
  ASSERT_NO_FATAL_FAILURE(ComputeExpectedRunTimes(m, expected));

  using RunTimes = CombinedGpuPerformanceModel::RunTimes;
  using FusionOutputKind = GpuPerformanceModelCache::FusionOutputKind;

  model_.GetCache().Set(*m.add, *m.exp, absl::Microseconds(111));
  model_.GetCache().Set(*m.add, *m.exp, absl::Microseconds(222),
                        FusionOutputKind::kMultiOutput);

  model_.Invalidate(*m.add);
  ASSERT_EQ(model_.GetCache().Get(*m.add, *m.exp), std::nullopt);
  ASSERT_EQ(
      model_.GetCache().Get(*m.add, *m.exp, FusionOutputKind::kMultiOutput),
      std::nullopt);

  ASSERT_OK_AND_ASSIGN(
      RunTimes multi_first,
      model_.EstimateRunTimesForMultiOutput(m.add, m.exp, &analysis_));
  EXPECT_EQ(multi_first.time_fused, expected.multi.time_fused);
  EXPECT_EQ(
      model_.GetCache().Get(*m.add, *m.exp, FusionOutputKind::kMultiOutput),
      expected.multi_fusion);
  EXPECT_EQ(model_.GetCache().Get(*m.add, *m.exp), std::nullopt);

  ASSERT_OK_AND_ASSIGN(RunTimes single_after_multi,
                       model_.EstimateRunTimes(m.add, &analysis_, {m.exp}));
  EXPECT_EQ(single_after_multi.time_fused, expected.single.time_fused);
  EXPECT_EQ(model_.GetCache().Get(*m.add, *m.exp), expected.single_fusion);
  EXPECT_EQ(
      model_.GetCache().Get(*m.add, *m.exp, FusionOutputKind::kMultiOutput),
      expected.multi_fusion);
}

TEST_F(CombinedGpuPerformanceModelTest,
       PreSeededSingleAndMultiOutputEntriesDoNotCollide) {
  AddExpModule m;
  ASSERT_NO_FATAL_FAILURE(InitAddExpModule(m));

  // Pre-seeded multi-output returns seeded + kKernelLaunchOverhead (no double
  // side-write charge) while single-output reads its own slot.
  constexpr absl::Duration kSeededSingle = absl::Microseconds(111);
  constexpr absl::Duration kSeededMulti = absl::Microseconds(222);
  model_.GetCache().Set(*m.add, *m.exp, kSeededSingle);
  model_.GetCache().Set(
      *m.add, *m.exp, kSeededMulti,
      GpuPerformanceModelCache::FusionOutputKind::kMultiOutput);

  ASSERT_OK_AND_ASSIGN(
      CombinedGpuPerformanceModel::RunTimes seeded_multi,
      model_.EstimateRunTimesForMultiOutput(m.add, m.exp, &analysis_));
  EXPECT_EQ(seeded_multi.time_fused,
            kSeededMulti + GpuPerformanceModelBase::kKernelLaunchOverhead);
  ASSERT_OK_AND_ASSIGN(CombinedGpuPerformanceModel::RunTimes seeded_single,
                       model_.EstimateRunTimes(m.add, &analysis_, {m.exp}));
  EXPECT_EQ(seeded_single.time_fused,
            kSeededSingle + GpuPerformanceModelBase::kKernelLaunchOverhead);
}

}  // namespace
}  // namespace gpu
}  // namespace xla
