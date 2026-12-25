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

#include "xla/backends/gpu/hlo/transforms/topk_rewriter_triton.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"  // IWYU pragma: keep
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/transforms/topk_specializer.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/expanders/comparison_expander.h"
#include "xla/hlo/transforms/simplifiers/algebraic_simplifier.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

class TopKRewriterTritonTest : public HloHardwareIndependentTestBase {
 protected:
  TopKRewriterTritonTest() { RegisterSymbolicExprStorage(&mlir_context_); }

  std::unique_ptr<HloModule> ParseCall(
      absl::string_view type, absl::string_view input, absl::string_view values,
      absl::string_view indices,
      absl::string_view comparison = "direction=GT, order=TOTAL",
      bool enable = true, absl::string_view layout = "",
      absl::string_view config = "") {
    std::string hlo = absl::Substitute(R"(
HloModule topk

compare {
  lhs = $0[] parameter(0)
  rhs = $0[] parameter(1)
  i = s32[] parameter(2)
  j = s32[] parameter(3)
  ROOT cmp = pred[] compare(lhs, rhs), $4
}

ENTRY main {
  x = $0[$1]$5 parameter(0)
  ROOT topk = ($0[$2], s32[$3]) custom-call(x),
    custom_call_target="TopK", to_apply=compare, backend_config="$6"
})",
                                       type, input, values, indices, comparison,
                                       layout, config);
    std::unique_ptr<VerifiedHloModule> module =
        ParseAndReturnVerifiedModule(hlo).value();
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_gpu_experimental_enable_triton_topk(enable);
    return module;
  }

  std::unique_ptr<HloModule> ParseTopK(int64_t rows, int64_t n, int64_t k,
                                       bool enable = true,
                                       absl::string_view input_layout = "{1,0}",
                                       absl::string_view config = "") {
    const std::string out = absl::StrCat(rows, ",", k);
    return ParseCall("f32", absl::StrCat(rows, ",", n), out, out,
                     "direction=GT, order=TOTAL", enable, input_layout, config);
  }

  absl::StatusOr<bool> Rewrite(HloModule* module) {
    TopKRewriterTriton rewriter(device_info_, HloCostAnalysis::DefaultShapeSize,
                                &mlir_context_);
    return rewriter.Run(module);
  }

  se::DeviceDescription device_info_{TestGpuDeviceInfo::AMDMI300DeviceInfo()};
  mlir::MLIRContext mlir_context_;
};

TEST_F(TopKRewriterTritonTest, CandidateIsRewrittenToTritonFusion) {
  std::unique_ptr<HloModule> module = ParseTopK(512, 1000, 8);
  ASSERT_OK_AND_ASSIGN(bool changed, Rewrite(module.get()));
  EXPECT_TRUE(changed);

  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig backend_config,
                       fusion->backend_config<GpuBackendConfig>());
  const FusionBackendConfig& fusion_config =
      backend_config.fusion_backend_config();
  EXPECT_EQ(fusion_config.kind(), "__triton");
  // Values and indices share one tile, and the `k` dimension is one tile.
  ASSERT_EQ(fusion_config.block_level_fusion_config().output_tiles_size(), 2);
  for (const auto& tile :
       fusion_config.block_level_fusion_config().output_tiles()) {
    ASSERT_EQ(tile.sizes_size(), 2);
    EXPECT_EQ(
        tile.sizes(0),
        fusion_config.block_level_fusion_config().output_tiles(0).sizes(0));
    EXPECT_GE(tile.sizes(1), 8);
  }

  const HloInstruction* root = fusion->fused_expression_root();
  ASSERT_EQ(root->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(root->get_frontend_attribute(kDisableTupleSimplifierAttribute),
            "true");
  const auto* topk = DynCast<HloTopKInstruction>(root->operand(0)->operand(0));
  ASSERT_NE(topk, nullptr);
  EXPECT_EQ(topk->k(), 8);
  EXPECT_TRUE(topk->largest());
  EXPECT_TRUE(topk->is_stable());
  EXPECT_EQ(root->operand(1)->operand(0), topk);
}

TEST_F(TopKRewriterTritonTest, PreservesMetadataAndControlDependencies) {
  std::unique_ptr<HloModule> module = ParseTopK(16, 256, 4);
  HloComputation* entry = module->entry_computation();
  HloInstruction* call = entry->root_instruction();
  OpMetadata metadata;
  metadata.set_op_name("scores/top_k");
  call->set_metadata(metadata);

  HloInstruction* before = entry->AddInstruction(HloInstruction::CreateToken());
  HloInstruction* after = entry->AddInstruction(HloInstruction::CreateToken());
  ASSERT_OK(before->AddControlDependencyTo(call));
  ASSERT_OK(call->AddControlDependencyTo(after));

  ASSERT_THAT(Rewrite(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion = entry->root_instruction();
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(fusion->metadata().op_name(), metadata.op_name());
  EXPECT_THAT(fusion->control_predecessors(), ::testing::ElementsAre(before));
  EXPECT_THAT(fusion->control_successors(), ::testing::ElementsAre(after));
  EXPECT_THAT(before->control_successors(), ::testing::ElementsAre(fusion));
  EXPECT_THAT(after->control_predecessors(), ::testing::ElementsAre(fusion));
}

TEST_F(TopKRewriterTritonTest, UnstableTopKKeepsItsStability) {
  std::unique_ptr<HloModule> module =
      ParseTopK(16, 256, 4, /*enable=*/true, "{1,0}", R"({is_stable = false})");
  ASSERT_OK_AND_ASSIGN(bool changed, Rewrite(module.get()));
  ASSERT_TRUE(changed);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  EXPECT_FALSE(Cast<HloTopKInstruction>(
                   fusion->fused_expression_root()->operand(0)->operand(0))
                   ->is_stable());
}

TEST_F(TopKRewriterTritonTest, ChecksCustomCallShapesAndComparator) {
  auto check = [&](absl::string_view input, absl::string_view values,
                   absl::string_view indices, absl::string_view comparison,
                   bool expected) {
    SCOPED_TRACE(
        absl::StrCat(input, " -> ", values, ", ", indices, " ", comparison));
    auto module = ParseCall("f32", input, values, indices, comparison);
    EXPECT_EQ(
        IsTritonTopKCandidate(*module->entry_computation()->root_instruction(),
                              device_info_),
        expected);
  };
  constexpr absl::string_view kGt = "direction=GT, order=TOTAL";
  check("4,<=1000", "4,4", "4,4", kGt, false);
  check("<=4,1000", "<=4,4", "<=4,4", kGt, false);
  check("4,1000", "4,<=4", "4,<=4", kGt, false);
  check("4,1000", "4,4", "4,8", kGt, false);
  check("4,1000", "2,4", "2,4", kGt, false);
  check("8,25,4000", "8,20,8", "8,20,8", kGt, false);
  check("8,25,4000", "8,25,8", "8,25,8", kGt, true);
  check("16,1024", "16,200", "16,200", kGt, false);  // k above 128
  check("4,1000", "4,4", "4,4", "direction=LT, order=TOTAL", false);
  check("4,1000", "4,4", "4,4", "direction=GT, order=PARTIAL", false);
}

TEST_F(TopKRewriterTritonTest, RejectsEmptyBatchesBeforeTiling) {
  auto check = [&](absl::string_view input, absl::string_view output) {
    SCOPED_TRACE(input);
    auto module = ParseCall("f32", input, output, output);
    const HloInstruction* topk =
        module->entry_computation()->root_instruction();
    EXPECT_FALSE(IsTritonTopKCandidate(*topk, device_info_));
    EXPECT_THAT(Rewrite(module.get()), IsOkAndHolds(false));
  };
  check("0,8192", "0,16");
  check("4,0,8192", "4,0,16");

  auto nonempty = ParseTopK(1, 8192, 16);
  EXPECT_TRUE(IsTritonTopKCandidate(
      *nonempty->entry_computation()->root_instruction(), device_info_));
}

TEST_F(TopKRewriterTritonTest, RequiresOneBlockPerRowToFitTheGrid) {
  // A larger tile could fit the smaller grid, but we conservatively require
  // the one-row candidate to be feasible before skipping decomposition.
  for (int64_t limit : {127, 128}) {
    SCOPED_TRACE(limit);
    device_info_.set_block_dim_limit_x(limit);
    auto module = ParseCall("f32", "8,16,512", "8,16,16", "8,16,16");
    const auto* topk = module->entry_computation()->root_instruction();
    EXPECT_EQ(IsTritonTopKCandidate(*topk, device_info_), limit == 128);
    EXPECT_THAT(Rewrite(module.get()), IsOkAndHolds(limit == 128));
  }
}

TEST_F(TopKRewriterTritonTest, ChecksPaddedRowAgainstRegisterBudget) {
  // The model charges one 32-bit register per BF16 element. The padded
  // width is 2048, exactly 40% of 5120.
  for (int64_t limit : {5119, 5120}) {
    SCOPED_TRACE(limit);
    device_info_.set_registers_per_block_limit(limit);
    auto module = ParseCall("bf16", "7,1025", "7,17", "7,17");
    const auto* topk = module->entry_computation()->root_instruction();
    EXPECT_EQ(IsTritonTopKCandidate(*topk, device_info_), limit == 5120);
    EXPECT_THAT(Rewrite(module.get()), IsOkAndHolds(limit == 5120));
  }
}

TEST_F(TopKRewriterTritonTest, RejectsMissingComparator) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule topk
ENTRY main {
  x = f32[4] parameter(0)
  ROOT topk = (f32[2], s32[2]) custom-call(x), custom_call_target="TopK"
})"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_triton_topk(true);
  EXPECT_FALSE(IsTritonTopKCandidate(
      *module->entry_computation()->root_instruction(), device_info_));
  EXPECT_THAT(Rewrite(module.get()), IsOkAndHolds(false));
}

// The decomposer sees the expanded comparator, the rewriter its bitcast form.
TEST_F(TopKRewriterTritonTest, RewritesComparatorFormsOfThePipeline) {
  auto module = ParseTopK(4, 1000, 4);
  const HloInstruction* topk = module->entry_computation()->root_instruction();
  ASSERT_THAT(ComparisonExpander().Run(module.get()), IsOkAndHolds(true));
  EXPECT_TRUE(IsTritonTopKCandidate(*topk, device_info_));

  AlgebraicSimplifierOptions options;
  options.set_is_layout_sensitive(true);
  options.set_rewrite_no_op_bitcast_convert_to_bitcast(true);
  ASSERT_THAT(AlgebraicSimplifier(options).Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(Rewrite(module.get()), IsOkAndHolds(true));
}

TEST_F(TopKRewriterTritonTest, Bf16TopKIsRewrittenToTritonFusion) {
  auto module = ParseCall("bf16", "64,1000", "64,8", "64,8");
  ASSERT_THAT(Rewrite(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig backend_config,
                       fusion->backend_config<GpuBackendConfig>());
  EXPECT_EQ(backend_config.fusion_backend_config().kind(), "__triton");
  const auto* topk = DynCast<HloTopKInstruction>(
      fusion->fused_expression_root()->operand(0)->operand(0));
  ASSERT_NE(topk, nullptr);
  EXPECT_EQ(topk->operand(0)->shape().element_type(), BF16);
}

TEST_F(TopKRewriterTritonTest, OnlyRocmReservesCandidatesWithTheFlag) {
  for (const auto& device : {TestGpuDeviceInfo::AMDMI300DeviceInfo(),
                             TestGpuDeviceInfo::AMDMI350DeviceInfo(),
                             TestGpuDeviceInfo::RTXA6000DeviceInfo()}) {
    device_info_ = device;
    const bool rocm = device_info_.gpu_compute_capability().IsRocm();
    for (const char* type : {"f32", "bf16"}) {
      SCOPED_TRACE(type);
      SCOPED_TRACE(rocm);
      auto module = ParseCall(type, "7,1025", "7,17", "7,17");
      const auto* topk = module->entry_computation()->root_instruction();
      EXPECT_EQ(IsTritonTopKCandidate(*topk, device_info_), rocm);
      EXPECT_THAT(Rewrite(module.get()), IsOkAndHolds(rocm));
    }
  }
}

TEST_F(TopKRewriterTritonTest, CudaKeepsStableRaftWithEitherFlagValue) {
  const auto device = TestGpuDeviceInfo::H100SXMDeviceInfo();
  for (bool enable : {false, true}) {
    SCOPED_TRACE(enable);
    auto module = ParseTopK(8, 1024, 32, enable, "{1,0}",
                            R"({is_stable = true, order = \"TOTAL\"})");
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_gpu_experimental_enable_raft_for_stable_topk(true);
    const auto* topk = module->entry_computation()->root_instruction();
    EXPECT_FALSE(IsTritonTopKCandidate(*topk, device));
    ASSERT_THAT(TopkSpecializer(device).Run(module.get()), IsOkAndHolds(true));

    // The stable F32 adapter passes packed U64 keys to RAFT select_k.
    int raft_calls = 0;
    for (const auto* instr : module->entry_computation()->instructions()) {
      if (instr->IsCustomCall("__gpu$TopK")) {
        EXPECT_EQ(instr->operand(0)->shape().element_type(), U64);
        ++raft_calls;
      }
    }
    EXPECT_EQ(raft_calls, 1);
  }
}

TEST_F(TopKRewriterTritonTest, NotACandidateWithoutTheFlag) {
  std::unique_ptr<HloModule> module = ParseTopK(512, 1000, 8, /*enable=*/false);
  EXPECT_FALSE(IsTritonTopKCandidate(
      *module->entry_computation()->root_instruction(), device_info_));
  ASSERT_OK_AND_ASSIGN(bool changed, Rewrite(module.get()));
  EXPECT_FALSE(changed);
}

// Every accepted candidate must tile on the device that accepted it. Exercise
// the boundaries of k <= 128, k / n < 0.85 and n <= 16384 on both targets.
TEST_F(TopKRewriterTritonTest, EveryCandidateShapeTiles) {
  for (const auto& device : {TestGpuDeviceInfo::AMDMI300DeviceInfo(),
                             TestGpuDeviceInfo::AMDMI350DeviceInfo()}) {
    device_info_ = device;
    SCOPED_TRACE(device_info_.gpu_compute_capability().ToString());
    for (const char* type : {"f32", "bf16"}) {
      SCOPED_TRACE(type);
      int num_candidates = 0;
      for (int64_t rows : {1, 7, 4096}) {
        for (int64_t n :
             {2, 3, 20, 1000, 1024, 1025, 4096, 16383, 16384, 16385}) {
          for (int64_t k : {1, 8, 16, 17, 128}) {
            SCOPED_TRACE(
                absl::StrCat("rows = ", rows, ", n = ", n, ", k = ", k));
            const std::string out = absl::StrCat(rows, ",", k);
            auto module = ParseCall(type, absl::StrCat(rows, ",", n), out, out);
            const HloInstruction* topk =
                module->entry_computation()->root_instruction();
            if (!IsTritonTopKCandidate(*topk, device_info_)) {
              continue;
            }
            ++num_candidates;
            EXPECT_THAT(Rewrite(module.get()), IsOkAndHolds(true));
          }
        }
      }
      EXPECT_GT(num_candidates, 0);
    }
  }
}

TEST_F(TopKRewriterTritonTest, PartialOrderTopKIsNotACandidate) {
  std::unique_ptr<HloModule> module = ParseTopK(
      512, 1000, 8, /*enable=*/true, "{1,0}", R"({order = \"PARTIAL\"})");
  EXPECT_FALSE(IsTritonTopKCandidate(
      *module->entry_computation()->root_instruction(), device_info_));
  ASSERT_OK_AND_ASSIGN(bool changed, Rewrite(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(TopKRewriterTritonTest, CandidateWithoutDefaultLayoutsIsAnError) {
  // GPU layout assignment gives candidates default layouts, so another layout
  // here means that rule did not run.
  std::unique_ptr<HloModule> module =
      ParseTopK(512, 1000, 8, /*enable=*/true, "{0,1}");
  EXPECT_THAT(Rewrite(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("does not have default layouts")));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
