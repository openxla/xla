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

#include "xla/hlo/transforms/expanders/scatter_utils.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/transforms/expanders/scatter_expander.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_verifier.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

class ScatterUtilsTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<bool> CheckBinaryCombiner(absl::string_view type,
                                           absl::string_view op,
                                           absl::string_view lhs,
                                           absl::string_view rhs) {
    const std::string hlo = absl::StrCat(
        "HloModule m\ncomb {\n  p0 = ", type, "[] parameter(0)\n  p1 = ", type,
        "[] parameter(1)\n  ROOT r = ", type, "[] ", op, "(", lhs, ", ", rhs,
        ")\n}\nENTRY main {\n  ROOT c = s32[] constant(0)\n}\n");
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo));
    return IsScatterCombinerAssociative(module->GetComputationWithName("comb"));
  }

  std::unique_ptr<HloModule> MakeSyntheticIndicesScatterModule(
      const std::vector<int64_t>& index_dims, int64_t index_vector_dim) {
    auto module =
        std::make_unique<HloModule>("synthetic", GetModuleConfigForTest());
    HloComputation* comb = nullptr;
    {
      HloComputation::Builder cb("overwrite");
      cb.AddInstruction(HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {}), "a"));
      HloInstruction* b = cb.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {}), "b"));
      comb = module->AddEmbeddedComputation(cb.Build(b));
    }
    HloComputation::Builder eb("main");
    HloInstruction* op = eb.AddInstruction(HloInstruction::CreateParameter(
        0, ShapeUtil::MakeShape(F32, {4}), "op"));
    std::vector<int64_t> safe_dims(index_dims.size(), 1);
    HloInstruction* idx = eb.AddInstruction(HloInstruction::CreateParameter(
        1, ShapeUtil::MakeShape(S32, safe_dims), "idx"));
    std::vector<int64_t> upd_dims;
    for (int64_t i = 0; i < static_cast<int64_t>(safe_dims.size()); ++i) {
      if (i != index_vector_dim) {
        upd_dims.push_back(1);
      }
    }
    HloInstruction* upd = eb.AddInstruction(HloInstruction::CreateParameter(
        2, ShapeUtil::MakeShape(F32, upd_dims), "upd"));
    ScatterDimensionNumbers dnums;
    dnums.set_index_vector_dim(index_vector_dim);
    dnums.add_inserted_window_dims(0);
    dnums.add_scatter_dims_to_operand_dims(0);
    HloInstruction* scatter = eb.AddInstruction(HloInstruction::CreateScatter(
        op->shape(), op, idx, upd, comb, dnums, /*indices_are_sorted=*/false,
        /*unique_indices=*/false));
    module->AddEntryComputation(eb.Build(scatter));
    // Mutate dimensions directly after instruction creation to exercise 64-bit
    // overflow and unbounded-dynamic shapes without tripping builder checks.
    for (int64_t i = 0; i < static_cast<int64_t>(index_dims.size()); ++i) {
      if (index_dims[i] == Shape::kUnboundedSize) {
        idx->mutable_shape()->set_dynamic_dimension(i, true);
      }
      idx->mutable_shape()->set_dimensions(i, index_dims[i]);
    }
    return module;
  }
};

TEST_F(ScatterUtilsTest,
       RejectsSelfOperandAndOneParamCombinersAndEliminatesIndeterminism) {
  EXPECT_FALSE(IsScatterCombinerAssociative(nullptr));

  struct BadCase {
    absl::string_view type;
    absl::string_view op;
    absl::string_view lhs;
    absl::string_view rhs;
  };
  const BadCase kBadCases[] = {
      {"f32", "minimum", "p1", "p1"},  {"s32", "minimum", "p1", "p1"},
      {"f32", "maximum", "p1", "p1"},  {"s32", "maximum", "p0", "p0"},
      {"s32", "add", "p1", "p1"},      {"s32", "add", "p0", "p0"},
      {"s32", "multiply", "p1", "p1"}, {"s32", "multiply", "p0", "p0"},
      {"s32", "and", "p1", "p1"},      {"s32", "or", "p1", "p1"},
      {"s32", "xor", "p1", "p1"},      {"pred", "or", "p1", "p1"},
      {"s32", "subtract", "p0", "p1"}, {"f32", "add", "p0", "p1"},
      {"f32", "multiply", "p0", "p1"}, {"c64", "add", "p0", "p1"},
  };
  for (const BadCase& tc : kBadCases) {
    ASSERT_OK_AND_ASSIGN(bool assoc,
                         CheckBinaryCombiner(tc.type, tc.op, tc.lhs, tc.rhs));
    EXPECT_FALSE(assoc) << tc.type << " " << tc.op << "(" << tc.lhs << ","
                        << tc.rhs << ")";
  }

  // Reject 3-instruction 1-parameter combiner add(p0, constant), 2-instruction
  // overwrite, and 4-instruction combiner.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> misc,
                       ParseAndReturnVerifiedModule(R"(
    HloModule misc
    one_param {
      p0 = s32[] parameter(0)
      c = s32[] constant(1)
      ROOT r = s32[] add(p0, c)
    }
    overwrite {
      p0 = s32[] parameter(0)
      ROOT p1 = s32[] parameter(1)
    }
    four_inst {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      s = s32[] add(p0, p1)
      ROOT r = s32[] add(s, p1)
    }
    ENTRY main {
      ROOT z = s32[] constant(0)
    })"));
  EXPECT_FALSE(
      IsScatterCombinerAssociative(misc->GetComputationWithName("one_param")));
  EXPECT_FALSE(
      IsScatterCombinerAssociative(misc->GetComputationWithName("overwrite")));
  EXPECT_FALSE(
      IsScatterCombinerAssociative(misc->GetComputationWithName("four_inst")));

  // Self-operand minimum(p1, p1) is an overwrite combiner; duplicate-index
  // scatter is non-deterministic and must be eliminated by ScatterExpander.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
                       ParseAndReturnVerifiedModule(R"(
    HloModule self_min_scatter
    self_min {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] minimum(p1, p1)
    }
    ENTRY main {
      op = f32[3] constant({10, 20, 30})
      idx = s32[2,1] constant({{1}, {1}})
      upd = f32[2] constant({5, 99})
      ROOT s = f32[3] scatter(op, idx, upd), update_window_dims={},
          inserted_window_dims={0}, scatter_dims_to_operand_dims={0},
          index_vector_dim=1, to_apply=self_min
    })"));
  const auto* scatter =
      Cast<HloScatterInstruction>(mod->entry_computation()->root_instruction());
  EXPECT_FALSE(IsScatterDeterministic(scatter));
  ScatterExpander expander(ScatterExpander::kEliminateIndeterministicScatters);
  ASSERT_OK_AND_ASSIGN(bool changed, expander.Run(mod.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(HloVerifier(/*layout_sensitive=*/false,
                          /*allow_mixed_precision=*/false)
                  .Run(mod.get()),
              IsOk());
  HloEvaluator evaluator;
  ASSERT_OK_AND_ASSIGN(Literal out, evaluator.Evaluate(*mod, {}));
  EXPECT_EQ(out, LiteralUtil::CreateR1<float>({10.0f, 99.0f, 30.0f}));
}

TEST_F(ScatterUtilsTest, AcceptsCommutedAssociativeIntFloatAndPredCombiners) {
  struct GoodCase {
    absl::string_view type;
    absl::string_view op;
  };
  const GoodCase kGoodCases[] = {
      {"f32", "minimum"},  {"bf16", "maximum"}, {"s32", "minimum"},
      {"u32", "maximum"},  {"pred", "minimum"}, {"pred", "maximum"},
      {"s8", "add"},       {"s32", "add"},      {"u64", "add"},
      {"s32", "multiply"}, {"u16", "multiply"}, {"s32", "and"},
      {"u32", "and"},      {"s64", "or"},       {"u8", "xor"},
      {"pred", "and"},     {"pred", "or"},      {"pred", "xor"},
  };
  for (const GoodCase& tc : kGoodCases) {
    ASSERT_OK_AND_ASSIGN(bool fwd,
                         CheckBinaryCombiner(tc.type, tc.op, "p0", "p1"));
    ASSERT_OK_AND_ASSIGN(bool rev,
                         CheckBinaryCombiner(tc.type, tc.op, "p1", "p0"));
    EXPECT_TRUE(fwd) << tc.type << " " << tc.op << "(p0,p1)";
    EXPECT_TRUE(rev) << tc.type << " " << tc.op << "(p1,p0)";
  }

  // Integer kAnd and PRED kAnd/kOr/kXor scatters are deterministic and skipped
  // by kEliminateIndeterministicScatters.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> det_mod,
                       ParseAndReturnVerifiedModule(R"(
    HloModule det_and_xor
    s32_and {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT r = s32[] and(p1, p0)
    }
    pred_xor {
      p0 = pred[] parameter(0)
      p1 = pred[] parameter(1)
      ROOT r = pred[] xor(p0, p1)
    }
    ENTRY main {
      s_op = s32[4] parameter(0)
      p_op = pred[4] parameter(1)
      idx = s32[3,1] parameter(2)
      s_upd = s32[3] parameter(3)
      p_upd = pred[3] parameter(4)
      sc0 = s32[4] scatter(s_op, idx, s_upd), update_window_dims={},
          inserted_window_dims={0}, scatter_dims_to_operand_dims={0},
          index_vector_dim=1, to_apply=s32_and
      sc1 = pred[4] scatter(p_op, idx, p_upd), update_window_dims={},
          inserted_window_dims={0}, scatter_dims_to_operand_dims={0},
          index_vector_dim=1, to_apply=pred_xor
      ROOT t = (s32[4], pred[4]) tuple(sc0, sc1)
    })"));
  ScatterExpander expander(ScatterExpander::kEliminateIndeterministicScatters);
  ASSERT_OK_AND_ASSIGN(bool changed, expander.Run(det_mod.get()));
  EXPECT_FALSE(changed);
}

TEST_F(ScatterUtilsTest,
       ScatterIndicesCountAvoidsOverflowAndHandlesZeroAndUnboundedDims) {
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  constexpr int64_t kTwo32 = int64_t{1} << 32;
  constexpr int64_t kDyn = Shape::kUnboundedSize;

  auto check = [&](const std::vector<int64_t>& dims, int64_t ivd,
                   int64_t expected_count, bool expected_det) {
    auto mod = MakeSyntheticIndicesScatterModule(dims, ivd);
    const auto* sc = Cast<HloScatterInstruction>(
        mod->entry_computation()->root_instruction());
    EXPECT_EQ(ScatterIndicesCount(sc), expected_count);
    EXPECT_EQ(IsScatterDeterministic(sc), expected_det);
  };

  // Zero non-index_vector_dim returns 0 and is deterministic, even after an
  // overflowing prefix or an unbounded dynamic dimension.
  check({0, 1}, 1, 0, true);
  check({2, 0, 1}, 2, 0, true);
  check({0, kMax, 1}, 2, 0, true);
  check({kTwo32, kTwo32, 0, 1}, 3, 0, true);
  check({kDyn, 0, 1}, 2, 0, true);

  // Overflowing and unbounded-dynamic products saturate to INT64_MAX instead of
  // wrapping to 0, -1 (IsInt32), or +1 (false IsScatterDeterministic).
  check({kTwo32, kTwo32, 1}, 2, kMax, false);
  check({kTwo32 + 1, kTwo32 - 1, 1}, 2, kMax, false);
  check({4294967299LL, 8198552921171471019LL, 1}, 2, kMax, false);
  check({3037000500LL, 3037000500LL, 0}, 2, kMax, false);
  check({kDyn, 1}, 1, kMax, false);
  check({kDyn, kDyn, 1}, 2, kMax, false);
  check({kMax, 1}, 1, kMax, false);

  // Exact counts for single-index, zero-length index vector, and multi-dim.
  check({1, 1}, 1, 1, true);
  check({2}, 0, 1, true);
  check({5, 0}, 1, 5, false);
  check({2, 3}, 2, 6, false);
}

TEST_F(ScatterUtilsTest,
       ExtractsHeterogeneousVariadicCombinerWithThreadControlDepsAndDce) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule hetero_variadic
    comb {
      p0 = f32[] parameter(0)
      p1 = s32[] parameter(1)
      p2 = pred[] parameter(2)
      p3 = f32[] parameter(3)
      p4 = s32[] parameter(4)
      p5 = pred[] parameter(5)
      f_sum = f32[] add(p0, p3)
      f_out = f32[] maximum(f_sum, p3)
      i_prod = s32[] multiply(p1, p4)
      i_out = s32[] add(i_prod, p1)
      b_out = pred[] xor(p2, p5)
      ROOT t = (f32[], s32[], pred[]) tuple(f_out, i_out, b_out)
    }
    ENTRY main {
      ROOT z = s32[] constant(0)
    })"));
  HloComputation* comb = module->GetComputationWithName("comb");
  comb->SetExecutionThread("worker_thread");

  ASSERT_OK_AND_ASSIGN(HloComputation * c0,
                       CallComputationAndGetIthOutputWithBinaryParams(comb, 0));
  ASSERT_OK_AND_ASSIGN(HloComputation * c1,
                       CallComputationAndGetIthOutputWithBinaryParams(comb, 1));
  ASSERT_OK_AND_ASSIGN(HloComputation * c2,
                       CallComputationAndGetIthOutputWithBinaryParams(comb, 2));
  EXPECT_THAT(HloVerifier(/*layout_sensitive=*/false,
                          /*allow_mixed_precision=*/false)
                  .Run(module.get()),
              IsOk());

  // Reverse-postorder DCE leaves only the 2 parameters and live ops for output.
  EXPECT_EQ(c0->execution_thread(), "worker_thread");
  EXPECT_EQ(c1->execution_thread(), "worker_thread");
  EXPECT_EQ(c2->execution_thread(), "worker_thread");
  EXPECT_EQ(c0->instruction_count(), 4);
  EXPECT_EQ(c1->instruction_count(), 4);
  EXPECT_EQ(c2->instruction_count(), 3);

  HloEvaluator evaluator;
  auto f_a = LiteralUtil::CreateR0<float>(2.5f);
  auto f_b = LiteralUtil::CreateR0<float>(-1.0f);
  ASSERT_OK_AND_ASSIGN(Literal r0, evaluator.Evaluate(*c0, {&f_a, &f_b}));
  EXPECT_EQ(r0, LiteralUtil::CreateR0<float>(1.5f));

  auto i_a = LiteralUtil::CreateR0<int32_t>(3);
  auto i_b = LiteralUtil::CreateR0<int32_t>(7);
  ASSERT_OK_AND_ASSIGN(Literal r1, evaluator.Evaluate(*c1, {&i_a, &i_b}));
  EXPECT_EQ(r1, LiteralUtil::CreateR0<int32_t>(24));

  auto b_a = LiteralUtil::CreateR0<bool>(true);
  auto b_b = LiteralUtil::CreateR0<bool>(true);
  ASSERT_OK_AND_ASSIGN(Literal r2, evaluator.Evaluate(*c2, {&b_a, &b_b}));
  EXPECT_EQ(r2, LiteralUtil::CreateR0<bool>(false));

  // Control dependency onto tuple root is preserved safely and stays valid.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> ctrl_mod,
                       ParseAndReturnVerifiedModule(R"(
    HloModule ctrl_variadic
    comb {
      p0 = f32[] parameter(0)
      p1 = s32[2] parameter(1)
      p2 = f32[] parameter(2)
      p3 = s32[2] parameter(3)
      a0 = f32[] add(p0, p2)
      a1 = s32[2] add(p1, p3)
      ROOT t = (f32[], s32[2]) tuple(a0, a1), control-predecessors={a1}
    }
    ENTRY main {
      ROOT z = s32[] constant(0)
    })"));
  ASSERT_OK_AND_ASSIGN(HloComputation * ctrl_c0,
                       CallComputationAndGetIthOutputWithBinaryParams(
                           ctrl_mod->GetComputationWithName("comb"), 0));
  EXPECT_EQ(ctrl_c0->root_instruction()->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_FALSE(
      ctrl_c0->root_instruction()->operand(0)->control_predecessors().empty());
  EXPECT_THAT(HloVerifier(/*layout_sensitive=*/false,
                          /*allow_mixed_precision=*/false)
                  .Run(ctrl_mod.get()),
              IsOk());
}

TEST_F(ScatterUtilsTest,
       RejectsInvalidOddOutOfBoundsCrossCoupledAndNonArrayCombiners) {
  EXPECT_THAT(CallComputationAndGetIthOutputWithBinaryParams(nullptr, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule invalid_combiners
    scalar2 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT r = f32[] add(p0, p1)
    }
    scalar3 {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      p2 = f32[] parameter(2)
      ROOT r = f32[] add(p0, p1)
    }
    odd5 {
      p0 = f32[] parameter(0)
      p1 = s32[] parameter(1)
      p2 = f32[] parameter(2)
      p3 = s32[] parameter(3)
      p4 = f32[] parameter(4)
      ROOT t = (f32[], s32[]) tuple(f32[] add(p0, p2), s32[] add(p1, p3))
    }
    empty_tuple {
      ROOT t = () tuple()
    }
    cross_coupled {
      p0 = f32[] parameter(0)
      p1 = s32[] parameter(1)
      p2 = f32[] parameter(2)
      p3 = s32[] parameter(3)
      c = f32[] convert(p3)
      s = f32[] add(p0, p2)
      ROOT t = (f32[], s32[]) tuple(f32[] add(s, c), s32[] add(p1, p3))
    }
    token_unused {
      p0 = f32[] parameter(0)
      p1 = token[] parameter(1)
      p2 = f32[] parameter(2)
      p3 = token[] parameter(3)
      ROOT t = (f32[], token[]) tuple(f32[] add(p0, p2), p3)
    }
    ENTRY main {
      ROOT z = s32[] constant(0)
    })"));
  const int64_t initial_comp_count = module->computation_count();

  HloComputation* scalar2 = module->GetComputationWithName("scalar2");
  ASSERT_OK_AND_ASSIGN(
      HloComputation * same,
      CallComputationAndGetIthOutputWithBinaryParams(scalar2, 0));
  EXPECT_EQ(same, scalar2);
  EXPECT_THAT(CallComputationAndGetIthOutputWithBinaryParams(scalar2, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CallComputationAndGetIthOutputWithBinaryParams(scalar2, -1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CallComputationAndGetIthOutputWithBinaryParams(
                  module->GetComputationWithName("scalar3"), 0),
              StatusIs(absl::StatusCode::kInvalidArgument));

  HloComputation* odd5 = module->GetComputationWithName("odd5");
  EXPECT_THAT(CallComputationAndGetIthOutputWithBinaryParams(odd5, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CallComputationAndGetIthOutputWithBinaryParams(
                  module->GetComputationWithName("empty_tuple"), 0),
              StatusIs(absl::StatusCode::kInvalidArgument));

  HloComputation* cross = module->GetComputationWithName("cross_coupled");
  EXPECT_THAT(CallComputationAndGetIthOutputWithBinaryParams(cross, -1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CallComputationAndGetIthOutputWithBinaryParams(cross, 2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CallComputationAndGetIthOutputWithBinaryParams(cross, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CallComputationAndGetIthOutputWithBinaryParams(
                  module->GetComputationWithName("token_unused"), 0),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Rejected calls fail before mutating the module.
  EXPECT_EQ(module->computation_count(), initial_comp_count);

  // Independent output 1 of cross_coupled still extracts cleanly.
  ASSERT_OK_AND_ASSIGN(
      HloComputation * ok1,
      CallComputationAndGetIthOutputWithBinaryParams(cross, 1));
  EXPECT_EQ(ok1->instruction_count(), 3);
  EXPECT_THAT(HloVerifier(/*layout_sensitive=*/false,
                          /*allow_mixed_precision=*/false)
                  .Run(module.get()),
              IsOk());
}

}  // namespace
}  // namespace xla
