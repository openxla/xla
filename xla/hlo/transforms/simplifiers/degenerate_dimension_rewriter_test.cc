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

#include "xla/hlo/transforms/simplifiers/degenerate_dimension_rewriter.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/simplifiers/hlo_rewrite_utils.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_verifier.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {

namespace {

namespace op = xla::testing::opcode_matchers;
using ::absl_testing::IsOkAndHolds;

void ExpectBitExactLiterals(const Literal& a, const Literal& b) {
  ASSERT_EQ(a.shape().element_type(), b.shape().element_type());
  ASSERT_EQ(a.shape().dimensions(), b.shape().dimensions());
  ASSERT_EQ(a.size_bytes(), b.size_bytes());
  if (a.size_bytes() > 0) {
    EXPECT_EQ(std::memcmp(a.untyped_data(), b.untyped_data(), a.size_bytes()),
              0);
  }
}

using DegenerateDimensionRewriterTest = HloHardwareIndependentTestBase;

TEST_F(DegenerateDimensionRewriterTest,
       ElementwiseWithReshapesAndBroadcastInputs) {
  const char* hlo_string = R"hlo(
HloModule module

ENTRY test {
  param0 = pred[1,2048,2048]{2,1,0} parameter(0)
  reshape.0 = pred[1,1,1,2048,2048]{4,3,2,1,0} reshape(param0)
  param1 = f32[2048,2048]{1,0} parameter(1)
  reshape.3 = f32[1,1,1,2048,2048]{4,3,2,1,0} reshape(param1)
  constant.49 = f32[] constant(-2.38197633e+38)
  broadcast.0 = f32[1,1,1,2048,2048]{4,3,2,1,0} broadcast(constant.49)

  ROOT  select.0 = f32[1,1,1,2048,2048]{4,3,2,1,0} select(reshape.0, reshape.3, broadcast.0)

})hlo";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  Shape original_shape =
      module->entry_computation()->root_instruction()->shape();
  DegenerateDimensionRewriter rewriter;
  EXPECT_THAT(rewriter.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Reshape(op::Select(op::Reshape(), op::Parameter(), op::Broadcast())));
  EXPECT_EQ(module->entry_computation()->root_instruction()->shape(),
            original_shape);
  Shape new_select_shape = ShapeUtil::MakeShape(F32, {2048, 2048});
  EXPECT_EQ(
      module->entry_computation()->root_instruction()->operand(0)->shape(),
      new_select_shape);
}

TEST_F(DegenerateDimensionRewriterTest, AvoidsNoOpReshapes) {
  constexpr absl::string_view kModule = R"hlo(
HloModule module

ENTRY test {
  %p0 = s32[1,1]{1,0} parameter(0)
  %iota = s32[1,2560]{1,0} iota(), iota_dimension=1

  // We wish to guard against the pass introducing a s32[] -> s32[] reshape
  // here, as at least one implementation has done in the past.
  %reshape = s32[] reshape(s32[1,1]{1,0} %p0)
  %broadcast = s32[1,2560]{1,0} broadcast(s32[] %reshape), dimensions={}
  ROOT %compare = pred[1,2560]{1,0} compare(s32[1,2560]{1,0} %iota, s32[1,2560]{1,0} %broadcast), direction=LT
})hlo";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModule));

  DegenerateDimensionRewriter rewriter;
  EXPECT_THAT(rewriter.Run(module.get()), IsOkAndHolds(true));

  // We expect the degenerate dimension to be removed (i.e., s32[2560] instead
  // of s32[1, 2560]). Furthermore, we want to ensure that no no-op reshapes
  // are introduced.
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Reshape(op::Compare()));
  EXPECT_EQ(module->entry_computation()->root_instruction()->shape(),
            ShapeUtil::MakeShape(PRED, {1, 2560}));
  const HloInstruction* reshaped_from =
      module->entry_computation()->root_instruction()->operand(0);
  EXPECT_EQ(reshaped_from->opcode(), HloOpcode::kCompare);
  EXPECT_EQ(reshaped_from->shape(), ShapeUtil::MakeShape(PRED, {2560}));

  for (const auto* instruction : module->entry_computation()->instructions()) {
    EXPECT_FALSE(instruction->opcode() == HloOpcode::kReshape &&
                 ShapeUtil::Equal(instruction->shape(),
                                  instruction->operand(0)->shape()))
        << "No-op reshape detected: " << instruction->ToString();
  }
}

TEST_F(DegenerateDimensionRewriterTest,
       RelaysRootControlDependenciesAndPreservesInteriorAndBoundaryBarriers) {
  // Exact b/573970573 / OpenXLA #50826 reproducer plus control successor,
  // converged under HloPassFix without aborting or leaking dead ops.
  constexpr absl::string_view kRootCtrl = R"hlo(
HloModule m
ENTRY e {
  p0 = f32[2,128] parameter(0)
  c = s32[] constant(3)
  sink = s32[] constant(7)
  r = f32[1,2,128] reshape(p0)
  a = f32[1,2,128] add(r, r), control-predecessors={c}
  n = f32[1,2,128] negate(a), control-predecessors={c}
  after = s32[] add(sink, c), control-predecessors={n}
  ROOT out = (f32[1,2,128], s32[]) tuple(n, after)
})hlo";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kRootCtrl));
  HloPassFix<DegenerateDimensionRewriter> fix;
  EXPECT_THAT(fix.Run(m.get()), IsOkAndHolds(true));
  EXPECT_THAT(DegenerateDimensionRewriter().Run(m.get()), IsOkAndHolds(false));
  const HloInstruction* c = FindInstruction(m.get(), "c");
  const HloInstruction* after = FindInstruction(m.get(), "after");
  const HloInstruction* n_reshape =
      m->entry_computation()->root_instruction()->operand(0);
  ASSERT_EQ(n_reshape->opcode(), HloOpcode::kReshape);
  const HloInstruction* n_2d = n_reshape->operand(0);
  EXPECT_EQ(n_2d->shape(), ShapeUtil::MakeShape(F32, {2, 128}));
  EXPECT_EQ(n_2d->operand(0)->opcode(), HloOpcode::kAdd);
  EXPECT_THAT(n_2d->control_predecessors(), ::testing::ElementsAre(c));
  EXPECT_THAT(n_2d->operand(0)->control_predecessors(),
              ::testing::ElementsAre(c));
  EXPECT_THAT(after->control_predecessors(), ::testing::ElementsAre(n_reshape));

  // Interior, boundary reshape/broadcast/constant/iota, and sibling reshape
  // control dependencies are not silently dropped or turned into cycles.
  const absl::string_view kBlocked[] = {
      R"hlo(
HloModule interior_ctrl
ENTRY e {
  p = f32[2,4] parameter(0)
  c = s32[] constant(1)
  r = f32[1,2,4] reshape(p), control-predecessors={c}
  ROOT n = f32[1,2,4] negate(r)
})hlo",
      R"hlo(
HloModule boundary_ctrl_succ
ENTRY e {
  p = f32[2,4] parameter(0)
  r = f32[1,2,4] reshape(p)
  c = s32[] constant(1), control-predecessors={r}
  n = f32[1,2,4] negate(r)
  ROOT t = (f32[1,2,4], s32[]) tuple(n, c)
})hlo",
      R"hlo(
HloModule iota_ctrl
ENTRY e {
  c = s32[] constant(1)
  io = s32[1,8] iota(), iota_dimension=1, control-predecessors={c}
  ROOT n = s32[1,8] negate(io)
})hlo",
      R"hlo(
HloModule sibling_reshape_cycle
ENTRY e {
  p = f32[1,2,4] parameter(0)
  n = f32[1,2,4] negate(p)
  sib = f32[2,4] reshape(p), control-predecessors={n}
  ROOT t = (f32[1,2,4], f32[2,4]) tuple(n, sib)
})hlo",
  };
  for (absl::string_view hlo : kBlocked) {
    ASSERT_OK_AND_ASSIGN(auto bm, ParseAndReturnVerifiedModule(hlo));
    EXPECT_THAT(DegenerateDimensionRewriter().Run(bm.get()),
                IsOkAndHolds(false));
  }
}

TEST_F(DegenerateDimensionRewriterTest,
       PreservesExactValuesForUnsortedAndDuplicateDimensionBroadcasts) {
  auto verify_eval = [&](absl::string_view hlo, const Literal& arg) {
    ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(Literal expected, HloEvaluator().Evaluate(*m, {&arg}));
    EXPECT_THAT(DegenerateDimensionRewriter().Run(m.get()), IsOkAndHolds(true));
    ASSERT_OK(HloVerifier(/*layout_sensitive=*/true,
                          /*allow_mixed_precision=*/false)
                  .Run(m.get())
                  .status());
    ASSERT_OK_AND_ASSIGN(Literal actual, HloEvaluator().Evaluate(*m, {&arg}));
    ExpectBitExactLiterals(expected, actual);
  };

  // Equal-element unsorted broadcast (no redundant reshape after transpose).
  const Literal p23 = LiteralUtil::CreateR2<float>({{1, 2, 3}, {4, 5, 6}});
  verify_eval(R"hlo(
HloModule unsorted_eq
ENTRY e {
  p = f32[2,3]{1,0} parameter(0)
  b = f32[3,1,2]{2,1,0} broadcast(p), dimensions={2,0}
  ROOT n = f32[3,1,2]{2,1,0} negate(b)
})hlo",
              p23);

  // Square unsorted broadcast (must still insert transpose).
  const Literal p33 =
      LiteralUtil::CreateR2<float>({{1, 2, 3}, {4, 5, 6}, {7, 8, 9}});
  verify_eval(R"hlo(
HloModule unsorted_sq
ENTRY e {
  p = f32[3,3]{1,0} parameter(0)
  b = f32[3,1,4,3]{3,2,1,0} broadcast(p), dimensions={3,0}
  ROOT n = f32[3,1,4,3]{3,2,1,0} negate(b)
})hlo",
              p33);

  // General expanding unsorted broadcast.
  verify_eval(R"hlo(
HloModule unsorted_expand
ENTRY e {
  p = f32[2,3]{1,0} parameter(0)
  b = f32[3,1,4,2]{3,2,1,0} broadcast(p), dimensions={3,0}
  ROOT n = f32[3,1,4,2]{3,2,1,0} negate(b)
})hlo",
              p23);

  // Duplicate broadcast dimensions (diagonal extraction) preserved bit-exact.
  verify_eval(R"hlo(
HloModule dup_bcast_dims
ENTRY e {
  p = f32[3,3]{1,0} parameter(0)
  b = f32[3,1]{1,0} broadcast(p), dimensions={0,0}
  ROOT n = f32[3,1]{1,0} negate(b)
})hlo",
              p33);

  // transform_trivial=false returning nullptr on unsorted broadcast removes the
  // provisional transpose without deleting the broadcast operand.
  ASSERT_OK_AND_ASSIGN(auto triv_m, ParseAndReturnVerifiedModule(R"hlo(
HloModule unsorted_nontrivial
ENTRY e {
  p = f32[5,3]{1,0} parameter(0)
  ROOT b = f32[3,2,5]{2,1,0} broadcast(p), dimensions={2,0}
})hlo"));
  HloComputation* entry = triv_m->entry_computation();
  const int64_t before_count = entry->instruction_count();
  EXPECT_EQ(TransformBroadcast(ShapeUtil::MakeShape(F32, {3, 10}),
                               entry->root_instruction(), entry,
                               /*transform_trivial=*/false),
            nullptr);
  EXPECT_EQ(entry->instruction_count(), before_count);

  // 2D partial-broadcast split attaches derived metadata and clears invalid
  // sharding without inverted SetupDerivedInstruction calls.
  ASSERT_OK_AND_ASSIGN(auto split_m, ParseAndReturnVerifiedModule(R"hlo(
HloModule split_2d_bcast
ENTRY e {
  p = f32[6]{0} parameter(0)
  b = f32[6,4]{1,0} broadcast(p), dimensions={0},
    sharding={devices=[2,2]0,1,2,3}, metadata={op_name="orig_b"}
  ROOT r = f32[2,12,1]{2,1,0} reshape(b)
})hlo"));
  HloInstruction* b = FindInstruction(split_m.get(), "b");
  HloInstruction* rewritten = TransformBroadcast(
      ShapeUtil::MakeShape(F32, {2, 12, 1}), b, split_m->entry_computation(),
      /*transform_trivial=*/false);
  ASSERT_NE(rewritten, nullptr);
  EXPECT_EQ(rewritten->metadata().op_name(), "orig_b");
  EXPECT_FALSE(rewritten->has_sharding());
  ASSERT_OK(split_m->entry_computation()->ReplaceInstruction(
      split_m->entry_computation()->root_instruction(), rewritten));
  ASSERT_OK(HloVerifier(/*layout_sensitive=*/false,
                        /*allow_mixed_precision=*/false)
                .Run(split_m.get())
                .status());
}

TEST_F(DegenerateDimensionRewriterTest,
       SkipsBoundedDynamicAndMixedDynamicShapesSafely) {
  const absl::string_view kDynamic[] = {
      R"hlo(
HloModule bounded_le1
ENTRY e {
  p = f32[<=1,4,8] parameter(0)
  c = f32[] constant(1.0)
  b = f32[1,4,8] broadcast(c), dimensions={}
  s = s32[] parameter(1)
  bd = f32[<=1,4,8] set-dimension-size(b, s), dimensions={0}
  ROOT a = f32[<=1,4,8] add(bd, p)
})hlo",
      R"hlo(
HloModule mixed_static_dyn
ENTRY e {
  p = f32[<=4,8] parameter(0)
  c = s32[] constant(4)
  r = f32[1,<=4,8] reshape(p)
  ROOT n = f32[1,<=4,8] negate(r)
})hlo",
  };
  for (absl::string_view hlo : kDynamic) {
    ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo));
    EXPECT_THAT(DegenerateDimensionRewriter().Run(m.get()),
                IsOkAndHolds(false));
  }

  // Unbounded dynamic shape handled cleanly without ElementsIn abort.
  ASSERT_OK_AND_ASSIGN(auto ub, ParseAndReturnUnverifiedModule(R"hlo(
HloModule unbounded
ENTRY e {
  p = f32[1,?] parameter(0)
  c = f32[] constant(2.0)
  b = f32[1,?] broadcast(c), dimensions={}
  ROOT n = f32[1,?] negate(b)
})hlo"));
  EXPECT_THAT(DegenerateDimensionRewriter().Run(ub.get()), IsOkAndHolds(false));
  EXPECT_EQ(TransformBroadcast(ShapeUtil::MakeShape(F32, {4}),
                               FindInstruction(ub.get(), "b"),
                               ub->entry_computation(),
                               /*transform_trivial=*/false),
            nullptr);
}

TEST_F(DegenerateDimensionRewriterTest,
       HandlesZeroSizedAndRankChangingBroadcastSliceAndConcatWithoutCrash) {
  const absl::string_view kZeroAndEdge[] = {
      // Zero-element broadcast from non-empty operand (was 0 % 0 SIGFPE).
      R"hlo(
HloModule zero_bcast_nonempty
ENTRY e {
  p = f32[1] parameter(0)
  b = f32[1,0] broadcast(p), dimensions={0}
  ROOT n = f32[1,0] negate(b)
})hlo",
      // Zero-element broadcast from empty operand.
      R"hlo(
HloModule zero_bcast_empty
ENTRY e {
  p = f32[0] parameter(0)
  b = f32[1,0] broadcast(p), dimensions={1}
  ROOT n = f32[1,0] negate(b)
})hlo",
      // Zero-element non-trivial iota (was 0 % 0 SIGFPE).
      R"hlo(
HloModule zero_iota
ENTRY e {
  io = s32[1,0] iota(), iota_dimension=0
  ROOT n = s32[1,0] negate(io)
})hlo",
      // Rank-4 concatenate with trailing unit dims (was OOB in
      // TransformConcat).
      R"hlo(
HloModule rank4_concat
ENTRY e {
  p = f32[2,3,1,1] parameter(0)
  cat = f32[2,3,1,1] concatenate(p), dimensions={3}
  ROOT n = f32[2,3,1,1] negate(cat)
})hlo",
      // Rank-3 concatenate with trailing unit dim.
      R"hlo(
HloModule rank3_concat
ENTRY e {
  p = f32[2,3,1] parameter(0)
  cat = f32[2,3,1] concatenate(p), dimensions={2}
  ROOT n = f32[2,3,1] negate(cat)
})hlo",
  };
  for (absl::string_view hlo : kZeroAndEdge) {
    ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo));
    EXPECT_THAT(DegenerateDimensionRewriter().Run(m.get()), IsOkAndHolds(true));
    ASSERT_OK(HloVerifier(/*layout_sensitive=*/false,
                          /*allow_mixed_precision=*/false)
                  .Run(m.get())
                  .status());
  }

  // Direct TransformBroadcast zero-dim with transform_trivial=false (no
  // SIGFPE).
  ASSERT_OK_AND_ASSIGN(auto zb, ParseAndReturnVerifiedModule(R"hlo(
HloModule zb
ENTRY e {
  p = f32[3] parameter(0)
  ROOT b = f32[3,0] broadcast(p), dimensions={0}
})hlo"));
  EXPECT_EQ(TransformBroadcast(ShapeUtil::MakeShape(F32, {2, 0}),
                               zb->entry_computation()->root_instruction(),
                               zb->entry_computation(),
                               /*transform_trivial=*/false),
            nullptr);

  // Direct TransformSlice SIGFPE, OOB, mismatch, and valid 2D rewrite.
  ASSERT_OK_AND_ASSIGN(auto sl, ParseAndReturnVerifiedModule(R"hlo(
HloModule sl
ENTRY e {
  p4 = f32[4] parameter(0)
  p1 = f32[1] parameter(1)
  p12 = f32[12] parameter(2)
  sl0 = f32[0] slice(p4), slice={[2:2]}
  sl1 = f32[1] slice(p1), slice={[0:1]}
  sl6 = f32[6] slice(p12), slice={[2:8]}
  ROOT t = (f32[0], f32[1], f32[6]) tuple(sl0, sl1, sl6)
})hlo"));
  EXPECT_EQ(TransformSlice(ShapeUtil::MakeShape(F32, {2, 0}),
                           FindInstruction(sl.get(), "sl0"), false),
            nullptr);
  EXPECT_EQ(TransformSlice(ShapeUtil::MakeShape(F32, {0, 5, 2}),
                           FindInstruction(sl.get(), "sl0"), false),
            nullptr);
  EXPECT_EQ(TransformSlice(ShapeUtil::MakeShape(F32, {1, 1}),
                           FindInstruction(sl.get(), "sl1"), false),
            nullptr);
  HloInstruction* s6_new =
      TransformSlice(ShapeUtil::MakeShape(F32, {1, 3, 2}),
                     FindInstruction(sl.get(), "sl6"), false);
  ASSERT_NE(s6_new, nullptr);
  EXPECT_EQ(s6_new->opcode(), HloOpcode::kSlice);
  EXPECT_EQ(s6_new->shape(), ShapeUtil::MakeShape(F32, {1, 3, 2}));
  EXPECT_EQ(s6_new->operand(0)->shape(), ShapeUtil::MakeShape(F32, {1, 6, 2}));
}

TEST_F(DegenerateDimensionRewriterTest,
       PreservesRankZeroScalarOperandsOnClampAndSelect) {
  constexpr absl::string_view kClampSelect = R"hlo(
HloModule scalar_clamp_select
%add_f32 (a: f32[], b: f32[]) -> f32[] {
  %a = f32[] parameter(0)
  %b = f32[] parameter(1)
  ROOT %r = f32[] add(%a, %b)
}
ENTRY e {
  x = f32[2,3] parameter(0)
  v = f32[4] parameter(1)
  hi1 = f32[1] parameter(2)
  cond = pred[] parameter(3)
  z = f32[] constant(0.0)
  lo = f32[] reduce(v, z), dimensions={0}, to_apply=%add_f32
  hi = f32[] reshape(hi1)
  xr = f32[1,2,3] reshape(x)
  cl = f32[1,2,3] clamp(lo, xr, hi)
  ROOT sel = f32[1,2,3] select(cond, cl, xr)
})hlo";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kClampSelect));
  const Literal x = LiteralUtil::CreateR2<float>({{-5, 0.5, 9}, {1, 2, -1}});
  const Literal v = LiteralUtil::CreateR1<float>({-1, 0.25, 0.25, 0.5});
  const Literal hi1 = LiteralUtil::CreateR1<float>({2.0});
  const Literal cond = LiteralUtil::CreateR0<bool>(true);
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       HloEvaluator().Evaluate(*m, {&x, &v, &hi1, &cond}));
  EXPECT_THAT(HloPassFix<DegenerateDimensionRewriter>().Run(m.get()),
              IsOkAndHolds(true));
  ASSERT_OK_AND_ASSIGN(Literal actual,
                       HloEvaluator().Evaluate(*m, {&x, &v, &hi1, &cond}));
  ExpectBitExactLiterals(expected, actual);
}

TEST_F(DegenerateDimensionRewriterTest,
       PreservesValidShardingsLayoutAttrsAndModuleSchedule) {
  constexpr absl::string_view kShardedScheduled = R"hlo(
HloModule sharded_scheduled, is_scheduled=true
ENTRY e {
  p = s4[2,4]{1,0:E(4)S(1)} parameter(0), sharding={devices=[2,2]0,1,2,3}
  r = s4[1,2,4]{2,1,0:E(4)S(1)} reshape(p), sharding={devices=[1,2,2]0,1,2,3}
  c = s4[1,2,4]{2,1,0:E(4)S(1)} constant({{{0,1,2,3},{4,5,6,7}}}),
    sharding={devices=[1,2,2]0,1,2,3}
  cmp = pred[1,2,4]{2,1,0} compare(r, c), direction=LT,
    sharding={devices=[1,2,2]0,1,2,3}
  ROOT n = pred[1,2,4]{2,1,0} not(cmp), sharding={replicated}
})hlo";
  ASSERT_OK_AND_ASSIGN(auto m,
                       ParseAndReturnUnverifiedModule(kShardedScheduled));
  FindInstruction(m.get(), "c")
      ->mutable_shape()
      ->mutable_layout()
      ->set_element_size_in_bits(4);
  HloSchedule schedule(m.get());
  schedule.set_sequence(m->entry_computation(),
                        m->entry_computation()->MakeInstructionPostOrder());
  ASSERT_OK(m->set_schedule(schedule));
  ASSERT_OK(HloVerifier(/*layout_sensitive=*/true,
                        /*allow_mixed_precision=*/false)
                .Run(m.get())
                .status());

  EXPECT_THAT(DegenerateDimensionRewriter().Run(m.get()), IsOkAndHolds(true));
  ASSERT_OK(HloVerifier(/*layout_sensitive=*/true,
                        /*allow_mixed_precision=*/false)
                .Run(m.get())
                .status());
  ASSERT_OK(m->schedule().Verify());

  const HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_TRUE(root->has_sharding() && root->sharding().IsReplicated());
  ASSERT_EQ(root->operand(0)->opcode(), HloOpcode::kNot);
  EXPECT_FALSE(root->operand(0)->has_sharding()) << m->ToString();
  EXPECT_FALSE(root->operand(0)->operand(0)->has_sharding()) << m->ToString();
  for (const HloInstruction* inst : m->entry_computation()->instructions()) {
    if (inst->shape().element_type() == S4) {
      EXPECT_EQ(inst->shape().layout().element_size_in_bits(), 4);
      EXPECT_EQ(inst->shape().layout().memory_space(), 1);
    } else if (inst->shape().element_type() == PRED) {
      EXPECT_EQ(inst->shape().layout().element_size_in_bits(), 0);
      EXPECT_EQ(inst->shape().layout().memory_space(), 0);
    }
  }

  // Reshape with differing memory_space is not bypassed.
  ASSERT_OK_AND_ASSIGN(auto ms, ParseAndReturnVerifiedModule(R"hlo(
HloModule memspace_reshape
ENTRY e {
  p = f32[2,4]{1,0} parameter(0)
  r = f32[1,2,4]{2,1,0:S(1)} reshape(p)
  ROOT n = f32[1,2,4]{2,1,0:S(1)} negate(r)
})hlo"));
  EXPECT_THAT(DegenerateDimensionRewriter().Run(ms.get()), IsOkAndHolds(true));
  ASSERT_OK(HloVerifier(/*layout_sensitive=*/true,
                        /*allow_mixed_precision=*/false)
                .Run(ms.get())
                .status());
  const HloInstruction* n2d =
      ms->entry_computation()->root_instruction()->operand(0);
  EXPECT_EQ(n2d->shape().layout().memory_space(), 1);
  EXPECT_EQ(n2d->operand(0)->shape().layout().memory_space(), 1);
}

TEST_F(DegenerateDimensionRewriterTest,
       RewritesPureMapSkipsSideEffectingMapAndNoOpComputations) {
  constexpr absl::string_view kPureMap = R"hlo(
HloModule pure_map
%fn (x: f32[]) -> f32[] {
  %x = f32[] parameter(0)
  ROOT %y = f32[] negate(%x)
}
ENTRY e {
  p = f32[2,4] parameter(0)
  r = f32[1,2,4] reshape(p)
  ROOT m = f32[1,2,4] map(r), dimensions={0,1,2}, to_apply=%fn
})hlo";
  ASSERT_OK_AND_ASSIGN(auto pm, ParseAndReturnVerifiedModule(kPureMap));
  EXPECT_THAT(DegenerateDimensionRewriter().Run(pm.get()), IsOkAndHolds(true));
  EXPECT_THAT(pm->entry_computation()->root_instruction(),
              op::Reshape(op::Map(op::Parameter())));

  constexpr absl::string_view kSideEffectMap = R"hlo(
HloModule side_effect_map
%se (x: f32[]) -> f32[] {
  %x = f32[] parameter(0)
  ROOT %y = f32[] custom-call(%x), custom_call_target="foo",
    custom_call_has_side_effect=true
}
ENTRY e {
  p = f32[2,4] parameter(0)
  r = f32[1,2,4] reshape(p)
  ROOT m = f32[1,2,4] map(r), dimensions={0,1,2}, to_apply=%se
})hlo";
  ASSERT_OK_AND_ASSIGN(auto sm, ParseAndReturnVerifiedModule(kSideEffectMap));
  EXPECT_THAT(DegenerateDimensionRewriter().Run(sm.get()), IsOkAndHolds(false));

  // Large candidate-free computation with non-elementwise and effective-scalar
  // degenerate ops skips post-order construction and returns false cleanly.
  std::string big =
      "HloModule noop\nENTRY e {\n  p = f32[4,8] parameter(0)\n"
      "  s = f32[1,1] constant({{1.0}})\n"
      "  sn = f32[1,1] negate(s)\n"
      "  cp = f32[1,4,8] reshape(p)\n"
      "  cc = f32[1,4,8] copy(cp)\n"
      "  v0 = f32[4,8] add(p, p)\n";
  for (int i = 1; i <= 200; ++i) {
    absl::StrAppend(&big, "  v", i, " = f32[4,8] add(v", i - 1, ", p)\n");
  }
  absl::StrAppend(&big,
                  "  ROOT out = (f32[4,8], f32[1,1], f32[1,4,8]) tuple(v200, "
                  "sn, cc)\n}\n");
  ASSERT_OK_AND_ASSIGN(auto nm, ParseAndReturnVerifiedModule(big));
  EXPECT_THAT(DegenerateDimensionRewriter().Run(nm.get()), IsOkAndHolds(false));
}

}  // namespace

}  // namespace xla
