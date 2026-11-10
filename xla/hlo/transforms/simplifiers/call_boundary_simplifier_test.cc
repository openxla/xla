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

#include "xla/hlo/transforms/simplifiers/call_boundary_simplifier.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "absl/algorithm/container.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parallel/hlo_parallel_utils.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;

class CallBoundarySimplifierTest : public HloHardwareIndependentTestBase {
 protected:
  CallBoundarySimplifierTest()
      : HloHardwareIndependentTestBase(/*verifier_layout_sensitive=*/true) {}
};

TEST_F(CallBoundarySimplifierTest,
       DeduplicatesIdenticalCallOperandsAndRunsCalleeCse) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule deduplicate_call_operands

late_callee {
  p0 = f32[64,64]{1,0} parameter(0)
  p1 = f32[64,64]{1,0} parameter(1)
  p2 = f32[64,64]{1,0} parameter(2)
  exp0 = f32[64,64]{1,0} exponential(p0)
  exp2 = f32[64,64]{1,0} exponential(p2)
  sum = f32[64,64]{1,0} add(exp0, exp2)
  ROOT out = f32[64,64]{1,0} multiply(sum, p1)
}

ENTRY main {
  a = f32[64,64]{1,0} parameter(0)
  b = f32[64,64]{1,0} parameter(1)
  ROOT res = f32[64,64]{1,0} call(a, b, a), to_apply=late_callee, frontend_attributes={inlineable="xla_late"}
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  const HloComputation* callee = module->GetComputationWithName("late_callee");
  ASSERT_NE(callee, nullptr);
  EXPECT_EQ(callee->num_parameters(), 2);
  EXPECT_EQ(absl::c_count_if(callee->instructions(),
                             [](const HloInstruction* inst) {
                               return inst->opcode() == HloOpcode::kExp;
                             }),
            1);
  EXPECT_EQ(module->entry_computation()->root_instruction()->operand_count(),
            2);
}

TEST_F(CallBoundarySimplifierTest,
       DeduplicatesIdenticalCallTupleOutputsAndCompactsUnusedTupleElements) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule deduplicate_and_compact_tuple_outputs

late_callee {
  p0 = f32[64,64]{1,0} parameter(0)
  p1 = f32[64,64]{1,0} parameter(1)
  shared_sum = f32[64,64]{1,0} add(p0, p1)
  dead_neg = f32[64,64]{1,0} negate(p0)
  prod = f32[64,64]{1,0} multiply(p0, p1)
  ROOT out = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) tuple(shared_sum, dead_neg, shared_sum, prod)
}

ENTRY main {
  a = f32[64,64]{1,0} parameter(0)
  b = f32[64,64]{1,0} parameter(1)
  call_out = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) call(a, b), to_apply=late_callee, frontend_attributes={inlineable="xla_late"}
  gte0 = f32[64,64]{1,0} get-tuple-element(call_out), index=0
  gte2 = f32[64,64]{1,0} get-tuple-element(call_out), index=2
  gte3 = f32[64,64]{1,0} get-tuple-element(call_out), index=3
  sum_dup = f32[64,64]{1,0} add(gte0, gte2)
  ROOT root = f32[64,64]{1,0} multiply(sum_dup, gte3)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  HloComputation* callee = module->GetComputationWithName("late_callee");
  ASSERT_NE(callee, nullptr);
  EXPECT_EQ(callee->root_instruction()->shape().tuple_shapes().size(), 2);
  EXPECT_EQ(callee->GetInstructionWithName("dead_neg"), nullptr);
}

TEST_F(CallBoundarySimplifierTest,
       CascadesDeadOutputAndParameterRemovalAcrossProducerConsumerChain) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule cascade_dead_output_and_param_cleanup

fwd_block {
  x = f32[64,64]{1,0} parameter(0)
  w = f32[64,64]{1,0} parameter(1)
  aux_param = f32[64,64]{1,0} parameter(2)
  act = f32[64,64]{1,0} add(x, w)
  scaled = f32[64,64]{1,0} multiply(act, w)
  aux_out = f32[64,64]{1,0} exponential(aux_param)
  ROOT out = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) tuple(act, scaled, aux_out)
}

bwd_block {
  grad = f32[64,64]{1,0} parameter(0)
  saved_act = f32[64,64]{1,0} parameter(1)
  saved_aux = f32[64,64]{1,0} parameter(2)
  dx = f32[64,64]{1,0} add(grad, saved_act)
  dw = f32[64,64]{1,0} multiply(grad, saved_act)
  dead_bwd_out = f32[64,64]{1,0} negate(saved_aux)
  ROOT out = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) tuple(dx, dw, dead_bwd_out)
}

ENTRY main {
  p_x = f32[64,64]{1,0} parameter(0)
  p_w = f32[64,64]{1,0} parameter(1)
  p_aux = f32[64,64]{1,0} parameter(2)
  p_dy = f32[64,64]{1,0} parameter(3)
  fwd = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) call(p_x, p_w, p_aux), to_apply=fwd_block, frontend_attributes={inlineable="xla_late"}
  fwd_act = f32[64,64]{1,0} get-tuple-element(fwd), index=0
  fwd_scaled = f32[64,64]{1,0} get-tuple-element(fwd), index=1
  fwd_aux = f32[64,64]{1,0} get-tuple-element(fwd), index=2
  bwd = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) call(p_dy, fwd_act, fwd_aux), to_apply=bwd_block, frontend_attributes={inlineable="xla_late"}
  bwd_dx = f32[64,64]{1,0} get-tuple-element(bwd), index=0
  bwd_dw = f32[64,64]{1,0} get-tuple-element(bwd), index=1
  ROOT root = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) tuple(fwd_scaled, bwd_dx, bwd_dw)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  const HloComputation* fwd = module->GetComputationWithName("fwd_block");
  const HloComputation* bwd = module->GetComputationWithName("bwd_block");
  ASSERT_NE(fwd, nullptr);
  ASSERT_NE(bwd, nullptr);
  EXPECT_EQ(fwd->num_parameters(), 2);
  EXPECT_EQ(fwd->root_instruction()->shape().tuple_shapes().size(), 2);
  EXPECT_EQ(bwd->num_parameters(), 2);
  EXPECT_EQ(bwd->root_instruction()->shape().tuple_shapes().size(), 2);
}

TEST_F(CallBoundarySimplifierTest,
       CompactsSharedMultiCallerCalleesInPlaceWithoutCloning) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule shared_multi_caller_in_place

shared_block {
  p0 = f32[64,64]{1,0} parameter(0)
  p1 = f32[64,64]{1,0} parameter(1)
  unused_p2 = f32[64,64]{1,0} parameter(2)
  sum = f32[64,64]{1,0} add(p0, p1)
  prod = f32[64,64]{1,0} multiply(p0, p1)
  dead_exp = f32[64,64]{1,0} exponential(unused_p2)
  ROOT out = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) tuple(sum, dead_exp, prod)
}

ENTRY main {
  a = f32[64,64]{1,0} parameter(0)
  b = f32[64,64]{1,0} parameter(1)
  c = f32[64,64]{1,0} parameter(2)
  call0 = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) call(a, b, c), to_apply=shared_block, frontend_attributes={inlineable="xla_late"}
  c0_sum = f32[64,64]{1,0} get-tuple-element(call0), index=0
  c0_prod = f32[64,64]{1,0} get-tuple-element(call0), index=2
  call1 = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) call(c0_sum, c0_prod, c), to_apply=shared_block, frontend_attributes={inlineable="xla_late"}
  c1_sum = f32[64,64]{1,0} get-tuple-element(call1), index=0
  c1_prod = f32[64,64]{1,0} get-tuple-element(call1), index=2
  ROOT root = f32[64,64]{1,0} add(c1_sum, c1_prod)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(module->computation_count(), 2);
  const HloComputation* shared = module->GetComputationWithName("shared_block");
  ASSERT_NE(shared, nullptr);
  EXPECT_EQ(shared->num_parameters(), 2);
  EXPECT_EQ(shared->root_instruction()->shape().tuple_shapes().size(), 2);
}

TEST_F(CallBoundarySimplifierTest, SplitsSharedCalleeOnlyWhenCallSitesDiverge) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule split_divergent_shared_late_callees

shared_block {
  p0 = f32[64,64]{1,0} parameter(0)
  p1 = f32[64,64]{1,0} parameter(1)
  sum = f32[64,64]{1,0} add(p0, p1)
  prod = f32[64,64]{1,0} multiply(p0, p1)
  diff = f32[64,64]{1,0} subtract(p0, p1)
  ROOT out = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) tuple(sum, prod, diff)
}

ENTRY main {
  a = f32[64,64]{1,0} parameter(0)
  b = f32[64,64]{1,0} parameter(1)
  call0 = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) call(a, b), to_apply=shared_block, frontend_attributes={inlineable="xla_late"}
  c0_sum = f32[64,64]{1,0} get-tuple-element(call0), index=0
  c0_prod = f32[64,64]{1,0} get-tuple-element(call0), index=1
  c0_diff = f32[64,64]{1,0} get-tuple-element(call0), index=2
  call1 = (f32[64,64]{1,0}, f32[64,64]{1,0}, f32[64,64]{1,0}) call(c0_sum, c0_prod), to_apply=shared_block, frontend_attributes={inlineable="xla_late"}
  c1_sum = f32[64,64]{1,0} get-tuple-element(call1), index=0
  c1_diff = f32[64,64]{1,0} get-tuple-element(call1), index=2
  combined = f32[64,64]{1,0} add(c1_sum, c1_diff)
  ROOT root = f32[64,64]{1,0} add(combined, c0_diff)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(module->computation_count(), 3);
  const HloInstruction* call0 =
      module->entry_computation()->GetInstructionWithName("call0");
  const HloInstruction* call1 =
      module->entry_computation()->GetInstructionWithName("call1");
  ASSERT_NE(call0, nullptr);
  ASSERT_NE(call1, nullptr);
  EXPECT_EQ(call0->shape().tuple_shapes().size(), 3);
  EXPECT_EQ(call1->shape().tuple_shapes().size(), 2);
}

TEST_F(CallBoundarySimplifierTest,
       RespectsCustomAndDefaultCallFilterPredicates) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule filter_calls

non_late_callee {
  p0 = f32[64,64]{1,0} parameter(0)
  p1 = f32[64,64]{1,0} parameter(1)
  sum = f32[64,64]{1,0} add(p0, p1)
  ROOT out = (f32[64,64]{1,0}, f32[64,64]{1,0}) tuple(sum, sum)
}

ENTRY main {
  a = f32[64,64]{1,0} parameter(0)
  call_out = (f32[64,64]{1,0}, f32[64,64]{1,0}) call(a, a), to_apply=non_late_callee, frontend_attributes={inlineable="false"}
  gte0 = f32[64,64]{1,0} get-tuple-element(call_out), index=0
  gte1 = f32[64,64]{1,0} get-tuple-element(call_out), index=1
  ROOT root = f32[64,64]{1,0} add(gte0, gte1)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(
      RunHloPass(CallBoundarySimplifier(parallel::IsXlaLateCall), module.get()),
      IsOkAndHolds(false));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  const HloComputation* non_late_callee =
      module->GetComputationWithName("non_late_callee");
  ASSERT_NE(non_late_callee, nullptr);
  EXPECT_EQ(non_late_callee->num_parameters(), 1);
}

TEST_F(CallBoundarySimplifierTest,
       PreservesSideEffectingZeroUserCallAndRemovesDeadParam) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule side_effect_zero_user_call

bwd_side_effect {
  p0 = f32[4]{0} parameter(0)
  tok = token[] parameter(1)
  dead_p = f32[4]{0} parameter(2)
  ROOT out = token[] outfeed(p0, tok), outfeed_shape=f32[4]{0}
}

ENTRY main {
  x = f32[4]{0} parameter(0)
  tok = token[] after-all()
  unused_expr = f32[4]{0} negate(x)
  side_call = token[] call(x, tok, unused_expr), to_apply=bwd_side_effect, frontend_attributes={inlineable="xla_late"}
  ROOT r = f32[4]{0} add(x, x)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  const HloComputation* callee =
      module->GetComputationWithName("bwd_side_effect");
  ASSERT_NE(callee, nullptr);
  EXPECT_EQ(callee->num_parameters(), 2);
  EXPECT_EQ(module->entry_computation()->GetInstructionWithName("unused_expr"),
            nullptr);
}

TEST_F(CallBoundarySimplifierTest, RemovesCascadingDeadPureCall) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule cascading_dead_pure_call

prod_callee {
  p0 = f32[4]{0} parameter(0)
  neg = f32[4]{0} negate(p0)
  pos = f32[4]{0} exponential(p0)
  ROOT out = (f32[4]{0}, f32[4]{0}) tuple(neg, pos)
}

cons_callee {
  used = f32[4]{0} parameter(0)
  unused = f32[4]{0} parameter(1)
  ROOT r = f32[4]{0} add(used, used)
}

ENTRY main {
  x = f32[4]{0} parameter(0)
  prod = (f32[4]{0}, f32[4]{0}) call(x), to_apply=prod_callee, frontend_attributes={inlineable="xla_late"}
  prod_g0 = f32[4]{0} get-tuple-element(prod), index=0
  ROOT cons = f32[4]{0} call(x, prod_g0), to_apply=cons_callee, frontend_attributes={inlineable="xla_late"}
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(module->entry_computation()->GetInstructionWithName("prod"),
            nullptr);
  EXPECT_EQ(module->GetComputationWithName("prod_callee"), nullptr);
}

TEST_F(CallBoundarySimplifierTest, RemovesDiamondDeadOperandChainInEntry) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule diamond_dead_operands

callee {
  used = f32[4]{0} parameter(0)
  dead0 = f32[4]{0} parameter(1)
  dead1 = f32[4]{0} parameter(2)
  ROOT r = f32[4]{0} add(used, used)
}

ENTRY main {
  x = f32[4]{0} parameter(0)
  a = f32[4]{0} negate(x)
  b = f32[4]{0} exponential(a)
  ROOT res = f32[4]{0} call(x, a, b), to_apply=callee
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(module->entry_computation()->GetInstructionWithName("a"), nullptr);
  EXPECT_EQ(module->entry_computation()->GetInstructionWithName("b"), nullptr);
}

TEST_F(CallBoundarySimplifierTest,
       CompactsTwoOutputTupleDownToSingleUsedElement) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule compact_to_one_tuple

callee {
  p0 = f32[4]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  dead_out = f32[4]{0} negate(p0)
  live_out = f32[8]{0} exponential(p1)
  ROOT out = (f32[4]{0}, f32[8]{0}) tuple(dead_out, live_out)
}

ENTRY main {
  x = f32[4]{0} parameter(0)
  y = f32[8]{0} parameter(1)
  c = (f32[4]{0}, f32[8]{0}) call(x, y), to_apply=callee
  ROOT g1 = f32[8]{0} get-tuple-element(c), index=1
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  const HloComputation* callee = module->GetComputationWithName("callee");
  ASSERT_NE(callee, nullptr);
  EXPECT_EQ(callee->num_parameters(), 1);
  ASSERT_EQ(callee->root_instruction()->shape().tuple_shapes().size(), 1);
  EXPECT_EQ(callee->root_instruction()->shape().tuple_shapes(0).dimensions(0),
            8);
  EXPECT_EQ(module->entry_computation()->root_instruction()->tuple_index(), 0);
}

TEST_F(CallBoundarySimplifierTest,
       SplitsSharedCalleeOnDivergentDuplicateOperands) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule divergent_dup_operands

shared_callee {
  p0 = f32[4]{0} parameter(0)
  p1 = f32[4]{0} parameter(1)
  e0 = f32[4]{0} exponential(p0)
  e1 = f32[4]{0} exponential(p1)
  ROOT out = f32[4]{0} add(e0, e1)
}

ENTRY main {
  a = f32[4]{0} parameter(0)
  b = f32[4]{0} parameter(1)
  c_same = f32[4]{0} call(a, a), to_apply=shared_callee
  c_diff = f32[4]{0} call(a, b), to_apply=shared_callee
  ROOT out = f32[4]{0} add(c_same, c_diff)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(module->computation_count(), 3);
  const HloInstruction* c_same = FindInstruction(module.get(), "c_same");
  const HloInstruction* c_diff = FindInstruction(module.get(), "c_diff");
  ASSERT_NE(c_same, nullptr);
  ASSERT_NE(c_diff, nullptr);
  EXPECT_EQ(c_same->operand_count(), 1);
  EXPECT_EQ(c_diff->operand_count(), 2);
}

TEST_F(CallBoundarySimplifierTest, CompactsShardedRootTuple) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule compact_tuple_with_root_sharding

callee {
  p0 = f32[4]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  dead_out = f32[4]{0} negate(p0)
  live_out = f32[8]{0} exponential(p1)
  ROOT out = (f32[4]{0}, f32[8]{0}) tuple(dead_out, live_out),
      sharding={{replicated}, {replicated}}
}

ENTRY main {
  x = f32[4]{0} parameter(0)
  y = f32[8]{0} parameter(1)
  c = (f32[4]{0}, f32[8]{0}) call(x, y), to_apply=callee
  ROOT g1 = f32[8]{0} get-tuple-element(c), index=1
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  const HloComputation* callee = module->GetComputationWithName("callee");
  ASSERT_NE(callee, nullptr);
  const HloInstruction* root = callee->root_instruction();
  EXPECT_EQ(root->shape().tuple_shapes().size(), 1);
  ASSERT_TRUE(root->has_sharding());
  EXPECT_TRUE(root->sharding().IsTuple());
  EXPECT_EQ(root->sharding().tuple_elements().size(), 1);
}

TEST_F(CallBoundarySimplifierTest, PreservesSideEffectingDeadCallOperand) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule preserve_side_effect_operand

callee {
  p0 = f32[4]{0} parameter(0)
  p1 = f32[4]{0} parameter(1)
  ROOT out = f32[4]{0} negate(p0)
}

ENTRY main {
  x = f32[4]{0} parameter(0)
  se = f32[4]{0} custom-call(x), custom_call_target="side_effect_op",
      custom_call_has_side_effect=true
  ROOT c = f32[4]{0} call(x, se), to_apply=callee
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  EXPECT_NE(FindInstruction(module.get(), "se"), nullptr);
  const HloInstruction* c = module->entry_computation()->root_instruction();
  EXPECT_EQ(c->operand_count(), 1);
}

}  // namespace
}  // namespace xla
