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

#include "xla/hlo/transforms/simplifiers/call_producer_sinker.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>

#include "absl/algorithm/container.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/simplifiers/call_boundary_simplifier.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;

constexpr absl::string_view kSimpleBroadcastCallHlo = R"hlo(
HloModule simple_broadcast_call
fwd_block {
  x = f32[128,128]{1,0} parameter(0)
  bias = f32[128]{0} parameter(1)
  bcast = f32[128,128]{1,0} broadcast(bias), dimensions={1}
  act = f32[128,128]{1,0} add(x, bcast)
  ROOT out = (f32[128,128]{1,0}, f32[128,128]{1,0}) tuple(act, bcast)
}
bwd_block {
  dy = f32[128,128]{1,0} parameter(0)
  saved = f32[128,128]{1,0} parameter(1)
  ROOT dx = f32[128,128]{1,0} add(dy, saved)
}
ENTRY main {
  p0 = f32[128,128]{1,0} parameter(0)
  p1 = f32[128]{0} parameter(1)
  fwd = (f32[128,128]{1,0}, f32[128,128]{1,0}) call(p0, p1), to_apply=fwd_block
  g0 = f32[128,128]{1,0} get-tuple-element(fwd), index=0
  g1 = f32[128,128]{1,0} get-tuple-element(fwd), index=1
  bwd = f32[128,128]{1,0} call(g0, g1), to_apply=bwd_block
  ROOT res = (f32[128,128]{1,0}, f32[128,128]{1,0}) tuple(g0, bwd)
}
)hlo";

bool ContainsOpcode(const HloComputation* comp, HloOpcode opcode) {
  return absl::c_any_of(
      comp->instructions(),
      [opcode](const HloInstruction* i) { return i->opcode() == opcode; });
}

int64_t RootTupleSize(const HloComputation* comp) {
  return comp->root_instruction()->shape().tuple_shapes().size();
}

class CallProducerSinkerTest : public HloHardwareIndependentTestBase {
 protected:
  CallProducerSinkerTest()
      : HloHardwareIndependentTestBase(/*verifier_layout_sensitive=*/true) {}

  absl::StatusOr<bool> RunProducerSinkerAndBoundarySimplifier(
      HloModule* module) {
    HloPassPipeline pipeline("call-producer-and-boundary-simplifier");
    pipeline.AddPass<CallProducerSinker>();
    pipeline.AddPass<CallBoundarySimplifier>();
    return pipeline.Run(module);
  }
};

// End-to-end example referenced by `call_producer_sinker.h`:
// Before `CallProducerSinker`: large f32[1024,512] upcast crosses the boundary.
// After `CallProducerSinker`: compact bf16[1024,512] leaf (`act`) is appended
//   to `producer`'s root tuple and `convert` is reconstructed inside
//   `consumer`, leaving the original f32 parameter (`q0`) dead.
// After `CallBoundarySimplifier`: dead `q0`, `g`, and `up` are pruned so only
//   the compact bf16[1024,512] leaf crosses the call boundary.
TEST_F(CallProducerSinkerTest, SinksUpcastAcrossCallBoundaryExample) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule sink_upcast_example
producer {
  p0 = bf16[1024,512]{1,0} parameter(0)
  act = bf16[1024,512]{1,0} negate(p0)
  up = f32[1024,512]{1,0} convert(act)
  ROOT out = (f32[1024,512]{1,0}) tuple(up)
}
consumer {
  q0 = f32[1024,512]{1,0} parameter(0)
  ROOT r = f32[1024,512]{1,0} multiply(q0, q0)
}
ENTRY main {
  x = bf16[1024,512]{1,0} parameter(0)
  p = (f32[1024,512]{1,0}) call(x), to_apply=producer
  g = f32[1024,512]{1,0} get-tuple-element(p), index=0
  ROOT c = f32[1024,512]{1,0} call(g), to_apply=consumer
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  // Step 1: CallProducerSinker exposes the bf16 leaf and sinks the convert.
  EXPECT_THAT(RunHloPass(CallProducerSinker(), module.get()),
              IsOkAndHolds(true));
  const HloComputation* producer = module->GetComputationWithName("producer");
  const HloComputation* consumer = module->GetComputationWithName("consumer");
  ASSERT_NE(producer, nullptr);
  ASSERT_NE(consumer, nullptr);
  EXPECT_EQ(RootTupleSize(producer), 2);
  EXPECT_EQ(consumer->num_parameters(), 2);
  EXPECT_TRUE(consumer->parameter_instruction(0)->IsDead());
  EXPECT_EQ(consumer->parameter_instruction(1)->shape().element_type(), BF16);
  EXPECT_TRUE(ContainsOpcode(consumer, HloOpcode::kConvert));

  // Step 2: CallBoundarySimplifier prunes the dead f32 boundary tensor.
  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(RootTupleSize(producer), 1);
  EXPECT_EQ(producer->root_instruction()->operand(0)->shape().element_type(),
            BF16);
  EXPECT_FALSE(ContainsOpcode(producer, HloOpcode::kConvert));
  EXPECT_EQ(consumer->num_parameters(), 1);
  EXPECT_EQ(consumer->parameter_instruction(0)->shape().element_type(), BF16);
  EXPECT_TRUE(ContainsOpcode(consumer, HloOpcode::kConvert));
}

TEST_F(CallProducerSinkerTest, SinksBroadcastedProducerExprAndIsIdempotent) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kSimpleBroadcastCallHlo));
  EXPECT_THAT(RunHloPass(CallProducerSinker(), module.get()),
              IsOkAndHolds(true));
  const HloComputation* bwd = module->GetComputationWithName("bwd_block");
  ASSERT_NE(bwd, nullptr);
  EXPECT_EQ(bwd->num_parameters(), 3);
  EXPECT_TRUE(bwd->parameter_instruction(1)->IsDead());
  EXPECT_EQ(bwd->root_instruction()->operand(1)->opcode(),
            HloOpcode::kBroadcast);
  EXPECT_THAT(RunHloPass(CallProducerSinker(), module.get()),
              IsOkAndHolds(false));

  EXPECT_THAT(RunHloPass(CallBoundarySimplifier(), module.get()),
              IsOkAndHolds(true));
  const HloComputation* fwd = module->GetComputationWithName("fwd_block");
  ASSERT_NE(fwd, nullptr);
  EXPECT_EQ(RootTupleSize(fwd), 1);
  EXPECT_EQ(bwd->num_parameters(), 2);
  EXPECT_THAT(bwd->parameter_instruction(1)->shape().dimensions(),
              ElementsAre(128));
}

TEST_F(CallProducerSinkerTest,
       SinksUpcastAndTrigRopeProducerTreeAcrossCallBoundary) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule sink_upcast_trig
fwd_block {
  x = bf16[128,128]{1,0} parameter(0)
  w = bf16[128,128]{1,0} parameter(1)
  act_bf16 = bf16[128,128]{1,0} add(x, w)
  cos_act = f32[128,128]{1,0} cosine(f32[128,128]{1,0} convert(act_bf16))
  scale = f32[128,128]{1,0} broadcast(f32[] constant(0.5)), dimensions={}
  rope_f32 = f32[128,128]{1,0} multiply(cos_act, scale)
  out_bf16 = bf16[128,128]{1,0} convert(rope_f32)
  ROOT out = (bf16[128,128]{1,0}, f32[128,128]{1,0}) tuple(out_bf16, rope_f32)
}
bwd_block {
  dy = bf16[128,128]{1,0} parameter(0)
  saved = f32[128,128]{1,0} parameter(1)
  ROOT grad = f32[128,128]{1,0} multiply(f32[128,128]{1,0} convert(dy), saved)
}
ENTRY main {
  p0 = bf16[128,128]{1,0} parameter(0)
  p1 = bf16[128,128]{1,0} parameter(1)
  fwd = (bf16[128,128]{1,0}, f32[128,128]{1,0}) call(p0, p1), to_apply=fwd_block
  g0 = bf16[128,128]{1,0} get-tuple-element(fwd), index=0
  g1 = f32[128,128]{1,0} get-tuple-element(fwd), index=1
  bwd = f32[128,128]{1,0} call(g0, g1), to_apply=bwd_block
  ROOT res = (bf16[128,128]{1,0}, f32[128,128]{1,0}) tuple(g0, bwd)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunProducerSinkerAndBoundarySimplifier(module.get()),
              IsOkAndHolds(true));
  const HloComputation* fwd = module->GetComputationWithName("fwd_block");
  ASSERT_NE(fwd, nullptr);
  EXPECT_EQ(fwd->root_instruction()->shape().tuple_shapes(1).element_type(),
            BF16);
  const HloComputation* bwd = module->GetComputationWithName("bwd_block");
  ASSERT_NE(bwd, nullptr);
  EXPECT_EQ(bwd->parameter_instruction(1)->shape().element_type(), BF16);
  EXPECT_TRUE(ContainsOpcode(bwd, HloOpcode::kCos));
}

TEST_F(CallProducerSinkerTest,
       SinksProjectionSliceWhenFullProjectionAlreadyReturnedToConsumer) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule sink_projection_slice
fwd_block {
  lhs = f32[128,128]{1,0} parameter(0)
  rhs = f32[128,384]{1,0} parameter(1)
  proj = f32[128,384]{1,0} dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  q_slice = f32[128,128]{1,0} slice(proj), slice={[0:128], [0:128]}
  q_tanh = f32[128,128]{1,0} tanh(q_slice)
  ROOT out = (f32[128,128]{1,0}, f32[128,384]{1,0}, f32[128,128]{1,0}, f32[128,128]{1,0}) tuple(lhs, proj, q_tanh, q_slice)
}
bwd_block {
  full_proj = f32[128,384]{1,0} parameter(0)
  saved_tanh = f32[128,128]{1,0} parameter(1)
  saved_q = f32[128,128]{1,0} parameter(2)
  k_slice = f32[128,128]{1,0} slice(full_proj), slice={[0:128], [128:256]}
  ROOT res = f32[128,128]{1,0} add(f32[128,128]{1,0} multiply(k_slice, saved_tanh), saved_q)
}
ENTRY main {
  p0 = f32[128,128]{1,0} parameter(0)
  p1 = f32[128,384]{1,0} parameter(1)
  fwd = (f32[128,128]{1,0}, f32[128,384]{1,0}, f32[128,128]{1,0}, f32[128,128]{1,0}) call(p0, p1), to_apply=fwd_block
  g0 = f32[128,128]{1,0} get-tuple-element(fwd), index=0
  g1 = f32[128,384]{1,0} get-tuple-element(fwd), index=1
  g2 = f32[128,128]{1,0} get-tuple-element(fwd), index=2
  g3 = f32[128,128]{1,0} get-tuple-element(fwd), index=3
  bwd = f32[128,128]{1,0} call(g1, g2, g3), to_apply=bwd_block
  ROOT root = (f32[128,128]{1,0}, f32[128,384]{1,0}, f32[128,128]{1,0}) tuple(g0, g1, bwd)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunProducerSinkerAndBoundarySimplifier(module.get()),
              IsOkAndHolds(true));
  const HloComputation* fwd = module->GetComputationWithName("fwd_block");
  ASSERT_NE(fwd, nullptr);
  EXPECT_EQ(RootTupleSize(fwd), 2);
  const HloComputation* bwd = module->GetComputationWithName("bwd_block");
  ASSERT_NE(bwd, nullptr);
  EXPECT_EQ(bwd->num_parameters(), 1);
}

TEST_F(CallProducerSinkerTest,
       DoesNotSinkWhenAddedLeafBytesWouldNotDecreaseBoundarySize) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule no_byte_savings
fwd_block {
  x = f32[128,128]{1,0} parameter(0)
  w1 = f32[128,128]{1,0} parameter(1)
  w2 = f32[128,128]{1,0} parameter(2)
  c1 = f32[128,128]{1,0} convolution(x, w1), dim_labels=bf_io->bf
  c2 = f32[128,128]{1,0} convolution(x, w2), dim_labels=bf_io->bf
  ROOT out = (f32[128,128]{1,0}, f32[128,128]{1,0}) tuple(c1, f32[128,128]{1,0} tanh(c2))
}
bwd_block {
  dy = f32[128,128]{1,0} parameter(0)
  saved = f32[128,128]{1,0} parameter(1)
  ROOT dx = f32[128,128]{1,0} multiply(dy, saved)
}
ENTRY main {
  p0 = f32[128,128]{1,0} parameter(0)
  p1 = f32[128,128]{1,0} parameter(1)
  p2 = f32[128,128]{1,0} parameter(2)
  fwd = (f32[128,128]{1,0}, f32[128,128]{1,0}) call(p0, p1, p2), to_apply=fwd_block
  g0 = f32[128,128]{1,0} get-tuple-element(fwd), index=0
  g1 = f32[128,128]{1,0} get-tuple-element(fwd), index=1
  bwd = f32[128,128]{1,0} call(g0, g1), to_apply=bwd_block
  ROOT res = (f32[128,128]{1,0}, f32[128,128]{1,0}) tuple(g0, bwd)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallProducerSinker(), module.get()),
              IsOkAndHolds(false));
}

TEST_F(CallProducerSinkerTest,
       RejectsIsolatedExpandingSliceComponentWhileSinkingWinningEdge) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule per_component_cost
fwd_block {
  x = f32[256,256]{1,0} parameter(0)
  w = f32[256,512]{1,0} parameter(1)
  bias = f32[256]{0} parameter(2)
  bcast = f32[256,256]{1,0} broadcast(bias), dimensions={1}
  big_proj = f32[256,512]{1,0} dot(x, w), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  small_slice = f32[256,128]{1,0} slice(big_proj), slice={[0:256], [0:128]}
  act = f32[256,256]{1,0} add(x, bcast)
  ROOT out = (f32[256,256]{1,0}, f32[256,256]{1,0}, f32[256,128]{1,0}) tuple(act, bcast, small_slice)
}
bwd_block {
  dy = f32[256,256]{1,0} parameter(0)
  saved_bcast = f32[256,256]{1,0} parameter(1)
  saved_slice = f32[256,128]{1,0} parameter(2)
  half = f32[256,128]{1,0} slice(f32[256,256]{1,0} add(dy, saved_bcast)), slice={[0:256], [0:128]}
  ROOT res = f32[256,128]{1,0} add(half, saved_slice)
}
ENTRY main {
  p0 = f32[256,256]{1,0} parameter(0)
  p1 = f32[256,512]{1,0} parameter(1)
  p2 = f32[256]{0} parameter(2)
  fwd = (f32[256,256]{1,0}, f32[256,256]{1,0}, f32[256,128]{1,0}) call(p0, p1, p2), to_apply=fwd_block
  g0 = f32[256,256]{1,0} get-tuple-element(fwd), index=0
  g1 = f32[256,256]{1,0} get-tuple-element(fwd), index=1
  g2 = f32[256,128]{1,0} get-tuple-element(fwd), index=2
  bwd = f32[256,128]{1,0} call(g0, g1, g2), to_apply=bwd_block
  ROOT res = (f32[256,256]{1,0}, f32[256,128]{1,0}) tuple(g0, bwd)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunProducerSinkerAndBoundarySimplifier(module.get()),
              IsOkAndHolds(true));
  // `bcast` (256 KiB -> 1 KiB param) sinks, while `small_slice` (128 KiB ->
  // 512 KiB `big_proj`) is rejected as its own connected component.
  const HloComputation* fwd = module->GetComputationWithName("fwd_block");
  ASSERT_NE(fwd, nullptr);
  const HloComputation* bwd = module->GetComputationWithName("bwd_block");
  ASSERT_NE(bwd, nullptr);
  EXPECT_EQ(RootTupleSize(fwd), 2);
  EXPECT_THAT(fwd->root_instruction()->shape().tuple_shapes(1).dimensions(),
              ElementsAre(256, 128));
  EXPECT_TRUE(ContainsOpcode(bwd, HloOpcode::kBroadcast));
  EXPECT_THAT(bwd->parameter_instruction(1)->shape().dimensions(),
              ElementsAre(256, 128));
  EXPECT_THAT(bwd->parameter_instruction(2)->shape().dimensions(),
              ElementsAre(256));
}

TEST_F(CallProducerSinkerTest,
       SimplifiesSharedMultiCallerCalleesInPlaceWithoutCloning) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule shared_in_place
fwd_block {
  x = f32[128,128]{1,0} parameter(0)
  bias = f32[128]{0} parameter(1)
  bcast = f32[128,128]{1,0} broadcast(bias), dimensions={1}
  act = f32[128,128]{1,0} add(x, bcast)
  ROOT out = (f32[128,128]{1,0}, f32[128,128]{1,0}) tuple(act, bcast)
}
bwd_block {
  dy = f32[128,128]{1,0} parameter(0)
  saved = f32[128,128]{1,0} parameter(1)
  ROOT dx = f32[128,128]{1,0} add(dy, saved)
}
ENTRY main {
  p_x = f32[128,128]{1,0} parameter(0)
  p_b0 = f32[128]{0} parameter(1)
  p_b1 = f32[128]{0} parameter(2)
  fwd0 = (f32[128,128]{1,0}, f32[128,128]{1,0}) call(p_x, p_b0), to_apply=fwd_block
  f0_a = f32[128,128]{1,0} get-tuple-element(fwd0), index=0
  f0_b = f32[128,128]{1,0} get-tuple-element(fwd0), index=1
  fwd1 = (f32[128,128]{1,0}, f32[128,128]{1,0}) call(f0_a, p_b1), to_apply=fwd_block
  f1_a = f32[128,128]{1,0} get-tuple-element(fwd1), index=0
  f1_b = f32[128,128]{1,0} get-tuple-element(fwd1), index=1
  bwd1 = f32[128,128]{1,0} call(f1_a, f1_b), to_apply=bwd_block
  bwd0 = f32[128,128]{1,0} call(bwd1, f0_b), to_apply=bwd_block
  ROOT res = (f32[128,128]{1,0}, f32[128,128]{1,0}) tuple(f1_a, bwd0)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunProducerSinkerAndBoundarySimplifier(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(module->computation_count(), 3);
  const HloComputation* fwd = module->GetComputationWithName("fwd_block");
  ASSERT_NE(fwd, nullptr);
  EXPECT_EQ(RootTupleSize(fwd), 1);
  const HloComputation* bwd = module->GetComputationWithName("bwd_block");
  ASSERT_NE(bwd, nullptr);
  EXPECT_THAT(bwd->parameter_instruction(1)->shape().dimensions(),
              ElementsAre(128));
  EXPECT_EQ(bwd->root_instruction()->operand(1)->opcode(),
            HloOpcode::kBroadcast);
}

TEST_F(CallProducerSinkerTest,
       SplitsSharedProducerAndConsumerCalleesWhenSinkingDiverges) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule split_divergent
fwd_block {
  x = f32[128,128]{1,0} parameter(0)
  bias = f32[128]{0} parameter(1)
  bcast = f32[128,128]{1,0} broadcast(bias), dimensions={0}
  act = f32[128,128]{1,0} add(x, bcast)
  ROOT out = (f32[128,128]{1,0}, f32[128,128]{1,0}) tuple(act, bcast)
}
bwd_block {
  grad = f32[128,128]{1,0} parameter(0)
  saved = f32[128,128]{1,0} parameter(1)
  ROOT dx = f32[128,128]{1,0} multiply(grad, saved)
}
ENTRY main {
  p_x0 = f32[128,128]{1,0} parameter(0)
  p_b0 = f32[128]{0} parameter(1)
  p_x1 = f32[128,128]{1,0} parameter(2)
  p_b1 = f32[128]{0} parameter(3)
  p_dy = f32[128,128]{1,0} parameter(4)
  fwd0 = (f32[128,128]{1,0}, f32[128,128]{1,0}) call(p_x0, p_b0), to_apply=fwd_block
  f0_a = f32[128,128]{1,0} get-tuple-element(fwd0), index=0
  f0_b = f32[128,128]{1,0} get-tuple-element(fwd0), index=1
  fwd1 = (f32[128,128]{1,0}, f32[128,128]{1,0}) call(p_x1, p_b1), to_apply=fwd_block
  f1_a = f32[128,128]{1,0} get-tuple-element(fwd1), index=0
  f1_b = f32[128,128]{1,0} get-tuple-element(fwd1), index=1
  bwd0 = f32[128,128]{1,0} call(p_dy, f0_b), to_apply=bwd_block
  bwd1 = f32[128,128]{1,0} call(bwd0, f1_b), to_apply=bwd_block
  ROOT root = (f32[128,128]{1,0}, f32[128,128]{1,0}, f32[128,128]{1,0}, f32[128,128]{1,0}) tuple(f0_a, f1_a, f1_b, bwd1)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunProducerSinkerAndBoundarySimplifier(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(module->computation_count(), 5);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fwd0 = root->operand(0)->operand(0);
  const HloInstruction* fwd1 = root->operand(1)->operand(0);
  const HloInstruction* bwd1 = root->operand(3);
  const HloInstruction* bwd0 = bwd1->operand(0);
  EXPECT_EQ(RootTupleSize(fwd0->to_apply()), 1);
  EXPECT_EQ(RootTupleSize(fwd1->to_apply()), 2);
  EXPECT_TRUE(ContainsOpcode(bwd0->to_apply(), HloOpcode::kBroadcast));
  EXPECT_FALSE(ContainsOpcode(bwd1->to_apply(), HloOpcode::kBroadcast));
}

TEST_F(CallProducerSinkerTest, AdaptsSunkExpressionLayoutViaUpdateLayoutFn) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule cross_type_layout_update
fwd_block {
  x = bf16[128,128]{1,0} parameter(0)
  w = bf16[128,128]{1,0} parameter(1)
  act_bf16 = bf16[128,128]{1,0} add(x, w)
  act_f32 = f32[128,128]{1,0} convert(act_bf16)
  ROOT out = (bf16[128,128]{1,0}, f32[128,128]{1,0}) tuple(act_bf16, act_f32)
}
bwd_block {
  dy = f32[128,128]{0,1} parameter(0)
  saved = f32[128,128]{0,1} parameter(1)
  ROOT dx = f32[128,128]{0,1} add(dy, saved)
}
ENTRY main {
  p0 = bf16[128,128]{1,0} parameter(0)
  p1 = bf16[128,128]{1,0} parameter(1)
  p2 = f32[128,128]{0,1} parameter(2)
  fwd = (bf16[128,128]{1,0}, f32[128,128]{1,0}) call(p0, p1), to_apply=fwd_block
  g0 = bf16[128,128]{1,0} get-tuple-element(fwd), index=0
  g1_raw = f32[128,128]{1,0} get-tuple-element(fwd), index=1
  g1 = f32[128,128]{0,1} copy(g1_raw)
  bwd = f32[128,128]{0,1} call(p2, g1), to_apply=bwd_block
  ROOT res = (bf16[128,128]{1,0}, f32[128,128]{0,1}) tuple(g0, bwd)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  bool callback_called = false;
  const Tile kExpectedTile({8, 128});
  auto update_layout = [&](Shape* shape) {
    callback_called = true;
    if (shape->IsArray() && shape->dimensions().size() == 2) {
      shape->mutable_layout()->mutable_tiles()->push_back(kExpectedTile);
    }
  };
  EXPECT_THAT(RunHloPass(CallProducerSinker(update_layout), module.get()),
              IsOkAndHolds(true));
  EXPECT_TRUE(callback_called);
  const HloComputation* bwd = module->GetComputationWithName("bwd_block");
  ASSERT_NE(bwd, nullptr);
  const HloInstruction* cloned_convert = bwd->root_instruction()->operand(1);
  ASSERT_EQ(cloned_convert->opcode(), HloOpcode::kConvert);
  EXPECT_EQ(cloned_convert->shape().layout(), LayoutUtil::MakeLayout({0, 1}));
  const HloInstruction* layout_copy = cloned_convert->operand(0);
  ASSERT_EQ(layout_copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(layout_copy->shape().element_type(), BF16);
  EXPECT_THAT(layout_copy->shape().layout().minor_to_major(),
              ElementsAre(0, 1));
  EXPECT_THAT(layout_copy->shape().layout().tiles(),
              ElementsAre(kExpectedTile));
}

TEST_F(CallProducerSinkerTest, RespectsDefaultCustomAndNullCallFilters) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> filtered,
                       ParseAndReturnVerifiedModule(kSimpleBroadcastCallHlo));
  EXPECT_THAT(RunHloPass(CallProducerSinker(
                             /*update_layout=*/nullptr,
                             [](const HloInstruction*) { return false; }),
                         filtered.get()),
              IsOkAndHolds(false));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> null_filter,
                       ParseAndReturnVerifiedModule(kSimpleBroadcastCallHlo));
  EXPECT_THAT(RunHloPass(CallProducerSinker(/*update_layout=*/nullptr,
                                            /*call_filter=*/nullptr),
                         null_filter.get()),
              IsOkAndHolds(true));
}

TEST_F(CallProducerSinkerTest, ReusesExistingConsumerParameterForSharedLeaf) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule reuse_existing_param
fwd_block {
  x = bf16[128,128]{1,0} parameter(0)
  w = bf16[128,128]{1,0} parameter(1)
  act_bf16 = bf16[128,128]{1,0} add(x, w)
  act_f32 = f32[128,128]{1,0} convert(act_bf16)
  ROOT out = (bf16[128,128]{1,0}, f32[128,128]{1,0}) tuple(act_bf16, act_f32)
}
bwd_block {
  s_bf16 = bf16[128,128]{1,0} parameter(0)
  s_f32 = f32[128,128]{1,0} parameter(1)
  ROOT res = f32[128,128]{1,0} add(f32[128,128]{1,0} convert(s_bf16), s_f32)
}
ENTRY main {
  p0 = bf16[128,128]{1,0} parameter(0)
  p1 = bf16[128,128]{1,0} parameter(1)
  fwd = (bf16[128,128]{1,0}, f32[128,128]{1,0}) call(p0, p1), to_apply=fwd_block
  g0 = bf16[128,128]{1,0} get-tuple-element(fwd), index=0
  g1 = f32[128,128]{1,0} get-tuple-element(fwd), index=1
  bwd = f32[128,128]{1,0} call(g0, g1), to_apply=bwd_block
  ROOT res = (bf16[128,128]{1,0}, f32[128,128]{1,0}) tuple(g0, bwd)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(CallProducerSinker(), module.get()),
              IsOkAndHolds(true));
  const HloComputation* bwd = module->GetComputationWithName("bwd_block");
  ASSERT_NE(bwd, nullptr);
  EXPECT_EQ(bwd->num_parameters(), 2);
  EXPECT_TRUE(bwd->parameter_instruction(1)->IsDead());
}

TEST_F(CallProducerSinkerTest, SkipsShardedControlDependentAndAliasedCalls) {
  // Sharded consumer parameter blocks sinking.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> sharded,
                       ParseAndReturnVerifiedModule(kSimpleBroadcastCallHlo));
  FindInstruction(sharded.get(), "saved")
      ->set_sharding(HloSharding::Replicate());
  EXPECT_THAT(RunHloPass(CallProducerSinker(), sharded.get()),
              IsOkAndHolds(false));

  // Control dependency on producer expression blocks sinking.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> ctrl_dep,
                       ParseAndReturnVerifiedModule(kSimpleBroadcastCallHlo));
  ASSERT_OK(
      FindInstruction(ctrl_dep.get(), "x")
          ->AddControlDependencyTo(FindInstruction(ctrl_dep.get(), "bcast")));
  EXPECT_THAT(RunHloPass(CallProducerSinker(), ctrl_dep.get()),
              IsOkAndHolds(false));

  // Output-to-operand aliasing on producer call blocks sinking.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> aliased,
                       ParseAndReturnVerifiedModule(kSimpleBroadcastCallHlo));
  FindInstruction(aliased.get(), "fwd")
      ->set_output_to_operand_aliasing({{{0}, {0, {}}}});
  EXPECT_THAT(RunHloPass(CallProducerSinker(), aliased.get()),
              IsOkAndHolds(false));
}

}  // namespace
}  // namespace xla
