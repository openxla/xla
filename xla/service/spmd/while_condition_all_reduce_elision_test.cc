/* Copyright 2027 The OpenXLA Authors.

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

#include "xla/service/spmd/while_condition_all_reduce_elision.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_verifier.h"
#include "xla/tsl/platform/test_benchmark.h"

namespace xla::spmd {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
namespace op = ::xla::testing::opcode_matchers;

int64_t CountAllReduces(const HloComputation* computation) {
  int64_t count = 0;
  for (const HloInstruction* inst : computation->instructions()) {
    if (inst->opcode() == HloOpcode::kAllReduce) {
      ++count;
    }
  }
  return count;
}

// Builds a standard 2-element `(val: s32[2], lim: s32[2])` post-partitioned
// while loop with customizable body ops, condition tail, and extra helpers.
std::string MakePostPartitionedWhileHlo(
    absl::string_view body_update, absl::string_view body_extra = "",
    absl::string_view body_compare_dir = "LT", absl::string_view cond_tail = R"(
  init = pred[] constant(false)
  local_red = pred[] reduce(active, init), dimensions={0}, to_apply=or_red
  ROOT ar = pred[] all-reduce(local_red), channel_id=1,
    replica_groups={{0,1}}, use_global_device_ids=true, to_apply=or_red)",
    absl::string_view extra_comps = "") {
  return absl::StrReplaceAll(
      R"hlo(
HloModule post_partitioned_while

or_red {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT res = pred[] or(lhs, rhs)
}

add_s32 {
  lhs = s32[] parameter(0)
  rhs = s32[] parameter(1)
  ROOT res = s32[] add(lhs, rhs)
}

$extra_comps

while_body {
  state = (s32[2], s32[2]) parameter(0)
  val = s32[2] get-tuple-element(state), index=0
  lim = s32[2] get-tuple-element(state), index=1
  active = pred[2] compare(val, lim), direction=$body_compare_dir
  one = s32[] constant(1)
  ones = s32[2] broadcast(one), dimensions={}
  inc = s32[2] add(val, ones)
  $body_extra
  next_val = s32[2] $body_update
  ROOT out = (s32[2], s32[2]) tuple(next_val, lim)
}

while_cond {
  state = (s32[2], s32[2]) parameter(0)
  val = s32[2] get-tuple-element(state), index=0
  lim = s32[2] get-tuple-element(state), index=1
  active = pred[2] compare(val, lim), direction=LT
  $cond_tail
}

ENTRY main {
  zero = s32[] constant(0)
  init_val = s32[2] broadcast(zero), dimensions={}
  lim = s32[2] parameter(0)
  state = (s32[2], s32[2]) tuple(init_val, lim)
  loop = (s32[2], s32[2]) while(state), condition=while_cond, body=while_body
  ROOT res = s32[2] get-tuple-element(loop), index=0
}
)hlo",
      {{"$body_update", body_update},
       {"$body_extra", body_extra},
       {"$body_compare_dir", body_compare_dir},
       {"$cond_tail", cond_tail},
       {"$extra_comps", extra_comps}});
}

class WhileConditionAllReduceElisionTest
    : public HloHardwareIndependentTestBase {};

TEST_F(WhileConditionAllReduceElisionTest,
       ElidesBasicWhileAndMatchesNumericalSemantics) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
                           "select(active, inc, val)")));
  WhileConditionAllReduceElision pass(/*num_partitions=*/2, /*num_replicas=*/1);
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(true));

  HloInstruction* while_op = FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(while_op, nullptr);
  EXPECT_EQ(CountAllReduces(while_op->while_condition()), 0);
  EXPECT_THAT(while_op->while_condition()->root_instruction(), op::Reduce());

  Literal shard0_in = LiteralUtil::CreateR1<int32_t>({1, 2});
  Literal shard1_in = LiteralUtil::CreateR1<int32_t>({5, 7});
  ASSERT_OK_AND_ASSIGN(Literal shard0_out,
                       HloEvaluator().Evaluate(*module, {&shard0_in}));
  ASSERT_OK_AND_ASSIGN(Literal shard1_out,
                       HloEvaluator().Evaluate(*module, {&shard1_in}));
  EXPECT_EQ(shard0_out, LiteralUtil::CreateR1<int32_t>({1, 2}));
  EXPECT_EQ(shard1_out, LiteralUtil::CreateR1<int32_t>({5, 7}));
}

TEST_F(WhileConditionAllReduceElisionTest, ElidesDeMorganNotAndReduce) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule de_morgan_not_and

and_red {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT res = pred[] and(lhs, rhs)
}

while_body {
  state = (s32[2], s32[2]) parameter(0)
  val = s32[2] get-tuple-element(state), index=0
  lim = s32[2] get-tuple-element(state), index=1
  done = pred[2] compare(val, lim), direction=GE
  one = s32[] constant(1)
  ones = s32[2] broadcast(one), dimensions={}
  inc = s32[2] add(val, ones)
  next_val = s32[2] select(done, val, inc)
  ROOT out = (s32[2], s32[2]) tuple(next_val, lim)
}

while_cond {
  state = (s32[2], s32[2]) parameter(0)
  val = s32[2] get-tuple-element(state), index=0
  lim = s32[2] get-tuple-element(state), index=1
  done = pred[2] compare(val, lim), direction=GE
  init = pred[] constant(true)
  local_and = pred[] reduce(done, init), dimensions={0}, to_apply=and_red
  ar = pred[] all-reduce(local_and), channel_id=1,
    replica_groups={{0,1}}, use_global_device_ids=true, to_apply=and_red
  ROOT cont = pred[] not(ar)
}

ENTRY main {
  val = s32[2] parameter(0)
  lim = s32[2] parameter(1)
  state = (s32[2], s32[2]) tuple(val, lim)
  loop = (s32[2], s32[2]) while(state), condition=while_cond, body=while_body
  ROOT res = s32[2] get-tuple-element(loop), index=0
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  WhileConditionAllReduceElision pass(/*num_partitions=*/2, /*num_replicas=*/1);
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
  HloInstruction* while_op = FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(while_op, nullptr);
  EXPECT_EQ(CountAllReduces(while_op->while_condition()), 0);
  EXPECT_THAT(while_op->while_condition()->root_instruction(),
              op::Not(op::Reduce()));
}

TEST_F(WhileConditionAllReduceElisionTest,
       ElidesBooleanAlgebraBroadcastMaskIntAddCarriedPredAndDeadState) {
  // Covers compound OR condition `or(active_a, active_b)`, flipped compare
  // (`lim_a > a`), `select(not(active_a), old, new)`, strengthened mask
  // `and(active_b, extra)`, `broadcast(active_a)` for 2D state, integral
  // `add(c, convert(active_a))`, carried predicate updated via `and`, pure
  // `rng-bit-generator`, loop-invariant replicated state, and dead unmasked
  // tuple state not in V_obs.
  constexpr absl::string_view kValidHlo = R"hlo(
HloModule compound_quiescence_features

or_red {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT res = pred[] or(lhs, rhs)
}

while_body {
  state = (s32[2], s32[2], s32[2], s32[2], f32[2,4], s32[2], pred[2],
           u64[2,2], f32[], s32[2]) parameter(0)
  a = s32[2] get-tuple-element(state), index=0
  lim_a = s32[2] get-tuple-element(state), index=1
  b = s32[2] get-tuple-element(state), index=2
  lim_b = s32[2] get-tuple-element(state), index=3
  mat = f32[2,4] get-tuple-element(state), index=4
  c = s32[2] get-tuple-element(state), index=5
  carried = pred[2] get-tuple-element(state), index=6
  key = u64[2,2] get-tuple-element(state), index=7
  inv_scalar = f32[] get-tuple-element(state), index=8
  dead = s32[2] get-tuple-element(state), index=9

  active_a = pred[2] compare(lim_a, a), direction=GT
  active_b = pred[2] compare(b, lim_b), direction=LT
  one = s32[] constant(1)
  ones = s32[2] broadcast(one), dimensions={}

  not_a = pred[2] not(active_a)
  a_inc = s32[2] add(a, ones)
  next_a = s32[2] select(not_a, a, a_inc)

  extra = pred[2] compare(b, a), direction=LE
  strong_b = pred[2] and(active_b, extra)
  b_inc = s32[2] add(b, ones)
  next_b = s32[2] select(strong_b, b_inc, b)

  rng_out = (u64[2,2], f32[2,4]) rng-bit-generator(key), algorithm=rng_three_fry
  cand_key = u64[2,2] get-tuple-element(rng_out), index=0
  noise = f32[2,4] get-tuple-element(rng_out), index=1
  mat_noisy = f32[2,4] add(mat, noise)
  active_mat = pred[2,4] broadcast(active_a), dimensions={0}
  next_mat = f32[2,4] select(active_mat, mat_noisy, mat)
  active_key = pred[2,2] broadcast(active_a), dimensions={0}
  next_key = u64[2,2] select(active_key, cand_key, key)

  delta_c = s32[2] convert(active_a)
  next_c = s32[2] add(c, delta_c)
  next_carried = pred[2] and(carried, active_b)
  next_dead = s32[2] add(dead, ones)

  ROOT out = (s32[2], s32[2], s32[2], s32[2], f32[2,4], s32[2], pred[2],
              u64[2,2], f32[], s32[2])
    tuple(next_a, lim_a, next_b, lim_b, next_mat, next_c, next_carried,
          next_key, inv_scalar, next_dead)
}

while_cond {
  state = (s32[2], s32[2], s32[2], s32[2], f32[2,4], s32[2], pred[2],
           u64[2,2], f32[], s32[2]) parameter(0)
  a = s32[2] get-tuple-element(state), index=0
  lim_a = s32[2] get-tuple-element(state), index=1
  b = s32[2] get-tuple-element(state), index=2
  lim_b = s32[2] get-tuple-element(state), index=3
  carried = pred[2] get-tuple-element(state), index=6
  active_a = pred[2] compare(a, lim_a), direction=LT
  active_b = pred[2] compare(b, lim_b), direction=LT
  ab = pred[2] or(active_a, active_b)
  any_active = pred[2] or(ab, carried)
  init = pred[] constant(false)
  local_red = pred[] reduce(any_active, init), dimensions={0}, to_apply=or_red
  ROOT ar = pred[] all-reduce(local_red), channel_id=1,
    replica_groups={{0,1}}, use_global_device_ids=true, to_apply=or_red
}

ENTRY main {
  s = (s32[2], s32[2], s32[2], s32[2], f32[2,4], s32[2], pred[2],
       u64[2,2], f32[], s32[2]) parameter(0)
  loop = (s32[2], s32[2], s32[2], s32[2], f32[2,4], s32[2], pred[2],
          u64[2,2], f32[], s32[2]) while(s),
    condition=while_cond, body=while_body
  ROOT res = f32[2,4] get-tuple-element(loop), index=4
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kValidHlo));
  WhileConditionAllReduceElision pass(/*num_partitions=*/2, /*num_replicas=*/1);
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
  HloInstruction* while_op = FindInstruction(module.get(), HloOpcode::kWhile);
  ASSERT_NE(while_op, nullptr);
  EXPECT_EQ(CountAllReduces(while_op->while_condition()), 0);
}

TEST_F(WhileConditionAllReduceElisionTest,
       ElidesMultiDimChainAndPartialChainOnHybrid2DMesh) {
  // 2x2 mesh: data={0,2},{1,3}, model={0,1},{2,3}.
  // 1) Zero body collectives -> elides BOTH ar_data and ar_model.
  constexpr absl::string_view kChainTail = R"(
  init = pred[] constant(false)
  local_red = pred[] reduce(active, init), dimensions={0}, to_apply=or_red
  ar_data = pred[] all-reduce(local_red), channel_id=2,
    replica_groups={{0,2},{1,3}}, use_global_device_ids=true, to_apply=or_red
  ROOT ar_model = pred[] all-reduce(ar_data), channel_id=3,
    replica_groups={{0,1},{2,3}}, use_global_device_ids=true, to_apply=or_red)";

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> full_mod,
      ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
          "select(active, inc, val)", /*body_extra=*/"", "LT", kChainTail)));
  WhileConditionAllReduceElision pass4(/*num_partitions=*/4,
                                       /*num_replicas=*/1);
  EXPECT_THAT(pass4.Run(full_mod.get()), IsOkAndHolds(true));
  EXPECT_EQ(CountAllReduces(FindInstruction(full_mod.get(), HloOpcode::kWhile)
                                ->while_condition()),
            0);

  // 2) Model-axis collective in body -> keeps ar_model, elides ar_data.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> partial_mod,
      ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
          "select(active, ar_m, val)",
          "ar_m = s32[2] all-reduce(val), channel_id=1, "
          "replica_groups={{0,1},{2,3}}, use_global_device_ids=true, "
          "to_apply=add_s32",
          "LT", kChainTail)));
  EXPECT_THAT(pass4.Run(partial_mod.get()), IsOkAndHolds(true));
  HloComputation* cond =
      FindInstruction(partial_mod.get(), HloOpcode::kWhile)->while_condition();
  EXPECT_EQ(CountAllReduces(cond), 1);
  EXPECT_THAT(cond->root_instruction(), op::AllReduce(op::Reduce()));
  EXPECT_THAT(cond->root_instruction()->replica_groups()[0].replica_ids(),
              ElementsAre(0, 1));
  EXPECT_THAT(cond->root_instruction()->replica_groups()[1].replica_ids(),
              ElementsAre(2, 3));
}

TEST_F(WhileConditionAllReduceElisionTest,
       ElidesWithConditionalAndModelCollectiveInCondition) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule cond_model_collective_and_conditional

or_red {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT res = pred[] or(lhs, rhs)
}

add_s32 {
  lhs = s32[] parameter(0)
  rhs = s32[] parameter(1)
  ROOT res = s32[] add(lhs, rhs)
}

true_branch {
  val = s32[2] parameter(0)
  one = s32[] constant(1)
  ones = s32[2] broadcast(one), dimensions={}
  ROOT inc = s32[2] add(val, ones)
}

false_branch {
  ROOT val = s32[2] parameter(0)
}

while_body {
  state = (s32[2], s32[2]) parameter(0)
  val = s32[2] get-tuple-element(state), index=0
  lim = s32[2] get-tuple-element(state), index=1
  sum_m = s32[2] all-reduce(val), channel_id=11,
    replica_groups={{0,1},{2,3}}, use_global_device_ids=true, to_apply=add_s32
  active = pred[2] compare(sum_m, lim), direction=LT
  init = pred[] constant(false)
  any_active = pred[] reduce(active, init), dimensions={0}, to_apply=or_red
  next_val = s32[2] conditional(any_active, val, val),
    true_computation=true_branch, false_computation=false_branch
  ROOT out = (s32[2], s32[2]) tuple(next_val, lim)
}

while_cond {
  state = (s32[2], s32[2]) parameter(0)
  val = s32[2] get-tuple-element(state), index=0
  lim = s32[2] get-tuple-element(state), index=1
  sum_m = s32[2] all-reduce(val), channel_id=10,
    replica_groups={{0,1},{2,3}}, use_global_device_ids=true, to_apply=add_s32
  active = pred[2] compare(sum_m, lim), direction=LT,
    sharding={devices=[2,2]<=[4] last_tile_dim_replicate}
  init = pred[] constant(false)
  local_red = pred[] reduce(active, init), dimensions={0}, to_apply=or_red
  ROOT ar_data = pred[] all-reduce(local_red), channel_id=12,
    replica_groups={{0,2},{1,3}}, use_global_device_ids=true, to_apply=or_red
}

ENTRY main {
  val = s32[2] parameter(0)
  lim = s32[2] parameter(1)
  state = (s32[2], s32[2]) tuple(val, lim)
  loop = (s32[2], s32[2]) while(state), condition=while_cond, body=while_body
  ROOT res = s32[2] get-tuple-element(loop), index=0
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  WhileConditionAllReduceElision pass(/*num_partitions=*/4, /*num_replicas=*/1);
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
  HloComputation* cond =
      FindInstruction(module.get(), HloOpcode::kWhile)->while_condition();
  EXPECT_EQ(CountAllReduces(cond), 1);  // `sum_m` kept, `ar_data` elided.
  EXPECT_THAT(cond->root_instruction(), op::Reduce());
}

TEST_F(WhileConditionAllReduceElisionTest,
       ClonesSharedConditionWithPartialElisionAndFreshChannelIds) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule shared_cond_partial

or_red {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT res = pred[] or(lhs, rhs)
}

add_s32 {
  lhs = s32[] parameter(0)
  rhs = s32[] parameter(1)
  ROOT res = s32[] add(lhs, rhs)
}

good_body {
  state = (s32[2], s32[2]) parameter(0)
  val = s32[2] get-tuple-element(state), index=0
  lim = s32[2] get-tuple-element(state), index=1
  active = pred[2] compare(val, lim), direction=LT
  ar_m = s32[2] all-reduce(val), channel_id=1,
    replica_groups={{0,1},{2,3}}, use_global_device_ids=true, to_apply=add_s32
  next_val = s32[2] select(active, ar_m, val)
  ROOT out = (s32[2], s32[2]) tuple(next_val, lim)
}

bad_body {
  state = (s32[2], s32[2]) parameter(0)
  val = s32[2] get-tuple-element(state), index=0
  lim = s32[2] get-tuple-element(state), index=1
  one = s32[] constant(1)
  ones = s32[2] broadcast(one), dimensions={}
  ROOT out = (s32[2], s32[2]) tuple(add(val, ones), lim)
}

shared_cond {
  state = (s32[2], s32[2]) parameter(0)
  val = s32[2] get-tuple-element(state), index=0
  lim = s32[2] get-tuple-element(state), index=1
  active = pred[2] compare(val, lim), direction=LT
  init = pred[] constant(false)
  local_red = pred[] reduce(active, init), dimensions={0}, to_apply=or_red
  ar_data = pred[] all-reduce(local_red), channel_id=2,
    replica_groups={{0,2},{1,3}}, use_global_device_ids=true, to_apply=or_red
  ROOT ar_model = pred[] all-reduce(ar_data), channel_id=3,
    replica_groups={{0,1},{2,3}}, use_global_device_ids=true, to_apply=or_red
}

ENTRY main {
  val = s32[2] parameter(0)
  lim = s32[2] parameter(1)
  state = (s32[2], s32[2]) tuple(val, lim)
  loop_good = (s32[2], s32[2]) while(state),
    condition=shared_cond, body=good_body
  loop_bad = (s32[2], s32[2]) while(state),
    condition=shared_cond, body=bad_body
  a = s32[2] get-tuple-element(loop_good), index=0
  b = s32[2] get-tuple-element(loop_bad), index=0
  ROOT res = s32[2] add(a, b)
}
)hlo";

  // Replace inline `add` in `bad_body` with named instruction for HLO parser.
  std::string hlo = absl::StrReplaceAll(
      kHlo, {{"ROOT out = (s32[2], s32[2]) tuple(add(val, ones), lim)",
              "inc = s32[2] add(val, ones)\n"
              "  ROOT out = (s32[2], s32[2]) tuple(inc, lim)"}});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  WhileConditionAllReduceElision pass(/*num_partitions=*/4, /*num_replicas=*/1);
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(true));

  HloVerifier verifier(/*layout_sensitive=*/false,
                       /*allow_mixed_precision=*/false);
  EXPECT_OK(verifier.Run(module.get()));
  const HloInstruction* loop_good = FindInstruction(module.get(), "loop_good");
  const HloInstruction* loop_bad = FindInstruction(module.get(), "loop_bad");
  ASSERT_NE(loop_good, nullptr);
  ASSERT_NE(loop_bad, nullptr);
  EXPECT_NE(loop_good->while_condition(), loop_bad->while_condition());
  EXPECT_EQ(CountAllReduces(loop_good->while_condition()), 1);
  EXPECT_EQ(CountAllReduces(loop_bad->while_condition()), 2);
}

TEST_F(WhileConditionAllReduceElisionTest,
       ElidesThroughHelperCallNestedWhileNonTupleAndUnevenPaddingMap) {
  // 1) Helper kCall + nested while (processed bottom-up).
  constexpr absl::string_view kExtra = R"(
step_helper {
  v = s32[2] parameter(0)
  act = pred[2] parameter(1)
  one = s32[] constant(1)
  ones = s32[2] broadcast(one), dimensions={}
  inc = s32[2] add(v, ones)
  ROOT out = s32[2] select(act, inc, v)
}
inner_body {
  st = (s32[2], s32[2]) parameter(0)
  v = s32[2] get-tuple-element(st), index=0
  l = s32[2] get-tuple-element(st), index=1
  act = pred[2] compare(v, l), direction=LT
  nv = s32[2] call(v, act), to_apply=step_helper
  ROOT out = (s32[2], s32[2]) tuple(nv, l)
}
inner_cond {
  st = (s32[2], s32[2]) parameter(0)
  v = s32[2] get-tuple-element(st), index=0
  l = s32[2] get-tuple-element(st), index=1
  act = pred[2] compare(v, l), direction=LT
  init = pred[] constant(false)
  lr = pred[] reduce(act, init), dimensions={0}, to_apply=or_red
  ROOT ar = pred[] all-reduce(lr), channel_id=2,
    replica_groups={{0,1}}, use_global_device_ids=true, to_apply=or_red
})";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> nested_mod,
      ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
          "select(active, inner_v, val)",
          "inner = (s32[2], s32[2]) while(state), condition=inner_cond, "
          "body=inner_body\n  inner_v = s32[2] get-tuple-element(inner), "
          "index=0",
          "LT",
          "init = pred[] constant(false)\n"
          "  lr = pred[] reduce(active, init), dimensions={0}, "
          "to_apply=or_red\n"
          "  ROOT ar = pred[] all-reduce(lr), channel_id=1, "
          "replica_groups={{0,1}}, use_global_device_ids=true, to_apply=or_red",
          kExtra)));
  WhileConditionAllReduceElision pass(/*num_partitions=*/2, /*num_replicas=*/1);
  EXPECT_THAT(pass.Run(nested_mod.get()), IsOkAndHolds(true));
  for (const HloComputation* comp : nested_mod->computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      if (inst->opcode() == HloOpcode::kWhile) {
        EXPECT_EQ(CountAllReduces(inst->while_condition()), 0);
      }
    }
  }

  // 2) Non-tuple single-array while + explicit `unpadded_reduce_inputs` map.
  constexpr absl::string_view kNonTupleHlo = R"hlo(
HloModule non_tuple_uneven

or_red {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT res = pred[] or(lhs, rhs)
}

while_body {
  val = s32[2] parameter(0), sharding={devices=[2]<=[2]}
  ten = s32[] constant(10)
  tens = s32[2] broadcast(ten), dimensions={}, sharding={devices=[2]<=[2]}
  active = pred[2] compare(val, tens), direction=LT, sharding={devices=[2]<=[2]}
  one = s32[] constant(1)
  ones = s32[2] broadcast(one), dimensions={}, sharding={devices=[2]<=[2]}
  inc = s32[2] add(val, ones), sharding={devices=[2]<=[2]}
  ROOT next_val = s32[2] select(active, inc, val), sharding={devices=[2]<=[2]}
}

while_cond {
  val = s32[2] parameter(0), sharding={devices=[2]<=[2]}
  ten = s32[] constant(10)
  tens = s32[2] broadcast(ten), dimensions={}, sharding={devices=[2]<=[2]}
  cond_active = pred[2] compare(val, tens), direction=LT,
    sharding={devices=[2]<=[2]}
  in_bounds = pred[2] constant({true, false})
  f = pred[] constant(false)
  fb = pred[2] broadcast(f), dimensions={}
  padded = pred[2] select(in_bounds, cond_active, fb),
    sharding={devices=[2]<=[2]}
  local_red = pred[] reduce(padded, f), dimensions={0}, to_apply=or_red
  ROOT ar = pred[] all-reduce(local_red), channel_id=1,
    replica_groups={{0,1}}, use_global_device_ids=true, to_apply=or_red
}

ENTRY main {
  val = s32[2] parameter(0), sharding={devices=[2]<=[2]}
  ROOT loop = s32[2] while(val), condition=while_cond, body=while_body,
    sharding={devices=[2]<=[2]}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> uneven_mod,
                       ParseAndReturnVerifiedModule(kNonTupleHlo));
  absl::flat_hash_map<const HloInstruction*, const HloInstruction*> unpadded = {
      {FindInstruction(uneven_mod.get(), "local_red"),
       FindInstruction(uneven_mod.get(), "cond_active")}};
  WhileConditionAllReduceElision uneven_pass(/*num_partitions=*/2,
                                             /*num_replicas=*/1, &unpadded);
  EXPECT_THAT(uneven_pass.Run(uneven_mod.get()), IsOkAndHolds(true));
  EXPECT_EQ(CountAllReduces(FindInstruction(uneven_mod.get(), HloOpcode::kWhile)
                                ->while_condition()),
            0);
}

// === Negative / Soundness Counterexample Tests ===

TEST_F(WhileConditionAllReduceElisionTest,
       RejectsUnmaskedWrongBranchMismatchedGuardAndFpAdd) {
  WhileConditionAllReduceElision pass(/*num_partitions=*/2, /*num_replicas=*/1);

  // 1) Unmasked update (`inc` directly).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> unmasked,
                       ParseAndReturnVerifiedModule(
                           MakePostPartitionedWhileHlo("add(val, ones)")));
  EXPECT_THAT(pass.Run(unmasked.get()), IsOkAndHolds(false));

  // 2) Wrong select false branch (`select(active, val, lim)`).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> wrong_branch,
                       ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
                           "select(active, val, lim)")));
  EXPECT_THAT(pass.Run(wrong_branch.get()), IsOkAndHolds(false));

  // 3) Mismatched select guard (`LE` in body vs `LT` in condition).
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> bad_guard,
      ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
          "select(active, inc, val)", /*body_extra=*/"", "LE")));
  EXPECT_THAT(pass.Run(bad_guard.get()), IsOkAndHolds(false));

  // 4) Independent second state guarded by a different predicate (`y < 2`).
  constexpr absl::string_view kMismatchedSecondState = R"hlo(
HloModule mismatched_second_state
or_red { p0 = pred[] parameter(0) p1 = pred[] parameter(1) ROOT r = pred[] or(p0, p1) }
while_body {
  s = (s32[2], s32[2], s32[2]) parameter(0)
  i = s32[2] get-tuple-element(s), index=0
  lim = s32[2] get-tuple-element(s), index=1
  y = s32[2] get-tuple-element(s), index=2
  one = s32[] constant(1) ones = s32[2] broadcast(one), dimensions={}
  two = s32[] constant(2) twos = s32[2] broadcast(two), dimensions={}
  ni = s32[2] select(compare(i, lim), direction=LT, add(i, ones), i)
  ny = s32[2] select(compare(y, twos), direction=LT, add(y, ones), y)
  ROOT out = (s32[2], s32[2], s32[2]) tuple(ni, lim, ny)
}
while_cond {
  s = (s32[2], s32[2], s32[2]) parameter(0)
  i = s32[2] get-tuple-element(s), index=0
  lim = s32[2] get-tuple-element(s), index=1
  act = pred[2] compare(i, lim), direction=LT
  f = pred[] constant(false)
  lr = pred[] reduce(act, f), dimensions={0}, to_apply=or_red
  ROOT ar = pred[] all-reduce(lr), channel_id=1, replica_groups={{0,1}},
    use_global_device_ids=true, to_apply=or_red
}
ENTRY main {
  s = (s32[2], s32[2], s32[2]) parameter(0)
  loop = (s32[2], s32[2], s32[2]) while(s), condition=while_cond, body=while_body
  ROOT res = s32[2] get-tuple-element(loop), index=2
}
)hlo";
  std::string mismatched_hlo = absl::StrReplaceAll(
      kMismatchedSecondState,
      {{"ni = s32[2] select(compare(i, lim), direction=LT, add(i, ones), i)",
        "act = pred[2] compare(i, lim), direction=LT\n"
        "  i1 = s32[2] add(i, ones)\n"
        "  ni = s32[2] select(act, i1, i)"},
       {"ny = s32[2] select(compare(y, twos), direction=LT, add(y, ones), y)",
        "yg = pred[2] compare(y, twos), direction=LT\n"
        "  y1 = s32[2] add(y, ones)\n"
        "  ny = s32[2] select(yg, y1, y)"}});
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mismatched_mod,
                       ParseAndReturnVerifiedModule(mismatched_hlo));
  EXPECT_THAT(pass.Run(mismatched_mod.get()), IsOkAndHolds(false));

  // 5) Floating-point `add(x, convert(active))` (`-0.0 + 0.0` != `-0.0`).
  constexpr absl::string_view kFpAdd = R"hlo(
HloModule fp_add
or_red { p0 = pred[] parameter(0) p1 = pred[] parameter(1) ROOT r = pred[] or(p0, p1) }
while_body {
  s = (f32[2], f32[2]) parameter(0)
  v = f32[2] get-tuple-element(s), index=0
  l = f32[2] get-tuple-element(s), index=1
  act = pred[2] compare(v, l), direction=LT
  d = f32[2] convert(act)
  nv = f32[2] add(v, d)
  ROOT out = (f32[2], f32[2]) tuple(nv, l)
}
while_cond {
  s = (f32[2], f32[2]) parameter(0)
  v = f32[2] get-tuple-element(s), index=0
  l = f32[2] get-tuple-element(s), index=1
  act = pred[2] compare(v, l), direction=LT
  f = pred[] constant(false)
  lr = pred[] reduce(act, f), dimensions={0}, to_apply=or_red
  ROOT ar = pred[] all-reduce(lr), channel_id=1, replica_groups={{0,1}},
    use_global_device_ids=true, to_apply=or_red
}
ENTRY main {
  s = (f32[2], f32[2]) parameter(0)
  ROOT loop = (f32[2], f32[2]) while(s), condition=while_cond, body=while_body
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> fp_mod,
                       ParseAndReturnVerifiedModule(kFpAdd));
  EXPECT_THAT(pass.Run(fp_mod.get()), IsOkAndHolds(false));
}

TEST_F(WhileConditionAllReduceElisionTest,
       RejectsIntraLoopCollectivesSideEffectsAndCustomCalls) {
  WhileConditionAllReduceElision pass2(/*num_partitions=*/2,
                                       /*num_replicas=*/1);

  // 1) Synchronous cross-partition all-reduce in body.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> sync_ar,
      ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
          "select(active, ar_b, val)",
          "ar_b = s32[2] all-reduce(val), channel_id=2, "
          "replica_groups={{0,1}}, use_global_device_ids=true, "
          "to_apply=add_s32")));
  EXPECT_THAT(pass2.Run(sync_ar.get()), IsOkAndHolds(false));

  // 2) Async all-reduce-start/done in body.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> async_ar,
      ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
          "select(active, ar_d, val)",
          "ar_s = s32[2] all-reduce-start(val), channel_id=2, "
          "replica_groups={{0,1}}, use_global_device_ids=true, "
          "to_apply=add_s32\n  ar_d = s32[2] all-reduce-done(ar_s)")));
  EXPECT_THAT(pass2.Run(async_ar.get()), IsOkAndHolds(false));

  // 3) Collective-permute in body.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> cp_mod,
                       ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
                           "select(active, cp, val)",
                           "cp = s32[2] collective-permute(val), channel_id=2, "
                           "source_target_pairs={{0,1},{1,0}}")));
  EXPECT_THAT(pass2.Run(cp_mod.get()), IsOkAndHolds(false));

  // 4) Unrecognized custom-call in body.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> cc_mod,
      ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
          "select(active, cc, val)",
          "cc = s32[2] custom-call(val), custom_call_target=\"unknown\"")));
  EXPECT_THAT(pass2.Run(cc_mod.get()), IsOkAndHolds(false));

  // 5) Cross-replica collective in body on 2 replicas x 2 partitions.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> cross_rep,
      ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
          "select(active, cr, val)",
          "cr = s32[2] all-reduce(val), replica_groups={{0,1}}, "
          "to_apply=add_s32",
          "LT",
          "init = pred[] constant(false)\n"
          "  local_red = pred[] reduce(active, init), dimensions={0}, "
          "to_apply=or_red\n"
          "  ROOT ar = pred[] all-reduce(local_red), channel_id=1, "
          "replica_groups={{0,1},{2,3}}, use_global_device_ids=true, "
          "to_apply=or_red")));
  WhileConditionAllReduceElision pass2x2(/*num_partitions=*/2,
                                         /*num_replicas=*/2);
  EXPECT_THAT(pass2x2.Run(cross_rep.get()), IsOkAndHolds(false));

  // 6) Hybrid 2x2 mesh where active is NOT replicated across model axis.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> model_only,
      ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
          "select(active, ar_m, val)",
          "ar_m = s32[2] all-reduce(val), channel_id=2, "
          "replica_groups={{0,1},{2,3}}, use_global_device_ids=true, "
          "to_apply=add_s32",
          "LT",
          "init = pred[] constant(false)\n"
          "  local_red = pred[] reduce(active, init), dimensions={0}, "
          "to_apply=or_red\n"
          "  ROOT ar = pred[] all-reduce(local_red), channel_id=1, "
          "replica_groups={{0,1},{2,3}}, use_global_device_ids=true, "
          "to_apply=or_red")));
  WhileConditionAllReduceElision pass4(/*num_partitions=*/4,
                                       /*num_replicas=*/1);
  EXPECT_THAT(pass4.Run(model_only.get()), IsOkAndHolds(false));

  // 7) Side-effecting outfeed in body.
  constexpr absl::string_view kOutfeed = R"hlo(
HloModule outfeed_while
or_red { p0 = pred[] parameter(0) p1 = pred[] parameter(1) ROOT r = pred[] or(p0, p1) }
while_body {
  s = (s32[2], s32[2], token[]) parameter(0)
  v = s32[2] get-tuple-element(s), index=0
  l = s32[2] get-tuple-element(s), index=1
  t = token[] get-tuple-element(s), index=2
  act = pred[2] compare(v, l), direction=LT
  one = s32[] constant(1) ones = s32[2] broadcast(one), dimensions={}
  inc = s32[2] add(v, ones)
  nv = s32[2] select(act, inc, v)
  nt = token[] outfeed(nv, t), outfeed_shape=s32[2]
  ROOT out = (s32[2], s32[2], token[]) tuple(nv, l, nt)
}
while_cond {
  s = (s32[2], s32[2], token[]) parameter(0)
  v = s32[2] get-tuple-element(s), index=0
  l = s32[2] get-tuple-element(s), index=1
  act = pred[2] compare(v, l), direction=LT
  f = pred[] constant(false)
  lr = pred[] reduce(act, f), dimensions={0}, to_apply=or_red
  ROOT ar = pred[] all-reduce(lr), channel_id=1, replica_groups={{0,1}},
    use_global_device_ids=true, to_apply=or_red
}
ENTRY main {
  v = s32[2] parameter(0) l = s32[2] parameter(1) t = token[] after-all()
  s = (s32[2], s32[2], token[]) tuple(v, l, t)
  ROOT loop = (s32[2], s32[2], token[]) while(s), condition=while_cond, body=while_body
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> outfeed_mod,
                       ParseAndReturnVerifiedModule(kOutfeed));
  EXPECT_THAT(pass2.Run(outfeed_mod.get()), IsOkAndHolds(false));
}

TEST_F(WhileConditionAllReduceElisionTest,
       RejectsPlainAndExtraConsumerReplicatedCounterAndDynamicShape) {
  WhileConditionAllReduceElision pass(/*num_partitions=*/2, /*num_replicas=*/1);

  // 1) Plain non-negated AND condition.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> plain_and,
      ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
          "select(active, inc, val)", /*body_extra=*/"", "LT",
          "init = pred[] constant(true)\n"
          "  lr = pred[] reduce(active, init), dimensions={0}, "
          "to_apply=and_red\n"
          "  ROOT ar = pred[] all-reduce(lr), channel_id=1, "
          "replica_groups={{0,1}}, use_global_device_ids=true, "
          "to_apply=and_red",
          "and_red { p0 = pred[] parameter(0) p1 = pred[] parameter(1) "
          "ROOT r = pred[] and(p0, p1) }")));
  EXPECT_THAT(pass.Run(plain_and.get()), IsOkAndHolds(false));

  // 2) Condition chain all-reduce has an extra consumer.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> extra_user,
      ParseAndReturnVerifiedModule(MakePostPartitionedWhileHlo(
          "select(active, inc, val)", /*body_extra=*/"", "LT",
          "init = pred[] constant(false)\n"
          "  lr = pred[] reduce(active, init), dimensions={0}, "
          "to_apply=or_red\n"
          "  ar = pred[] all-reduce(lr), channel_id=1, "
          "replica_groups={{0,1}}, use_global_device_ids=true, "
          "to_apply=or_red\n"
          "  ROOT both = pred[] and(ar, ar)")));
  EXPECT_THAT(pass.Run(extra_user.get()), IsOkAndHolds(false));

  // 3) Unmasked replicated counter in loop tuple.
  constexpr absl::string_view kRepCounter = R"hlo(
HloModule rep_counter
or_red { p0 = pred[] parameter(0) p1 = pred[] parameter(1) ROOT r = pred[] or(p0, p1) }
while_body {
  s = (s32[2], s32[2], s32[]) parameter(0)
  v = s32[2] get-tuple-element(s), index=0
  l = s32[2] get-tuple-element(s), index=1
  k = s32[] get-tuple-element(s), index=2
  act = pred[2] compare(v, l), direction=LT
  one = s32[] constant(1) ones = s32[2] broadcast(one), dimensions={}
  inc = s32[2] add(v, ones)
  nv = s32[2] select(act, inc, v)
  nk = s32[] add(k, one)
  ROOT out = (s32[2], s32[2], s32[]) tuple(nv, l, nk)
}
while_cond {
  s = (s32[2], s32[2], s32[]) parameter(0)
  v = s32[2] get-tuple-element(s), index=0
  l = s32[2] get-tuple-element(s), index=1
  act = pred[2] compare(v, l), direction=LT
  f = pred[] constant(false)
  lr = pred[] reduce(act, f), dimensions={0}, to_apply=or_red
  ROOT ar = pred[] all-reduce(lr), channel_id=1, replica_groups={{0,1}},
    use_global_device_ids=true, to_apply=or_red
}
ENTRY main {
  s = (s32[2], s32[2], s32[]) parameter(0)
  loop = (s32[2], s32[2], s32[]) while(s), condition=while_cond, body=while_body
  ROOT res = s32[] get-tuple-element(loop), index=2
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> rep_mod,
                       ParseAndReturnVerifiedModule(kRepCounter));
  EXPECT_THAT(pass.Run(rep_mod.get()), IsOkAndHolds(false));

  // 4) Dynamic shape in loop state.
  constexpr absl::string_view kDynamic = R"hlo(
HloModule dyn_while
or_red { p0 = pred[] parameter(0) p1 = pred[] parameter(1) ROOT r = pred[] or(p0, p1) }
while_body {
  s = (s32[<=2], s32[<=2]) parameter(0)
  v = s32[<=2] get-tuple-element(s), index=0
  l = s32[<=2] get-tuple-element(s), index=1
  act = pred[<=2] compare(v, l), direction=LT
  inc = s32[<=2] add(v, v)
  nv = s32[<=2] select(act, inc, v)
  ROOT out = (s32[<=2], s32[<=2]) tuple(nv, l)
}
while_cond {
  s = (s32[<=2], s32[<=2]) parameter(0)
  v = s32[<=2] get-tuple-element(s), index=0
  l = s32[<=2] get-tuple-element(s), index=1
  act = pred[<=2] compare(v, l), direction=LT
  f = pred[] constant(false)
  lr = pred[] reduce(act, f), dimensions={0}, to_apply=or_red
  ROOT ar = pred[] all-reduce(lr), channel_id=1, replica_groups={{0,1}},
    use_global_device_ids=true, to_apply=or_red
}
ENTRY main {
  s = (s32[<=2], s32[<=2]) parameter(0)
  ROOT loop = (s32[<=2], s32[<=2]) while(s), condition=while_cond, body=while_body
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> dyn_mod,
                       ParseAndReturnVerifiedModule(kDynamic));
  EXPECT_THAT(pass.Run(dyn_mod.get()), IsOkAndHolds(false));
}

std::string MakeMultiLoopPostPartitionedHlo(int64_t num_loops,
                                            bool qualifying) {
  std::string hlo = "HloModule multi_loop_bench\n\n";
  if (qualifying) {
    absl::StrAppend(
        &hlo,
        "or_red { p0 = pred[] parameter(0) p1 = pred[] parameter(1) "
        "ROOT r = pred[] or(p0, p1) }\n\n");
  }
  for (int64_t i = 0; i < num_loops; ++i) {
    if (qualifying) {
      absl::StrAppend(
          &hlo, "cond_", i,
          " {\n"
          "  s = (s32[2], s32[2]) parameter(0)\n"
          "  v = s32[2] get-tuple-element(s), index=0\n"
          "  l = s32[2] get-tuple-element(s), index=1\n"
          "  act = pred[2] compare(v, l), direction=LT\n"
          "  f = pred[] constant(false)\n"
          "  lr = pred[] reduce(act, f), dimensions={0}, to_apply=or_red\n"
          "  ROOT ar = pred[] all-reduce(lr), channel_id=",
          i + 1,
          ", replica_groups={{0,1,2,3,4,5,6,7}}, use_global_device_ids=true, "
          "to_apply=or_red\n}\n"
          "body_",
          i,
          " {\n"
          "  s = (s32[2], s32[2]) parameter(0)\n"
          "  v = s32[2] get-tuple-element(s), index=0\n"
          "  l = s32[2] get-tuple-element(s), index=1\n"
          "  act = pred[2] compare(v, l), direction=LT\n"
          "  one = s32[] constant(1)\n"
          "  ones = s32[2] broadcast(one), dimensions={}\n"
          "  inc = s32[2] add(v, ones)\n"
          "  nv = s32[2] select(act, inc, v)\n"
          "  ROOT out = (s32[2], s32[2]) tuple(nv, l)\n}\n\n");
    } else {
      absl::StrAppend(&hlo, "cond_", i,
                      " {\n"
                      "  s = (s32[], s32[2]) parameter(0)\n"
                      "  k = s32[] get-tuple-element(s), index=0\n"
                      "  lim = s32[] constant(10)\n"
                      "  ROOT cmp = pred[] compare(k, lim), direction=LT\n}\n"
                      "body_",
                      i,
                      " {\n"
                      "  s = (s32[], s32[2]) parameter(0)\n"
                      "  k = s32[] get-tuple-element(s), index=0\n"
                      "  v = s32[2] get-tuple-element(s), index=1\n"
                      "  one = s32[] constant(1)\n"
                      "  nk = s32[] add(k, one)\n"
                      "  nv = s32[2] add(v, v)\n"
                      "  ROOT out = (s32[], s32[2]) tuple(nk, nv)\n}\n\n");
    }
  }
  absl::StrAppend(&hlo,
                  "ENTRY main {\n"
                  "  v0 = s32[2] parameter(0)\n");
  if (qualifying) {
    absl::StrAppend(&hlo, "  l = s32[2] parameter(1)\n");
  } else {
    absl::StrAppend(&hlo, "  z = s32[] constant(0)\n");
  }
  std::string prev = "v0";
  for (int64_t i = 0; i < num_loops; ++i) {
    if (qualifying) {
      absl::StrAppend(&hlo, "  t", i, " = (s32[2], s32[2]) tuple(", prev,
                      ", l)\n"
                      "  w",
                      i, " = (s32[2], s32[2]) while(t", i, "), condition=cond_",
                      i, ", body=body_", i, "\n  v", i + 1,
                      " = s32[2] get-tuple-element(w", i, "), index=0\n");
    } else {
      absl::StrAppend(&hlo, "  t", i, " = (s32[], s32[2]) tuple(z, ", prev,
                      ")\n"
                      "  w",
                      i, " = (s32[], s32[2]) while(t", i, "), condition=cond_",
                      i, ", body=body_", i, "\n  v", i + 1,
                      " = s32[2] get-tuple-element(w", i, "), index=1\n");
    }
    prev = absl::StrCat("v", i + 1);
  }
  absl::StrAppend(&hlo, "  ROOT res = s32[2] copy(", prev, ")\n}\n");
  return hlo;
}

TEST_F(WhileConditionAllReduceElisionTest,
       SkipsModuleWithNoCandidateWhileLoopsFastPath) {
  WhileConditionAllReduceElision pass(/*num_partitions=*/4096,
                                      /*num_replicas=*/1);
  for (int64_t num_loops : {0, 16}) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(
            MakeMultiLoopPostPartitionedHlo(num_loops, /*qualifying=*/false)));
    EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
  }
}

// NOLINTBEGIN(misc-include-cleaner): test_benchmark.h exports benchmark APIs
// across internal and OSS builds.
void BM_ElisionFastPathNoCandidateWhiles(benchmark::State& state) {
  const int64_t num_loops = state.range(0);
  absl::StatusOr<std::unique_ptr<HloModule>> module =
      ParseAndReturnUnverifiedModule(
          MakeMultiLoopPostPartitionedHlo(num_loops, /*qualifying=*/false));
  CHECK_OK(module.status());
  WhileConditionAllReduceElision pass(/*num_partitions=*/4096,
                                      /*num_replicas=*/1);
  for (auto s : state) {
    absl::StatusOr<bool> changed = pass.Run(module->get());
    CHECK_OK(changed.status());
    benchmark::DoNotOptimize(*changed);
  }
}
BENCHMARK(BM_ElisionFastPathNoCandidateWhiles)->Arg(0)->Arg(16)->Arg(64);

void BM_ElisionQualifyingBatchedWhiles(benchmark::State& state) {
  const int64_t num_loops = state.range(0);
  absl::StatusOr<std::unique_ptr<HloModule>> base_module =
      ParseAndReturnUnverifiedModule(
          MakeMultiLoopPostPartitionedHlo(num_loops, /*qualifying=*/true));
  CHECK_OK(base_module.status());
  WhileConditionAllReduceElision pass(/*num_partitions=*/8, /*num_replicas=*/1);
  for (auto s : state) {
    state.PauseTiming();
    std::unique_ptr<HloModule> clone = (*base_module)->Clone();
    state.ResumeTiming();
    absl::StatusOr<bool> changed = pass.Run(clone.get());
    CHECK_OK(changed.status());
    benchmark::DoNotOptimize(*changed);
  }
}
BENCHMARK(BM_ElisionQualifyingBatchedWhiles)->Arg(1)->Arg(8)->Arg(32);
// NOLINTEND(misc-include-cleaner)

}  // namespace
}  // namespace xla::spmd
