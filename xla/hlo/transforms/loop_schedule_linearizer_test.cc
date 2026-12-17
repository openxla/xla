/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/hlo/transforms/loop_schedule_linearizer.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>

#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test_helpers.h"
#include "xla/hlo/transforms/copy_insertion.h"
#include "xla/layout.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

int64_t CountCopies(const HloComputation& computation) {
  int64_t count = 0;
  for (const auto& instruction : computation.instructions()) {
    if (instruction->opcode() == HloOpcode::kCopy) {
      count++;
    }
  }
  return count;
}

int64_t CountControlEdges(const HloComputation& computation) {
  int64_t count = 0;
  for (const auto& instruction : computation.instructions()) {
    count += instruction->control_successors().size();
  }
  return count;
}

class LoopScheduleLinearizerTest : public HloHardwareIndependentTestBase {
 protected:
  void InsertCopies(HloModule* module, bool expect_change) {
    AliasInfo alias_info;
    LoopScheduleLinearizer loop_schedule_linearizer(&alias_info);
    ASSERT_OK_AND_ASSIGN(bool changed, loop_schedule_linearizer.Run(module));
    ASSERT_EQ(changed, expect_change);

    CopyInsertion copy_insertion(&alias_info);
    ASSERT_IS_OK(copy_insertion.Run(module).status());
  }
};

TEST_F(LoopScheduleLinearizerTest, NoExtraCopiesRequired) {
  absl::string_view hlo_string = R"(
HloModule module

while_body {
  input = (s32[], s32[]) parameter(0)
  counter = s32[] get-tuple-element(input), index=0
  buffer = s32[] get-tuple-element(input), index=1

  one = s32[] constant(1)

  updated_counter = s32[] add(counter, one)

  updated_buffer = s32[] add(buffer, counter)
  ROOT out = (s32[], s32[]) tuple(updated_counter, updated_buffer)
}

while_cond {
  input = (s32[], s32[]) parameter(0)
  counter = s32[] get-tuple-element(input), index=0
  bound = s32[] constant(100)
  ROOT cmp = pred[] compare(counter, bound), direction=LT
}

ENTRY entry {
  zero = s32[] constant(0)
  buffer = s32[] parameter(0)
  while_input = (s32[], s32[]) tuple(zero, buffer)
  ROOT out = (s32[], s32[]) while(while_input), condition=while_cond, body=while_body
}

  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get(), /*expect_change=*/true);
  EXPECT_EQ(CountCopies(
                *module->entry_computation()->root_instruction()->while_body()),
            0);
  EXPECT_EQ(CountControlEdges(
                *module->entry_computation()->root_instruction()->while_body()),
            1);
}

TEST_F(LoopScheduleLinearizerTest, SkipAsyncCollectives) {
  absl::string_view hlo_string = R"(
HloModule module

add {
  x = s32[] parameter(0)
  y = s32[] parameter(1)
  ROOT add = s32[] add(x, y)
}

while_body {
  input = (s32[], s32[]) parameter(0)
  counter = s32[] get-tuple-element(input), index=0
  buffer = s32[] get-tuple-element(input), index=1

  one = s32[] constant(1)

  updated_counter = s32[] add(counter, one)

  updated_buffer = s32[] add(buffer, counter)
  ar_start = s32[] all-reduce-start(updated_buffer), replica_groups={}, to_apply=add
  ar_done = s32[] all-reduce-done(ar_start)
  ROOT out = (s32[], s32[]) tuple(updated_counter, ar_done)
}

while_cond {
  input = (s32[], s32[]) parameter(0)
  counter = s32[] get-tuple-element(input), index=0
  bound = s32[] constant(100)
  ROOT cmp = pred[] compare(counter, bound), direction=LT
}

ENTRY entry {
  zero = s32[] constant(0)
  buffer = s32[] parameter(0)
  while_input = (s32[], s32[]) tuple(zero, buffer)
  ROOT out = (s32[], s32[]) while(while_input), condition=while_cond, body=while_body
}

  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get(), /*expect_change=*/false);
}

TEST_F(LoopScheduleLinearizerTest,
       SkipSmallScalarsInPipelinedSyncCollectiveLoop) {
  // Mirrors a reduce-scatter loop peeled by CollectivePipeliner: `prev_rev_i`
  // (s32[], 4 bytes) feeds a DUS of the previous iteration's synchronous
  // reduce-scatter, while `rev_i` (`bound - counter`) feeds current-iteration
  // compute (`next_grad`) and carries into root slot `prev_rev_i`. Both
  // LoopScheduleLinearizer and CopyInsertion (when preserving tiny loop-carried
  // array copies) must avoid placing a hard control edge from `dus_rs` to
  // `rev_i` / `next_grad`, while still ordering large loop-carried arrays.
  absl::string_view hlo_string = R"(
HloModule module

add {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

while_body {
  input = (s32[], s32[], f32[4,8], f32[8], f32[32], f32[32]) parameter(0)
  counter = s32[] get-tuple-element(input), index=0
  prev_rev_i = s32[] get-tuple-element(input), index=1
  grad_acc = f32[4,8] get-tuple-element(input), index=2
  prev_grad = f32[8] get-tuple-element(input), index=3
  large_buf = f32[32] get-tuple-element(input), index=4
  large_sink = f32[32] get-tuple-element(input), index=5

  one = s32[] constant(1)
  zero = s32[] constant(0)
  bound = s32[] constant(3)
  updated_counter = s32[] add(counter, one)
  rev_i = s32[] subtract(bound, counter)

  rs = f32[4] reduce-scatter(prev_grad), replica_groups={}, dimensions={0}, to_apply=add
  rs_2d = f32[1,4] reshape(rs)
  pad_zero = f32[] constant(0)
  rs_wide = f32[1,8] pad(rs_2d, pad_zero), padding=0_0x0_4
  dus_rs = f32[4,8] dynamic-update-slice(grad_acc, rs_wide, prev_rev_i, zero)

  large_read = f32[32] negate(large_buf)
  large_sink_out = f32[32] add(large_sink, large_read)
  large_const = f32[32] broadcast(pad_zero), dimensions={}
  new_large = f32[32] add(large_const, large_const)
  rev_f = f32[] convert(rev_i)
  rev_b = f32[8] broadcast(rev_f), dimensions={}
  next_grad = f32[8] add(rev_b, prev_grad)
  ROOT out = (s32[], s32[], f32[4,8], f32[8], f32[32], f32[32]) tuple(
      updated_counter, rev_i, dus_rs, next_grad, new_large, large_sink_out)
}

while_cond {
  input = (s32[], s32[], f32[4,8], f32[8], f32[32], f32[32]) parameter(0)
  counter = s32[] get-tuple-element(input), index=0
  bound = s32[] constant(4)
  ROOT cmp = pred[] compare(counter, bound), direction=LT
}

ENTRY entry {
  zero = s32[] constant(0)
  acc = f32[4,8] parameter(0)
  grad = f32[8] parameter(1)
  large = f32[32] parameter(2)
  sink = f32[32] parameter(3)
  while_input = (s32[], s32[], f32[4,8], f32[8], f32[32], f32[32]) tuple(
      zero, zero, acc, grad, large, sink)
  ROOT out = (s32[], s32[], f32[4,8], f32[8], f32[32], f32[32]) while(while_input),
      condition=while_cond, body=while_body
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  AliasInfo alias_info;
  LoopScheduleLinearizer linearizer(&alias_info,
                                    /*is_extra_collective=*/nullptr,
                                    kMaxSkippedCollectiveLoopArrayBytes);
  ASSERT_OK_AND_ASSIGN(bool changed, linearizer.Run(module.get()));
  EXPECT_TRUE(changed);
  HloComputation* body =
      module->entry_computation()->root_instruction()->while_body();
  const HloInstruction* dus_rs = body->GetInstructionWithName("dus_rs");
  ASSERT_NE(dus_rs, nullptr);
  EXPECT_THAT(dus_rs->control_successors(), ::testing::IsEmpty())
      << body->ToString();

  // Verify large_buf (f32[32] = 128 B > kMaxSkippedCollectiveLoopArrayBytes)
  // STILL receives a read-before-write control edge: large_read -> new_large.
  const HloInstruction* large_read = body->GetInstructionWithName("large_read");
  const HloInstruction* new_large = body->GetInstructionWithName("new_large");
  ASSERT_NE(large_read, nullptr);
  ASSERT_NE(new_large, nullptr);
  EXPECT_THAT(large_read->control_successors(), ::testing::Contains(new_large))
      << body->ToString();

  // Verify zero control edge touches `dus_rs` and tiny scalar copies are
  // retained when CopyInsertion uses the production skip predicate.
  CopyInsertion copy_insertion(&alias_info,
                               MakeSkipSmallCollectiveLoopArrayCopyPredicate(
                                   /*is_extra_collective=*/nullptr,
                                   kMaxSkippedCollectiveLoopArrayBytes));
  ASSERT_OK(copy_insertion.Run(module.get()));
  EXPECT_THAT(dus_rs->control_successors(), ::testing::IsEmpty())
      << body->ToString();
  EXPECT_GT(CountCopies(*body), 0) << body->ToString();
  for (const HloInstruction* inst : body->instructions()) {
    if (inst->opcode() == HloOpcode::kCopy) {
      EXPECT_TRUE(IsSmallStaticLoopArray(inst->shape()))
          << "Unexpected retained copy: " << inst->ToString();
    }
  }
}

TEST_F(LoopScheduleLinearizerTest, IsSmallStaticLoopArrayBoundaries) {
  EXPECT_TRUE(IsSmallStaticLoopArray(ShapeUtil::MakeShape(S32, {})));
  EXPECT_TRUE(IsSmallStaticLoopArray(ShapeUtil::MakeShape(U8, {64})));
  EXPECT_FALSE(IsSmallStaticLoopArray(ShapeUtil::MakeShape(U8, {65})));
  EXPECT_FALSE(IsSmallStaticLoopArray(ShapeUtil::MakeShape(F32, {32})));

  Shape dyn_shape = ShapeUtil::MakeShape(S32, {4}, {true});
  EXPECT_FALSE(IsSmallStaticLoopArray(dyn_shape));

  EXPECT_FALSE(IsSmallStaticLoopArray(ShapeUtil::MakeTokenShape()));
  EXPECT_FALSE(IsSmallStaticLoopArray(
      ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(S32, {})})));
  ASSERT_OK_AND_ASSIGN(Shape buffer_shape, ShapeUtil::MakeValidatedBufferShape(
                                               ShapeUtil::MakeShape(S32, {})));
  EXPECT_FALSE(IsSmallStaticLoopArray(buffer_shape));

  Shape default_space = ShapeUtil::MakeShapeWithDenseLayout(
      S32, {}, {}, /*tiles=*/{}, /*tail_padding_alignment_in_elements=*/1,
      /*element_size_in_bits=*/0, Layout::kDefaultMemorySpace);
  EXPECT_TRUE(IsSmallStaticLoopArray(default_space));

  Shape host_space = ShapeUtil::MakeShapeWithDenseLayout(
      F32, {2, 8}, {1, 0}, /*tiles=*/{},
      /*tail_padding_alignment_in_elements=*/1, /*element_size_in_bits=*/0,
      /*memory_space=*/5);
  EXPECT_FALSE(IsSmallStaticLoopArray(host_space));

  Shape collective_space = ShapeUtil::MakeShapeWithDenseLayout(
      S32, {}, {}, /*tiles=*/{}, /*tail_padding_alignment_in_elements=*/1,
      /*element_size_in_bits=*/0, /*memory_space=*/1);
  EXPECT_FALSE(IsSmallStaticLoopArray(collective_space));
}

TEST_F(LoopScheduleLinearizerTest,
       DisableWhileLoopCopiesRetainsScalarControlEdges) {
  absl::string_view hlo_string = R"(
HloModule module

add {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

while_body {
  input = (s32[], f32[4]) parameter(0)
  counter = s32[] get-tuple-element(input), index=0
  buf = f32[4] get-tuple-element(input), index=1
  one = s32[] constant(1)
  counter_copy = s32[] copy(counter)
  updated_counter = s32[] add(counter, one)
  rs = f32[2] reduce-scatter(buf), replica_groups={}, dimensions={0}, to_apply=add
  rs_pad = f32[4] pad(rs, f32[] constant(0)), padding=0_2
  read_counter = s32[] add(counter_copy, one)
  read_f = f32[] convert(read_counter)
  read_b = f32[4] broadcast(read_f), dimensions={}
  next_buf = f32[4] add(rs_pad, read_b)
  ROOT out = (s32[], f32[4]) tuple(updated_counter, next_buf)
}

while_cond {
  input = (s32[], f32[4]) parameter(0)
  counter = s32[] get-tuple-element(input), index=0
  bound = s32[] constant(4)
  ROOT cmp = pred[] compare(counter, bound), direction=LT
}

ENTRY entry {
  zero = s32[] constant(0)
  buf = f32[4] parameter(0)
  while_input = (s32[], f32[4]) tuple(zero, buf)
  ROOT out = (s32[], f32[4]) while(while_input),
      condition=while_cond, body=while_body,
      frontend_attributes={xla_disable_while_loop_copies="true"}
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  AliasInfo alias_info;
  LoopScheduleLinearizer linearizer(&alias_info,
                                    /*is_extra_collective=*/nullptr,
                                    kMaxSkippedCollectiveLoopArrayBytes);
  ASSERT_OK_AND_ASSIGN(bool changed, linearizer.Run(module.get()));
  EXPECT_TRUE(changed);

  HloComputation* body =
      module->entry_computation()->root_instruction()->while_body();
  const HloInstruction* counter_copy =
      body->GetInstructionWithName("counter_copy");
  const HloInstruction* updated_counter =
      body->GetInstructionWithName("updated_counter");
  ASSERT_NE(counter_copy, nullptr);
  ASSERT_NE(updated_counter, nullptr);
  EXPECT_THAT(counter_copy->control_successors(),
              ::testing::Contains(updated_counter))
      << body->ToString();

  auto skip_pred = MakeSkipSmallCollectiveLoopArrayCopyPredicate(
      /*is_extra_collective=*/nullptr, kMaxSkippedCollectiveLoopArrayBytes);
  EXPECT_FALSE(skip_pred(counter_copy));
}

TEST_F(LoopScheduleLinearizerTest,
       CopyInsertionPredicateHandlesBranchesNestedTuplesAndExtraCollectives) {
  absl::string_view hlo_string = R"(
HloModule module

add {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

fake_collective_fusion {
  p = f32[4] parameter(0)
  ROOT out = f32[4] negate(p)
}

collective_body {
  input = ((s32[], s32[]), f32[4], f32[4]{0:S(5)}) parameter(0)
  inner = (s32[], s32[]) get-tuple-element(input), index=0
  c0 = s32[] get-tuple-element(inner), index=0
  c1 = s32[] get-tuple-element(inner), index=1
  buf = f32[4] get-tuple-element(input), index=1
  host_buf = f32[4]{0:S(5)} get-tuple-element(input), index=2

  param_copy = s32[] copy(c0)
  one = s32[] constant(1)
  next_c0 = s32[] add(param_copy, one)
  interior_copy = s32[] copy(next_c0)
  next_c1 = s32[] add(c1, interior_copy)
  root_copy = s32[] copy(next_c1)
  host_to_dev = f32[4]{0} copy(host_buf)

  ar_start = f32[4] all-reduce-start(buf), replica_groups={}, to_apply=add
  ar_done = f32[4] all-reduce-done(ar_start)
  next_buf = f32[4] add(ar_done, host_to_dev)
  next_inner = (s32[], s32[]) tuple(next_c0, root_copy)
  ROOT out = ((s32[], s32[]), f32[4], f32[4]{0:S(5)}) tuple(
      next_inner, next_buf, host_buf)
}

collective_cond {
  input = ((s32[], s32[]), f32[4], f32[4]{0:S(5)}) parameter(0)
  inner = (s32[], s32[]) get-tuple-element(input), index=0
  c0 = s32[] get-tuple-element(inner), index=0
  cond_copy = s32[] copy(c0)
  bound = s32[] constant(4)
  ROOT cmp = pred[] compare(cond_copy, bound), direction=LT
}

non_collective_body {
  input = (s32[], f32[4]) parameter(0)
  c0 = s32[] get-tuple-element(input), index=0
  buf = f32[4] get-tuple-element(input), index=1
  plain_copy = s32[] copy(c0)
  fused = f32[4] fusion(buf), kind=kCustom, calls=fake_collective_fusion
  ROOT out = (s32[], f32[4]) tuple(plain_copy, fused)
}

non_collective_cond {
  input = (s32[], f32[4]) parameter(0)
  c0 = s32[] get-tuple-element(input), index=0
  bound = s32[] constant(4)
  ROOT cmp = pred[] compare(c0, bound), direction=LT
}

ENTRY entry {
  zero = s32[] constant(0)
  buf = f32[4] parameter(0)
  host_buf = f32[4]{0:S(5)} parameter(1)
  inner = (s32[], s32[]) tuple(zero, zero)
  w1_in = ((s32[], s32[]), f32[4], f32[4]{0:S(5)}) tuple(inner, buf, host_buf)
  w1 = ((s32[], s32[]), f32[4], f32[4]{0:S(5)}) while(w1_in),
      condition=collective_cond, body=collective_body
  w2_in = (s32[], f32[4]) tuple(zero, buf)
  w2 = (s32[], f32[4]) while(w2_in),
      condition=non_collective_cond, body=non_collective_body
  ROOT res = tuple(w1, w2)
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  // Default predicate (`max_bytes = 0`) skips nothing.
  auto default_disabled_pred = MakeSkipSmallCollectiveLoopArrayCopyPredicate();
  HloComputation* c_body = module->GetComputationWithName("collective_body");
  HloComputation* c_cond = module->GetComputationWithName("collective_cond");
  HloComputation* nc_body =
      module->GetComputationWithName("non_collective_body");
  ASSERT_NE(c_body, nullptr);
  ASSERT_NE(c_cond, nullptr);
  ASSERT_NE(nc_body, nullptr);
  EXPECT_FALSE(
      default_disabled_pred(c_body->GetInstructionWithName("param_copy")));
  EXPECT_FALSE(
      default_disabled_pred(c_body->GetInstructionWithName("root_copy")));

  auto default_pred = MakeSkipSmallCollectiveLoopArrayCopyPredicate(
      /*is_extra_collective=*/nullptr, kMaxSkippedCollectiveLoopArrayBytes);

  // Nested-tuple param and root boundary copies in async-collective while body.
  EXPECT_TRUE(default_pred(c_body->GetInstructionWithName("param_copy")));
  EXPECT_TRUE(default_pred(c_body->GetInstructionWithName("root_copy")));
  // Interior copy and host-memory operand copy must not be preserved.
  EXPECT_FALSE(default_pred(c_body->GetInstructionWithName("interior_copy")));
  EXPECT_FALSE(default_pred(c_body->GetInstructionWithName("host_to_dev")));
  // Condition computation copy and non-collective while body copy.
  EXPECT_FALSE(default_pred(c_cond->GetInstructionWithName("cond_copy")));
  EXPECT_FALSE(default_pred(nc_body->GetInstructionWithName("plain_copy")));

  // With an extra collective predicate matching `kFusion`, the second loop's
  // boundary copy is also preserved.
  auto fusion_pred = MakeSkipSmallCollectiveLoopArrayCopyPredicate(
      [](const HloInstruction* inst) {
        return inst->opcode() == HloOpcode::kFusion;
      },
      kMaxSkippedCollectiveLoopArrayBytes);
  EXPECT_TRUE(fusion_pred(nc_body->GetInstructionWithName("plain_copy")));

  // Setting max_bytes = 0 disables preservation.
  auto disabled_pred = MakeSkipSmallCollectiveLoopArrayCopyPredicate(
      [](const HloInstruction* inst) {
        return inst->opcode() == HloOpcode::kFusion;
      },
      /*max_bytes=*/0);
  EXPECT_FALSE(disabled_pred(nc_body->GetInstructionWithName("plain_copy")));
}

TEST_F(LoopScheduleLinearizerTest,
       ExtraCollectiveCallbackHandlesSyncAndAsyncWrappedCollectives) {
  auto is_fake_collective = [](const HloInstruction* inst) {
    if (inst->IsAsynchronous()) {
      return inst->async_wrapped_opcode() == HloOpcode::kFusion;
    }
    return inst->opcode() == HloOpcode::kFusion;
  };

  // Sync extra collective fusion: preserves large_buf edge, skips small scalar.
  absl::string_view sync_hlo = R"(
HloModule module

fake_collective {
  p = f32[32] parameter(0)
  ROOT out = f32[32] negate(p)
}

while_body {
  input = (s32[], f32[32]) parameter(0)
  idx = s32[] get-tuple-element(input), index=0
  buf = f32[32] get-tuple-element(input), index=1
  one = s32[] constant(1)
  next_idx = s32[] add(idx, one)
  idx_read = s32[] add(idx, one)
  idx_copy = s32[] copy(idx_read)
  cf = f32[32] fusion(buf), kind=kCustom, calls=fake_collective
  c0 = f32[] constant(0)
  b0 = f32[32] broadcast(c0), dimensions={}
  next_buf = f32[32] add(cf, b0)
  ROOT out = (s32[], f32[32]) tuple(next_idx, next_buf)
}

while_cond {
  input = (s32[], f32[32]) parameter(0)
  idx = s32[] get-tuple-element(input), index=0
  bound = s32[] constant(4)
  ROOT cmp = pred[] compare(idx, bound), direction=LT
}

ENTRY entry {
  zero = s32[] constant(0)
  buf = f32[32] parameter(0)
  init = (s32[], f32[32]) tuple(zero, buf)
  ROOT w = (s32[], f32[32]) while(init), condition=while_cond, body=while_body
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> sync_mod,
                       ParseAndReturnVerifiedModule(sync_hlo));
  AliasInfo alias_info;
  LoopScheduleLinearizer sync_lin(&alias_info, is_fake_collective,
                                  kMaxSkippedCollectiveLoopArrayBytes);
  ASSERT_OK_AND_ASSIGN(bool sync_changed, sync_lin.Run(sync_mod.get()));
  EXPECT_TRUE(sync_changed);
  HloComputation* sync_body =
      sync_mod->entry_computation()->root_instruction()->while_body();
  // Scalar idx read (`idx_read`) has NO control edge to `next_idx`.
  EXPECT_THAT(
      sync_body->GetInstructionWithName("idx_read")->control_successors(),
      ::testing::IsEmpty());
  // Large buf read (`cf`) STILL gets a control edge to `next_buf`.
  EXPECT_THAT(
      sync_body->GetInstructionWithName("cf")->control_successors(),
      ::testing::Contains(sync_body->GetInstructionWithName("next_buf")));

  // Default constructor (`max_skipped_small_array_bytes == 0`) disables small
  // array skipping so scalar gets linearized too.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> sync_default,
                       ParseAndReturnVerifiedModule(sync_hlo));
  LoopScheduleLinearizer sync_lin_default(&alias_info, is_fake_collective);
  ASSERT_OK(sync_lin_default.Run(sync_default.get()).status());
  HloComputation* default_body =
      sync_default->entry_computation()->root_instruction()->while_body();
  EXPECT_THAT(
      default_body->GetInstructionWithName("idx_read")->control_successors(),
      ::testing::Contains(default_body->GetInstructionWithName("next_idx")));

  // When max_skipped_small_array_bytes == 0, scalar gets linearized too.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> sync_disabled,
                       ParseAndReturnVerifiedModule(sync_hlo));
  LoopScheduleLinearizer sync_lin_disabled(&alias_info, is_fake_collective,
                                           /*max_skipped_small_array_bytes=*/0);
  ASSERT_OK(sync_lin_disabled.Run(sync_disabled.get()).status());
  HloComputation* disabled_body =
      sync_disabled->entry_computation()->root_instruction()->while_body();
  EXPECT_THAT(
      disabled_body->GetInstructionWithName("idx_read")->control_successors(),
      ::testing::Contains(disabled_body->GetInstructionWithName("next_idx")));

  // Async-update wrapping an extra collective must be treated as async and the
  // whole loop skipped (no edges inserted).
  absl::string_view async_update_hlo = R"(
HloModule module

fake_collective {
  p = f32[32] parameter(0)
  ROOT out = f32[32] negate(p)
}

async_body {
  p = f32[32] parameter(0)
  ROOT f = f32[32] fusion(p), kind=kCustom, calls=fake_collective
}

while_body {
  input = (s32[], f32[32], ((f32[32]), f32[32], s32[])) parameter(0)
  idx = s32[] get-tuple-element(input), index=0
  buf = f32[32] get-tuple-element(input), index=1
  tok = ((f32[32]), f32[32], s32[]) get-tuple-element(input), index=2
  updated = ((f32[32]), f32[32], s32[]) async-update(tok), calls=async_body
  buf_read = f32[32] negate(buf)
  next_buf = f32[32] add(buf_read, buf_read)
  one = s32[] constant(1)
  next_idx = s32[] add(idx, one)
  ROOT out = (s32[], f32[32], ((f32[32]), f32[32], s32[])) tuple(next_idx, next_buf, updated)
}

while_cond {
  input = (s32[], f32[32], ((f32[32]), f32[32], s32[])) parameter(0)
  idx = s32[] get-tuple-element(input), index=0
  bound = s32[] constant(4)
  ROOT cmp = pred[] compare(idx, bound), direction=LT
}

ENTRY entry {
  zero = s32[] constant(0)
  buf = f32[32] parameter(0)
  tok = ((f32[32]), f32[32], s32[]) async-start(buf), calls=async_body
  init = (s32[], f32[32], ((f32[32]), f32[32], s32[])) tuple(zero, buf, tok)
  w = (s32[], f32[32], ((f32[32]), f32[32], s32[])) while(init),
      condition=while_cond, body=while_body
  final_tok = ((f32[32]), f32[32], s32[]) get-tuple-element(w), index=2
  ROOT done = f32[32] async-done(final_tok), calls=async_body
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> async_mod,
                       ParseAndReturnUnverifiedModule(async_update_hlo));
  LoopScheduleLinearizer async_lin(&alias_info, is_fake_collective);
  ASSERT_OK_AND_ASSIGN(bool async_changed, async_lin.Run(async_mod.get()));
  EXPECT_FALSE(async_changed);
}
}  // namespace
}  // namespace xla
