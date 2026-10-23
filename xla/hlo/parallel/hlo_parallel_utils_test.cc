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

#include "xla/hlo/parallel/hlo_parallel_utils.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/layout.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla::parallel {
namespace {

using HloParallelUtilsTest = HloHardwareIndependentTestBase;

TEST_F(HloParallelUtilsTest, XlaLatePredicatesDistinguishLateFromFalseCalls) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule predicates_test

late_callee {
  p0 = f32[8,8]{1,0} parameter(0)
  ROOT out = f32[8,8]{1,0} negate(p0)
}

false_callee {
  p0 = f32[8,8]{1,0} parameter(0)
  ROOT out = f32[8,8]{1,0} exponential(p0)
}

ENTRY main {
  x = f32[8,8]{1,0} parameter(0)
  c_late = f32[8,8]{1,0} call(x), to_apply=late_callee, frontend_attributes={inlineable="xla_late"}
  c_false = f32[8,8]{1,0} call(c_late), to_apply=false_callee, frontend_attributes={inlineable="false"}
  ROOT res = f32[8,8]{1,0} add(c_late, c_false)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_TRUE(HasXlaLateCall(*module));

  const HloInstruction* c_late =
      module->entry_computation()->GetInstructionWithName("c_late");
  const HloInstruction* c_false =
      module->entry_computation()->GetInstructionWithName("c_false");
  EXPECT_TRUE(IsXlaLateCall(c_late));
  EXPECT_FALSE(IsXlaLateCall(c_false));

  const HloComputation* late_comp =
      module->GetComputationWithName("late_callee");
  const HloComputation* false_comp =
      module->GetComputationWithName("false_callee");
  EXPECT_TRUE(IsXlaLateCallee(*late_comp, /*main_thread_only=*/true));
  EXPECT_FALSE(IsXlaLateCallee(*false_comp, /*main_thread_only=*/true));
}

TEST_F(HloParallelUtilsTest, SplitCalleeByCallerKeyPreservesOrClonesCallees) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule split_callee_test

shared {
  p0 = f32[8,8]{1,0} parameter(0)
  ROOT out = f32[8,8]{1,0} negate(p0)
}

ENTRY main {
  x = f32[8,8]{1,0} parameter(0)
  c0 = f32[8,8]{1,0} call(x), to_apply=shared, frontend_attributes={inlineable="xla_late"}
  c1 = f32[8,8]{1,0} call(c0), to_apply=shared, frontend_attributes={inlineable="xla_late"}
  ROOT c2 = f32[8,8]{1,0} call(c1), to_apply=shared, frontend_attributes={inlineable="xla_late"}
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::vector<CalleeCallersGroup> groups =
      GetSimplifiableCalleesInPostOrder(module->entry_computation());
  ASSERT_EQ(groups.size(), 1);
  ASSERT_EQ(groups[0].callers.size(), 3);

  auto uniform = SplitCalleeByCallerKey<int>(
      groups[0], [](HloInstruction* /*call*/) { return 7; });
  ASSERT_EQ(uniform.size(), 1);
  EXPECT_EQ(module->computation_count(), 2);

  auto diverged = SplitCalleeByCallerKey<bool>(
      groups[0], [](HloInstruction* call) { return call->name() == "c2"; });
  ASSERT_EQ(diverged.size(), 2);
  EXPECT_EQ(diverged[0].first.callers.size(), 2);
  EXPECT_EQ(diverged[1].first.callers.size(), 1);
  EXPECT_EQ(module->computation_count(), 3);
}

TEST_F(HloParallelUtilsTest, WithUpdatedLayoutInvokesCallbackOnCrossTypeFlip) {
  Shape src = ShapeUtil::MakeShapeWithDenseLayout(BF16, {16, 128}, {1, 0});
  Shape dst = ShapeUtil::MakeShapeWithDenseLayout(F32, {16, 128}, {0, 1});

  bool callback_called = false;
  Shape updated = WithUpdatedLayoutIfSameDims(
      [&](Shape* s) {
        callback_called = true;
        *s->mutable_layout()->add_tiles() = Tile({8, 128});
      },
      src, dst);
  EXPECT_TRUE(callback_called);
  EXPECT_EQ(updated.element_type(), BF16);
  ASSERT_EQ(updated.layout().tiles().size(), 1);
}

}  // namespace
}  // namespace xla::parallel
