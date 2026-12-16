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

#include "xla/hlo/transforms/simplifiers/call_simplification_utils.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"

namespace xla {
namespace {

using ::testing::IsEmpty;
using CallSimplificationUtilsTest = HloHardwareIndependentTestBase;

TEST_F(CallSimplificationUtilsTest,
       SplitCalleeByCallerKeyPreservesOrClonesCallees) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule split_callee_test

callee {
  p0 = f32[4] parameter(0)
  ROOT neg = f32[4] negate(p0)
}

ENTRY main {
  a = f32[4] parameter(0)
  b = f32[4] parameter(1)
  c0 = f32[4] call(a), to_apply=callee
  c1 = f32[4] call(b), to_apply=callee
  c2 = f32[4] call(c0), to_apply=callee
  ROOT out = (f32[4], f32[4], f32[4]) tuple(c0, c1, c2)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::vector<CalleeCallersGroup> groups =
      CollectCallGroupsInPostOrder(module->entry_computation());
  ASSERT_EQ(groups.size(), 1);
  ASSERT_EQ(groups[0].callers.size(), 3);

  // Agreeing callers retain the callee in-place with zero cloning.
  std::vector<SplitCalleeGroup<int>> uniform =
      SplitCalleeByCallerKey(groups[0], [](HloInstruction*) { return 0; });
  ASSERT_EQ(uniform.size(), 1);
  EXPECT_EQ(module->computation_count(), 2);

  // Divergent callers clone only for the second equivalence class.
  HloInstruction* c0 = FindInstruction(module.get(), "c0");
  HloInstruction* c1 = FindInstruction(module.get(), "c1");
  HloInstruction* c2 = FindInstruction(module.get(), "c2");
  ASSERT_NE(c0, nullptr);
  ASSERT_NE(c1, nullptr);
  ASSERT_NE(c2, nullptr);
  std::vector<SplitCalleeGroup<bool>> split = SplitCalleeByCallerKey(
      groups[0], [&](HloInstruction* c) { return c == c2; });
  ASSERT_EQ(split.size(), 2);
  EXPECT_EQ(module->computation_count(), 3);
  EXPECT_EQ(c0->to_apply(), c1->to_apply());
  EXPECT_NE(c2->to_apply(), c0->to_apply());
}

TEST_F(CallSimplificationUtilsTest,
       SkipsCallsWithOutputToOperandAliasingOrUnmatchedCallers) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule skip_aliasing_test

aliased_callee {
  p0 = f32[4] parameter(0)
  ROOT neg = f32[4] negate(p0)
}

mixed_callee {
  p0 = f32[4] parameter(0)
  ROOT neg = f32[4] negate(p0)
}

ENTRY main {
  a = f32[4] parameter(0)
  c_alias = f32[4] call(a), to_apply=aliased_callee, frontend_attributes={tag="keep"}
  c_tagged = f32[4] call(a), to_apply=mixed_callee, frontend_attributes={tag="keep"}
  c_untagged = f32[4] call(a), to_apply=mixed_callee
  ROOT out = (f32[4], f32[4], f32[4]) tuple(c_alias, c_tagged, c_untagged)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* c_alias = FindInstruction(module.get(), "c_alias");
  ASSERT_NE(c_alias, nullptr);
  c_alias->set_output_to_operand_aliasing({{{}, {0, {}}}});
  std::vector<CalleeCallersGroup> groups = CollectCallGroupsInPostOrder(
      module->entry_computation(), [](const HloInstruction* inst) {
        return inst->frontend_attributes().map().contains("tag");
      });
  EXPECT_THAT(groups, IsEmpty());
}

TEST_F(CallSimplificationUtilsTest, SkipsCompositeCalls) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule skip_composite_test

composite_callee {
  p0 = f32[4] parameter(0)
  ROOT neg = f32[4] negate(p0)
}

ENTRY main {
  a = f32[4] parameter(0)
  ROOT c = f32[4] call(a), to_apply=composite_callee, is_composite=true,
      frontend_attributes={composite.name="my.op", composite.version="1"}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(CollectCallGroupsInPostOrder(module->entry_computation()),
              IsEmpty());
}

}  // namespace
}  // namespace xla
