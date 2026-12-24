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

#include "xla/hlo/utils/hlo_passthrough_utils.h"

#include <memory>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using ::testing::Contains;
using ::testing::Not;

using HloPassthroughUtilsTest = HloHardwareIndependentTestBase;

// Verifies acyclic control predecessors move onto operand 0 and successors
// attach to operand 0, while a cycle creating predecessor (reachable from
// operand 0) relays onto the passthrough's control successors and data users.
TEST_F(HloPassthroughUtilsTest, AcyclicTransferAndCycleCreatingRelay) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule control_transfer

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  op = f32[8]{0} negate(p0)
  acyclic_pred = f32[8]{0} abs(p1)
  cycle_pred = f32[8]{0} negate(op)
  pt = f32[8]{0} custom-call(op), custom_call_target="pt",
      control-predecessors={acyclic_pred, cycle_pred}
  ctrl_succ = f32[8]{0} abs(p0), control-predecessors={pt}
  data_user = f32[8]{0} add(pt, ctrl_succ)
  ROOT out = (f32[8]{0}, f32[8]{0}) tuple(data_user, ctrl_succ)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* op = FindInstruction(module.get(), "op");
  HloInstruction* acyclic_pred = FindInstruction(module.get(), "acyclic_pred");
  HloInstruction* cycle_pred = FindInstruction(module.get(), "cycle_pred");
  HloInstruction* pt = FindInstruction(module.get(), "pt");
  HloInstruction* ctrl_succ = FindInstruction(module.get(), "ctrl_succ");
  HloInstruction* data_user = FindInstruction(module.get(), "data_user");

  ASSERT_OK(TransferAndRemovePassthroughs({pt}));
  EXPECT_EQ(FindInstruction(module.get(), "pt"), nullptr);
  EXPECT_EQ(data_user->operand(0), op);
  EXPECT_THAT(op->control_predecessors(), Contains(acyclic_pred));
  EXPECT_THAT(op->control_predecessors(), Not(Contains(cycle_pred)));
  EXPECT_THAT(ctrl_succ->control_predecessors(), Contains(op));
  EXPECT_THAT(ctrl_succ->control_predecessors(), Contains(cycle_pred));
}

// Verifies root promotion and removal of stacked passthroughs in both
// inner-first and outer-first order, plus error rejection on zero operand
// instructions.
TEST_F(HloPassthroughUtilsTest, StackedRootPromotionAndInvalidInputRejected) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule stacked_root

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  pt1 = f32[8]{0} custom-call(p0), custom_call_target="pt"
  ROOT pt2 = f32[8]{0} custom-call(pt1), custom_call_target="pt"
}
)hlo";
  for (bool outer_first : {false, true}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(kHlo));
    HloInstruction* p0 = FindInstruction(module.get(), "p0");
    HloInstruction* pt1 = FindInstruction(module.get(), "pt1");
    HloInstruction* pt2 = FindInstruction(module.get(), "pt2");
    if (outer_first) {
      ASSERT_OK(TransferAndRemovePassthroughs({pt2, pt1}));
    } else {
      ASSERT_OK(TransferAndRemovePassthroughs({pt1, pt2}));
    }
    EXPECT_EQ(module->entry_computation()->root_instruction(), p0);
    EXPECT_EQ(module->entry_computation()->instruction_count(), 1);
  }

  constexpr absl::string_view kZeroOperandHlo = R"hlo(
HloModule zero_op

ENTRY main {
  ROOT cc = f32[8]{0} custom-call(), custom_call_target="pt"
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> bad_mod,
                       ParseAndReturnVerifiedModule(kZeroOperandHlo));
  EXPECT_THAT(TransferAndRemovePassthroughs(
                  {bad_mod->entry_computation()->root_instruction()}),
              Not(IsOk()));
}

// Verifies that `PassthroughScheduleOrder::kPreserve` relays a control
// predecessor scheduled after operand 0 onto the passthrough's control
// successors and data users instead of adding a backward scheduled edge onto
// operand 0, and keeps the schedule valid without reordering.
TEST_F(HloPassthroughUtilsTest,
       PreserveScheduleOrderRelaysBackwardScheduledPredecessor) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule scheduled_preserve, is_scheduled=true

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  op = f32[8]{0} negate(p0)
  later_pred = f32[8]{0} abs(p1)
  pt = f32[8]{0} custom-call(op), custom_call_target="pt",
      control-predecessors={later_pred}
  ctrl_succ = f32[8]{0} abs(p0), control-predecessors={pt}
  data_user = f32[8]{0} negate(pt)
  ROOT out = (f32[8]{0}, f32[8]{0}) tuple(data_user, ctrl_succ)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* op = FindInstruction(module.get(), "op");
  HloInstruction* later_pred = FindInstruction(module.get(), "later_pred");
  HloInstruction* pt = FindInstruction(module.get(), "pt");
  HloInstruction* ctrl_succ = FindInstruction(module.get(), "ctrl_succ");
  HloInstruction* data_user = FindInstruction(module.get(), "data_user");

  ASSERT_OK(
      TransferAndRemovePassthroughs({pt}, PassthroughScheduleOrder::kPreserve));
  ASSERT_OK(module->schedule().Verify());
  EXPECT_EQ(FindInstruction(module.get(), "pt"), nullptr);
  EXPECT_EQ(data_user->operand(0), op);
  EXPECT_THAT(op->control_predecessors(), Not(Contains(later_pred)));
  EXPECT_THAT(ctrl_succ->control_predecessors(), Contains(op));
  EXPECT_THAT(ctrl_succ->control_predecessors(), Contains(later_pred));
  EXPECT_THAT(data_user->control_predecessors(), Contains(later_pred));
}

}  // namespace
}  // namespace xla
