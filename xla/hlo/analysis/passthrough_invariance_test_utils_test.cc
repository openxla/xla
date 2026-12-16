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

#include "xla/hlo/analysis/passthrough_invariance_test_utils.h"

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

bool IsTestPassthrough(const HloInstruction* inst) {
  return inst->IsCustomCall("passthrough");
}

// Runs `fn` inside a scoped GoogleTest failure interceptor and verifies at
// least one test failure was reported.
void ExpectTestFailure(absl::FunctionRef<void()> fn) {
  ::testing::TestPartResultArray results;
  {
    ::testing::ScopedFakeTestPartResultReporter reporter(
        ::testing::ScopedFakeTestPartResultReporter::
            INTERCEPT_ONLY_CURRENT_THREAD,
        &results);
    fn();
  }
  EXPECT_GT(results.size(), 0);
}

class PassthroughInvarianceTestUtilsTest
    : public HloHardwareIndependentTestBase {};

// Verifies positive invariance across stacked/root passthroughs, backward
// scheduled control predecessors, scheduled copies landing at different slots
// relative to unrelated ops, tuple/GTE deep copy canonicalization, fusion
// repeated operands, and `execution_threads` filtering.
TEST_F(PassthroughInvarianceTestUtilsTest, PositiveInvarianceEdgeCases) {
  AliasInfo alias_info;

  // 1. Stacked and root passthroughs with a backward scheduled control
  // predecessor preserve schedule order and control edges.
  {
    constexpr absl::string_view kBackwardSchedHlo = R"hlo(
HloModule BackwardScheduledControlPred, is_scheduled=true

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  a = f32[8]{0} add(p0, p0)
  later_side = f32[8]{0} negate(p1)
  m1 = f32[8]{0} custom-call(a), custom_call_target="passthrough",
      control-predecessors={later_side}
  m2 = f32[8]{0} custom-call(m1), custom_call_target="passthrough"
  b = f32[8]{0} abs(m2)
  ROOT m_root = f32[8]{0} custom-call(b), custom_call_target="passthrough"
}
)hlo";
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                            ParseAndReturnVerifiedModule(kBackwardSchedHlo));
    ExpectPassthroughAnalysisInvariance(*module, &alias_info,
                                        IsTestPassthrough);
    ExpectCopyInsertionInvariance(*module, IsTestPassthrough,
                                  [](HloModule*) { return absl::OkStatus(); });
  }

  // 2. Scheduled copy placed at different slots relative to an unrelated op
  // still satisfies invariance while `schedule().Verify()` succeeds.
  {
    constexpr absl::string_view kScheduledCopySlotHlo = R"hlo(
HloModule ScheduledCopySlot, is_scheduled=true

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  a = f32[8]{0} add(p0, p0)
  side = f32[8]{0} negate(p1)
  m = f32[8]{0} custom-call(a), custom_call_target="passthrough"
  b = f32[8]{0} abs(m)
  ROOT out = (f32[8]{0}, f32[8]{0}) tuple(b, side)
}
)hlo";
    TF_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(kScheduledCopySlotHlo));
    auto insert_copy_different_slot = [](HloModule* m) -> absl::Status {
      HloComputation* entry = m->entry_computation();
      HloInstruction* b = entry->GetInstructionWithName("b");
      HloInstruction* op = b->mutable_operand(0);
      HloInstruction* copy = entry->AddInstruction(
          HloInstruction::CreateUnary(op->shape(), HloOpcode::kCopy, op));
      absl::Status s = b->ReplaceOperandWith(0, copy);
      if (!s.ok()) {
        return s;
      }
      HloInstructionSequence seq = m->schedule().sequence(entry);
      std::vector<HloInstruction*> new_order;
      const bool had_passthrough = op->IsCustomCall("passthrough");
      for (HloInstruction* inst : seq.instructions()) {
        if (had_passthrough && inst == b) {
          new_order.push_back(copy);
        }
        new_order.push_back(inst);
        if (!had_passthrough && inst == op) {
          new_order.push_back(copy);
        }
      }
      m->schedule().set_sequence(entry, new_order);
      return absl::OkStatus();
    };
    ExpectCopyInsertionInvariance(*module, IsTestPassthrough,
                                  insert_copy_different_slot);
  }

  // 3. Tuple/GTE deep copy canonicalization and fusion repeated operands.
  {
    constexpr absl::string_view kTupleAndFusionHlo = R"hlo(
HloModule TupleAndFusion

fused_add {
  fp0 = f32[8]{0} parameter(0)
  fp1 = f32[8]{0} parameter(1)
  ROOT fsum = f32[8]{0} add(fp0, fp1)
}

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  m = f32[8]{0} custom-call(p0), custom_call_target="passthrough"
  f = f32[8]{0} fusion(m, m), kind=kLoop, calls=fused_add
  ROOT t = (f32[8]{0}, f32[8]{0}) tuple(m, f)
}
)hlo";
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                            ParseAndReturnVerifiedModule(kTupleAndFusionHlo));
    ExpectPassthroughAnalysisInvariance(*module, &alias_info,
                                        IsTestPassthrough);
    auto rebuild_tuple_with_copy = [](HloModule* m) -> absl::Status {
      HloComputation* entry = m->entry_computation();
      HloInstruction* t = entry->root_instruction();
      HloInstruction* g0 =
          entry->AddInstruction(HloInstruction::CreateGetTupleElement(t, 0));
      HloInstruction* c0 = entry->AddInstruction(
          HloInstruction::CreateUnary(g0->shape(), HloOpcode::kCopy, g0));
      HloInstruction* g1 =
          entry->AddInstruction(HloInstruction::CreateGetTupleElement(t, 1));
      HloInstruction* new_root =
          entry->AddInstruction(HloInstruction::CreateTuple({c0, g1}));
      entry->set_root_instruction(new_root);
      return absl::OkStatus();
    };
    ExpectCopyInsertionInvariance(*module, IsTestPassthrough,
                                  rebuild_tuple_with_copy);
  }

  // 4. `execution_threads` filtering strips and checks only matching threads.
  {
    constexpr absl::string_view kThreadedHlo = R"hlo(
HloModule ThreadedPassthrough

other_comp {
  op = f32[8]{0} parameter(0)
  ROOT om = f32[8]{0} custom-call(op), custom_call_target="passthrough"
}, execution_thread="other"

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  m = f32[8]{0} custom-call(p0), custom_call_target="passthrough"
  as = ((f32[8]{0}), f32[8]{0}) async-start(m), async_execution_thread="other",
      calls=other_comp
  ROOT ad = f32[8]{0} async-done(as)
}
)hlo";
    TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                            ParseAndReturnVerifiedModule(kThreadedHlo));
    ExpectPassthroughAnalysisInvariance(
        *module, &alias_info, IsTestPassthrough,
        {.execution_threads = {HloInstruction::kMainExecutionThread}});
  }
}

// Negative tests verifying `ExpectCopyInsertionInvariance` catches missing or
// misplaced copies (including across a `kBitcast`), mismatched control edges,
// mutated attributes, wrong schedule order, and unscheduled copies.
TEST_F(PassthroughInvarianceTestUtilsTest,
       CopyInsertionInvarianceCatchesViolations) {
  constexpr absl::string_view kBaseHlo = R"hlo(
HloModule NegCopy, is_scheduled=true

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  a = f32[8]{0} negate(p0)
  side = f32[8]{0} abs(p1)
  m = f32[8]{0} custom-call(a), custom_call_target="passthrough"
  bc = f32[2,4]{1,0} bitcast(m)
  ROOT out = (f32[2,4]{1,0}, f32[8]{0}) tuple(bc, side)
}
)hlo";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kBaseHlo));

  // 1. Missing copy only when passthrough is present.
  auto missing_copy = [](HloModule* m) -> absl::Status {
    HloComputation* entry = m->entry_computation();
    if (entry->GetInstructionWithName("m") != nullptr) {
      return absl::OkStatus();
    }
    HloInstruction* bc = entry->GetInstructionWithName("bc");
    HloInstruction* a = entry->GetInstructionWithName("a");
    HloInstruction* c = entry->AddInstruction(
        HloInstruction::CreateUnary(a->shape(), HloOpcode::kCopy, a));
    absl::Status s = bc->ReplaceOperandWith(0, c);
    if (!s.ok()) {
      return s;
    }
    return m->schedule().Update();
  };
  ExpectTestFailure([&]() {
    ExpectCopyInsertionInvariance(*module, IsTestPassthrough, missing_copy);
  });

  // 2. Copy placed on wrong side of `kBitcast` when passthrough is present.
  auto wrong_side_of_bitcast = [](HloModule* m) -> absl::Status {
    HloComputation* entry = m->entry_computation();
    HloInstruction* bc = entry->GetInstructionWithName("bc");
    if (entry->GetInstructionWithName("m") != nullptr) {
      HloInstruction* c = entry->AddInstruction(
          HloInstruction::CreateUnary(bc->shape(), HloOpcode::kCopy, bc));
      HloInstruction* out = entry->root_instruction();
      absl::Status s = out->ReplaceOperandWith(0, c);
      if (!s.ok()) {
        return s;
      }
    } else {
      HloInstruction* a = entry->GetInstructionWithName("a");
      HloInstruction* c = entry->AddInstruction(
          HloInstruction::CreateUnary(a->shape(), HloOpcode::kCopy, a));
      absl::Status s = bc->ReplaceOperandWith(0, c);
      if (!s.ok()) {
        return s;
      }
    }
    return m->schedule().Update();
  };
  ExpectTestFailure([&]() {
    ExpectCopyInsertionInvariance(*module, IsTestPassthrough,
                                  wrong_side_of_bitcast);
  });

  // 3. Mismatched control edge added only when passthrough is present.
  auto mismatched_control_edge = [](HloModule* m) -> absl::Status {
    HloComputation* entry = m->entry_computation();
    if (entry->GetInstructionWithName("m") != nullptr) {
      return entry->GetInstructionWithName("a")->AddControlDependencyTo(
          entry->GetInstructionWithName("side"));
    }
    return absl::OkStatus();
  };
  EXPECT_NONFATAL_FAILURE(
      ExpectCopyInsertionInvariance(*module, IsTestPassthrough,
                                    mismatched_control_edge),
      "control_edges");

  // 4. Mutated frontend attribute only when passthrough is present.
  auto mutated_attr = [](HloModule* m) -> absl::Status {
    HloComputation* entry = m->entry_computation();
    if (entry->GetInstructionWithName("m") != nullptr) {
      FrontendAttributes attrs;
      (*attrs.mutable_map())["extra_attr"] = "1";
      entry->GetInstructionWithName("a")->set_frontend_attributes(attrs);
    }
    return absl::OkStatus();
  };
  EXPECT_NONFATAL_FAILURE(
      ExpectCopyInsertionInvariance(*module, IsTestPassthrough, mutated_attr),
      "named_instructions");

  // 5. Wrong schedule order only when passthrough is present.
  auto wrong_schedule_order = [](HloModule* m) -> absl::Status {
    HloComputation* entry = m->entry_computation();
    if (entry->GetInstructionWithName("m") != nullptr) {
      m->schedule().set_sequence(entry, {entry->GetInstructionWithName("p0"),
                                         entry->GetInstructionWithName("p1"),
                                         entry->GetInstructionWithName("side"),
                                         entry->GetInstructionWithName("a"),
                                         entry->GetInstructionWithName("m"),
                                         entry->GetInstructionWithName("bc"),
                                         entry->GetInstructionWithName("out")});
    }
    return absl::OkStatus();
  };
  EXPECT_NONFATAL_FAILURE(ExpectCopyInsertionInvariance(
                              *module, IsTestPassthrough, wrong_schedule_order),
                          "scheduled_non_copy_order");

  // 6. Newly inserted copy omitted from schedule is caught by
  // `schedule().Verify()`.
  auto unscheduled_copy = [](HloModule* m) -> absl::Status {
    HloComputation* entry = m->entry_computation();
    HloInstruction* bc = entry->GetInstructionWithName("bc");
    HloInstruction* op = bc->mutable_operand(0);
    HloInstruction* c = entry->AddInstruction(
        HloInstruction::CreateUnary(op->shape(), HloOpcode::kCopy, op));
    return bc->ReplaceOperandWith(0, c);
  };
  ExpectTestFailure([&]() {
    ExpectCopyInsertionInvariance(*module, IsTestPassthrough, unscheduled_copy);
  });
}

// Negative test verifying `ExpectPassthroughAnalysisInvariance` fails when a
// passthrough instruction is not recognized by `HloDataflowAnalysis` (so it
// leaks into `GetUses()` and defines its own value).
TEST_F(PassthroughInvarianceTestUtilsTest,
       AnalysisInvarianceCatchesLeakedPassthrough) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule AnalysisNeg

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  a = f32[8]{0} negate(p0)
  m = f32[8]{0} custom-call(a), custom_call_target="passthrough"
  ROOT b = f32[8]{0} abs(m)
}
)hlo";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kHlo));
  AliasInfo alias_info;
  // Accept `m` during stripping (cloned `stripped` module), then return false
  // on the original `module` so `HloDataflowAnalysis` treats `m` as a regular
  // non passthrough custom call.
  const HloModule* orig_ptr = module.get();
  auto buggy_pred = [orig_ptr](const HloInstruction* inst) {
    return inst->GetModule() != orig_ptr && IsTestPassthrough(inst);
  };
  ExpectTestFailure([&]() {
    ExpectPassthroughAnalysisInvariance(*module, &alias_info, buggy_pred);
  });
}

}  // namespace
}  // namespace xla
