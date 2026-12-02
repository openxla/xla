/* Copyright 2018 The OpenXLA Authors.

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

#include "xla/hlo/transforms/while_loop_invariant_code_motion.h"

#include <cstdint>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/while_loop_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/transforms/compile_time_cap.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/map_util.h"
#include "xla/service/memory_annotations.h"
#include "xla/service/while_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"

namespace xla {

using absl::flat_hash_map;
using absl::flat_hash_set;

// Returns true if `instruction` is worth hoisting only if it lets us hoist some
// instruction using it. The rationale is that hoisting these instructions will
// prevent simplification, fusion, and sharding annotation in the while body.
bool WhileLoopInvariantCodeMotion::NotWorthHoistingIndividually(
    const HloInstruction& instruction) {
  if (instruction.IsCustomCall("Sharding")) {
    return true;
  }

  switch (instruction.opcode()) {
    default:
      return false;

    case HloOpcode::kConstant:
      return !hoist_constants_;

    case HloOpcode::kReshape:
      return !hoist_reshapes_;

    case HloOpcode::kBitcast:
    case HloOpcode::kBroadcast:
    case HloOpcode::kIota:
    case HloOpcode::kPartitionId:
    case HloOpcode::kReplicaId:
    case HloOpcode::kReverse:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
    case HloOpcode::kTuple:
      return true;
  }
}

absl::StatusOr<bool>
WhileLoopInvariantCodeMotion::TryHoistingInvariantInstructionsFromWhileBody(
    HloInstruction* while_instr, BoundNonLinearCompilerAnalysis* allowance) {
  auto print_no_metadata = HloPrintOptions{}.set_print_metadata(false);

  if (!while_instr->shape().IsTuple()) {
    // This restriction leaves one interesting pattern on the table:
    //
    //  while_body(f32[1024, 1024] %param) {
    //    %value = expensive_op(%param)
    //    outfeed(%value)
    //    ROOT = %param
    //  }
    //
    // If we see that pattern in the while, instead of generalizing this
    // algorithm to work with non-tuples, we should instead add a pass that
    // canonicalizes while loops like the above to use a tuple state.
    return false;
  }

  // Only used by VLOG, and the string carries the whole loop state shape.
  std::string while_instr_name;
  if (VLOG_IS_ON(1)) {
    while_instr_name = while_instr->ToString(print_no_metadata);
  }
  VLOG(2) << "Trying to hoist from " << while_instr_name;

  auto maybe_upper_bound = ComputeWhileLoopTripCountUpperBound(while_instr);
  if (maybe_upper_bound && *maybe_upper_bound <= 1) {
    VLOG(2) << "Loop has a trip count of at most 1, skipping.";
    return false;
  }

  HloComputation* while_body = while_instr->while_body();

  // Maps instructions in the while body to instructions hoisted outside the
  // while that compute the same value.
  flat_hash_map<HloInstruction*, HloInstruction*> hoisted_instructions;
  flat_hash_set<HloInstruction*> hoisted_candidates;

  // Contains instructions that can be legally hoisted, but were deemed to be
  // unprofitable to be hoisted alone by NotWorthHoistingIndividually.  When we
  // hoist an instruction in this set, we move it from
  // unhoisted_invariant_instructions to hoisted_instructions.
  flat_hash_set<HloInstruction*> unhoisted_invariant_instructions;

  // Invariant GTE's axiomatically satisfy the constraints for
  // unhoisted_invariant_instructions -- they can be legally hoisted, but there
  // is no benefit to hoisting them unless something that uses it is also
  // hoisted. Seed all GTEs matching invariant tuple indices so duplicate GTEs
  // on the same slot are recognized.
  flat_hash_set<int64_t> invariant_gte_indices;
  for (auto* instr : WhileUtil::GetInvariantGTEsForWhileBody(*while_body)) {
    if (instr->shape().IsArray()) {
      invariant_gte_indices.insert(instr->tuple_index());
    }
  }
  for (HloInstruction* user : while_body->parameter_instruction(0)->users()) {
    if (user->opcode() == HloOpcode::kGetTupleElement &&
        invariant_gte_indices.contains(user->tuple_index())) {
      // TODO(b/79147885): We should try to generalize this to tuples for
      // uniformity's sake, if nothing else.
      InsertOrDie(&unhoisted_invariant_instructions, user);
    }
  }

  if (unhoisted_invariant_instructions.empty() && !hoist_constants_) {
    // There are no obviously loop invariant elements in the state being
    // threaded through the while loop so give up.  In theory this precondition
    // is too strong -- we could have code that e.g. permutes the elements in
    // the while state but uses a select to pick the same value on every
    // iteration.
    //
    // If we were asked to hoist constants, we need to scan the while body for
    // constants even if we didn't find any loop invariant values in the while
    // state tuple.
    return false;
  }

  // This scan bails on any match, so it does not need the post order.
  for (const auto* instruction : while_body->instructions()) {
    if (instruction->IsCustomCall("SPMDFullToShardShape") ||
        instruction->IsCustomCall("SPMDShardShapeToFull")) {
      return false;
    }

    // Host offloading annotation should stay in its original position.
    if (instruction->IsCustomCall(std::vector<absl::string_view>{
            memory_annotations::kMoveToDeviceCustomCallTarget,
            memory_annotations::kMoveToHostCustomCallTarget})) {
      return false;
    }
  }

  // instructions_to_replace[i] is a hoisted candidate that may become live-in
  // if it keeps any remaining users inside the while body.
  std::vector<HloInstruction*> instructions_to_replace;

  const auto is_invariant = [&](HloInstruction* op) {
    return op->opcode() == HloOpcode::kConstant ||
           hoisted_candidates.contains(op) ||
           unhoisted_invariant_instructions.contains(op);
  };

  const std::vector<HloInstruction*> post_order =
      while_body->MakeInstructionPostOrder();
  for (auto* instruction : post_order) {
    allowance->DeductCost(1);
    if (!allowance->ContinueAnalysis()) {
      return false;
    }

    if (instruction->HasSideEffect() ||
        instruction->opcode() == HloOpcode::kAfterAll ||
        instruction->opcode() == HloOpcode::kParameter ||
        !instruction->control_predecessors().empty() ||
        !instruction->control_successors().empty()) {
      continue;
    }

    if (!hoist_other_ && instruction->opcode() != HloOpcode::kConstant &&
        instruction->opcode() != HloOpcode::kReshape) {
      continue;
    }

    // Cheap check first. Both checks are pure filters, so their order does not
    // change which instructions are hoisted.
    if (!absl::c_all_of(instruction->operands(), is_invariant)) {
      continue;
    }

    // Constants don't inflate, so size inflation check doesn't make sense for
    // constants. Do not exempt kPartitionId/kReplicaId here: hoisting
    // f(partition-id) out of while bodies before collective fusion breaks
    // MatchReduceScatter and similar collective pattern matchers.
    if (hoist_size_inflation_ratio_ &&
        instruction->opcode() != HloOpcode::kConstant) {
      // Check that hoisting the instruction doesn't cause a significant memory
      // blow-up. LICM extends the live-range of the output of the hoisted
      // instruction to be the entire while loop, which may be problematic on
      // platforms where memory is limited. This can be especially harmful if
      // the instruction has a significantly larger output than its input, e.g.
      // kIota, kBroadcast or kConstant.
      int64_t input_size = 0, output_size = 0;

      for (auto* operand : instruction->operands()) {
        ShapeUtil::ForEachSubshape(
            operand->shape(), [&input_size, this](const Shape& subshape,
                                                  const ShapeIndex& /*index*/) {
              if (subshape.IsArray()) {
                input_size += shape_size_function_(subshape);
              }
            });
      }
      ShapeUtil::ForEachSubshape(
          instruction->shape(),
          [&output_size, this](const Shape& subshape,
                               const ShapeIndex& /*index*/) {
            if (subshape.IsArray()) {
              output_size += shape_size_function_(subshape);
            }
          });

      if (output_size > input_size * *hoist_size_inflation_ratio_) {
        continue;
      }
    }

    if (NotWorthHoistingIndividually(*instruction)) {
      VLOG(2) << "Adding " << instruction->ToString(print_no_metadata)
              << " to unhoisted invariant set.";
      // Approximately half of the instructions that reach this point are
      // constants.  We save a bit of compile time by not putting these in the
      // hashtable.
      if (instruction->opcode() != HloOpcode::kConstant) {
        InsertOrDie(&unhoisted_invariant_instructions, instruction);
      }
      continue;
    }

    VLOG(2) << "Hoisting " << instruction->ToString(print_no_metadata);
    hoisted_candidates.insert(instruction);
    instructions_to_replace.push_back(instruction);
  }

  if (instructions_to_replace.empty()) {
    return false;
  }

  // Only hoisted instructions that still have a user remaining in the loop body
  // (or are the root or dead) need a live-in while-tuple slot. Unhoisted
  // instructions (e.g. constants or broadcasts) whose only users are removed
  // will also be cleaned up by DCE, so walk in reverse post-order to find the
  // full removed closure.
  flat_hash_set<HloInstruction*> removed(instructions_to_replace.begin(),
                                         instructions_to_replace.end());
  auto only_feeds_removed = [&](const HloInstruction* instruction) {
    return !instruction->IsDead() && !instruction->IsRoot() &&
           !instruction->HasSideEffect() &&
           instruction->opcode() != HloOpcode::kParameter &&
           !instruction->HasControlDependencies() &&
           absl::c_all_of(instruction->users(), [&](HloInstruction* user) {
             return removed.contains(user);
           });
  };
  for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
    if (only_feeds_removed(*it)) {
      removed.insert(*it);
    }
  }

  std::vector<HloInstruction*> live_in_instructions;
  for (HloInstruction* instruction : instructions_to_replace) {
    if (instruction->IsRoot() || instruction->IsDead() ||
        absl::c_any_of(instruction->users(), [&](HloInstruction* user) {
          return !removed.contains(user);
        })) {
      live_in_instructions.push_back(instruction);
    }
  }
  if (live_in_instructions.empty()) {
    return false;
  }

  auto is_hoisted = [&](HloInstruction* instr) {
    return hoisted_instructions.contains(instr);
  };
  auto get_hoisted = [&](HloInstruction* instr) {
    return FindOrDie(hoisted_instructions, instr);
  };
  auto set_hoisted = [&](HloInstruction* old_instr, HloInstruction* new_instr) {
    InsertOrDie(&hoisted_instructions, old_instr, new_instr);
  };
  std::vector<HloInstruction*> live_in_replacements;
  live_in_replacements.reserve(live_in_instructions.size());
  for (HloInstruction* to_hoist : live_in_instructions) {
    WhileUtil::CreateLoopInvariantCopy(to_hoist, while_instr, is_hoisted,
                                       get_hoisted, set_hoisted);
    live_in_replacements.push_back(FindOrDie(hoisted_instructions, to_hoist));
  }

  ABSL_ASSIGN_OR_RETURN(
      WhileUtil::MakeInstructionsLiveInResult live_in_instructions_result,
      WhileUtil::MakeInstructionsLiveIn(while_instr, live_in_replacements));

  HloComputation* new_while_body =
      live_in_instructions_result.new_while_instr->while_body();

  for (int i = 0; i < live_in_instructions.size(); i++) {
    HloInstruction* instruction_to_replace_in_new_while =
        FindOrDie(live_in_instructions_result.while_body_instruction_map,
                  live_in_instructions[i]);
    ABSL_RETURN_IF_ERROR(new_while_body->ReplaceInstruction(
        instruction_to_replace_in_new_while,
        live_in_instructions_result.while_body_live_in_values[i]));
  }

  VLOG(1) << "Hoisted " << live_in_instructions.size() << " instructions from "
          << while_instr_name;

  return true;
}

absl::StatusOr<bool> WhileLoopInvariantCodeMotion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  if (module->config().GetAnalysisAllowance(name()) == 0) {
    return false;
  }
  VLOG(3) << "HLO module before WhileLoopInvariantCodeMotion:";
  XLA_VLOG_LINES(3, module->ToString());

  bool changed = false;
  std::vector<HloInstruction*> while_instrs;
  for (auto* comp : module->MakeComputationPostOrder(execution_threads)) {
    absl::c_copy_if(comp->instructions(), std::back_inserter(while_instrs),
                    HloPredicateIsOp<HloOpcode::kWhile>);
  }
  BoundNonLinearCompilerAnalysis allowance(module, name(), 10);

  // Currently, if a loop body that is used by multiple while
  // ops contains an op that can be hoisted, we will make a new computation for
  // each of the while ops, instead of using one shared new computation. This is
  // probably fine, but we may want to improve it in the future if we decide to
  // double-down on shared while bodies.
  for (HloInstruction* while_instr : while_instrs) {
    // Right now we only hoist computations from the while body, but
    // TryHoistingInvariantInstructionsFromWhileBody can be generalized to
    // optimize the condition computation too, if needed.
    //
    // The transform we do here is a pessimization for while loops that execute
    // zero times*, but at this time we expect those to be rare.  If this
    // becomes a problem we can consider using the conditional HLO to avoid
    // doing extra work for while loops with zero trip count.
    //
    // * We delete while loops that have a zero trip count, so this would have
    //   to be a while loop with a somewhat opaque condition expression.

    if (!allowance.ContinueAnalysis()) {
      break;
    }

    if (while_instr->has_frontend_attribute(
            "_xla_disable_loop_instr_hoisting")) {
      // If this frontend attr is present, we have knowledge from the framework
      // to disable hoisting from this loop.
      auto print_no_metadata = HloPrintOptions{}.set_print_metadata(false);
      std::string while_instr_name = while_instr->ToString(print_no_metadata);
      VLOG(2) << "Skipping hoisting from: " << while_instr_name
              << " because it is disabled via xla metadata.";
      continue;
    }

    ABSL_ASSIGN_OR_RETURN(
        bool result,
        TryHoistingInvariantInstructionsFromWhileBody(while_instr, &allowance));
    changed |= result;
  }

  if (changed) {
    if (module->has_schedule()) {
      ABSL_RETURN_IF_ERROR(module->schedule().Update(execution_threads));
    }
    // Run DCE if changed. This pass may create new while loops with new
    // computations and if we don't delete the old ones, we can have spurious
    // verification failures (e.g., the verifier may see multiple channel
    // instructions that have the same channel ids).
    HloDCE dce;
    ABSL_RETURN_IF_ERROR(dce.Run(module, execution_threads).status());
    // Simplify while loops after narrowing / widening.
    TupleSimplifier tuple_simplifier;
    ABSL_RETURN_IF_ERROR(
        tuple_simplifier.Run(module, execution_threads).status());
  }

  if (changed) {
    VLOG(3) << "HLO module after WhileLoopInvariantCodeMotion:";
    XLA_VLOG_LINES(3, module->ToString());
  } else {
    VLOG(3) << "HLO module unchanged after WhileLoopInvariantCodeMotion";
  }

  return changed;
}
}  // namespace xla
