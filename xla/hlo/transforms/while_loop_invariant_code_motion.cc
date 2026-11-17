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

#include <cstddef>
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
#include "absl/types/span.h"
#include "xla/frontend_attributes.h"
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

namespace {

bool IsSupportedFootprintOp(const HloInstruction& inst) {
  switch (inst.opcode()) {
    case HloOpcode::kCopy:
    case HloOpcode::kCopyStart:
    case HloOpcode::kCopyDone:
    case HloOpcode::kCustomCall:
    case HloOpcode::kOptimizationBarrier:
      return false;
    case HloOpcode::kFusion:
      return inst.fusion_kind() == HloInstruction::FusionKind::kLoop &&
             inst.output_operand_aliasing().empty() &&
             ((inst.shape().IsArray() && inst.shape().has_layout()) ||
              (inst.shape().IsTuple() && !inst.shape().tuple_shapes().empty() &&
               absl::c_all_of(inst.shape().tuple_shapes(),
                              [](const Shape& s) {
                                return s.IsArray() && s.has_layout();
                              }) &&
               absl::c_all_of(inst.users(),
                              HloPredicateIsOp<HloOpcode::kGetTupleElement>)));
    default:
      return inst.shape().IsArray() && inst.shape().has_layout();
  }
}

}  // namespace

std::vector<HloInstruction*>
WhileLoopInvariantCodeMotion::SelectFootprintSafeLiveIns(
    const HloInstruction& while_instr,
    absl::Span<HloInstruction* const> post_order,
    const flat_hash_set<HloInstruction*>& removed,
    const flat_hash_set<int64_t>& invariant_gte_indices) const {
  const HloInstruction* body_param =
      while_instr.while_body()->parameter_instruction(0);
  const HloInstruction* body_root =
      while_instr.while_body()->root_instruction();
  const int64_t num_slots = while_instr.shape().tuple_shapes().size();
  auto is_cand = [&](const HloInstruction* op) {
    return removed.contains(op) &&
           !(op->opcode() == HloOpcode::kGetTupleElement &&
             op->operand(0) == body_param);
  };

  // Phase 1: Identify pass-through while-tuple slots that become dead if all
  // connected candidate ops are hoisted. Clear slots used by the condition,
  // external while users, cross-slot root copies, or non-candidate body ops.
  std::vector<std::vector<const HloInstruction*>> slot_gtes(num_slots);
  for (const HloInstruction* gte : body_param->users()) {
    if (invariant_gte_indices.contains(gte->tuple_index())) {
      slot_gtes[gte->tuple_index()].push_back(gte);
    }
  }
  for (const HloInstruction* u :
       while_instr.while_condition()->parameter_instruction(0)->users()) {
    slot_gtes[u->tuple_index()].clear();
  }
  for (const HloInstruction* u : while_instr.users()) {
    slot_gtes[u->tuple_index()].clear();
  }
  for (int64_t i = 0; i < body_root->operand_count(); ++i) {
    const HloInstruction* op = body_root->operand(i);
    if (op->opcode() == HloOpcode::kGetTupleElement &&
        op->operand(0) == body_param && op->tuple_index() != i) {
      slot_gtes[op->tuple_index()].clear();
    }
  }
  for (auto& gtes : slot_gtes) {
    bool has_cand = false;
    if (!absl::c_all_of(gtes,
                        [&](const HloInstruction* g) {
                          return absl::c_all_of(
                              g->users(), [&](const HloInstruction* u) {
                                has_cand |= (u != body_root);
                                return u == body_root || is_cand(u);
                              });
                        }) ||
        !has_cand) {
      gtes.clear();
    }
  }

  // Phase 2: BFS over connected components of freeable slots and candidate ops,
  // accepting a component only if it contains a worthwhile op, has no escaping
  // tuple outputs, and does not increase live-in slot count or byte footprint.
  flat_hash_set<const HloInstruction*> visited_ops;
  flat_hash_set<const HloInstruction*> selected_outputs;
  std::vector<bool> slot_visited(num_slots, false);
  for (int64_t seed_slot = 0; seed_slot < num_slots; ++seed_slot) {
    if (slot_gtes[seed_slot].empty() || slot_visited[seed_slot]) {
      continue;
    }
    std::vector<const HloInstruction*> comp_ops;
    std::vector<const HloInstruction*> ext_outputs;
    int64_t freed_count = 0;
    int64_t freed_bytes = 0;
    int64_t out_bytes = 0;
    bool has_worth_op = false;
    bool incomplete_tuple = false;
    auto add_op = [&](const HloInstruction* op) {
      if (is_cand(op) && visited_ops.insert(op).second) {
        comp_ops.push_back(op);
      }
    };
    auto visit_slot = [&](int64_t slot) {
      if (slot_gtes[slot].empty() || slot_visited[slot]) {
        return;
      }
      slot_visited[slot] = true;
      ++freed_count;
      freed_bytes +=
          shape_size_function_(while_instr.shape().tuple_shapes(slot));
      for (const HloInstruction* g : slot_gtes[slot]) {
        for (const HloInstruction* u : g->users()) {
          if (u != body_root) {
            add_op(u);
          }
        }
      }
    };
    visit_slot(seed_slot);
    for (size_t qi = 0; qi < comp_ops.size(); ++qi) {
      const HloInstruction* cur = comp_ops[qi];
      has_worth_op |= !NotWorthHoistingIndividually(*cur);
      for (const HloInstruction* op : cur->operands()) {
        add_op(op);
        if (op->opcode() == HloOpcode::kGetTupleElement &&
            op->operand(0) == body_param) {
          visit_slot(op->tuple_index());
        }
      }
      bool has_ext_user = false;
      for (const HloInstruction* u : cur->users()) {
        add_op(u);
        has_ext_user |= !is_cand(u);
      }
      if (has_ext_user) {
        if (cur->shape().IsTuple()) {
          incomplete_tuple = true;
        } else {
          ext_outputs.push_back(cur);
          out_bytes += shape_size_function_(cur->shape());
        }
      }
    }
    if (!incomplete_tuple && has_worth_op && !ext_outputs.empty() &&
        ext_outputs.size() <= static_cast<size_t>(freed_count) &&
        out_bytes <= freed_bytes) {
      selected_outputs.insert(ext_outputs.begin(), ext_outputs.end());
    }
  }

  // Phase 3: Emit selected live-in outputs in deterministic post-order.
  std::vector<HloInstruction*> live_in_candidates;
  live_in_candidates.reserve(selected_outputs.size());
  for (HloInstruction* inst : post_order) {
    if (selected_outputs.contains(inst)) {
      live_in_candidates.push_back(inst);
    }
  }
  return live_in_candidates;
}

// Returns true if `instruction` is worth hoisting only if it lets us hoist some
// instruction using it. The rationale is that hoisting these instructions will
// prevent simplification, fusion, and sharding annotation in the while body.
bool WhileLoopInvariantCodeMotion::NotWorthHoistingIndividually(
    const HloInstruction& instruction) const {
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
    HloInstruction* while_instr, BoundNonLinearCompilerAnalysis* allowance,
    const flat_hash_set<const HloComputation*>& copy_disabled_computations) {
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

  if (preserve_footprint_) {
    const HloComputation* cond = while_instr->while_condition();
    if (while_instr->IsRoot() ||
        frontend::HasDisableWhileLoopDceAttr(while_instr) ||
        !while_instr->parent()->IsSafelyRemovable(while_instr) ||
        copy_disabled_computations.contains(while_body) ||
        while_body->root_instruction()->opcode() != HloOpcode::kTuple ||
        !absl::c_all_of(while_body->parameter_instruction(0)->users(),
                        HloPredicateIsOp<HloOpcode::kGetTupleElement>) ||
        !absl::c_all_of(cond->parameter_instruction(0)->users(),
                        HloPredicateIsOp<HloOpcode::kGetTupleElement>) ||
        !absl::c_all_of(while_instr->users(),
                        HloPredicateIsOp<HloOpcode::kGetTupleElement>)) {
      return false;
    }
  }

  const std::vector<HloInstruction*> post_order =
      while_body->MakeInstructionPostOrder();
  flat_hash_set<const HloInstruction*> constant_leaves;
  std::vector<HloInstruction*> instructions_to_replace;

  const auto is_invariant = [&](HloInstruction* op) {
    return op->opcode() == HloOpcode::kConstant ||
           hoisted_candidates.contains(op) ||
           unhoisted_invariant_instructions.contains(op);
  };

  for (auto* instruction : post_order) {
    allowance->DeductCost(1);
    if (!allowance->ContinueAnalysis()) {
      if (preserve_footprint_) {
        break;
      }
      return false;
    }

    if (instruction->HasSideEffect() ||
        instruction->opcode() == HloOpcode::kAfterAll ||
        instruction->opcode() == HloOpcode::kParameter ||
        !instruction->control_predecessors().empty() ||
        !instruction->control_successors().empty()) {
      continue;
    }

    if (preserve_footprint_) {
      if (instruction->IsDead() || !IsSupportedFootprintOp(*instruction)) {
        continue;
      }
      const HloOpcode op = instruction->opcode();
      if (op == HloOpcode::kConstant || op == HloOpcode::kPartitionId ||
          op == HloOpcode::kReplicaId ||
          ((op == HloOpcode::kBroadcast || op == HloOpcode::kReshape ||
            op == HloOpcode::kBitcast) &&
           absl::c_all_of(instruction->operands(),
                          [&](const HloInstruction* o) {
                            return constant_leaves.contains(o);
                          }))) {
        constant_leaves.insert(instruction);
        if (op != HloOpcode::kConstant) {
          InsertOrDie(&unhoisted_invariant_instructions, instruction);
        }
        continue;
      }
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
    if (!preserve_footprint_ && hoist_size_inflation_ratio_ &&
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
           !constant_leaves.contains(instruction) &&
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
  if (preserve_footprint_) {
    live_in_instructions = SelectFootprintSafeLiveIns(
        *while_instr, post_order, removed, invariant_gte_indices);
  } else {
    for (HloInstruction* instruction : instructions_to_replace) {
      if (instruction->IsRoot() || instruction->IsDead() ||
          absl::c_any_of(instruction->users(), [&](HloInstruction* user) {
            return !removed.contains(user);
          })) {
        live_in_instructions.push_back(instruction);
      }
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
  BoundNonLinearCompilerAnalysis allowance(module, name(),
                                           preserve_footprint_ ? 1 : 10);
  flat_hash_set<const HloComputation*> copy_disabled_computations;
  if (preserve_footprint_) {
    copy_disabled_computations =
        WhileUtil::GetCopyDisabledWhileLoopComputations(module);
  }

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
        bool result, TryHoistingInvariantInstructionsFromWhileBody(
                         while_instr, &allowance, copy_disabled_computations));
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
