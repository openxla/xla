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

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/ir/hlo_original_value_util.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/hlo/transforms/simplifiers/call_simplification_utils.h"
#include "xla/hlo/transforms/simplifiers/hlo_cse.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"

namespace xla {
namespace {

bool HaveCompatibleShardings(const HloInstruction* a, const HloInstruction* b) {
  if (a->has_sharding() != b->has_sharding()) {
    return false;
  }
  return !a->has_sharding() || a->sharding() == b->sharding();
}

// Maps each operand index `i` of `call` to the earliest operand index passing
// the same instruction with a matching parameter shape and sharding, or `i` if
// unique. Returns empty if `call` has no duplicate operands. Parameters with
// control dependencies are left unmerged so control edges are never dropped.
std::vector<int64_t> FindCanonicalOperandIndices(const HloInstruction* call) {
  const HloComputation* callee = call->to_apply();
  std::vector<int64_t> canonical_indices(call->operand_count());
  bool has_duplicates = false;
  absl::flat_hash_map<const HloInstruction*, absl::InlinedVector<int64_t, 2>>
      seen_operands;
  for (int64_t i = 0; i < call->operand_count(); ++i) {
    canonical_indices[i] = i;
    const HloInstruction* param = callee->parameter_instruction(i);
    if (param->HasControlDependencies()) {
      continue;
    }
    auto [it, inserted] = seen_operands.try_emplace(call->operand(i));
    if (!inserted) {
      auto match = absl::c_find_if(it->second, [&](int64_t prev_idx) {
        const HloInstruction* prev_param =
            callee->parameter_instruction(prev_idx);
        return ShapeUtil::Equal(param->shape(), prev_param->shape()) &&
               HaveCompatibleShardings(param, prev_param);
      });
      if (match != it->second.end()) {
        canonical_indices[i] = *match;
        has_duplicates = true;
        continue;
      }
    }
    it->second.push_back(i);
  }
  if (!has_duplicates) {
    return {};
  }
  return canonical_indices;
}

// Replaces duplicate callee parameters with their canonical earlier parameter
// and returns the set of modified callees that need follow-up CSE. Callers with
// identical canonical parameter maps keep sharing a single callee; divergent
// callers are split onto a cloned callee first.
absl::StatusOr<absl::flat_hash_set<HloComputation*>> DeduplicateCallOperands(
    HloComputation* entry, const HloPredicate& call_filter) {
  absl::flat_hash_set<HloComputation*> comps_needing_cse;
  for (const CalleeCallersGroup& group :
       CollectCallGroupsInPostOrder(entry, call_filter)) {
    auto sub_groups =
        SplitCalleeByCallerKey(group, FindCanonicalOperandIndices);
    for (const auto& [canonical_indices, sub_group] : sub_groups) {
      if (canonical_indices.empty()) {
        continue;
      }
      for (int64_t i = 0; i < static_cast<int64_t>(canonical_indices.size());
           ++i) {
        if (canonical_indices[i] != i) {
          ABSL_RETURN_IF_ERROR(
              sub_group.callee->parameter_instruction(i)->ReplaceAllUsesWith(
                  sub_group.callee->parameter_instruction(
                      canonical_indices[i])));
        }
      }
      comps_needing_cse.insert(sub_group.callee);
    }
  }
  return comps_needing_cse;
}

// Rewrites each caller to drop operands at `dead_param_indices` and removes any
// caller operands that become dead as a result.
absl::Status RemoveDeadOperandsFromCallers(
    absl::Span<HloInstruction* const> callers,
    const absl::flat_hash_set<int64_t>& dead_param_indices) {
  absl::flat_hash_set<HloInstruction*> removed_insts;
  for (HloInstruction* caller : callers) {
    if (removed_insts.contains(caller)) {
      continue;
    }
    HloComputation* parent = caller->parent();
    std::vector<HloInstruction*> new_operands;
    std::vector<HloInstruction*> dead_operands;
    new_operands.reserve(caller->operand_count() - dead_param_indices.size());
    for (int64_t i = 0; i < caller->operand_count(); ++i) {
      if (dead_param_indices.contains(i)) {
        dead_operands.push_back(caller->mutable_operand(i));
      } else {
        new_operands.push_back(caller->mutable_operand(i));
      }
    }
    // Defer unused-operand cleanup to the loop below so `removed_insts` tracks
    // every deleted instruction across callers (avoiding UAF on shared dead
    // operands).
    HloInstruction* new_call = parent->AddInstruction(
        caller->CloneWithNewOperands(caller->shape(), new_operands));
    ABSL_RETURN_IF_ERROR(
        parent
            ->ReplaceInstruction(caller, new_call,
                                 /*preserve_sharding=*/false,
                                 /*relay_control_dependency=*/false,
                                 /*remove_unused_operands=*/false)
            .status());
    removed_insts.insert(caller);

    for (HloInstruction* operand : dead_operands) {
      if (removed_insts.contains(operand) || !operand->IsDead() ||
          operand->HasSideEffect() || !parent->IsSafelyRemovable(operand)) {
        continue;
      }
      ABSL_RETURN_IF_ERROR(parent->RemoveInstructionAndUnusedOperands(
          operand,
          [&](HloInstruction* removed) { removed_insts.insert(removed); }));
    }
  }
  return absl::OkStatus();
}

// Runs DCE inside `callee`, removes any resulting dead parameters from both
// `callee` and all of its callers, and cleans up caller operands that become
// dead as a result.
// Example:
//   Before:
//     callee(p0, p1) { dead = negate(p1); return add(p0, p0) }
//     y = negate(x)
//     c = call(x, y), to_apply=callee
//   After:
//     callee(p0) { return add(p0, p0) }
//     c = call(x), to_apply=callee  // y is also removed if now dead
absl::StatusOr<bool> RemoveDeadInstructionsAndParameters(
    HloComputation* callee) {
  ABSL_ASSIGN_OR_RETURN(
      bool changed,
      HloDCE::RunOnComputation(
          callee, /*remove_cross_partition_collective_ops=*/false));

  const absl::InlinedVector<HloInstruction*, 1> raw_callers =
      callee->caller_instructions();
  if (raw_callers.empty()) {
    return changed;
  }
  std::vector<HloInstruction*> callers(raw_callers.begin(), raw_callers.end());
  auto get_callers = [&](const HloComputation*) { return callers; };

  // Collect dead parameters in reverse index order so RemoveParameter does not
  // shift remaining indices.
  std::vector<int64_t> dead_param_indices;
  for (int64_t i = callee->num_parameters() - 1; i >= 0; --i) {
    HloInstruction* param = callee->parameter_instruction(i);
    if (param->IsDead() &&
        callee->IsSafelyRemovable(param, /*ignore_control_dependency=*/false,
                                  /*computation_callers=*/get_callers)) {
      dead_param_indices.push_back(i);
    }
  }
  if (dead_param_indices.empty()) {
    return changed;
  }

  for (int64_t param_idx : dead_param_indices) {
    ABSL_RETURN_IF_ERROR(callee->RemoveParameter(param_idx));
  }

  absl::flat_hash_set<int64_t> dead_param_set(dead_param_indices.begin(),
                                              dead_param_indices.end());
  ABSL_RETURN_IF_ERROR(RemoveDeadOperandsFromCallers(callers, dead_param_set));
  return true;
}

// Redirects GTE users of duplicate elements in `callee`'s root tuple to the
// first (canonical) index producing the same value, leaving the redundant
// tuple elements dead for subsequent compaction.
// Example:
//   Before:
//     callee(p0) { a = add(p0, p0); return tuple(a, a) }
//     c = call(x), to_apply=callee
//     g0 = get-tuple-element(c), index=0
//     g1 = get-tuple-element(c), index=1
//   After:
//     callee(p0) { a = add(p0, p0); return tuple(a, a) }
//     c = call(x), to_apply=callee
//     g0 = get-tuple-element(c), index=0  // uses of g1 replaced with g0
absl::StatusOr<bool> DeduplicateCallTupleOutputs(HloComputation* callee) {
  HloInstruction* root = callee->root_instruction();
  if (root->opcode() != HloOpcode::kTuple || root->HasControlDependencies()) {
    return false;
  }
  absl::flat_hash_map<const HloInstruction*, int64_t> seen_outputs;
  absl::flat_hash_map<int64_t, int64_t> dup_to_canonical;
  for (int64_t i = 0; i < root->operand_count(); ++i) {
    auto [it, inserted] = seen_outputs.try_emplace(root->operand(i), i);
    if (!inserted) {
      dup_to_canonical.try_emplace(i, it->second);
    }
  }
  if (dup_to_canonical.empty()) {
    return false;
  }

  bool changed = false;
  for (HloInstruction* call : callee->caller_instructions()) {
    HloComputation* parent = call->parent();
    absl::flat_hash_map<int64_t, HloInstruction*> canonical_gte;
    std::vector<HloInstruction*> dup_gtes;
    for (HloInstruction* user : call->users()) {
      if (user->opcode() != HloOpcode::kGetTupleElement ||
          user->HasControlDependencies()) {
        continue;
      }
      int64_t idx = user->tuple_index();
      if (dup_to_canonical.contains(idx)) {
        dup_gtes.push_back(user);
      } else {
        canonical_gte.try_emplace(idx, user);
      }
    }
    // Retarget the first duplicate GTE to the canonical index if no canonical
    // GTE exists yet; otherwise merge into the existing one when shardings
    // match.
    for (HloInstruction* dup_gte : dup_gtes) {
      int64_t match_idx = dup_to_canonical.at(dup_gte->tuple_index());
      auto it = canonical_gte.find(match_idx);
      if (it == canonical_gte.end()) {
        dup_gte->set_tuple_index(match_idx);
        canonical_gte.try_emplace(match_idx, dup_gte);
        changed = true;
      } else if (HaveCompatibleShardings(dup_gte, it->second)) {
        ABSL_RETURN_IF_ERROR(parent->ReplaceInstruction(dup_gte, it->second));
        changed = true;
      }
    }
  }
  return changed;
}

// Returns the sorted root-tuple indices that must be retained for `call` (any
// index consumed by a GTE user or holding a side-effecting root operand).
// Returns empty if `call` cannot or need not be compacted (root call, non-GTE
// user, or all tuple elements already live).
std::vector<int64_t> ComputeCompactedTupleIndicesForCall(
    const HloInstruction* call, int64_t tuple_size,
    const absl::flat_hash_set<int64_t>& side_effect_indices) {
  if (call->IsRoot()) {
    return {};
  }
  absl::flat_hash_set<int64_t> used_indices = side_effect_indices;
  for (const HloInstruction* user : call->users()) {
    if (user->opcode() != HloOpcode::kGetTupleElement) {
      return {};
    }
    used_indices.insert(user->tuple_index());
  }
  if (used_indices.empty() ||
      static_cast<int64_t>(used_indices.size()) == tuple_size) {
    return {};
  }
  std::vector<int64_t> kept_indices(used_indices.begin(), used_indices.end());
  absl::c_sort(kept_indices);
  return kept_indices;
}

// Rebuilds `callee`'s root tuple with only `kept_indices`, updates caller
// shapes, GTE indices, and OriginalValue metadata, then runs DCE to prune
// instructions and parameters that fed only dropped outputs.
absl::Status CompactCalleeRootTuple(HloComputation* callee,
                                    absl::Span<HloInstruction* const> callers,
                                    absl::Span<const int64_t> kept_indices) {
  HloInstruction* root = callee->root_instruction();
  absl::flat_hash_map<int64_t, int64_t> old_to_new_idx;
  std::vector<Shape> new_tuple_shapes;
  std::vector<HloInstruction*> new_root_operands;
  new_tuple_shapes.reserve(kept_indices.size());
  new_root_operands.reserve(kept_indices.size());
  for (int64_t new_idx = 0; new_idx < static_cast<int64_t>(kept_indices.size());
       ++new_idx) {
    int64_t old_idx = kept_indices[new_idx];
    old_to_new_idx.try_emplace(old_idx, new_idx);
    new_tuple_shapes.push_back(root->shape().tuple_shapes(old_idx));
    new_root_operands.push_back(root->mutable_operand(old_idx));
  }
  Shape new_tuple_shape = ShapeUtil::MakeTupleShape(new_tuple_shapes);

  for (HloInstruction* call : callers) {
    *call->mutable_shape() = new_tuple_shape;
    if (std::shared_ptr<OriginalValue> ov = call->original_value();
        ov != nullptr && !ov->is_synthetic_call()) {
      CopyOriginalValue(call, call, old_to_new_idx);
    }
    for (HloInstruction* user : call->users()) {
      user->set_tuple_index(old_to_new_idx.at(user->tuple_index()));
    }
  }

  HloInstruction* new_root =
      callee->AddInstruction(HloInstruction::CreateTuple(new_root_operands));
  if (std::shared_ptr<OriginalValue> ov = root->original_value();
      ov != nullptr && !ov->is_synthetic_call()) {
    CopyOriginalValue(root, new_root, old_to_new_idx);
  }
  // Slice the root's tuple sharding down to the kept elements. Letting
  // ReplaceInstructionWithDifferentShape copy it directly would leave extra
  // leaf shardings for dropped elements and fail HLO verification.
  if (root->has_sharding()) {
    if (root->sharding().IsTuple()) {
      std::vector<HloSharding> leaf_shardings;
      for (int64_t old_idx : kept_indices) {
        HloSharding sub =
            root->sharding().GetSubSharding(root->shape(), {old_idx});
        if (sub.IsTuple()) {
          leaf_shardings.insert(leaf_shardings.end(),
                                sub.tuple_elements().begin(),
                                sub.tuple_elements().end());
        } else {
          leaf_shardings.push_back(std::move(sub));
        }
      }
      new_root->set_sharding(
          HloSharding::Tuple(new_tuple_shape, leaf_shardings));
    } else {
      new_root->set_sharding(root->sharding());
    }
  }
  ABSL_RETURN_IF_ERROR(callee
                           ->ReplaceInstructionWithDifferentShape(
                               root, new_root, /*preserve_sharding=*/false)
                           .status());
  ABSL_RETURN_IF_ERROR(RemoveDeadInstructionsAndParameters(callee).status());
  return absl::OkStatus();
}

// Compacts unused elements out of `callee`'s root tuple, partitioning callers
// by their live-index set so callers consuming the same outputs stay shared.
// Example:
//   Before:
//     callee(p0, p1) { a = add(p0, p0); b = negate(p1); return tuple(a, b) }
//     c = call(x, y), to_apply=callee
//     g0 = get-tuple-element(c), index=0  // index 1 is unused
//   After:
//     callee(p0) { a = add(p0, p0); return tuple(a) }
//     c = call(x), to_apply=callee
//     g0 = get-tuple-element(c), index=0
absl::StatusOr<bool> CompactUnusedCallTupleOutputsAndCleanup(
    HloComputation* callee) {
  HloInstruction* root = callee->root_instruction();
  if (root->opcode() != HloOpcode::kTuple || root->HasControlDependencies() ||
      root->user_count() != 0) {
    return false;
  }
  const absl::InlinedVector<HloInstruction*, 1> raw_callers =
      callee->caller_instructions();
  if (raw_callers.empty()) {
    return false;
  }
  std::vector<HloInstruction*> callers(raw_callers.begin(), raw_callers.end());
  const int64_t tuple_size = root->operand_count();
  absl::flat_hash_set<int64_t> side_effect_indices;
  for (int64_t i = 0; i < tuple_size; ++i) {
    if (root->operand(i)->HasSideEffect()) {
      side_effect_indices.insert(i);
    }
  }

  auto sub_groups =
      SplitCalleeByCallerKey(CalleeCallersGroup{callee, std::move(callers)},
                             [&](HloInstruction* call) {
                               return ComputeCompactedTupleIndicesForCall(
                                   call, tuple_size, side_effect_indices);
                             });

  bool changed = false;
  for (const auto& [kept_indices, sub_group] : sub_groups) {
    if (kept_indices.empty()) {
      continue;
    }
    ABSL_RETURN_IF_ERROR(CompactCalleeRootTuple(
        sub_group.callee, sub_group.callers, kept_indices));
    changed = true;
  }
  return changed;
}

const HloPassFactory* const kCallBoundarySimplifierRegistration =
    RegisterHloPassFactory<DefaultHloPassFactory<CallBoundarySimplifier>>(
        CallBoundarySimplifier::kName);

}  // namespace

absl::StatusOr<bool> CallBoundarySimplifier::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  HloComputation* entry = module->entry_computation();
  if (entry == nullptr ||
      (!execution_threads.empty() &&
       !execution_threads.contains(entry->execution_thread()))) {
    return false;
  }

  // Phase 1: Deduplicate identical call operands before reverse-topological
  // DCE/compaction so newly-redundant parameters are cleaned up in Phase 2.
  // Example:
  //   Before:
  //     callee(p0, p1) { return add(p0, p1) }
  //     c = call(x, x), to_apply=callee
  //   After Phase 1:
  //     callee(p0, p1) { return add(p0, p0) }  // p1 is now dead
  //     c = call(x, x), to_apply=callee
  ABSL_ASSIGN_OR_RETURN(absl::flat_hash_set<HloComputation*> comps_needing_cse,
                        DeduplicateCallOperands(entry, call_filter_));
  bool changed = !comps_needing_cse.empty();

  // Phase 2: Visit callees in reverse topological order (consumers before
  // producers) so dead-parameter removal on a consumer frees GTE users on its
  // producer, allowing output compaction and DCE to cascade in one sweep.
  // Continuing the example above:
  //   After Phase 2 (CSE + DCE + dead-param removal + tuple compaction):
  //     callee(p0) { return add(p0, p0) }
  //     c = call(x), to_apply=callee
  HloCSE cse(/*is_layout_sensitive=*/true);
  std::vector<CalleeCallersGroup> groups =
      CollectCallGroupsInPostOrder(entry, call_filter_);
  for (auto it = groups.rbegin(); it != groups.rend(); ++it) {
    HloComputation* callee = it->callee;
    if (callee->caller_instructions().empty()) {
      continue;
    }
    if (comps_needing_cse.contains(callee)) {
      ABSL_ASSIGN_OR_RETURN(bool cse_changed, cse.RunOnComputation(callee));
      changed |= cse_changed;
    }
    ABSL_ASSIGN_OR_RETURN(bool dce_changed,
                          RemoveDeadInstructionsAndParameters(callee));
    changed |= dce_changed;
    ABSL_ASSIGN_OR_RETURN(bool dedup_out_changed,
                          DeduplicateCallTupleOutputs(callee));
    changed |= dedup_out_changed;
    ABSL_ASSIGN_OR_RETURN(bool compact_changed,
                          CompactUnusedCallTupleOutputsAndCleanup(callee));
    changed |= compact_changed;
  }

  if (changed) {
    // Prune any callees orphaned by splitting and refresh the module schedule.
    ABSL_RETURN_IF_ERROR(module->RemoveUnusedComputations());
    if (module->has_schedule()) {
      ABSL_RETURN_IF_ERROR(module->schedule().Update(execution_threads));
    }
  }
  return changed;
}

}  // namespace xla
