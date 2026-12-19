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

#include "xla/hlo/transforms/expanders/op_expander_pass.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"

namespace xla {
namespace {

struct CompMatches {
  HloComputation* computation = nullptr;
  HloInstruction* single_match = nullptr;
  absl::flat_hash_set<const HloInstruction*> multi_matches;
};

using CompIdRange = std::pair<int64_t, int64_t>;

void RecordRejectedCompRange(std::vector<CompIdRange>& ranges, int64_t begin,
                             int64_t end) {
  if (end <= begin) {
    return;
  }
  if (!ranges.empty() && ranges.back().second >= begin) {
    ranges.back().second = std::max(ranges.back().second, end);
  } else {
    ranges.emplace_back(begin, end);
  }
}

bool InRejectedCompRanges(const std::vector<CompIdRange>& ranges, int64_t id) {
  auto it = std::upper_bound(
      ranges.begin(), ranges.end(), id,
      [](int64_t val, const CompIdRange& range) { return val < range.first; });
  return it != ranges.begin() && id < std::prev(it)->second;
}

// Removes dead instructions appended at or after `old_next_id` after a rejected
// or self-returning expansion, and reports whether any new op survived.
absl::StatusOr<bool> RollbackRejectedInstructions(HloComputation* parent,
                                                  int32_t old_next_id) {
  const int32_t new_next_id = parent->next_unique_instruction_internal_id();
  if (old_next_id < 0 || new_next_id <= old_next_id) {
    return false;
  }
  bool any_surviving = false;
  bool progress = true;
  while (progress) {
    progress = false;
    any_surviving = false;
    for (int32_t id = new_next_id - 1; id >= old_next_id; --id) {
      HloInstruction* added = parent->GetInstructionWithLocalId(id);
      if (added == nullptr) {
        continue;
      }
      if (added->IsDead() && added->control_successors().empty() &&
          parent->IsSafelyRemovable(added,
                                    /*ignore_control_dependency=*/true)) {
        if (!added->control_predecessors().empty()) {
          ABSL_RETURN_IF_ERROR(added->DropAllControlDeps());
        }
        ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(added));
        progress = true;
      } else {
        any_surviving = true;
      }
    }
    if (!any_surviving) {
      break;
    }
  }
  return any_surviving;
}

}  // namespace

absl::StatusOr<bool> OpExpanderPass::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  std::vector<CompMatches> matched_comps;
  for (HloComputation* computation : module->computations()) {
    if ((!execution_threads.empty() &&
         !execution_threads.contains(computation->execution_thread())) ||
        computation->IsFusionComputation()) {
      continue;
    }
    HloInstruction* first = nullptr;
    absl::flat_hash_set<const HloInstruction*> multi;
    for (HloInstruction* inst : computation->instructions()) {
      if (!InstructionMatchesPattern(inst) ||
          (extra_filter_ && !extra_filter_(inst))) {
        continue;
      }
      if (first == nullptr && multi.empty()) {
        first = inst;
      } else {
        if (first != nullptr) {
          multi.insert(first);
          first = nullptr;
        }
        multi.insert(inst);
      }
    }
    if (first != nullptr || !multi.empty()) {
      matched_comps.push_back(
          CompMatches{computation, first, std::move(multi)});
    }
  }
  if (matched_comps.empty()) {
    return false;
  }

  std::vector<HloInstruction*> matching_instructions;
  auto append_matches = [&](const CompMatches& entry) {
    if (entry.single_match != nullptr) {
      matching_instructions.push_back(entry.single_match);
      return;
    }
    for (HloInstruction* inst : entry.computation->MakeInstructionPostOrder()) {
      if (entry.multi_matches.contains(inst)) {
        matching_instructions.push_back(inst);
      }
    }
  };

  if (matched_comps.size() == 1) {
    append_matches(matched_comps[0]);
  } else {
    using CompIndex = std::pair<const HloComputation*, size_t>;
    std::vector<CompIndex> index;
    index.reserve(matched_comps.size());
    for (size_t i = 0; i < matched_comps.size(); ++i) {
      index.emplace_back(matched_comps[i].computation, i);
    }
    const std::less<const HloComputation*> ptr_less{};
    absl::c_sort(index, [&](const CompIndex& a, const CompIndex& b) {
      return ptr_less(a.first, b.first);
    });
    for (HloComputation* computation :
         module->MakeNonfusionComputations(execution_threads)) {
      auto it = std::lower_bound(
          index.begin(), index.end(), computation,
          [&](const CompIndex& entry, const HloComputation* target) {
            return ptr_less(entry.first, target);
          });
      if (it != index.end() && it->first == computation) {
        append_matches(matched_comps[it->second]);
      }
    }
  }

  bool changed = false;
  std::vector<CompIdRange> rejected_comp_ids;
  auto rollback = [&](HloComputation* parent, int32_t old_next_id,
                      int64_t old_comp_id) -> absl::StatusOr<bool> {
    ABSL_ASSIGN_OR_RETURN(bool any_surviving,
                          RollbackRejectedInstructions(parent, old_next_id));
    RecordRejectedCompRange(rejected_comp_ids, old_comp_id,
                            module->next_unique_computation_id());
    changed |= any_surviving;
    return any_surviving;
  };

  for (HloInstruction* inst : matching_instructions) {
    HloComputation* parent = inst->parent();
    if (parent == nullptr || parent->IsMarkedAsDead(inst)) {
      continue;
    }
    const int32_t old_next_id = parent->next_unique_instruction_internal_id();
    const int64_t old_comp_id = module->next_unique_computation_id();
    ABSL_ASSIGN_OR_RETURN(HloInstruction * expanded_root,
                          ExpandInstruction(inst));
    if (expanded_root == nullptr) {
      changed = true;
      continue;
    }
    if (expanded_root == inst) {
      ABSL_RETURN_IF_ERROR(rollback(parent, old_next_id, old_comp_id).status());
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(
        bool inst_changed,
        parent->ReplaceInstruction(inst, expanded_root, preserve_sharding_,
                                   relay_control_dependency_));
    if (inst_changed) {
      changed = true;
    } else {
      ABSL_RETURN_IF_ERROR(rollback(parent, old_next_id, old_comp_id).status());
    }
  }

  if (!rejected_comp_ids.empty()) {
    std::vector<HloComputation*> dead;
    while (true) {
      dead.clear();
      for (HloComputation* comp : module->computations()) {
        if (comp != module->entry_computation() &&
            comp->caller_instructions().empty() &&
            InRejectedCompRanges(rejected_comp_ids, comp->unique_id())) {
          dead.push_back(comp);
        }
      }
      if (dead.empty()) {
        if (!changed) {
          for (const HloComputation* comp : module->computations()) {
            if (InRejectedCompRanges(rejected_comp_ids, comp->unique_id())) {
              changed = true;
              break;
            }
          }
        }
        break;
      }
      for (HloComputation* comp : dead) {
        ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(comp));
      }
    }
  }

  return changed;
}

}  // namespace xla
