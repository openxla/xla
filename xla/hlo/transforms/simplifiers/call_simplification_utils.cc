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

#include <cstddef>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/util.h"

namespace xla {
namespace {

bool IsEligibleCall(const HloInstruction* inst, const HloComputation* parent,
                    const HloPredicate& call_filter) {
  if (inst->opcode() != HloOpcode::kCall || inst->parent() != parent ||
      inst->has_sharding() || inst->HasControlDependencies() ||
      inst->is_composite()) {
    return false;
  }
  // Skip calls with output-to-operand aliasing because callers of this helper
  // change call operand and output indices without updating the aliasing map.
  if (!Cast<HloCallInstruction>(inst)->output_to_operand_aliasing().empty()) {
    return false;
  }
  return !call_filter || call_filter(inst);
}

bool AreAllCallersEligible(const HloComputation* callee,
                           const HloComputation* parent,
                           const HloPredicate& call_filter) {
  if (callee->IsEntryComputation()) {
    return false;
  }
  return absl::c_all_of(callee->caller_instructions(),
                        [&](const HloInstruction* caller) {
                          return IsEligibleCall(caller, parent, call_filter);
                        });
}

}  // namespace

std::vector<CalleeCallersGroup> CollectCallGroupsInPostOrder(
    HloComputation* absl_nullable parent, const HloPredicate& call_filter) {
  std::vector<CalleeCallersGroup> groups;
  if (parent == nullptr) {
    return groups;
  }
  absl::flat_hash_map<HloComputation*, size_t> callee_to_idx;
  absl::flat_hash_set<HloComputation*> rejected_callees;
  for (HloInstruction* inst : parent->MakeInstructionPostOrder()) {
    if (!IsEligibleCall(inst, parent, call_filter)) {
      continue;
    }
    HloComputation* callee = inst->to_apply();
    if (rejected_callees.contains(callee)) {
      continue;
    }
    if (auto it = callee_to_idx.find(callee); it != callee_to_idx.end()) {
      groups[it->second].callers.push_back(inst);
      continue;
    }
    if (!AreAllCallersEligible(callee, parent, call_filter)) {
      rejected_callees.insert(callee);
      continue;
    }
    callee_to_idx.try_emplace(callee, groups.size());
    groups.push_back(CalleeCallersGroup{callee, {inst}});
  }
  return groups;
}

}  // namespace xla
