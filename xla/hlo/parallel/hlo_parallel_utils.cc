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

#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"

namespace xla::parallel {

bool HasXlaLateInlineableAttr(const HloInstruction* inst) {
  return inst->get_frontend_attribute(kInlineableAttr) == kXlaLateInlinePolicy;
}

bool IsXlaLateCall(const HloInstruction* inst) {
  return inst->opcode() == HloOpcode::kCall &&
         inst->called_computations().size() == 1 &&
         HasXlaLateInlineableAttr(inst);
}

bool HasXlaLateCall(const HloModule& module, bool skip_async_computations) {
  for (const HloComputation* comp : module.computations()) {
    if (skip_async_computations && comp->IsAsyncComputation()) {
      continue;
    }
    for (const HloInstruction* inst : comp->instructions()) {
      if (IsXlaLateCall(inst)) {
        return true;
      }
    }
  }
  return false;
}

bool IsXlaLateCallee(const HloComputation& computation, bool main_thread_only) {
  if (main_thread_only && !computation.IsMainThread()) {
    return false;
  }
  auto callers = computation.caller_instructions();
  if (callers.empty()) {
    return false;
  }
  return absl::c_all_of(
      callers, [main_thread_only](const HloInstruction* caller) {
        if (main_thread_only && (caller->parent() == nullptr ||
                                 !caller->parent()->IsMainThread())) {
          return false;
        }
        return IsXlaLateCall(caller);
      });
}

bool IsSimplifiableCallee(const HloComputation* callee,
                          const HloComputation* entry,
                          HloPredicate call_filter) {
  auto callers = callee->caller_instructions();
  if (callers.empty()) {
    return false;
  }
  return absl::c_all_of(callers, [&](const HloInstruction* caller) {
    return caller->parent() == entry && caller->opcode() == HloOpcode::kCall &&
           caller->called_computations().size() == 1 && call_filter(caller) &&
           !caller->has_sharding() && !caller->HasControlDependencies();
  });
}

std::vector<CalleeCallersGroup> GetSimplifiableCalleesInPostOrder(
    HloComputation* entry, HloPredicate call_filter) {
  std::vector<CalleeCallersGroup> groups;
  absl::flat_hash_map<HloComputation*, size_t> callee_to_group_idx;
  for (HloInstruction* inst : entry->MakeInstructionPostOrder()) {
    if (inst->opcode() != HloOpcode::kCall ||
        inst->called_computations().size() != 1 || !call_filter(inst)) {
      continue;
    }
    HloComputation* callee = inst->to_apply();
    if (auto it = callee_to_group_idx.find(callee);
        it != callee_to_group_idx.end()) {
      groups[it->second].callers.push_back(inst);
      continue;
    }
    if (!IsSimplifiableCallee(callee, entry, call_filter)) {
      continue;
    }
    callee_to_group_idx.emplace(callee, groups.size());
    groups.push_back(CalleeCallersGroup{callee, {inst}});
  }
  return groups;
}

absl::flat_hash_map<int64_t, std::vector<HloInstruction*>>
GroupGetTupleElementsByIndex(HloInstruction* call) {
  absl::flat_hash_map<int64_t, std::vector<HloInstruction*>> gtes_by_index;
  for (HloInstruction* user : call->users()) {
    if (user->opcode() == HloOpcode::kGetTupleElement) {
      gtes_by_index[user->tuple_index()].push_back(user);
    }
  }
  return gtes_by_index;
}

Shape WithUpdatedLayoutIfSameDims(const LayoutUpdateFn& update_layout,
                                  Shape shape, const Shape& target_shape) {
  if (shape.IsArray() && target_shape.IsArray() &&
      ShapeUtil::SameDimensions(shape, target_shape) &&
      shape.layout().memory_space() == target_shape.layout().memory_space()) {
    if (shape.element_type() == target_shape.element_type()) {
      *shape.mutable_layout() = target_shape.layout();
    } else if (shape.layout().minor_to_major() !=
               target_shape.layout().minor_to_major()) {
      int64_t mem_space = shape.layout().memory_space();
      shape = ShapeUtil::MakeShapeWithDenseLayout(
          shape.element_type(), shape.dimensions(),
          target_shape.layout().minor_to_major());
      shape.mutable_layout()->set_memory_space(mem_space);
      if (update_layout != nullptr) {
        update_layout(&shape);
      }
    }
  }
  return shape;
}

HloInstruction* MatchShapeLayoutIfSameDims(const LayoutUpdateFn& update_layout,
                                           HloInstruction* value,
                                           const Shape& target_shape,
                                           HloComputation* computation) {
  Shape new_shape =
      WithUpdatedLayoutIfSameDims(update_layout, value->shape(), target_shape);
  if (!LayoutUtil::Equal(value->shape().layout(), new_shape.layout())) {
    return computation->AddInstruction(
        HloInstruction::CreateUnary(new_shape, HloOpcode::kCopy, value));
  }
  return value;
}

}  // namespace xla::parallel
