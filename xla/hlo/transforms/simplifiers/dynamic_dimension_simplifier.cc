/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/hlo/transforms/simplifiers/dynamic_dimension_simplifier.h"

#include <cstdint>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/layout.h"
#include "xla/shape.h"
#include "xla/status_macros.h"

namespace xla {
namespace {

bool HasCompatibleForwardingLayout(const Shape& from, const Shape& to) {
  if (!from.IsArray() || !to.IsArray()) {
    return false;
  }
  const int64_t from_memory_space = from.has_layout()
                                        ? from.layout().memory_space()
                                        : Layout::kDefaultMemorySpace;
  const int64_t to_memory_space = to.has_layout() ? to.layout().memory_space()
                                                  : Layout::kDefaultMemorySpace;
  const int64_t from_element_bits =
      from.has_layout() ? from.layout().element_size_in_bits() : 0;
  const int64_t to_element_bits =
      to.has_layout() ? to.layout().element_size_in_bits() : 0;
  return from_memory_space == to_memory_space &&
         from_element_bits == to_element_bits;
}

HloInstructionSequence* MaybeScheduledSequence(HloComputation* comp) {
  HloModule* module = comp->parent();
  if (module != nullptr && module->has_schedule() &&
      module->schedule().is_computation_scheduled(comp)) {
    return &module->schedule().GetOrCreateSequence(comp);
  }
  return nullptr;
}

absl::StatusOr<bool> ForwardAndRemove(HloInstruction* inst,
                                      HloInstruction* replacement) {
  if (inst == replacement || inst->IsDead() || inst->HasControlDependencies() ||
      !HasCompatibleForwardingLayout(inst->shape(), replacement->shape())) {
    return false;
  }
  HloComputation* parent = inst->parent();
  ABSL_RETURN_IF_ERROR(inst->ReplaceAllUsesWith(replacement));
  if (HloInstructionSequence* seq = MaybeScheduledSequence(parent);
      seq != nullptr) {
    seq->remove_instruction(inst);
  }
  ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(inst));
  return true;
}

bool CanInlineConcatOperand(const HloInstruction* concat,
                            const HloInstruction* operand) {
  if (operand == concat || operand->opcode() != HloOpcode::kConcatenate ||
      operand->concatenate_dimension() != concat->concatenate_dimension() ||
      operand->operand_count() == 0 || operand->HasControlDependencies() ||
      operand->shape().element_type() != concat->shape().element_type() ||
      !HasCompatibleForwardingLayout(concat->shape(), operand->shape())) {
    return false;
  }
  for (const HloInstruction* nested : operand->operands()) {
    if (nested->shape().element_type() != concat->shape().element_type() ||
        !HasCompatibleForwardingLayout(concat->shape(), nested->shape())) {
      return false;
    }
  }
  return true;
}

// Concat(Concat(A, B), C) => Concat(A, B, C)
absl::StatusOr<bool> ConcatForwarding(HloInstruction* concat) {
  if (concat->opcode() != HloOpcode::kConcatenate || concat->IsDead() ||
      !concat->shape().IsArray()) {
    return false;
  }
  std::vector<HloInstruction*> new_operands;
  new_operands.reserve(concat->operand_count());
  std::vector<HloInstruction*> inlined_operands;
  absl::flat_hash_set<HloInstruction*> seen_inlined;
  for (HloInstruction* operand : concat->operands()) {
    if (!CanInlineConcatOperand(concat, operand)) {
      new_operands.push_back(operand);
      continue;
    }
    if (seen_inlined.insert(operand).second) {
      inlined_operands.push_back(operand);
    }
    new_operands.insert(new_operands.end(), operand->operands().begin(),
                        operand->operands().end());
  }
  if (inlined_operands.empty()) {
    return false;
  }

  HloComputation* parent = concat->parent();
  HloInstruction* new_concat =
      parent->AddInstruction(HloInstruction::CreateConcatenate(
          concat->shape(), new_operands, concat->concatenate_dimension()));
  new_concat->set_metadata(concat->metadata());
  if (concat->has_backend_config()) {
    new_concat->CopyBackendConfigFrom(concat);
  }
  new_concat->set_statistics_viz(concat->statistics_viz());

  HloInstructionSequence* seq = MaybeScheduledSequence(parent);
  if (seq != nullptr && seq->contains(concat)) {
    seq->replace_instruction(concat, new_concat);
  }
  ABSL_ASSIGN_OR_RETURN(bool replaced, parent->ReplaceInstruction(
                                           concat, new_concat,
                                           /*preserve_sharding=*/false,
                                           /*relay_control_dependency=*/true,
                                           /*remove_unused_operands=*/false));
  TF_RET_CHECK(replaced);
  for (HloInstruction* inner : inlined_operands) {
    if (inner->parent() == parent && inner->IsDead()) {
      if (seq != nullptr) {
        seq->remove_instruction(inner);
      }
      ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(inner));
    }
  }
  return true;
}

// Slice(Concat(A1, A2, ..., An, ...), [n:n+1]) => An
absl::StatusOr<bool> SliceConcatForwarding(HloInstruction* slice) {
  if (slice->opcode() != HloOpcode::kSlice || slice->IsDead() ||
      slice->HasControlDependencies()) {
    return false;
  }
  HloInstruction* concat = slice->mutable_operand(0);
  if (concat->opcode() != HloOpcode::kConcatenate ||
      !concat->control_predecessors().empty()) {
    return false;
  }
  const Shape& slice_shape = slice->shape();
  if (!slice_shape.IsArray() || slice_shape.dimensions().size() != 1 ||
      !concat->shape().IsArray() || concat->shape().dimensions().size() != 1 ||
      concat->shape().element_type() != slice_shape.element_type() ||
      concat->concatenate_dimension() != 0 ||
      slice->slice_starts().size() != 1 || slice->slice_limits().size() != 1 ||
      slice->slice_strides().size() != 1 || slice->slice_strides(0) != 1 ||
      slice_shape.is_dynamic_dimension(0)) {
    return false;
  }

  const int64_t slice_size = slice_shape.dimensions(0);
  const int64_t slice_start = slice->slice_starts(0);
  const int64_t slice_limit = slice->slice_limits(0);
  if (slice_size < 0 || slice_start < 0 || slice_limit < slice_start ||
      slice_limit - slice_start != slice_size) {
    return false;
  }
  int64_t size_so_far = 0;
  for (HloInstruction* operand : concat->operands()) {
    const Shape& op_shape = operand->shape();
    if (!op_shape.IsArray() || op_shape.dimensions().size() != 1 ||
        op_shape.element_type() != slice_shape.element_type() ||
        op_shape.is_dynamic_dimension(0)) {
      return false;
    }
    const int64_t op_size = op_shape.dimensions(0);
    if (op_size < 0) {
      return false;
    }
    if (size_so_far == slice_start && op_size == slice_size) {
      return ForwardAndRemove(slice, operand);
    }
    if (op_size > slice_start - size_so_far) {
      return false;
    }
    size_so_far += op_size;
  }
  return false;
}

// Reshape(Broadcast(A, []->[1]), [1]->[]) ==> A
absl::StatusOr<bool> ReshapeBroadcastForwarding(HloInstruction* reshape) {
  if (reshape->opcode() != HloOpcode::kReshape) {
    return false;
  }
  HloInstruction* broadcast = reshape->mutable_operand(0);
  if (broadcast->opcode() != HloOpcode::kBroadcast ||
      !broadcast->control_predecessors().empty()) {
    return false;
  }
  if (!reshape->shape().IsArray() || !reshape->shape().dimensions().empty() ||
      !broadcast->shape().IsArray() ||
      broadcast->shape().dimensions().size() != 1 ||
      broadcast->shape().dimensions(0) != 1 ||
      broadcast->shape().is_dynamic()) {
    return false;
  }
  HloInstruction* operand = broadcast->mutable_operand(0);
  if (!operand->shape().IsArray() || !operand->shape().dimensions().empty() ||
      operand->shape().element_type() != reshape->shape().element_type()) {
    return false;
  }
  return ForwardAndRemove(reshape, operand);
}

// Reshape(Reshape(A, []->[1]), [1]->[]) ==> A
absl::StatusOr<bool> ReshapeReshapeForwarding(HloInstruction* reshape) {
  if (reshape->opcode() != HloOpcode::kReshape) {
    return false;
  }
  HloInstruction* reshape_2 = reshape->mutable_operand(0);
  if (reshape_2->opcode() != HloOpcode::kReshape ||
      !reshape_2->control_predecessors().empty()) {
    return false;
  }
  const Shape& out_shape = reshape->shape();
  const Shape& mid_shape = reshape_2->shape();
  if (!Shape::Equal().IgnoreLayout()(out_shape,
                                     reshape_2->operand(0)->shape()) ||
      out_shape.is_static() != mid_shape.is_static() ||
      (out_shape.dimensions() == mid_shape.dimensions() &&
       out_shape.dynamic_dimensions() != mid_shape.dynamic_dimensions())) {
    return false;
  }
  return ForwardAndRemove(reshape, reshape_2->mutable_operand(0));
}

// Convert(A, T->T) ==> A
absl::StatusOr<bool> IdentityConvertRemoving(HloInstruction* convert) {
  if (convert->opcode() != HloOpcode::kConvert) {
    return false;
  }
  HloInstruction* operand = convert->mutable_operand(0);
  if (!Shape::Equal().IgnoreLayout()(convert->shape(), operand->shape())) {
    return false;
  }
  return ForwardAndRemove(convert, operand);
}

// Reshape(A, S->S) ==> A
absl::StatusOr<bool> IdentityReshapeRemoving(HloInstruction* reshape) {
  if (reshape->opcode() != HloOpcode::kReshape) {
    return false;
  }
  HloInstruction* operand = reshape->mutable_operand(0);
  if (!Shape::Equal().IgnoreLayout()(reshape->shape(), operand->shape())) {
    return false;
  }
  return ForwardAndRemove(reshape, operand);
}

bool HasSimplifiableOpcode(const HloComputation* comp) {
  int64_t concat_count = 0;
  bool has_slice = false;
  for (HloInstructionInfo info : comp->instructions_with_info()) {
    switch (info.opcode()) {
      case HloOpcode::kReshape:
      case HloOpcode::kConvert:
        return true;
      case HloOpcode::kConcatenate:
        if (++concat_count >= 2 || has_slice) {
          return true;
        }
        break;
      case HloOpcode::kSlice:
        has_slice = true;
        if (concat_count >= 1) {
          return true;
        }
        break;
      default:
        break;
    }
  }
  return false;
}

}  // namespace

absl::StatusOr<bool> DynamicDimensionSimplifier::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_VLOG_LINES(2, "DynamicDimensionSimplifier::RunImpl(), before:\n" +
                        module->ToString());
  bool changed = false;

  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    if (!HasSimplifiableOpcode(comp)) {
      continue;
    }
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      bool local_changed = false;
      switch (inst->opcode()) {
        case HloOpcode::kConcatenate: {
          ABSL_ASSIGN_OR_RETURN(local_changed, ConcatForwarding(inst));
          break;
        }
        case HloOpcode::kSlice: {
          ABSL_ASSIGN_OR_RETURN(local_changed, SliceConcatForwarding(inst));
          break;
        }
        case HloOpcode::kConvert: {
          ABSL_ASSIGN_OR_RETURN(local_changed, IdentityConvertRemoving(inst));
          break;
        }
        case HloOpcode::kReshape: {
          ABSL_ASSIGN_OR_RETURN(local_changed, IdentityReshapeRemoving(inst));
          if (!local_changed) {
            ABSL_ASSIGN_OR_RETURN(local_changed,
                                  ReshapeBroadcastForwarding(inst));
          }
          if (!local_changed) {
            ABSL_ASSIGN_OR_RETURN(local_changed,
                                  ReshapeReshapeForwarding(inst));
          }
          break;
        }
        default:
          break;
      }
      changed |= local_changed;
    }
  }
  XLA_VLOG_LINES(2, "DynamicDimensionSimplifier::RunImpl(), after:\n" +
                        module->ToString());
  return changed;
}
}  // namespace xla
