/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/hlo/transforms/layout_assignment.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/platform/platform.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/map_util.h"
#include "xla/permutation_util.h"
#include "xla/service/computation_layout.h"
#include "xla/service/hlo_value.h"
#include "xla/service/while_util.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {

namespace {
constexpr int64_t kMaxLayoutProp = 2;
bool IsLayoutConstrainedCollective(const HloInstruction* instruction) {
  const HloCollectiveInstruction* collective =
      DynCast<HloCollectiveInstruction>(instruction);
  return collective != nullptr && collective->constrain_layout();
}
// Computations for which this is true are required by the HLO verifier to
// contain only parameter instructions and a single root, and currently do.
bool IsProtectedAsyncComputation(const HloComputation* computation) {
  return computation->IsRestrictedAsyncComputation() &&
         computation->CanExpandIntoSingleInstruction();
}

bool IsVariadicPairedCollective(const HloInstruction* instruction) {
  switch (instruction->opcode()) {
    case HloOpcode::kAllReduce:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kAllGather:
    case HloOpcode::kReduceScatter:
      return true;
    default:
      return false;
  }
}

bool IsLayoutConstrainedCustomCall(const HloInstruction* instruction) {
  const HloCustomCallInstruction* custom_call =
      DynCast<HloCustomCallInstruction>(instruction);
  return custom_call != nullptr && custom_call->layout_constrained();
}

bool IsHardLayoutConstrainedInstruction(const HloInstruction* instruction) {
  return instruction->opcode() == HloOpcode::kInfeed ||
         IsLayoutConstrainedCustomCall(instruction) ||
         IsLayoutConstrainedCollective(instruction);
}

bool IsSubcomputationOrAsyncInstruction(const HloInstruction* instruction) {
  switch (instruction->opcode()) {
    case HloOpcode::kCall:
    case HloOpcode::kWhile:
    case HloOpcode::kConditional:
    case HloOpcode::kAllGatherStart:
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kAllReduceDone:
      return true;
    default:
      return instruction->IsAsynchronous();
  }
}

bool IsRankChangingBitcastConvert(const HloInstruction* instruction,
                                  int64_t operand_rank) {
  return instruction->opcode() == HloOpcode::kBitcastConvert &&
         instruction->shape().dimensions().size() != operand_rank;
}

bool HasConflictingMandatorySiblingOperand(
    const HloInstruction* instruction,
    const LayoutAssignment::LayoutConstraints& constraints,
    const Layout& layout, int64_t min_priority, int64_t skip_operand_no) {
  const int64_t rank = layout.minor_to_major().size();
  if (rank <= 1 || IsVariadicPairedCollective(instruction)) {
    return false;
  }
  for (int64_t i = 0; i < instruction->operand_count(); ++i) {
    if (i == skip_operand_no) {
      continue;
    }
    const OperandLayoutConstraint* op_c =
        constraints.GetOperandLayoutConstraint(instruction, i);
    if (op_c != nullptr && op_c->mandatory() &&
        op_c->priority() >= min_priority &&
        op_c->shape_layout().shape().IsArray() &&
        op_c->shape_layout().shape().dimensions().size() == rank &&
        !Layout::Equal().MinorToMajorOnly()(op_c->shape_layout().layout(),
                                            layout)) {
      return true;
    }
  }
  return false;
}

const HloInstruction* EnforcingInstruction(const HloValue& buffer,
                                           bool mandatory,
                                           const HloInstruction* user) {
  return user != nullptr ? user : (mandatory ? buffer.instruction() : nullptr);
}

void ResetLayoutPreservingMemorySpace(ShapeLayout* dst, const ShapeIndex& index,
                                      const Shape& mem_space_src,
                                      Layout layout) {
  if (mem_space_src.has_layout()) {
    layout.set_memory_space(mem_space_src.layout().memory_space());
  }
  dst->ResetLayout(layout, index);
}
}  // namespace

std::ostream& operator<<(std::ostream& out,
                         const LayoutConstraint& constraint) {
  out << constraint.ToString();
  return out;
}

BufferLayoutConstraint::BufferLayoutConstraint(
    const Layout& layout, const HloValue& buffer, bool mandatory, bool dfs,
    int64_t priority, const HloInstruction* enforcing_instruction)
    : LayoutConstraint(mandatory, dfs, priority),
      buffer_(&buffer),
      enforcing_instruction_(enforcing_instruction) {
  CHECK_OK(LayoutUtil::ValidateLayoutForShape(layout, buffer.shape()));
  layout_.push_back(layout);
}

std::string BufferLayoutConstraint::ToString() const {
  return absl::StrFormat(
      "BufferLayoutConstraint (priority=%d, mandatory=%d, dfs=%d) %s: %s",
      priority(), mandatory(), dfs(), buffer_->ToString(),
      LayoutUtil::HumanString(layout_[0]));
}

bool BufferLayoutConstraint::UpdateLayout(int64_t priority,
                                          const Layout& new_layout,
                                          bool mandatory, bool dfs,
                                          LayoutAssignment* assignment,
                                          const HloInstruction* user) {
  if (Layout::Equal().MinorToMajorOnly()(layout(), new_layout)) {
    bool change = false;
    if (!mandatory_ && mandatory) {
      mandatory_ = mandatory;
      priority_ = priority;
      enforcing_instruction_ = EnforcingInstruction(*buffer_, mandatory, user);
      negotiated_ = false;
      change = true;
    }
    // if dfs_ is true, it means an earlier propagation had required the layout
    // to be propagated dfs. Even if the new request requires a lower priority,
    // it may be desirable to still propagate the constraint at the higher
    // priority from the earlier request.
    // On the other hand, if the earlier request is not urgent, but the new
    // request is, we want to boost up the propagation priority.
    if (!dfs_ && dfs) {
      dfs_ = dfs;
      change = true;
    }
    if ((!mandatory_ || mandatory) && priority_ < priority) {
      priority_ = priority;
      enforcing_instruction_ = EnforcingInstruction(*buffer_, mandatory, user);
      change = true;
    }
    return change;
  }
  VLOG(3) << "Updating existing Buffer layout:" << ToString()
          << " with new layout" << LayoutUtil::HumanString(new_layout);

  bool negotiated = false;
  if (!mandatory) {
    // Do not update if this constraint has been updated too many times, to
    // make sure the propagation can terminate.
    if (layout_.size() > kMaxLayoutProp) {
      return false;
    }
    if (!buffer_->instruction()->shape().IsArray()) {
      return false;
    }
    if (mandatory_ || priority <= priority_) {
      const HloInstruction* orig_user =
          layout_.size() > 1 ? enforcing_instruction_ : nullptr;
      if (!assignment->NegotiateLayout(buffer_->instruction(), new_layout,
                                       layout(), user, orig_user)) {
        return false;
      }
      negotiated = true;
    }
  } else if (mandatory_ && priority_ > priority) {
    return false;
  }
  const bool upgrading_to_mandatory = !mandatory_ && mandatory;
  mandatory_ = mandatory;
  dfs_ = dfs;
  priority_ = upgrading_to_mandatory ? priority : std::max(priority_, priority);
  enforcing_instruction_ = EnforcingInstruction(*buffer_, mandatory, user);
  negotiated_ = negotiated;
  layout_.push_back(layout());
  layout_[0] = new_layout;
  return true;
}

OperandLayoutConstraint::OperandLayoutConstraint(
    const ShapeLayout& shape_layout, const HloInstruction* instruction,
    int64_t operand_no, bool mandatory, bool dfs, int64_t priority)
    : LayoutConstraint(mandatory, dfs, priority),
      shape_layout_(shape_layout),
      instruction_(instruction),
      operand_no_(operand_no) {
  CHECK(shape_layout.MinorToMajorInLayoutIsSet());
  CHECK(ShapeUtil::CompatibleKind(shape_layout.shape(),
                                  instruction->operand(operand_no)->shape(),
                                  /*ignore_buffer=*/true))
      << shape_layout.shape() << " is not compatible with "
      << instruction->operand(operand_no)->shape() << " (for operand "
      << operand_no << " of instruction " << instruction->ToString() << ")";
}

bool OperandLayoutConstraint::UpdateLayout(int64_t new_priority,
                                           const Shape& new_shape,
                                           bool mandatory, bool dfs) {
  if (shape_layout_.MatchesLayoutInShape(new_shape,
                                         /*minor_to_major_only=*/true)) {
    bool change = false;
    if (!mandatory_) {
      if (mandatory) {
        mandatory_ = true;
        priority_ = new_priority;
        dfs_ = dfs;
        change = true;
      } else if (!dfs_ && dfs) {
        dfs_ = true;
        change = true;
      }
    }
    if ((!mandatory_ || mandatory) && priority_ < new_priority) {
      priority_ = new_priority;
      change = true;
    }
    VLOG(3) << "SUCC b/c the new layout matches the existing one.";
    return change;
  }
  if (!mandatory) {
    return false;
  }
  if (mandatory_ && priority() > new_priority) {
    VLOG(5) << absl::StrFormat(
        "Cannot constrain layout of operand %d of instruction %s because "
        "Existing layout has higher priority: %d vs %d",
        operand_no_, instruction_->name(), priority(), new_priority);
    return false;
  }
  VLOG(3) << "Updating existing Operand layout:" << ToString();
  mandatory_ = true;
  dfs_ = dfs;
  priority_ = new_priority;
  shape_layout_ = ShapeLayout(new_shape);
  return true;
}

std::string OperandLayoutConstraint::ToString() const {
  return absl::StrFormat(
      "OperandLayoutConstraint (priority=%d) %s, operand %d: %s", priority(),
      instruction_->name(), operand_no_, shape_layout_.ToString());
}

std::string ComputationLayoutConstraint::ToString() const {
  return absl::StrFormat("ComputationLayoutConstraint (status=%d): %s",
                         result_layout_is_set_ ? 1 : 0,
                         computation_layout_.ToString());
}

void LayoutAssignment::SetDataflowAnalysis(
    std::unique_ptr<HloDataflowAnalysis> analysis) {
  dataflow_analysis_ = std::move(analysis);
  set_dataflow_analysis(dataflow_analysis_.get());
  buffer_sets_cache_.clear();
  buffer_sets_cache_analysis_ = dataflow_analysis_.get();
}

LayoutAssignment::BufferSet* LayoutAssignment::GetBufferSet(
    const HloInstruction* instruction) const {
  DCHECK_EQ(buffer_sets_cache_analysis_, dataflow_analysis_.get())
      << "dataflow_analysis_ changed behind buffer_sets_cache_; use "
         "SetDataflowAnalysis";
  auto it = buffer_sets_cache_.find(instruction);
  if (it != buffer_sets_cache_.end()) {
    return it->second.get();
  }
  auto& buffer_set =
      buffer_sets_cache_.emplace(instruction, std::make_unique<BufferSet>())
          .first->second;
  const auto& instruction_value_set =
      dataflow_analysis_->GetInstructionValueSet(instruction);
  instruction_value_set.ForEachElement(
      [&buffer_set](const ShapeIndex& /*index*/, const HloValueSet& value_set) {
        buffer_set->insert(value_set.values().begin(),
                           value_set.values().end());
      });
  return buffer_set.get();
}

bool LayoutAssignment::AnyOperandBufferForwarded(
    const HloInstruction* instruction, int64_t operand_no) const {
  // The operand is potentially forwarded if the intersection of value sets
  // of the operand and the instruction is non-empty.
  BufferSet* output_buffers = GetBufferSet(instruction);
  BufferSet* operand_buffers = GetBufferSet(instruction->operand(operand_no));
  // Probe the larger set with elements of the smaller one; intersection
  // emptiness is symmetric.
  BufferSet* small = output_buffers;
  BufferSet* large = operand_buffers;
  if (small->size() > large->size()) {
    std::swap(small, large);
  }
  return absl::c_any_of(*small,
                        [&](const HloValue* b) { return large->contains(b); });
}

bool LayoutAssignment::AllOperandBuffersForwarded(
    const HloInstruction* instruction, int64_t operand_no) const {
  // The operand is potentially forwarded if the intersection of value sets
  // of the operand and the instruction is non-empty.
  BufferSet* output_buffers = GetBufferSet(instruction);
  BufferSet* operand_buffers = GetBufferSet(instruction->operand(operand_no));
  // Each buffer in operand_buffers should also occur in output_buffers.
  return absl::c_all_of(*operand_buffers, [&](const HloValue* b) {
    return output_buffers->contains(b);
  });
}

absl::Status LayoutAssignment::SetBufferLayout(const Layout& layout,
                                               const HloValue& buffer,
                                               bool mandatory, bool dfs,
                                               int64_t priority,
                                               const HloInstruction* user) {
  VLOG(3) << "SetBufferLayout : " << buffer << " : "
          << LayoutUtil::HumanString(layout) << " with priority " << priority
          << "; mandatory = " << mandatory << "; dfs = " << dfs << "\n";
  if (!buffer.IsArray()) {
    return FailedPrecondition(
        "Layout of buffer %s cannot be constrained because buffer is not "
        "array-shaped, has shape: %s",
        buffer.ToString(), ShapeUtil::HumanString(buffer.shape()));
  }
  if (layout.minor_to_major().empty() && !buffer.shape().dimensions().empty()) {
    // AUTO layout has no minor_to_major.
    return absl::OkStatus();
  }
  ABSL_RETURN_IF_ERROR(
      LayoutUtil::ValidateLayoutForShape(layout, buffer.shape()));

  if (unconstrained_buffer_ids_.erase(buffer.id()) > 0) {
    VLOG(3) << "Erase buffer from unconstrained ids\n";
  }

  BufferLayoutConstraint* buffer_constraint =
      buffer_constraints_.Find(buffer.id());
  if (buffer_constraint == nullptr) {
    buffer_constraint = buffer_constraints_.Insert(
        buffer.id(), std::make_unique<BufferLayoutConstraint>(
                         layout, buffer, mandatory, dfs, priority,
                         EnforcingInstruction(buffer, mandatory, user)));
  } else {
    if (buffer_constraint->UpdateLayout(priority, layout, mandatory, dfs, this,
                                        user)) {
      if (IsAtMostRank1(buffer.shape())) {
        return absl::OkStatus();
      }
    } else {
      VLOG(3) << "Unable to update existing Buffer layout for "
              << buffer_constraint->ToString() << " with new layout"
              << LayoutUtil::HumanString(layout) << " at priority " << priority
              << "\n";
      return absl::OkStatus();
    }
  }
  VLOG(3) << "SUCC setting buffer constraint: "
          << buffer_constraint->ToString();
  PushAddedConstraints(buffer_constraint);
  const HloInstruction* instruction = buffer.instruction();
  if (HloCallableInstruction::ClassOf(instruction)) {
    // Check and propagate via output-operand aliasing
    VLOG(3) << "Propagating aliasing:" << instruction->ToString() << "\n";
    for (const auto& output_operand_pair :
         instruction->output_operand_aliasing()) {
      if (output_operand_pair.first != buffer.index()) {
        continue;
      }
      int operand_no = output_operand_pair.second.first;
      const ShapeIndex& operand_index = output_operand_pair.second.second;
      if (operand_index.empty()) {
        Shape shape(instruction->operand(operand_no)->shape());
        *shape.mutable_layout() = layout;
        VLOG(3) << "operand_no=" << operand_no << ":" << shape.ToString(true);
        ABSL_RETURN_IF_ERROR(LayoutUtil::ValidateLayoutInShape(shape));
        ABSL_RETURN_IF_ERROR(SetOperandLayout(shape, instruction, operand_no,
                                              mandatory, dfs, priority));
      }
    }
  }
  return absl::OkStatus();
}

absl::Status LayoutAssignment::SetOperandLayout(
    const Shape& shape_with_layout, const HloInstruction* instruction,
    int64_t operand_no, bool mandatory, bool dfs, int64_t priority) {
  return SetOperandLayout(shape_with_layout, instruction, operand_no, mandatory,
                          dfs, priority, /*elevate_mandatory_priority=*/false);
}

absl::Status LayoutAssignment::SetOperandLayout(
    const Shape& shape_with_layout, const HloInstruction* instruction,
    int64_t operand_no, bool mandatory, bool dfs, int64_t priority,
    bool elevate_mandatory_priority) {
  if (shape_with_layout.IsArray() && shape_with_layout.dimensions().empty()) {
    return absl::OkStatus();
  }
  LayoutConstraints& constraints =
      *FindOrDie(computation_layouts_, instruction->parent());
  if (elevate_mandatory_priority && mandatory) {
    if (const OperandLayoutConstraint* existing =
            constraints.GetOperandLayoutConstraint(instruction, operand_no);
        existing != nullptr && existing->mandatory()) {
      priority = std::max(priority, existing->priority());
    }
  }
  // The second and third operands (operand_no > 0) of a dynamic-update-slice
  // operation typically have much smaller sizes than the first (operand_no==0)
  // operand. It is necessary to downgrade the importance of the smaller
  // operands, so that the overall layout choice of the operation is dicated by
  // operand 0 when possible.
  if (instruction->opcode() == HloOpcode::kDynamicUpdateSlice &&
      operand_no > 0 && !mandatory &&
      priority > LayoutConstraint::kDefaultPriority) {
    dfs = false;
    priority--;
  } else if (instruction->opcode() == HloOpcode::kReshape && !mandatory &&
             instruction->operand(0)->opcode() == HloOpcode::kDynamicSlice) {
    dfs = false;
    priority--;
  }
  VLOG(3) << "SetOperandLayout : " << instruction->name() << ", operand "
          << operand_no << " : "
          << ShapeUtil::HumanStringWithLayout(shape_with_layout)
          << " : priority = " << priority << "; mandatory = " << mandatory
          << "; dfs = " << dfs << "\n";
  std::unique_ptr<OperandLayoutConstraint>& curr_shape_layout =
      constraints.MutableOperandLayoutConstraint(instruction, operand_no);
  if (curr_shape_layout == nullptr) {
    curr_shape_layout = std::make_unique<OperandLayoutConstraint>(
        ShapeLayout(shape_with_layout), instruction, operand_no, mandatory, dfs,
        priority);
  } else if (!curr_shape_layout->UpdateLayout(priority, shape_with_layout,
                                              mandatory, dfs)) {
    return absl::OkStatus();
  }
  PushAddedConstraints(curr_shape_layout.get());
  return absl::OkStatus();
}

void LayoutAssignment::PushAddedConstraints(
    const LayoutConstraint* constraint) {
  // Remove any prior entry for this constraint before reinserting it.
  if (!added_constraints_set_.insert(constraint).second) {
    std::erase(added_constraints_, constraint);
  }
  if (!constraint->dfs()) {
    // Insert a new constraint to the first location where it's strictly greater
    // than all the subsequent constraints.
    for (auto it = added_constraints_.end(); it != added_constraints_.begin();
         --it) {
      if (constraint->priority() <= (*std::prev(it))->priority()) {
        added_constraints_.insert(it, constraint);
        return;
      }
    }
    added_constraints_.insert(added_constraints_.begin(), constraint);
  } else {
    added_constraints_.push_back(constraint);
  }
}

absl::Status LayoutAssignment::SetArrayOperandLayout(
    const Layout& layout, const HloInstruction* instruction, int64_t operand_no,
    bool mandatory, bool dfs, int64_t priority) {
  return SetArrayOperandLayout(layout, instruction, operand_no, mandatory, dfs,
                               priority, /*elevate_mandatory_priority=*/false);
}

absl::Status LayoutAssignment::SetArrayOperandLayout(
    const Layout& layout, const HloInstruction* instruction, int64_t operand_no,
    bool mandatory, bool dfs, int64_t priority,
    bool elevate_mandatory_priority) {
  const HloInstruction* operand = instruction->operand(operand_no);
  TF_RET_CHECK(operand->shape().IsArray());
  Shape shape(operand->shape());
  *shape.mutable_layout() = layout;
  ABSL_RETURN_IF_ERROR(LayoutUtil::ValidateLayoutInShape(shape));
  return SetOperandLayout(shape, instruction, operand_no, mandatory, dfs,
                          priority, elevate_mandatory_priority);
}

void LayoutAssignment::LayoutConstraints::SetResultLayout(
    LayoutAssignment* assignment, const Shape& shape_with_layout,
    int64_t priority) {
  VLOG(3) << "  : " << ShapeUtil::HumanStringWithLayout(shape_with_layout)
          << "; priority = " << priority << ".\n";

  computation_constraint_.ResetResultLayout(ShapeLayout(shape_with_layout),
                                            priority);
  assignment->PushAddedConstraints(&computation_constraint_);
}

absl::Status LayoutAssignment::SetInstructionLayout(
    const Layout& layout, const HloInstruction* instruction, bool mandatory,
    bool dfs, bool allow_alias, int64_t priority) {
  if (priority < 0) {
    priority = current_priority_;
  }
  const bool requires_same_output_layout =
      instruction->opcode() == HloOpcode::kSort ||
      instruction->opcode() == HloOpcode::kReduce ||
      instruction->opcode() == HloOpcode::kReduceWindow;
  CHECK(instruction->shape().IsArray() || requires_same_output_layout);

  return ShapeUtil::ForEachSubshapeWithStatus(
      instruction->shape(),
      [this, &layout, instruction, mandatory, dfs, allow_alias, priority](
          const Shape& subshape, const ShapeIndex& index) -> absl::Status {
        const auto& buffers =
            dataflow_analysis_->GetValueSet(instruction, index).values();
        CHECK_EQ(1, buffers.size());
        if (!allow_alias) {
          CHECK_EQ(buffers[0]->instruction(), instruction);
        }
        if (subshape.IsArray()) {
          return SetBufferLayout(layout, *buffers[0], mandatory, dfs, priority);
        }
        return absl::OkStatus();
      });
}

absl::Status LayoutAssignment::SetInstructionLayout(
    const Shape& shape_with_layout, const HloInstruction* instruction,
    bool mandatory, bool dfs, bool allow_alias, int64_t priority) {
  return SetInstructionLayout(shape_with_layout, instruction, mandatory, dfs,
                              allow_alias, priority,
                              /*elevate_mandatory_priority=*/false);
}

absl::Status LayoutAssignment::SetInstructionLayout(
    const Shape& shape_with_layout, const HloInstruction* instruction,
    bool mandatory, bool dfs, bool allow_alias, int64_t priority,
    bool elevate_mandatory_priority) {
  VLOG(3) << "SetInstructionLayout : " << instruction->name() << ", "
          << ShapeUtil::HumanStringWithLayout(shape_with_layout)
          << ": priority = " << priority << " : mandatory = " << mandatory
          << "; dfs = " << dfs << "\n";

  if (!ShapeUtil::Compatible(shape_with_layout, instruction->shape())) {
    return FailedPrecondition(
        "Instruction %s of shape %s cannot be assigned incompatible layout %s",
        instruction->name(), ShapeUtil::HumanString(instruction->shape()),
        ShapeUtil::HumanStringWithLayout(shape_with_layout));
  }

  // Create a BufferLayoutConstraint for each array shape in the output of the
  // instruction.
  ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachSubshapeWithStatus(
      shape_with_layout,
      [this, dfs, instruction, mandatory, allow_alias, priority,
       elevate_mandatory_priority](const Shape& subshape,
                                   const ShapeIndex& index) -> absl::Status {
        const auto& buffers =
            dataflow_analysis_->GetValueSet(instruction, index).values();
        CHECK_EQ(1, buffers.size());
        if (!allow_alias) {
          CHECK_EQ(buffers[0]->instruction(), instruction);
        }

        if (subshape.IsArray() && subshape.has_layout()) {
          int64_t buf_priority = priority;
          if (elevate_mandatory_priority && mandatory) {
            if (const BufferLayoutConstraint* existing =
                    GetBufferLayoutConstraint(*buffers[0]);
                existing != nullptr && existing->mandatory()) {
              buf_priority = std::max(buf_priority, existing->priority());
            }
          }
          return SetBufferLayout(subshape.layout(), *buffers[0], mandatory,
                                 /*dfs=*/dfs, buf_priority);
        }
        return absl::OkStatus();
      }));
  VLOG(3) << "Setting operand layout?\n";
  if (shape_with_layout.IsArray() &&
      instruction->opcode() != HloOpcode::kWhile &&
      instruction->opcode() != HloOpcode::kConditional &&
      !InstructionCanChangeLayoutInstance(instruction)) {
    VLOG(3) << "Setting operand layout: " << instruction->ToString();
    for (int64_t i = 0; i < instruction->operand_count(); ++i) {
      if (instruction->operand(i)->shape().IsArray() &&
          instruction->operand(i)->shape().dimensions().size() ==
              shape_with_layout.dimensions().size()) {
        ABSL_RETURN_IF_ERROR(SetArrayOperandLayout(
            shape_with_layout.layout(), instruction, i, mandatory, dfs,
            priority, elevate_mandatory_priority));
      }
    }
  } else if (shape_with_layout.IsTuple() &&
             IsVariadicPairedCollective(instruction)) {
    const int64_t count = std::min<int64_t>(
        instruction->operand_count(), shape_with_layout.tuple_shapes().size());
    for (int64_t i = 0; i < count; ++i) {
      const Shape& elem_shape = shape_with_layout.tuple_shapes(i);
      if (elem_shape.IsArray() && elem_shape.has_layout() &&
          instruction->operand(i)->shape().IsArray() &&
          instruction->operand(i)->shape().dimensions().size() ==
              elem_shape.dimensions().size()) {
        ABSL_RETURN_IF_ERROR(SetArrayOperandLayout(
            elem_shape.layout(), instruction, i, mandatory, dfs, priority,
            elevate_mandatory_priority));
      }
    }
  }
  return absl::OkStatus();
}

const BufferLayoutConstraint* LayoutAssignment::GetBufferLayoutConstraint(
    const HloValue& buffer) const {
  return buffer_constraints_.Find(buffer.id());
}

const ShapeLayout* LayoutAssignment::LayoutConstraints::OperandLayout(
    const HloInstruction* instruction, int64_t operand_no) const {
  if (const auto* constraint =
          GetOperandLayoutConstraint(instruction, operand_no)) {
    return &constraint->shape_layout();
  }
  return nullptr;
}

const OperandLayoutConstraint*
LayoutAssignment::LayoutConstraints::GetOperandLayoutConstraint(
    const HloInstruction* instruction, int64_t operand_no) const {
  auto it = operand_constraints_.find(std::make_pair(instruction, operand_no));
  return it == operand_constraints_.end() ? nullptr : it->second.get();
}

std::unique_ptr<OperandLayoutConstraint>&
LayoutAssignment::LayoutConstraints::MutableOperandLayoutConstraint(
    const HloInstruction* instruction, int64_t operand_no) {
  return operand_constraints_[std::make_pair(instruction, operand_no)];
}

const ShapeLayout* LayoutAssignment::LayoutConstraints::ResultLayout() const {
  return (computation_->IsEntryComputation() ||
          computation_constraint_.result_layout_is_set())
             ? &computation_layout().result_layout()
             : nullptr;
}

std::string LayoutAssignment::ToString(
    const LayoutConstraints& constraints) const {
  std::string output;
  absl::StrAppend(&output, "LayoutConstraints for computation ",
                  constraints.computation()->name(), "\n");
  for (auto* instruction :
       constraints.computation()->MakeInstructionPostOrder()) {
    absl::StrAppend(&output, "  ", instruction->ToShortString(), "\n");
    for (int64_t i = 0; i < instruction->operand_count(); ++i) {
      if (constraints.OperandLayout(instruction, i) != nullptr) {
        absl::StrAppend(
            &output, "    operand (", i,
            "): ", constraints.OperandLayout(instruction, i)->ToString(), "\n");
      }
    }
    for (const auto& [index, value_set] :
         dataflow_analysis_->GetInstructionValueSet(instruction)) {
      for (const HloValue* buffer : value_set.values()) {
        if (buffer->instruction() != instruction) {
          continue;
        }
        auto* buffer_constraint = GetBufferLayoutConstraint(*buffer);
        if (buffer_constraint != nullptr) {
          absl::StrAppend(&output, "    ", buffer->ToString(), " : ",
                          LayoutUtil::HumanString(buffer_constraint->layout()),
                          "\n");
        }
      }
    }
  }

  absl::StrAppend(&output, "  => ",
                  constraints.computation_constraint().ToString(), "\n");
  return output;
}

namespace {

absl::Status ResetMemorySpaceInLayout(ShapeLayout& mutable_shape_layout) {
  Shape shape = mutable_shape_layout.shape();
  ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachMutableSubshapeWithStatus(
      &shape, [](Shape* subshape, const ShapeIndex& shape_index) {
        if (subshape->has_layout() && subshape->IsArray()) {
          subshape->mutable_layout()->set_memory_space(
              Layout::kDefaultMemorySpace);
        }
        return absl::OkStatus();
      }));
  ABSL_RETURN_IF_ERROR(mutable_shape_layout.CopyLayoutFromShape(shape));
  return absl::OkStatus();
}

}  // namespace

absl::Status LayoutAssignment::AddInfeedConstraints(
    HloInstruction* instruction) {
  // Infeed layouts must match the layout of the original inserted
  // instruction.
  // TODO(b/31425034): Change infeeds to be more like parameters, with
  // shapes in the ComputationLayout.
  return EnforceInstructionLayout(instruction->shape(), instruction,
                                  /*dfs=*/true, /*allow_alias=*/false);
}

absl::Status LayoutAssignment::AddOutfeedConstraints(
    HloInstruction* instruction) {
  return EnforceOperandLayout(instruction->outfeed_shape(), instruction, 0,
                              /*dfs=*/true);
}

absl::Status LayoutAssignment::AddParameterConstraints(
    HloInstruction* instruction, LayoutConstraints* constraints) {
  // Entry parameter layouts must match the respective layout in
  // ComputationLayout, if there is one.
  if (constraints->computation()->IsEntryComputation() &&
      entry_computation_layout_->AnyMinorToMajorInLayoutIsSet()) {
    ShapeLayout parameter_layout =
        constraints->computation_layout().parameter_layout(
            instruction->parameter_number());
    if (parameter_layout.AnyMinorToMajorInLayoutIsSet()) {
      // Clear out memory space in layout. Host offloader will do the analysis
      // later.
      ABSL_RETURN_IF_ERROR(ResetMemorySpaceInLayout(parameter_layout));
      ABSL_RETURN_IF_ERROR(
          EnforceInstructionLayout(parameter_layout.shape(), instruction));
    }
  }
  return absl::OkStatus();
}

absl::Status LayoutAssignment::AddCollectiveConstraints(
    HloInstruction* instruction) {
  // HloDataflowAnalysis forwards operand HloValues into tuple element {0} of
  // async collective start instructions and forwards start HloValues into
  // collective done instructions, so allow_alias is required when constraining
  // the instruction output shape.
  ABSL_RETURN_IF_ERROR(EnforceInstructionLayout(instruction->shape(),
                                                instruction,
                                                /*dfs=*/true,
                                                /*allow_alias=*/true));
  for (int64_t i = 0; i < instruction->operand_count(); ++i) {
    CHECK(instruction->shape().IsArray() ||
          (instruction->shape().IsTuple() &&
           instruction->shape().tuple_shapes().size() > i));
    const Shape& shape = instruction->shape().IsTuple()
                             ? instruction->shape().tuple_shapes(i)
                             : instruction->shape();
    ABSL_RETURN_IF_ERROR(
        EnforceOperandLayout(shape, instruction, i, /*dfs=*/true));
  }
  return absl::OkStatus();
}

absl::Status LayoutAssignment::AddInstructionLayoutConstraints(
    LayoutConstraints* constraints) {
  // Constrain layouts of instructions which define values with pre-existing
  // layouts.
  for (auto* instruction : constraints->computation()->instructions()) {
    switch (instruction->opcode()) {
      case HloOpcode::kInfeed:
        ABSL_RETURN_IF_ERROR(AddInfeedConstraints(instruction));
        break;
      case HloOpcode::kOutfeed:
        ABSL_RETURN_IF_ERROR(AddOutfeedConstraints(instruction));
        break;
      case HloOpcode::kParameter:
        ABSL_RETURN_IF_ERROR(AddParameterConstraints(instruction, constraints));
        break;
      default:
        if (IsLayoutConstrainedCollective(instruction)) {
          ABSL_RETURN_IF_ERROR(AddCollectiveConstraints(instruction));
        }
        break;
    }
  }
  return absl::OkStatus();
}

bool LayoutAssignment::HasConstrainedComputationLayout(
    const HloComputation* computation) const {
  auto it = computation_layouts_.find(computation);
  return it != computation_layouts_.end() &&
         it->second->computation_constraint().result_layout_is_set();
}

int64_t LayoutAssignment::MaxBufferPriorityAt(
    const HloInstruction* instruction) const {
  int64_t max_p = current_priority_ + kSubcomputationPriorityBoost;
  ShapeUtil::ForEachSubshape(instruction->shape(), [&](const Shape& subshape,
                                                       const ShapeIndex& idx) {
    if (!subshape.IsArray()) {
      return;
    }
    for (const HloValue* buf :
         dataflow_analysis_->GetValueSet(instruction, idx).values()) {
      if (const BufferLayoutConstraint* bc = GetBufferLayoutConstraint(*buf)) {
        max_p = std::max(max_p, bc->priority());
      }
    }
  });
  return max_p;
}

absl::Status LayoutAssignment::SetSubcomputationOperandLayout(
    ShapeLayout param_layout, const HloInstruction* instruction,
    int64_t operand_no, int64_t min_priority) {
  ABSL_RETURN_IF_ERROR(ResetMemorySpaceInLayout(param_layout));
  return EnforceOperandLayout(param_layout.shape(), instruction, operand_no,
                              /*dfs=*/true, min_priority);
}

bool LayoutAssignment::CanOverrideLocalRootAtIndex(
    const HloInstruction* instruction, const ShapeIndex& index,
    const HloComputation* local_root_computation) const {
  if (local_root_computation == nullptr) {
    return true;
  }
  return absl::c_all_of(
      dataflow_analysis_->GetValueSet(instruction, index).values(),
      [local_root_computation](const HloValue* buf) {
        const HloInstruction* def = buf->instruction();
        return def->parent() == local_root_computation &&
               def->opcode() != HloOpcode::kParameter &&
               !IsSubcomputationOrAsyncInstruction(def) &&
               !IsHardLayoutConstrainedInstruction(def);
      });
}

absl::Status LayoutAssignment::ConstrainOrOverrideShapeBuffers(
    const HloInstruction* instruction, const Shape& target_shape,
    int64_t priority, const HloInstruction* enforcing_user,
    absl::flat_hash_map<HloValue::Id, int64_t>* override_counts, bool* changed,
    const HloComputation* local_root_computation,
    bool allow_mandatory_override) {
  absl::flat_hash_map<HloValue::Id, int64_t> local_override_counts;
  if (override_counts == nullptr) {
    override_counts = &local_override_counts;
  }
  return ShapeUtil::ForEachSubshapeWithStatus(
      target_shape,
      [&](const Shape& subshape, const ShapeIndex& index) -> absl::Status {
        if (!subshape.IsArray() || !subshape.has_layout() ||
            !CanOverrideLocalRootAtIndex(instruction, index,
                                         local_root_computation)) {
          return absl::OkStatus();
        }
        return ConstrainOrOverrideBuffersAtIndex(
            instruction, index, subshape.layout(), /*dfs=*/true, priority,
            override_counts, changed, enforcing_user, allow_mandatory_override);
      });
}

absl::Status LayoutAssignment::PropagateCopyDisabledWhileSubcomputations(
    HloComputation* subcomp, int64_t* sync_priority,
    absl::flat_hash_map<HloValue::Id, int64_t>* override_counts) {
  absl::flat_hash_set<const HloComputation*> nested_set;
  nested_set.insert(subcomp);
  std::vector<HloComputation*> queue = {subcomp};
  for (size_t head = 0; head < queue.size(); ++head) {
    for (HloInstruction* inst : queue[head]->instructions()) {
      ForEachCallBoundary(
          inst,
          [&](const HloCallBoundary& boundary) {
            if (IsComputationIncluded(boundary.callee) &&
                copy_disabled_while_computations_.contains(boundary.callee) &&
                nested_set.insert(boundary.callee).second) {
              queue.push_back(boundary.callee);
            }
          },
          options());
    }
  }
  bool pruned = true;
  while (pruned) {
    pruned = false;
    for (HloComputation* comp : queue) {
      if (comp == subcomp || !nested_set.contains(comp)) {
        continue;
      }
      bool has_external_caller = false;
      ForEachCallerBoundary(
          comp,
          [&](const HloCallBoundary& boundary) {
            const HloComputation* caller_comp = boundary.callsite->parent();
            if (IsComputationIncluded(caller_comp) &&
                !nested_set.contains(caller_comp)) {
              has_external_caller = true;
            }
          },
          options());
      if (has_external_caller) {
        nested_set.erase(comp);
        pruned = true;
      }
    }
  }
  if (nested_set.size() <= 1) {
    return absl::OkStatus();
  }

  std::vector<HloComputation*> postorder;
  for (HloComputation* comp :
       subcomp->parent()->MakeComputationPostOrder(/*dfs_postorder=*/true)) {
    if (nested_set.contains(comp)) {
      postorder.push_back(comp);
    }
  }

  for (auto it = postorder.rbegin(); it != postorder.rend(); ++it) {
    HloComputation* caller_comp = *it;
    for (HloInstruction* callsite : caller_comp->instructions()) {
      ABSL_RETURN_IF_ERROR(ForEachCallBoundaryWithStatus(
          callsite,
          [&](const HloCallBoundary& boundary) -> absl::Status {
            if (boundary.callee == subcomp ||
                !nested_set.contains(boundary.callee)) {
              return absl::OkStatus();
            }
            HloComputation* callee = boundary.callee;
            LayoutConstraints* callee_constraints =
                mutable_computation_constraints(callee);
            ComputationLayout callee_layout =
                callee_constraints->computation_layout();
            bool callee_updated = false;
            for (int64_t i = 0; i < boundary.num_parameters(); ++i) {
              const HloInstruction* caller_op = boundary.caller_operand(i);
              HloInstruction* callee_param = boundary.callee_parameter(i);
              const int64_t callee_param_idx =
                  boundary.first_parameter_index + i;
              ShapeLayout* param_layout =
                  callee_layout.mutable_parameter_layout(callee_param_idx);
              Shape target_shape = callee_param->shape();
              LayoutUtil::ClearLayout(&target_shape);
              bool mismatch = false;
              ShapeUtil::ForEachMutableSubshape(
                  &target_shape, [&](Shape* sub, const ShapeIndex& idx) {
                    if (!sub->IsArray()) {
                      return;
                    }
                    const BufferLayoutConstraint* bc =
                        GetConstrainedLayoutAtIndex(caller_op, idx);
                    if (bc == nullptr) {
                      return;
                    }
                    *sub->mutable_layout() = bc->layout();
                    sub->mutable_layout()->set_memory_space(
                        Layout::kDefaultMemorySpace);
                    const BufferLayoutConstraint* param_bc =
                        GetConstrainedLayoutAtIndex(callee_param, idx);
                    const Shape& layout_sub =
                        ShapeUtil::GetSubshape(param_layout->shape(), idx);
                    if (param_bc == nullptr ||
                        !Layout::Equal().MinorToMajorOnly()(param_bc->layout(),
                                                            sub->layout()) ||
                        !LayoutUtil::HasMinorToMajorSetInLayout(layout_sub) ||
                        !Layout::Equal().MinorToMajorOnly()(layout_sub.layout(),
                                                            sub->layout())) {
                      mismatch = true;
                    }
                  });
              if (!mismatch) {
                continue;
              }
              ShapeUtil::ForEachSubshape(
                  target_shape, [&](const Shape& sub, const ShapeIndex& idx) {
                    if (sub.IsArray() && sub.has_layout()) {
                      ResetLayoutPreservingMemorySpace(
                          param_layout, idx,
                          ShapeUtil::GetSubshape(param_layout->shape(), idx),
                          sub.layout());
                    }
                  });
              ++(*sync_priority);
              callee_updated = true;
              ABSL_RETURN_IF_ERROR(ConstrainOrOverrideShapeBuffers(
                  callee_param, target_shape, *sync_priority, callsite,
                  override_counts));
              ABSL_RETURN_IF_ERROR(EnforceInstructionLayout(
                  target_shape, callee_param, /*dfs=*/true,
                  /*allow_alias=*/false, *sync_priority));
            }
            if (callee_updated) {
              pinned_result_computations_.erase(callee);
              callee_constraints->mutable_computation_constraint()
                  ->ResetComputationLayout(callee_layout, *sync_priority,
                                           /*prop_result_layout=*/false);
              ABSL_RETURN_IF_ERROR(PropagateConstraints());
              CalculateComputationLayout(callee_constraints);
            }
            return absl::OkStatus();
          },
          options()));
    }
  }

  const int64_t saved_priority = current_priority_;
  for (HloComputation* comp : postorder) {
    LayoutConstraints* comp_constraints = mutable_computation_constraints(comp);
    std::vector<std::pair<const HloValue*, Layout>> prior_call_layouts;
    for (HloInstruction* inst : comp->instructions()) {
      bool calls_nested = false;
      ForEachCallBoundary(
          inst,
          [&](const HloCallBoundary& boundary) {
            if (nested_set.contains(boundary.callee)) {
              calls_nested = true;
            }
          },
          options());
      if (!calls_nested) {
        continue;
      }
      dataflow_analysis_->GetInstructionValueSet(inst).ForEachElement(
          [&](const ShapeIndex&, const HloValueSet& value_set) {
            for (const HloValue* buffer : value_set.values()) {
              if (!buffer->IsArray() || buffer->instruction() != inst) {
                continue;
              }
              if (const BufferLayoutConstraint* bc =
                      GetBufferLayoutConstraint(*buffer)) {
                prior_call_layouts.emplace_back(buffer, bc->layout());
              }
            }
          });
    }
    ++(*sync_priority);
    current_priority_ = std::max(current_priority_, *sync_priority);
    ABSL_RETURN_IF_ERROR(AddSubcomputationLayoutConstraints(comp_constraints));
    for (const auto& [buffer, prior_layout] : prior_call_layouts) {
      const BufferLayoutConstraint* new_bc = GetBufferLayoutConstraint(*buffer);
      if (new_bc == nullptr ||
          Layout::Equal().MinorToMajorOnly()(prior_layout, new_bc->layout())) {
        continue;
      }
      const int64_t buf_rank = new_bc->layout().minor_to_major().size();
      for (auto [user, op_no] : GetArrayUsesOfBuffer(*buffer)) {
        if (!IsComputationIncluded(user->parent()) ||
            AnyOperandBufferForwarded(user, op_no) ||
            IsSubcomputationOrAsyncInstruction(user) ||
            InstructionCanChangeLayoutInstance(user) ||
            IsHardLayoutConstrainedInstruction(user) ||
            IsRankChangingBitcastConvert(user, buf_rank) ||
            !CanOverrideOperandLayoutOnBufferOverride(
                user, op_no, new_bc->layout(), prior_layout) ||
            (user == user->parent()->root_instruction() &&
             pinned_result_computations_.contains(user->parent()))) {
          continue;
        }
        const LayoutConstraints& user_constraints =
            computation_constraints(user->parent());
        const OperandLayoutConstraint* op_c =
            user_constraints.GetOperandLayoutConstraint(user, op_no);
        if (op_c == nullptr || !op_c->shape_layout().shape().IsArray() ||
            !Layout::Equal().MinorToMajorOnly()(op_c->shape_layout().layout(),
                                                prior_layout)) {
          continue;
        }
        int64_t override_prio = std::max<int64_t>(
            {current_priority_, new_bc->priority(), op_c->priority() + 1});
        auto bump_output = [&](const ShapeIndex& out_idx) {
          if (ShapeUtil::IndexIsValid(user->shape(), out_idx) &&
              dataflow_analysis_->ValueIsDefinedAt(user, out_idx)) {
            if (const BufferLayoutConstraint* user_c =
                    GetBufferLayoutConstraint(
                        dataflow_analysis_->GetValueDefinedAt(user, out_idx))) {
              override_prio = std::max(override_prio, user_c->priority() + 1);
            }
          }
        };
        if (IsVariadicPairedCollective(user)) {
          bump_output(user->shape().IsArray() ? ShapeIndex()
                                              : ShapeIndex({op_no}));
        } else {
          ShapeUtil::ForEachSubshape(
              user->shape(),
              [&](const Shape& out_sub, const ShapeIndex& out_idx) {
                if (out_sub.IsArray() &&
                    out_sub.dimensions().size() == buf_rank) {
                  bump_output(out_idx);
                }
              });
        }
        if (OperandLayoutAlwaysPropagateToSiblings(user) &&
            HasConflictingMandatorySiblingOperand(user, user_constraints,
                                                  new_bc->layout(),
                                                  override_prio, op_no)) {
          continue;
        }
        ABSL_RETURN_IF_ERROR(
            SetArrayOperandLayout(new_bc->layout(), user, op_no,
                                  /*mandatory=*/true,
                                  /*dfs=*/true, override_prio));
      }
    }
    ABSL_RETURN_IF_ERROR(PropagateConstraints());
    if (comp != subcomp) {
      CalculateComputationLayout(comp_constraints);
    }
  }
  *sync_priority = std::max(*sync_priority, current_priority_);
  current_priority_ = saved_priority;
  return absl::OkStatus();
}

absl::Status LayoutAssignment::AddCallConstraints(HloInstruction* instruction) {
  if (!HasConstrainedComputationLayout(instruction->to_apply())) {
    return absl::OkStatus();
  }
  const LayoutConstraints& callee_constraints =
      computation_constraints(instruction->to_apply());
  const ComputationLayout& called_computation_layout =
      callee_constraints.computation_layout();
  ShapeLayout result_layout = called_computation_layout.result_layout();
  ABSL_RETURN_IF_ERROR(ResetMemorySpaceInLayout(result_layout));
  const int64_t result_priority =
      std::max(current_priority_,
               callee_constraints.computation_constraint().priority());
  ABSL_RETURN_IF_ERROR(EnforceInstructionLayout(
      result_layout.shape(), instruction,
      /*dfs=*/true, /*allow_alias=*/false, result_priority));
  TF_RET_CHECK(instruction->operand_count() ==
               called_computation_layout.parameter_count());
  for (int64_t i = 0; i < instruction->operand_count(); ++i) {
    ABSL_RETURN_IF_ERROR(SetSubcomputationOperandLayout(
        called_computation_layout.parameter_layout(i), instruction, i,
        current_priority_));
  }
  return absl::OkStatus();
}

absl::Status LayoutAssignment::AddWhileConstraints(
    HloInstruction* instruction) {
  if (!HasConstrainedComputationLayout(instruction->while_body())) {
    return absl::OkStatus();
  }
  HloComputation* body = instruction->while_body();
  HloComputation* condition = instruction->while_condition();

  CHECK_EQ(1, instruction->operand_count());
  CHECK_EQ(1, body->num_parameters());
  CHECK_EQ(1, condition->num_parameters());

  int64_t sync_priority =
      std::max({MaxBufferPriorityAt(body->parameter_instruction(0)),
                MaxBufferPriorityAt(condition->parameter_instruction(0)),
                MaxBufferPriorityAt(instruction)});
  absl::flat_hash_map<HloValue::Id, int64_t> while_override_counts;

  auto sync_while_subcomputation =
      [&](HloComputation* subcomp,
          const ShapeLayout& target_param_layout) -> absl::Status {
    LayoutConstraints* subcomp_constraints =
        mutable_computation_constraints(subcomp);
    ComputationLayoutConstraint* subcomp_constraint =
        subcomp_constraints->mutable_computation_constraint();
    ComputationLayout subcomp_layout = subcomp_constraint->computation_layout();
    if (!subcomp_layout.parameter_layout(0).MatchesLayoutInShape(
            target_param_layout.shape(), /*minor_to_major_only=*/true)) {
      ShapeLayout clean_param_layout = target_param_layout;
      ABSL_RETURN_IF_ERROR(ResetMemorySpaceInLayout(clean_param_layout));
      ++sync_priority;
      *subcomp_layout.mutable_parameter_layout(0) = clean_param_layout;
      if (subcomp == body) {
        *subcomp_layout.mutable_result_layout() = clean_param_layout;
      }
      subcomp_constraint->ResetComputationLayout(
          subcomp_layout, sync_priority,
          /*prop_result_layout=*/subcomp == body ||
              subcomp_constraint->result_layout_is_set());
      if (copy_disabled_while_computations_.contains(subcomp)) {
        ABSL_RETURN_IF_ERROR(ConstrainOrOverrideShapeBuffers(
            subcomp->parameter_instruction(0), clean_param_layout.shape(),
            sync_priority, instruction, &while_override_counts));
      }
      ABSL_RETURN_IF_ERROR(EnforceInstructionLayout(
          clean_param_layout.shape(), subcomp->parameter_instruction(0),
          /*dfs=*/true, /*allow_alias=*/false, sync_priority));
      ABSL_RETURN_IF_ERROR(PropagateConstraints());
      if (copy_disabled_while_computations_.contains(subcomp)) {
        ABSL_RETURN_IF_ERROR(PropagateCopyDisabledWhileSubcomputations(
            subcomp, &sync_priority, &while_override_counts));
      }
      CalculateComputationLayout(subcomp_constraints);
    }
    return absl::OkStatus();
  };

  absl::flat_hash_map<HloValue::Id, int64_t> while_param_update_counts;
  while (true) {
    const ComputationLayout& body_layout =
        computation_constraints(body).computation_layout();
    Shape next_param_shape = body_layout.parameter_layout(0).shape();
    const Shape& result_shape = body_layout.result_layout().shape();
    bool any_leaf_updated = false;
    ShapeUtil::ForEachMutableSubshape(
        &next_param_shape, [&](Shape* subshape, const ShapeIndex& index) {
          if (!subshape->IsArray() ||
              !ShapeUtil::IndexIsValid(result_shape, index)) {
            return;
          }
          const Shape& result_subshape =
              ShapeUtil::GetSubshape(result_shape, index);
          if (!result_subshape.IsArray() ||
              !LayoutUtil::HasMinorToMajorSetInLayout(result_subshape) ||
              (LayoutUtil::HasMinorToMajorSetInLayout(*subshape) &&
               Layout::Equal().MinorToMajorOnly()(subshape->layout(),
                                                  result_subshape.layout()))) {
            return;
          }
          const HloValueSet& param_values = dataflow_analysis_->GetValueSet(
              body->parameter_instruction(0), index);
          for (const HloValue* value : param_values.values()) {
            if (value->IsArray() &&
                while_param_update_counts[value->id()] >= kMaxLayoutProp) {
              return;
            }
          }
          for (const HloValue* value : param_values.values()) {
            if (value->IsArray()) {
              ++while_param_update_counts[value->id()];
            }
          }
          *subshape->mutable_layout() = result_subshape.layout();
          any_leaf_updated = true;
        });
    if (!any_leaf_updated) {
      break;
    }
    ABSL_RETURN_IF_ERROR(
        sync_while_subcomputation(body, ShapeLayout(next_param_shape)));
  }

  LayoutConstraints* body_constraints = mutable_computation_constraints(body);
  ComputationLayout final_body_layout = body_constraints->computation_layout();
  if (!final_body_layout.parameter_layout(0).MatchesLayoutInShape(
          final_body_layout.result_layout().shape(),
          /*minor_to_major_only=*/true)) {
    *final_body_layout.mutable_result_layout() =
        final_body_layout.parameter_layout(0);
    sync_priority =
        std::max(sync_priority, MaxBufferPriorityAt(body->root_instruction())) +
        1;
    if (copy_disabled_while_computations_.contains(body)) {
      auto pin_copy_disabled_root = [&]() -> absl::Status {
        ABSL_RETURN_IF_ERROR(ConstrainOrOverrideShapeBuffers(
            body->root_instruction(), final_body_layout.result_layout().shape(),
            sync_priority, instruction, /*override_counts=*/nullptr,
            /*changed=*/nullptr, body));
        body_constraints->SetResultLayout(
            this, final_body_layout.result_layout().shape(), sync_priority);
        ABSL_RETURN_IF_ERROR(PropagateConstraints());
        CalculateComputationLayout(body_constraints);
        final_body_layout = body_constraints->computation_layout();
        return absl::OkStatus();
      };
      ABSL_RETURN_IF_ERROR(pin_copy_disabled_root());
      if (!final_body_layout.parameter_layout(0).MatchesLayoutInShape(
              final_body_layout.result_layout().shape(),
              /*minor_to_major_only=*/true)) {
        const HloInstruction* body_param = body->parameter_instruction(0);
        const HloInstruction* body_root = body->root_instruction();
        Shape unified_param_shape =
            final_body_layout.parameter_layout(0).shape();
        const Shape& curr_result_shape =
            final_body_layout.result_layout().shape();
        auto forwarded_param_index =
            [&](const ShapeIndex& idx) -> std::optional<ShapeIndex> {
          if (!ShapeUtil::IndexIsValid(body_root->shape(), idx)) {
            return std::nullopt;
          }
          const auto& vals =
              dataflow_analysis_->GetValueSet(body_root, idx).values();
          if (vals.size() == 1 && vals[0]->instruction() == body_param) {
            return vals[0]->index();
          }
          return std::nullopt;
        };
        absl::flat_hash_map<ShapeIndex, Layout> resolved_layouts;
        ShapeUtil::ForEachMutableSubshape(
            &unified_param_shape, [&](Shape* subshape, const ShapeIndex& idx) {
              if (!subshape->IsArray() ||
                  !ShapeUtil::IndexIsValid(curr_result_shape, idx)) {
                return;
              }
              auto it = resolved_layouts.find(idx);
              if (it != resolved_layouts.end()) {
                *subshape->mutable_layout() = it->second;
                return;
              }
              std::vector<ShapeIndex> chain;
              absl::flat_hash_set<ShapeIndex> seen;
              ShapeIndex curr = idx;
              Layout target = subshape->layout();
              while (true) {
                if (auto res_it = resolved_layouts.find(curr);
                    res_it != resolved_layouts.end()) {
                  target = res_it->second;
                  break;
                }
                if (!seen.insert(curr).second) {
                  target =
                      ShapeUtil::GetSubshape(
                          final_body_layout.parameter_layout(0).shape(), curr)
                          .layout();
                  break;
                }
                chain.push_back(curr);
                std::optional<ShapeIndex> next = forwarded_param_index(curr);
                if (!next.has_value()) {
                  const Shape& term_res =
                      ShapeUtil::GetSubshape(curr_result_shape, curr);
                  if (term_res.IsArray() &&
                      LayoutUtil::HasMinorToMajorSetInLayout(term_res)) {
                    target = term_res.layout();
                  }
                  break;
                }
                curr = *next;
              }
              for (const ShapeIndex& visited : chain) {
                resolved_layouts.emplace(visited, target);
              }
              *subshape->mutable_layout() = target;
            });
        while_override_counts.clear();
        ABSL_RETURN_IF_ERROR(
            sync_while_subcomputation(body, ShapeLayout(unified_param_shape)));
        final_body_layout = body_constraints->computation_layout();
        if (!final_body_layout.parameter_layout(0).MatchesLayoutInShape(
                final_body_layout.result_layout().shape(),
                /*minor_to_major_only=*/true)) {
          *final_body_layout.mutable_result_layout() =
              final_body_layout.parameter_layout(0);
          sync_priority =
              std::max(sync_priority,
                       MaxBufferPriorityAt(body->root_instruction())) +
              1;
          ABSL_RETURN_IF_ERROR(pin_copy_disabled_root());
          *final_body_layout.mutable_result_layout() =
              final_body_layout.parameter_layout(0);
        }
      }
    }
  }
  body_constraints->mutable_computation_constraint()->ResetComputationLayout(
      final_body_layout,
      std::max(sync_priority,
               body_constraints->computation_constraint().priority()),
      /*prop_result_layout=*/true);

  ShapeLayout converged_layout = final_body_layout.parameter_layout(0);
  ABSL_RETURN_IF_ERROR(ResetMemorySpaceInLayout(converged_layout));
  ABSL_RETURN_IF_ERROR(sync_while_subcomputation(condition, converged_layout));

  sync_priority = std::max(sync_priority, MaxBufferPriorityAt(instruction));
  ABSL_RETURN_IF_ERROR(SetSubcomputationOperandLayout(
      converged_layout, instruction, 0, sync_priority));
  return EnforceInstructionLayout(converged_layout.shape(), instruction,
                                  /*dfs=*/true, /*allow_alias=*/false,
                                  sync_priority);
}

namespace {

int64_t FindLargestConditionalBranch(const HloInstruction* conditional) {
  int64_t largest_branch = -1;
  int64_t largest_instruction_count = 0;
  for (int64_t j = 0; j < conditional->branch_count(); ++j) {
    const int64_t instruction_count =
        conditional->branch_computation(j)->instruction_count();
    if (instruction_count > largest_instruction_count &&
        !ShapeUtil::IsEmptyTuple(conditional->operand(j + 1)->shape())) {
      largest_branch = j;
      largest_instruction_count = instruction_count;
    }
  }
  return largest_branch == -1 ? 0 : largest_branch;
}

}  // namespace

absl::Status LayoutAssignment::AddConditionalConstraints(
    HloInstruction* instruction) {
  // Wait until every branch has a calculated or explicitly constrained
  // ComputationLayout before comparing branch result layouts against the
  // preferred branch.
  for (int j = 0; j < instruction->branch_count(); ++j) {
    if (!HasConstrainedComputationLayout(instruction->branch_computation(j))) {
      return absl::OkStatus();
    }
  }
  const int64_t largest_branch = FindLargestConditionalBranch(instruction);
  ShapeLayout best_result_layout =
      computation_constraints(instruction->branch_computation(largest_branch))
          .computation_layout()
          .result_layout();
  ABSL_RETURN_IF_ERROR(ResetMemorySpaceInLayout(best_result_layout));
  for (int64_t k = 0; k < instruction->branch_count(); ++k) {
    HloComputation* branch_comp = instruction->branch_computation(k);
    TF_RET_CHECK(branch_comp->num_parameters() == 1);
    LayoutConstraints* branch_constraints =
        mutable_computation_constraints(branch_comp);
    if (!branch_constraints->computation_layout()
             .result_layout()
             .MatchesLayoutInShape(best_result_layout.shape(),
                                   /*minor_to_major_only=*/true)) {
      pinned_result_computations_.insert(branch_comp);
      const int64_t reset_priority =
          current_priority_ + kSubcomputationPriorityBoost;
      branch_constraints->SetResultLayout(this, best_result_layout.shape(),
                                          reset_priority);
      ABSL_RETURN_IF_ERROR(ConstrainOrOverrideShapeBuffers(
          branch_comp->root_instruction(), best_result_layout.shape(),
          reset_priority, instruction, /*override_counts=*/nullptr,
          /*changed=*/nullptr, branch_comp));
      ABSL_RETURN_IF_ERROR(PropagateConstraints());
      CalculateComputationLayout(branch_constraints);
    }
    ABSL_RETURN_IF_ERROR(SetSubcomputationOperandLayout(
        branch_constraints->computation_layout().parameter_layout(0),
        instruction, k + 1, current_priority_));
  }
  const int64_t result_priority = MaxBufferPriorityAt(instruction);
  return EnforceInstructionLayout(best_result_layout.shape(), instruction,
                                  /*dfs=*/true, /*allow_alias=*/false,
                                  result_priority);
}

namespace {

Shape BuildAsyncProducerResultConstraintShape(
    const HloInstruction* async_op, const ShapeLayout& async_result_layout) {
  Shape out_shape = async_op->shape();
  LayoutUtil::ClearLayout(&out_shape);
  const Shape& result_shape = async_result_layout.shape();
  Shape* bound_output = ShapeUtil::GetMutableSubshape(&out_shape, {1});
  ShapeUtil::ForEachMutableSubshape(
      bound_output, [&](Shape* subshape, const ShapeIndex& sub_index) {
        if (!subshape->IsArray() ||
            !ShapeUtil::IndexIsValid(result_shape, sub_index)) {
          return;
        }
        const Shape& src_sub = ShapeUtil::GetSubshape(result_shape, sub_index);
        if (ShapeUtil::Compatible(*subshape, src_sub) &&
            LayoutUtil::HasMinorToMajorSetInLayout(src_sub)) {
          *subshape->mutable_layout() = src_sub.layout();
          subshape->mutable_layout()->set_memory_space(
              Layout::kDefaultMemorySpace);
        }
      });
  return out_shape;
}

}  // namespace

absl::Status LayoutAssignment::AddAsyncProducerConstraints(
    HloInstruction* instruction, bool elevate_result_priority) {
  HloComputation* async_comp = instruction->async_wrapped_computation();
  if (async_comp == nullptr || !HasConstrainedComputationLayout(async_comp)) {
    return absl::OkStatus();
  }
  int64_t first_op = 0;
  int64_t first_param = 0;
  if (instruction->opcode() == HloOpcode::kAsyncUpdate) {
    if (instruction->operand_count() < 1 ||
        !instruction->operand(0)->shape().IsTuple() ||
        instruction->operand(0)->shape().tuple_shapes().empty() ||
        !instruction->operand(0)->shape().tuple_shapes(0).IsTuple()) {
      return absl::OkStatus();
    }
    first_op = 1;
    first_param =
        instruction->operand(0)->shape().tuple_shapes(0).tuple_shapes().size();
  }
  const LayoutConstraints& async_constraint =
      computation_constraints(async_comp);
  const ComputationLayout& async_layout = async_constraint.computation_layout();
  for (int64_t i = first_op; i < instruction->operand_count(); ++i) {
    const int64_t param_idx = first_param + (i - first_op);
    if (param_idx < async_layout.parameter_count() &&
        async_layout.parameter_layout(param_idx).MinorToMajorInLayoutIsSet()) {
      ABSL_RETURN_IF_ERROR(SetSubcomputationOperandLayout(
          async_layout.parameter_layout(param_idx), instruction, i,
          current_priority_));
    }
  }
  if (async_layout.result_layout().AnyMinorToMajorInLayoutIsSet() &&
      instruction->shape().IsTuple() &&
      instruction->shape().tuple_shapes().size() > 1) {
    Shape result_tuple_constraint_shape =
        BuildAsyncProducerResultConstraintShape(instruction,
                                                async_layout.result_layout());
    const bool mandatory =
        async_constraint.computation_constraint().result_layout_is_set();
    const HloInstruction* done = instruction->async_chain_done();
    const bool has_async_done =
        done != nullptr && done->parent() == instruction->parent();
    const bool elevate =
        mandatory && (elevate_result_priority || !has_async_done);
    const int64_t result_priority =
        has_async_done && !elevate_result_priority
            ? current_priority_
            : std::max(current_priority_,
                       async_constraint.computation_constraint().priority());
    ABSL_RETURN_IF_ERROR(SetInstructionLayout(
        result_tuple_constraint_shape, instruction, mandatory,
        /*dfs=*/true, /*allow_alias=*/true, result_priority,
        /*elevate_mandatory_priority=*/elevate));
  }
  return absl::OkStatus();
}

absl::Status LayoutAssignment::AddAsyncDoneConstraints(
    HloInstruction* instruction, LayoutConstraints* constraints) {
  HloComputation* async_comp = instruction->async_wrapped_computation();
  if (async_comp == nullptr) {
    if (HloInstruction* start = instruction->async_chain_start()) {
      async_comp = start->async_wrapped_computation();
    }
  }
  if (async_comp == nullptr || !HasConstrainedComputationLayout(async_comp)) {
    return absl::OkStatus();
  }
  LayoutConstraints* async_constraint =
      mutable_computation_constraints(async_comp);
  ComputationLayout async_layout = async_constraint->computation_layout();
  bool reset_needed = false;
  if (!IsProtectedAsyncComputation(async_comp) &&
      async_comp->caller_instructions(HloOpcode::kAsyncStart).size() == 1) {
    Shape merged = async_layout.result_layout().shape();
    const bool use_entry_result =
        constraints->computation()->IsEntryComputation() &&
        instruction == constraints->computation()->root_instruction() &&
        entry_computation_layout_->result_layout()
            .AnyMinorToMajorInLayoutIsSet();
    const bool has_async_result =
        async_layout.result_layout().AnyMinorToMajorInLayoutIsSet();
    ShapeUtil::ForEachMutableSubshape(&merged, [&](Shape* subshape,
                                                   const ShapeIndex& index) {
      if (!subshape->IsArray()) {
        return;
      }
      if (!LayoutUtil::HasMinorToMajorSetInLayout(*subshape)) {
        if (const BufferLayoutConstraint* root_c = GetConstrainedLayoutAtIndex(
                async_comp->root_instruction(), index)) {
          *subshape->mutable_layout() = root_c->layout();
        }
      }
      if (use_entry_result) {
        const Shape& entry_sub = ShapeUtil::GetSubshape(
            entry_computation_layout_->result_layout().shape(), index);
        if (LayoutUtil::HasMinorToMajorSetInLayout(entry_sub)) {
          *subshape->mutable_layout() = entry_sub.layout();
        }
      } else if (has_async_result) {
        if (const BufferLayoutConstraint* done_c =
                GetConstrainedLayoutAtIndex(instruction, index)) {
          *subshape->mutable_layout() = done_c->layout();
        }
      }
      if (subshape->has_layout()) {
        subshape->mutable_layout()->set_memory_space(
            Layout::kDefaultMemorySpace);
      }
    });

    ShapeLayout merged_layout(merged);
    if (merged_layout.MinorToMajorInLayoutIsSet() &&
        !async_layout.result_layout().MatchesLayoutInShape(
            merged, /*minor_to_major_only=*/true)) {
      const int64_t override_priority =
          current_priority_ + kSubcomputationPriorityBoost;
      bool any_overridden = false;
      ABSL_RETURN_IF_ERROR(ConstrainOrOverrideShapeBuffers(
          async_comp->root_instruction(), merged, override_priority,
          instruction, /*override_counts=*/nullptr, &any_overridden,
          async_comp));
      if (any_overridden) {
        ABSL_RETURN_IF_ERROR(PropagateConstraints());
        CalculateComputationLayout(async_constraint);
        async_layout = async_constraint->computation_layout();
        reset_needed = true;
      }
      if (!async_layout.result_layout().MatchesLayoutInShape(
              merged, /*minor_to_major_only=*/true) &&
          !async_comp->IsRestrictedAsyncComputation()) {
        *async_layout.mutable_result_layout() = merged_layout;
        pinned_result_computations_.insert(async_comp);
        reset_needed = true;
      }
    }
  }

  std::vector<HloInstruction*> chain_producers;
  if (HloInstruction* start = instruction->async_chain_start();
      start != nullptr) {
    for (HloAsyncInstruction* member :
         Cast<HloAsyncInstruction>(start)->GetAsyncChain()) {
      if ((member->opcode() == HloOpcode::kAsyncStart ||
           member->opcode() == HloOpcode::kAsyncUpdate) &&
          IsComputationIncluded(member->parent())) {
        chain_producers.push_back(member);
      }
    }
  }
  if (reset_needed) {
    int64_t reset_priority = MaxBufferPriorityAt(instruction);
    for (HloInstruction* producer : chain_producers) {
      reset_priority = std::max(reset_priority, MaxBufferPriorityAt(producer));
    }
    async_constraint->mutable_computation_constraint()->ResetComputationLayout(
        async_layout, reset_priority, /*prop_result_layout=*/true);
  }
  const bool result_is_set =
      async_constraint->computation_constraint().result_layout_is_set();
  if (result_is_set) {
    for (HloInstruction* producer : chain_producers) {
      ABSL_RETURN_IF_ERROR(AddAsyncProducerConstraints(
          producer, /*elevate_result_priority=*/true));
    }
  }
  if (async_layout.result_layout().MinorToMajorInLayoutIsSet()) {
    // Require the caller result buffer to match the wrapped async interface.
    ShapeLayout done_result = async_layout.result_layout();
    ABSL_RETURN_IF_ERROR(ResetMemorySpaceInLayout(done_result));
    const int64_t done_priority =
        std::max(current_priority_,
                 async_constraint->computation_constraint().priority());
    ABSL_RETURN_IF_ERROR(
        SetInstructionLayout(done_result.shape(), instruction, result_is_set,
                             /*dfs=*/true, /*allow_alias=*/true, done_priority,
                             /*elevate_mandatory_priority=*/result_is_set));
  }
  return absl::OkStatus();
}

absl::Status LayoutAssignment::AddSubcomputationLayoutConstraints(
    LayoutConstraints* constraints) {
  for (auto* instruction : constraints->computation()->instructions()) {
    switch (instruction->opcode()) {
      case HloOpcode::kCall:
        ABSL_RETURN_IF_ERROR(AddCallConstraints(instruction));
        break;
      case HloOpcode::kWhile:
        ABSL_RETURN_IF_ERROR(AddWhileConstraints(instruction));
        break;
      case HloOpcode::kConditional:
        ABSL_RETURN_IF_ERROR(AddConditionalConstraints(instruction));
        break;
      case HloOpcode::kAsyncStart:
      case HloOpcode::kAsyncUpdate:
        ABSL_RETURN_IF_ERROR(AddAsyncProducerConstraints(instruction));
        break;
      case HloOpcode::kAsyncDone:
        ABSL_RETURN_IF_ERROR(AddAsyncDoneConstraints(instruction, constraints));
        break;
      default:
        break;
    }
  }
  return absl::OkStatus();
}

void LayoutAssignment::AddComputationResultLayoutConstraints(
    LayoutConstraints* constraints) {
  if (constraints->computation()->IsEntryComputation() &&
      entry_computation_layout_->result_layout()
          .AnyMinorToMajorInLayoutIsSet()) {
    const ShapeLayout* result_layout = constraints->ResultLayout();
    if (result_layout != nullptr) {
      VLOG(2) << "Setting computation result layout.\n";
      PushAddedConstraints(&constraints->computation_constraint());
    } else {
      VLOG(2) << "Computation result layout is not set.\n";
    }
  }
}

absl::Status LayoutAssignment::AddMandatoryConstraints(
    LayoutConstraints* constraints) {
  VLOG(2) << "Adding mandatory layout constraints to computation "
          << constraints->computation()->name();

  // Constrain instructions with preexisting or fixed layouts.
  ABSL_RETURN_IF_ERROR(AddInstructionLayoutConstraints(constraints));

  // Enqueue the entry computation result layout constraint when present.
  AddComputationResultLayoutConstraints(constraints);

  VLOG(4) << "Done adding mandatory constraints.";
  return absl::OkStatus();
}

namespace {

bool LayoutsInShapesEqual(const Shape& lhs, const Shape& rhs) {
  if (!lhs.has_layout() && !rhs.has_layout()) {
    return true;
  }
  CHECK(lhs.has_layout() && rhs.has_layout());
  return Layout::Equal().MinorToMajorOnly()(lhs.layout(), rhs.layout());
}

// Operands of layout-constrained custom calls must match the expected
// constrained layouts.
absl::Status CheckCustomCallLayout(HloInstruction* instruction) {
  if (IsLayoutConstrainedCustomCall(instruction) &&
      !instruction->IsCustomCall("LayoutConstraint")) {
    const HloCustomCallInstruction* custom_call =
        DynCast<HloCustomCallInstruction>(instruction);
    for (int64_t i = 0; i < custom_call->operand_count(); ++i) {
      TF_RET_CHECK(
          LayoutsInShapesEqual(custom_call->operand(i)->shape(),
                               custom_call->operand_shapes_with_layout()[i]));
    }
  }
  return absl::OkStatus();
}

// The layout of a parameter must match the respective layout in the
// computation's ComputationLayout.
absl::Status CheckParameterLayout(HloInstruction* parameter,
                                  const ComputationLayout& computation_layout) {
  const ShapeLayout& parameter_layout =
      computation_layout.parameter_layout(parameter->parameter_number());
  return ShapeUtil::ForEachSubshapeWithStatus(
      parameter_layout.shape(),
      [&](const Shape& subshape,
          const ShapeIndex& shape_index) -> absl::Status {
        if (!ShapeUtil::IsLeafIndex(parameter_layout.shape(), shape_index) ||
            !subshape.has_layout()) {
          return absl::OkStatus();
        }
        if (!Shape::Equal().MinorToMajorOnlyInLayout().IgnoreDynamicDimension()(
                subshape,
                ShapeUtil::GetSubshape(parameter->shape(), shape_index))) {
          return Internal(
              "parameter instruction %s does not match layout of computation "
              "shape: %s",
              parameter->ToString(), parameter_layout.ToString());
        }
        return absl::OkStatus();
      });
}

// The layout of a constant instruction must match the layout of its literal.
absl::Status CheckConstantLayout(HloInstruction* constant) {
  if (Cast<HloConstantInstruction>(constant)->HasLiteral() &&
      !Shape::Equal().IgnoreDynamicDimension().MinorToMajorOnlyInLayout()(
          constant->literal().shape(), constant->shape())) {
    return Internal(
        "constant instruction %s does not match the layout of its literal %s",
        constant->ToString(),
        ShapeUtil::HumanStringWithLayout(constant->literal().shape()));
  }
  return absl::OkStatus();
}

Layout GetBroadcastLayoutFromOutput(const Layout& layout,
                                    const HloInstruction* hlo) {
  CHECK_EQ(hlo->opcode(), HloOpcode::kBroadcast);
  Shape shape = hlo->shape();
  *shape.mutable_layout() = layout;
  shape = ShapeUtil::FilterDimensions(
      [&](int64_t dim) {
        return absl::c_linear_search(hlo->dimensions(), dim);
      },
      shape);
  return shape.layout();
}

absl::Status CheckBroadcastLayout(HloInstruction* broadcast) {
  CHECK_EQ(broadcast->opcode(), HloOpcode::kBroadcast);
  Shape shape = ShapeUtil::FilterDimensions(
      [&](int64_t dim) {
        return absl::c_linear_search(broadcast->dimensions(), dim);
      },
      broadcast->shape());
  if (!LayoutsInShapesEqual(shape, broadcast->operand(0)->shape())) {
    return Internal(
        "broadcast instruction %s does not match the layout of its operand %s",
        broadcast->ToString(), broadcast->operand(0)->ToString());
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<HloInstruction*> LayoutAssignment::CreateCopyWithNewLayout(
    const Shape& shape_with_layout, HloInstruction* instruction) {
  TF_RET_CHECK(LayoutUtil::HasLayout(shape_with_layout));
  DCHECK(ShapeUtil::Compatible(shape_with_layout, instruction->shape()))
      << ShapeUtil::HumanString(shape_with_layout) << " "
      << ShapeUtil::HumanString(instruction->shape())
      << " instruction: " << instruction->ToString();

  if (instruction->shape().IsTuple()) {
    // Copy tuple elements which have differing layouts.
    std::vector<HloInstruction*> element_copies;
    for (int64_t i = 0; i < ShapeUtil::TupleElementCount(instruction->shape());
         ++i) {
      const Shape& target_shape =
          ShapeUtil::GetSubshape(shape_with_layout, {i});
      const Shape& instr_shape =
          ShapeUtil::GetSubshape(instruction->shape(), {i});
      HloInstruction* gte = instruction->parent()->AddInstruction(
          HloInstruction::CreateGetTupleElement(instr_shape, instruction, i));

      if (Shape::Equal().MinorToMajorOnlyInLayout()(target_shape,
                                                    instr_shape)) {
        // Shapes and layouts are equal, no need to copy.
        element_copies.push_back(gte);
      } else {
        SetupCopiedInstruction(*instruction, gte, {i});
        // Recurse to copy each element.
        ABSL_ASSIGN_OR_RETURN(HloInstruction * element_copy,
                              CreateCopyWithNewLayout(target_shape, gte));
        element_copies.push_back(element_copy);
      }
    }
    // Gather element copies into a tuple with a new Tuple instruction.
    HloInstruction* tuple_copy = instruction->parent()->AddInstruction(
        HloInstruction::CreateTuple(element_copies));
    SetupCopiedInstruction(*instruction, tuple_copy, {});
    LayoutUtil::ClearLayout(tuple_copy->mutable_shape());
    ABSL_RETURN_IF_ERROR(LayoutUtil::CopyLayoutBetweenShapes(
        shape_with_layout, tuple_copy->mutable_shape()));
    return tuple_copy;
  }
  if (instruction->shape().IsArray()) {
    HloInstruction* copy =
        instruction->parent()->AddInstruction(HloInstruction::CreateUnary(
            instruction->shape(), HloOpcode::kCopy, instruction));
    SetupCopiedInstruction(*instruction, copy, {});
    LayoutUtil::ClearLayout(copy->mutable_shape());
    ABSL_RETURN_IF_ERROR(LayoutUtil::CopyLayoutBetweenShapes(
        shape_with_layout, copy->mutable_shape()));

    return copy;
  }

  return FailedPrecondition(
      "Can only copy array and tuple shaped instructions");
}

// Creates a copy of the given operand if the operand's layout does not match
// the given layout. This copy replaces the use in the given instruction. Tuple
// operands are copied element by element.
absl::Status LayoutAssignment::CopyOperandIfLayoutsDiffer(
    const ShapeLayout& operand_layout, HloInstruction* instruction,
    int64_t operand_no) {
  HloInstruction* operand = instruction->mutable_operand(operand_no);
  TF_RET_CHECK(operand_layout.MinorToMajorInLayoutIsSet());
  TF_RET_CHECK(LayoutUtil::HasLayout(operand->shape()));

  if (Shape::Equal().MinorToMajorOnlyInLayout()(operand_layout.shape(),
                                                operand->shape())) {
    VLOG(2) << "Operand " << operand->ToString() << " layout matches in "
            << instruction->ToString();
    // Operand layout already matches our constraint. Nothing to do.
    return absl::OkStatus();
  }
  VLOG(2) << "Operand " << operand->ToString() << " layout does not match "
          << operand_layout.ToString() << " in " << instruction->ToString();

  // If the operand is only used by a conditional, do the copy inside the branch
  // to avoid overhead for other branches.
  if (instruction->opcode() == HloOpcode::kConditional && operand_no > 0 &&
      instruction->operand(operand_no)->user_count() == 1 &&
      instruction->branch_computation(operand_no - 1)
              ->caller_instructions()
              .size() == 1 &&
      absl::c_count(instruction->branch_computations(),
                    instruction->branch_computation(operand_no - 1)) == 1) {
    auto branch_comp = instruction->branch_computation(operand_no - 1);
    auto param = branch_comp->parameter_instruction(0);
    *param->mutable_shape() = operand->shape();
    auto param_users = param->users();
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * param_copy,
        CreateCopyWithNewLayout(operand_layout.shape(), param));
    for (auto user : param_users) {
      ABSL_RETURN_IF_ERROR(
          param->ReplaceUseWithDifferentShape(user, param_copy));
    }
    VLOG(2) << "New copy of " << operand->ToString() << " is "
            << param_copy->ToString();
    if (param == branch_comp->root_instruction()) {
      branch_comp->set_root_instruction(param_copy,
                                        /*accept_different_shape=*/true);
    }

    ComputationLayout computed_computation_layout(
        branch_comp->ComputeProgramShape(),
        /*ignore_layouts=*/false);
    mutable_computation_constraints(branch_comp)
        ->mutable_computation_constraint()
        ->ResetComputationLayout(computed_computation_layout,
                                 current_priority_ + 1,
                                 /* prop_result_layout=*/false);
    return absl::OkStatus();
  }

  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * operand_copy,
      CreateCopyWithNewLayout(operand_layout.shape(), operand));

  VLOG(4) << "New copy of " << operand->ToString() << " is "
          << operand_copy->ToString();
  return instruction->ReplaceOperandWith(operand_no, operand_copy);
}

void LayoutAssignment::SetupCopiedInstruction(const HloInstruction& instruction,
                                              HloInstruction* copy,
                                              const ShapeIndex& index) {
  if (instruction.has_sharding()) {
    // If the index is empty, we want to copy the whole sharding, in case the
    // sharding is a tuple sharding.
    HloSharding sharding =
        !index.empty() && instruction.sharding().IsTuple()
            ? instruction.sharding().GetSubSharding(instruction.shape(), index)
            : instruction.sharding();
    // We propagate the sharding to the copied instruction only if it is a
    // special sharding, like tiled ones.
    // Otherwise it is preferable to leave the new instruction without device,
    // and let the automatic device placer to choose the best location.
    auto device = sharding.UniqueDevice();
    if (!device || HloSharding::IsReservedDevice(*device)) {
      copy->set_sharding(sharding);
    }
  }
  copy->set_metadata(instruction.metadata());
  copy->set_frontend_attributes(instruction.frontend_attributes());
}

absl::Status LayoutAssignment::CheckLayouts(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // Run dataflow analysis with propagate_through_control_flow=true so HloValue
  // positions span while, conditional, and optimization barrier boundaries and
  // the per HloValue layout check below verifies layout agreement across them.
  ABSL_ASSIGN_OR_RETURN(auto dataflow_analysis,
                        HloDataflowAnalysis::Run(
                            *module, /*ssa_form=*/false,
                            /*bitcast_defines_value=*/false, execution_threads,
                            /*propagate_through_calls=*/false,
                            /*precompute_uses=*/std::nullopt,
                            /*propagate_through_control_flow=*/true));
  for (auto* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (auto* instruction : computation->instructions()) {
      // Verify every instruction has a layout and the layout is valid for the
      // shape.
      TF_RET_CHECK(LayoutUtil::HasLayout(instruction->shape()));
      ABSL_RETURN_IF_ERROR(ShapeUtil::ValidateShape(instruction->shape()));

      // Use dataflow analysis to verify that every subshape element in the
      // output of the instruction matches the layout of the HloValue
      // which could be the source of the subshape value.
      const InstructionValueSet& value_set_tree =
          dataflow_analysis->GetInstructionValueSet(instruction);
      ABSL_RETURN_IF_ERROR(value_set_tree.ForEachElementWithStatus(
          [&instruction](ShapeIndex index,
                         const HloValueSet& value_set) -> absl::Status {
            if (ShapeUtil::IsLeafIndex(instruction->shape(), index)) {
              const Shape& instruction_subshape =
                  ShapeUtil::GetSubshape(instruction->shape(), index);
              for (const HloValue* buffer : value_set.values()) {
                if (!Shape::Equal()
                         .IgnoreDynamicDimension()
                         .IgnoreBuffer()
                         .MinorToMajorOnlyInLayout()(instruction_subshape,
                                                     buffer->shape())) {
                  return Internal(
                      "Layout of instruction %s at index {%s} does not match "
                      "source HloValue %s: %s vs %s",
                      instruction->name(), absl::StrJoin(index, ","),
                      buffer->ToString(),
                      ShapeUtil::HumanStringWithLayout(instruction_subshape),
                      ShapeUtil::HumanStringWithLayout(buffer->shape()));
                }
              }
            }
            return absl::OkStatus();
          }));

      // Verify instructions that have special layout constraints.
      ABSL_RETURN_IF_ERROR(ForEachCallBoundaryWithStatus(
          instruction,
          [&](const HloCallBoundary& boundary) -> absl::Status {
            if (instruction->opcode() == HloOpcode::kAsyncStart ||
                instruction->opcode() == HloOpcode::kAsyncUpdate) {
              return absl::OkStatus();
            }
            TF_RET_CHECK(boundary.callee->num_parameters() ==
                         boundary.caller_operands.size());
            if (instruction->opcode() == HloOpcode::kFusion) {
              for (int64_t i = 0; i < boundary.num_parameters(); ++i) {
                TF_RET_CHECK(
                    LayoutsInShapesEqual(boundary.callee_parameter(i)->shape(),
                                         boundary.caller_operand(i)->shape()));
              }
              TF_RET_CHECK(LayoutsInShapesEqual(
                  instruction->shape(), boundary.callee_root()->shape()));
              return absl::OkStatus();
            }
            const ComputationLayout& callee_layout =
                computation_constraints(boundary.callee).computation_layout();
            for (int64_t i = 0; i < boundary.num_parameters(); ++i) {
              TF_RET_CHECK(
                  callee_layout.parameter_layout(i).MatchesLayoutInShape(
                      boundary.caller_operand(i)->shape(),
                      /*minor_to_major_only=*/true));
            }
            if (boundary.root_feeds_callsite) {
              TF_RET_CHECK(callee_layout.result_layout().MatchesLayoutInShape(
                  instruction->shape(),
                  /*minor_to_major_only=*/true));
              TF_RET_CHECK(callee_layout.result_layout().MatchesLayoutInShape(
                  boundary.callee_root()->shape(),
                  /*minor_to_major_only=*/true));
            }
            return absl::OkStatus();
          },
          HloCallBoundaryOptions(/*include_calls_in=*/true,
                                 /*include_control_flow_in=*/true,
                                 /*include_fusions_in=*/true,
                                 /*include_associative_scans_in=*/false,
                                 &execution_threads)));
      switch (instruction->opcode()) {
        case HloOpcode::kCustomCall:
          ABSL_RETURN_IF_ERROR(CheckCustomCallLayout(instruction));
          break;
        case HloOpcode::kParameter:
          ABSL_RETURN_IF_ERROR(CheckParameterLayout(
              instruction, computation_constraints(instruction->parent())
                               .computation_layout()));
          break;
        case HloOpcode::kBroadcast:
          ABSL_RETURN_IF_ERROR(CheckBroadcastLayout(instruction));
          break;
        case HloOpcode::kConstant:
          ABSL_RETURN_IF_ERROR(CheckConstantLayout(instruction));
          break;
        default:
          break;
      }
      if (!InstructionCanChangeLayoutInstance(instruction) &&
          instruction->shape().IsArray() &&
          instruction->shape().dimensions().size() > 1) {
        for (int64_t operand_no = 0; operand_no < instruction->operand_count();
             ++operand_no) {
          const HloInstruction* operand = instruction->operand(operand_no);
          if (operand->shape().IsArray() &&
              operand->shape().dimensions().size() ==
                  instruction->shape().dimensions().size()) {
            TF_RET_CHECK(
                LayoutsInShapesEqual(operand->shape(), instruction->shape()))
                << "Operand " << operand_no << " of " << instruction->ToString()
                << " has different layout from output: "
                << ShapeUtil::HumanStringWithLayout(operand->shape()) << " vs "
                << ShapeUtil::HumanStringWithLayout(instruction->shape());
          }
        }
      }
    }
  }
  // Finally verify the result layout, if set, matches the layout of the entry
  // computation root.
  const ShapeLayout& result_layout =
      FindOrDie(computation_layouts_, module->entry_computation())
          ->computation_layout()
          .result_layout();
  if (result_layout.MinorToMajorInLayoutIsSet()) {
    TF_RET_CHECK(
        Shape::Equal().IgnoreDynamicDimension().MinorToMajorOnlyInLayout()(
            module->result_shape(), result_layout.shape()));
  }
  return absl::OkStatus();
}

LayoutAssignment::LayoutAssignment(ComputationLayout* entry_computation_layout)
    : HloDataflowPropagation(
          /*dataflow_analysis=*/nullptr,
          HloCallBoundaryOptions(/*include_calls_in=*/true,
                                 /*include_control_flow_in=*/true,
                                 /*include_fusions_in=*/false,
                                 /*include_associative_scans_in=*/false)),
      entry_computation_layout_(entry_computation_layout),
      saved_entry_computation_layout_(*entry_computation_layout) {
  VLOG(1) << "Entry computation layout given to layout assignment: "
          << entry_computation_layout_->ToString();
}

std::unique_ptr<Layout> LayoutAssignment::ChooseOperandLayoutFromOutputLayout(
    const Layout& output_layout, const HloInstruction* instruction,
    int64_t operand_no) {
  const HloInstruction* operand = instruction->operand(operand_no);
  CHECK(instruction->shape().IsArray());
  CHECK(operand->shape().IsArray());
  if (!ShapeUtil::IsScalar(operand->shape()) &&
      operand->shape().dimensions().size() ==
          instruction->shape().dimensions().size() &&
      !InstructionCanChangeLayoutInstance(instruction)) {
    // Propagate the result layout to the operand layout if the instruction
    // requires the same layout out for the result and the operand.
    //
    // For elementwise operations, using the same layout for the operands and
    // the result also has the following benefits:
    // 1) the elementwise operation can reuse its operand's buffer, and
    // 2) the input and output elements can reuse the same linear index.
    return std::make_unique<Layout>(output_layout);
  }

  if (instruction->opcode() == HloOpcode::kReshape) {
    // Prefer the operand layout that makes the reshape a bitcast. If any
    // dimension bound is 1 in the operand shape, there may be several such
    // layouts. So if 'output_layout' is the default layout, try if the
    // reshape is a bitcast when using the same layout. This may avoid copy
    // operations. For similar reasons, if the operand and output have the same
    // rank, try to match the operand's layout to the output.
    if (ShapeUtil::TrueNumDimensions(operand->shape()) == 1 &&
        ShapeUtil::TrueNumDimensions(instruction->shape()) == 1) {
      // Don't assign a layout in case of R1 -> effective R1 reshape.
      return nullptr;
    }

    const Shape& output_shape = instruction->shape();
    Shape output_shape_with_layout = ShapeUtil::MakeShapeWithDenseLayout(
        output_shape.element_type(), output_shape.dimensions(),
        LayoutUtil::MinorToMajor(output_layout));
    Shape operand_shape = operand->shape();
    *operand_shape.mutable_layout() =
        LayoutUtil::GetDefaultLayoutForShape(operand_shape);
    auto aligned_operand_shape =
        ShapeUtil::AlignLayouts(output_shape_with_layout, operand_shape);
    if (aligned_operand_shape) {
      auto operand_layout = aligned_operand_shape.value().layout();
      CHECK_OK(
          LayoutUtil::ValidateLayoutForShape(operand_layout, operand_shape));
      return std::make_unique<Layout>(operand_layout);
    }
  }

  if (instruction->opcode() == HloOpcode::kTranspose) {
    // Pick the operand layout that makes the transpose a bitcast.
    int64_t rank = instruction->shape().dimensions().size();
    std::vector<int64_t> new_minor_to_major(rank);
    for (int64_t i = 0; i < rank; ++i) {
      int64_t output_dim = LayoutUtil::Minor(output_layout, i);
      int64_t operand_dim = instruction->dimensions(output_dim);
      new_minor_to_major[i] = operand_dim;
    }
    Layout operand_layout = LayoutUtil::MakeLayout(new_minor_to_major);
    CHECK_OK(
        LayoutUtil::ValidateLayoutForShape(operand_layout, operand->shape()));
    return std::make_unique<Layout>(operand_layout);
  }

  if (instruction->opcode() == HloOpcode::kReduce &&
      !instruction->shape().IsTuple() &&
      PropagateReductionLayoutToOperand(instruction)) {
    // Pick the operand layout that makes the reduce a row reduction.
    int64_t rank = instruction->shape().dimensions().size();
    int64_t operand_rank = instruction->operand(0)->shape().dimensions().size();
    std::vector<int64_t> new_minor_to_major;
    new_minor_to_major.reserve(operand_rank);
    new_minor_to_major.insert(new_minor_to_major.begin(),
                              instruction->dimensions().rbegin(),
                              instruction->dimensions().rend());
    std::vector<int64_t> output_to_operand_mapping(rank);
    absl::flat_hash_set<int64_t> reduction_dims(
        instruction->dimensions().begin(), instruction->dimensions().end());
    for (int64_t operand_dim = 0, output_dim = 0; operand_dim < operand_rank;
         ++operand_dim) {
      if (!reduction_dims.contains(operand_dim)) {
        output_to_operand_mapping[output_dim++] = operand_dim;
      }
    }
    for (int64_t i = 0; i < rank; ++i) {
      int64_t output_dim = LayoutUtil::Minor(output_layout, i);
      new_minor_to_major.push_back(output_to_operand_mapping[output_dim]);
    }
    Layout operand_layout = LayoutUtil::MakeLayout(new_minor_to_major);
    CHECK_OK(
        LayoutUtil::ValidateLayoutForShape(operand_layout, operand->shape()));
    return std::make_unique<Layout>(operand_layout);
  }

  return nullptr;
}

static Layout GetReduceLayoutFromOperand(const Layout& operand_layout,
                                         const HloInstruction* hlo) {
  CHECK_EQ(hlo->opcode(), HloOpcode::kReduce);
  Shape operand_shape = hlo->operand(0)->shape();
  *operand_shape.mutable_layout() = operand_layout;
  operand_shape = ShapeUtil::DeleteDimensions(hlo->dimensions(), operand_shape);
  return LayoutUtil::MakeLayout(operand_shape.layout().minor_to_major());
}

bool LayoutAssignment::CanOverrideOperandLayoutOnBufferOverride(
    const HloInstruction* user, int64_t operand_no, const Layout& new_layout,
    const Layout& existing_layout) {
  if (InstructionCanChangeLayoutInstance(user)) {
    return false;
  }
  if (user->opcode() == HloOpcode::kConcatenate) {
    const HloInstruction* operand = user->operand(operand_no);
    for (int64_t i = 0; i < user->operand_count(); ++i) {
      const HloInstruction* sibling = user->operand(i);
      if (sibling != operand &&
          sibling->shape().dimensions(user->concatenate_dimension()) >
              operand->shape().dimensions(user->concatenate_dimension())) {
        return false;
      }
    }
  }
  return true;
}

bool LayoutAssignment::OperandLayoutAlwaysPropagateForward(
    const HloInstruction* user) {
  switch (user->opcode()) {
    case HloOpcode::kReduce:
    case HloOpcode::kTranspose:
      return true;
    default:
      return !InstructionCanChangeLayoutInstance(user);
  }
}

bool LayoutAssignment::OperandLayoutAlwaysPropagateToSiblings(
    const HloInstruction* user) {
  switch (user->opcode()) {
    case HloOpcode::kReduce:
      return true;
    default:
      return !InstructionCanChangeLayoutInstance(user);
  }
}

std::unique_ptr<Layout> LayoutAssignment::ChooseOutputLayoutFromOperandLayout(
    const Layout& operand_layout, const HloInstruction* user,
    int64_t operand_no) {
  const HloInstruction* operand = user->operand(operand_no);

  // Enforce standard layout on variadic reduction output to avoid having two
  // inconsistent layouts.
  if (user->opcode() == HloOpcode::kReduce && user->shape().IsTuple()) {
    return std::make_unique<Layout>(
        GetReduceLayoutFromOperand(operand_layout, user));
  }

  CHECK(user->shape().IsArray() && operand->shape().IsArray())
      << "Fails on instruction: " << user->ToString();

  if (!ShapeUtil::IsScalar(operand->shape()) &&
      operand->shape().dimensions().size() ==
          user->shape().dimensions().size() &&
      !InstructionCanChangeLayoutInstance(user)) {
    // Assign users the same layout as the operand.
    return std::make_unique<Layout>(operand_layout);
  }

  if (user->opcode() == HloOpcode::kReshape) {
    // Prefer the user layout that makes the reshape an bitcast. If any
    // dimension bound is 1 in the user shape, there may be several such
    // layouts. So if 'operand_layout' is the default layout, try if the
    // reshape is a bitcast when using the same layout. This may avoid copy
    // operations. For similar reasons, if the operand and output have the same
    // rank, try to match the outputs's layout to the operand.
    if (ShapeUtil::TrueNumDimensions(operand->shape()) == 1 &&
        ShapeUtil::TrueNumDimensions(user->shape()) == 1) {
      // Don't assign a layout in case of R1 -> effective R1 reshape.
      return nullptr;
    }
    Shape operand_shape_with_layout = ShapeUtil::MakeShapeWithDenseLayout(
        operand->shape().element_type(), operand->shape().dimensions(),
        LayoutUtil::MinorToMajor(operand_layout));
    Shape output_shape = user->shape();
    *output_shape.mutable_layout() =
        LayoutUtil::GetDefaultLayoutForShape(output_shape);
    auto aligned_user_shape =
        ShapeUtil::AlignLayouts(operand_shape_with_layout, output_shape);
    if (aligned_user_shape) {
      auto user_layout = aligned_user_shape.value().layout();
      CHECK_OK(LayoutUtil::ValidateLayoutForShape(user_layout, output_shape));
      return std::make_unique<Layout>(user_layout);
    }
  }

  if (user->opcode() == HloOpcode::kTranspose) {
    // Pick the user layout that makes the transpose a bitcast.
    int64_t rank = user->shape().dimensions().size();
    std::vector<int64_t> new_minor_to_major(rank);
    auto inverse_dimensions = InversePermutation(user->dimensions());
    for (int64_t i = 0; i < rank; ++i) {
      int64_t operand_dim = LayoutUtil::Minor(operand_layout, i);
      int64_t user_dim = inverse_dimensions[operand_dim];
      new_minor_to_major[i] = user_dim;
    }
    Layout user_layout = LayoutUtil::MakeLayout(new_minor_to_major);
    CHECK_OK(LayoutUtil::ValidateLayoutForShape(user_layout, user->shape()));
    return std::make_unique<Layout>(user_layout);
  }

  return nullptr;
}

absl::Status LayoutAssignment::PropagateConstraints() {
  // Gathers all initial constraints in a worklist and propagates them in
  // depth-first order. DFS order seems to be better than BFS because a
  // constraint is propagated as far as possible before propagating unrelated
  // constraints which makes it less likely that conflicting constraints will be
  // propagated to instructions. However, we should experiment with other orders
  // too.
  std::deque<const LayoutConstraint*> worklist;

  // Lambda for moving newly added constraints to the worklist.
  auto add_new_constraints_to_worklist = [this, &worklist]() {
    // Add constraints to the front of the deque for DFS ordering.
    for (auto* constraint : ConsumeAddedConstraints()) {
      if (constraint->dfs()) {
        worklist.push_front(constraint);
      } else {
        VLOG(3) << "push back constraint for propagation : "
                << constraint->ToString();
        worklist.push_back(constraint);
      }
    }
  };
  add_new_constraints_to_worklist();

  auto constraints_for_computation =
      [this](const HloComputation* comp) -> LayoutConstraints* {
    return FindOrDie(computation_layouts_, comp).get();
  };

  std::deque<const BufferLayoutConstraint*> cross_comp_worklist;
  while (!worklist.empty() || !cross_comp_worklist.empty()) {
    if (worklist.empty()) {
      const BufferLayoutConstraint* buffer_constraint =
          cross_comp_worklist.front();
      cross_comp_worklist.pop_front();
      ABSL_RETURN_IF_ERROR(PropagateForValue(buffer_constraint->buffer()));
      add_new_constraints_to_worklist();
      continue;
    }
    const LayoutConstraint* layout_constraint = worklist.front();
    worklist.pop_front();
    VLOG(2) << "Propagating " << layout_constraint->ToString()
            << " to its neighbors with priority = "
            << layout_constraint->priority()
            << "; mandatory = " << layout_constraint->mandatory() << "\n";
    if (auto* buffer_constraint =
            dynamic_cast<const BufferLayoutConstraint*>(layout_constraint)) {
      LayoutConstraints* comp_constraints = constraints_for_computation(
          buffer_constraint->buffer().instruction()->parent());
      ABSL_RETURN_IF_ERROR(
          PropagateBufferConstraint(*buffer_constraint, comp_constraints));
      if (propagate_cross_computation_constraints_) {
        cross_comp_worklist.push_back(buffer_constraint);
      }
    } else if (auto* operand_constraint =
                   dynamic_cast<const OperandLayoutConstraint*>(
                       layout_constraint)) {
      LayoutConstraints* comp_constraints = constraints_for_computation(
          operand_constraint->instruction()->parent());
      ABSL_RETURN_IF_ERROR(
          PropagateOperandConstraint(*operand_constraint, comp_constraints));
    } else if (auto* computation_constraint =
                   dynamic_cast<const ComputationLayoutConstraint*>(
                       layout_constraint)) {
      LayoutConstraints* comp_constraints =
          constraints_for_computation(computation_constraint->computation());
      ABSL_RETURN_IF_ERROR(
          PropagateResultConstraint(*computation_constraint, comp_constraints));
    } else {
      LOG(FATAL) << "Invalid constraint type: " << *layout_constraint;
    }
    add_new_constraints_to_worklist();
  }
  return absl::OkStatus();
}

/* static */
std::vector<std::pair<const HloInstruction*, int64_t>>
LayoutAssignment::GetArrayUsesOfBuffer(const HloValue& buffer) {
  std::vector<std::pair<const HloInstruction*, int64_t>> uses;
  for (const HloPosition& position : buffer.positions()) {
    if (!position.instruction->shape().IsArray() ||
        position.instruction->shape().dimensions().size() !=
            buffer.shape().dimensions().size()) {
      continue;
    }
    // This alias must be the top-level (index == {}) of the instruction's
    // result because the instruction produces an array.
    CHECK(position.index.empty());

    // Add all uses of the instruction's output.
    for (const HloInstruction* user : position.instruction->users()) {
      for (int64_t operand_no : user->OperandIndices(position.instruction)) {
        uses.emplace_back(user, operand_no);
      }
    }
  }
  return uses;
}

absl::Status LayoutAssignment::PropagateUseConstraintToDefs(
    const ShapeLayout& shape_layout, const HloInstruction* instruction,
    LayoutConstraints* constraints, int64_t priority,
    const HloInstruction* user) {
  const HloComputation* computation = instruction->parent();
  const bool from_async_root = user == computation->root_instruction() &&
                               IsProtectedAsyncComputation(computation);

  // Try to set all logical buffers which may be sources of the given operand to
  // match the given layout.
  const InstructionValueSet& value_set_tree =
      dataflow_analysis_->GetInstructionValueSet(instruction);
  return value_set_tree.ForEachElementWithStatus(
      [&shape_layout, this, priority, user, computation, from_async_root](
          const ShapeIndex& index,
          const HloValueSet& value_set) -> absl::Status {
        const auto& subshape =
            ShapeUtil::GetSubshape(shape_layout.shape(), index);
        if (ShapeUtil::IsLeafIndex(shape_layout.shape(), index) &&
            subshape.has_layout()) {
          for (const HloValue* buffer : value_set.values()) {
            if (buffer->shape().IsArray() &&
                (buffer->instruction()->opcode() != HloOpcode::kReduce ||
                 !buffer->instruction()->shape().IsTuple())) {
              // Async parameter buffers must follow the root's operand layout.
              const bool mandatory =
                  from_async_root &&
                  buffer->instruction()->opcode() == HloOpcode::kParameter &&
                  buffer->instruction()->parent() == computation;
              int64_t def_priority = priority;
              if (mandatory) {
                if (const BufferLayoutConstraint* existing =
                        GetBufferLayoutConstraint(*buffer);
                    existing != nullptr && existing->mandatory()) {
                  def_priority = std::max(def_priority, existing->priority());
                }
              }
              ABSL_RETURN_IF_ERROR(SetBufferLayout(subshape.layout(), *buffer,
                                                   mandatory, /*dfs=*/true,
                                                   def_priority, user));
            }
          }
        }
        return absl::OkStatus();
      });
}

namespace {
// A transpose or a reshape that only changes trivial dimensions have meaningful
// layouts that are valuable to propagate in a depthfirst manner to avoid
// unassigned layouts in the graph.
bool InstructionShouldPropagateDepthFirst(const HloInstruction& hlo) {
  switch (hlo.opcode()) {
    case HloOpcode::kFusion:
      return hlo.IsCustomFusion();
    case HloOpcode::kGather:
      return true;
    case HloOpcode::kReshape:
      return hlo.operand(0)->shape().dimensions().size() == 1 ||
             hlo.ReshapeMerelyInsertsOrDeletes1SizedDimensions().has_value();
    case HloOpcode::kScatter:
    case HloOpcode::kTranspose:
      return true;
    default:
      return false;
  }
}

}  // namespace

absl::Status LayoutAssignment::PropagateOperandConstraintToResultForCustomCall(
    const HloInstruction* user,
    const OperandLayoutConstraint& operand_constraint) {
  int64_t operand_no = operand_constraint.operand_no();
  for (const auto& output_operand_pair : user->output_operand_aliasing()) {
    if (output_operand_pair.second.first != operand_no) {
      continue;
    }
    ShapeIndex shape_index = output_operand_pair.first;
    if (!dataflow_analysis_->ValueIsDefinedAt(user, shape_index)) {
      return absl::OkStatus();
    }
    const HloValue& buffer =
        dataflow_analysis_->GetValueDefinedAt(user, shape_index);

    return SetBufferLayout(
        operand_constraint.shape_layout().layout(), buffer,
        /*mandatory=*/OperandLayoutAlwaysPropagateForward(user),
        /*dfs=*/InstructionShouldPropagateDepthFirst(*user),
        operand_constraint.priority());
  }
  return absl::OkStatus();
}

absl::Status LayoutAssignment::PropagateOperandConstraint(
    const OperandLayoutConstraint& operand_constraint,
    LayoutConstraints* constraints) {
  if (IsAtMostRank1(operand_constraint.operand()->shape())) {
    return absl::OkStatus();
  }

  VLOG(3) << "Propagate Operand Constraint : " << operand_constraint.ToString()
          << "\n";
  // Try to set the layout of the logical buffers in the given operand to match
  // the constrained layout. This avoids copies.
  ABSL_RETURN_IF_ERROR(PropagateUseConstraintToDefs(
      operand_constraint.shape_layout(), operand_constraint.operand(),
      constraints, operand_constraint.priority(),
      operand_constraint.instruction()));

  const HloInstruction* user = operand_constraint.instruction();
  if (user->opcode() == HloOpcode::kCustomCall) {
    ABSL_RETURN_IF_ERROR(PropagateOperandConstraintToResultForCustomCall(
        user, operand_constraint));
  }
  // CustomCall that can't change layout, such as TopK, are handled below.

  // For array-shaped operands and user instructions try to pick a minimum cost
  // layout. For example, if the operand of an elementwise instruction is
  // constrained to a certain layout we want the output of the instruction to
  // have the same layout.
  //
  // If the user is not array-shaped, we still want to propagate the layout
  // to siblings if the instruction can't change layout. This is to represent
  // the information that non-layout-changing instructions should have the same
  // layout for the operands with the same ranks.
  const HloInstruction* operand = operand_constraint.operand();
  if (!operand->shape().IsArray() || IsLayoutConstrainedCollective(user)) {
    return absl::OkStatus();
  }

  auto preserve_non_mandatory_if_same_layout = [this](const HloValue& buffer,
                                                      const Layout& new_layout,
                                                      bool default_mandatory) {
    // Keep non mandatory status when bouncing an output layout back from its
    // induced operand constraint.
    const BufferLayoutConstraint* existing = GetBufferLayoutConstraint(buffer);
    if (existing != nullptr &&
        Layout::Equal().MinorToMajorOnly()(existing->layout(), new_layout)) {
      return existing->mandatory();
    }
    return default_mandatory;
  };

  if (IsVariadicPairedCollective(user)) {
    const ShapeIndex shape_index =
        user->shape().IsArray() ? ShapeIndex()
                                : ShapeIndex({operand_constraint.operand_no()});
    if (!ShapeUtil::IndexIsValid(user->shape(), shape_index) ||
        !dataflow_analysis_->ValueIsDefinedAt(user, shape_index)) {
      return absl::OkStatus();
    }
    const HloValue& buffer =
        dataflow_analysis_->GetValueDefinedAt(user, shape_index);
    const Layout& new_layout = operand_constraint.shape_layout().layout();
    if (!operand_constraint.mandatory()) {
      const BufferLayoutConstraint* existing_buffer =
          GetBufferLayoutConstraint(buffer);
      if (existing_buffer != nullptr && existing_buffer->mandatory() &&
          !Layout::Equal().MinorToMajorOnly()(existing_buffer->layout(),
                                              new_layout)) {
        return SetArrayOperandLayout(
            existing_buffer->layout(), user, operand_constraint.operand_no(),
            /*mandatory=*/true, /*dfs=*/true, existing_buffer->priority());
      }
    }
    return SetBufferLayout(
        new_layout, buffer,
        preserve_non_mandatory_if_same_layout(buffer, new_layout,
                                              /*default_mandatory=*/true),
        /*dfs=*/true, operand_constraint.priority());
  }

  if (InstructionCanChangeLayoutInstance(user) &&
      user->opcode() != HloOpcode::kReduce &&
      (!user->shape().IsArray() || user->shape().dimensions().size() <= 1)) {
    return absl::OkStatus();
  }

  // Only try to choose a low cost layout if the instruction 'user' defines its
  // output (ie, doesn't forward a buffer from elsewhere).
  if (AnyOperandBufferForwarded(user, operand_constraint.operand_no())) {
    return absl::OkStatus();
  }

  int64_t operand_rank = operand->shape().dimensions().size();
  if (operand_rank <= 1) {
    return absl::OkStatus();
  }

  // Propagate layouts between operands of the same instruction. This is a
  // constraint on non-layout-changing instructions.
  if (OperandLayoutAlwaysPropagateToSiblings(user)) {
    // Only propgate the layout of the largest concatenate operand.
    if (user->opcode() == HloOpcode::kConcatenate) {
      for (int64_t operand_no = 0; operand_no < user->operand_count();
           ++operand_no) {
        const HloInstruction* sibling = user->operand(operand_no);
        if (sibling == operand) {
          continue;
        }
        if (sibling->shape().dimensions(user->concatenate_dimension()) >
            operand->shape().dimensions(user->concatenate_dimension())) {
          return absl::OkStatus();
        }
      }
    }
    const Layout& new_layout = operand_constraint.shape_layout().layout();
    if (!operand_constraint.mandatory()) {
      const Layout* best_mandatory_layout = nullptr;
      int64_t best_mandatory_priority = -1;
      auto consider_mandatory = [&](const Layout& candidate, int64_t prio) {
        if (!Layout::Equal().MinorToMajorOnly()(candidate, new_layout) &&
            (best_mandatory_layout == nullptr ||
             prio > best_mandatory_priority)) {
          best_mandatory_layout = &candidate;
          best_mandatory_priority = prio;
        }
      };
      for (int64_t i = 0; i < user->operand_count(); ++i) {
        const OperandLayoutConstraint* sib =
            i != operand_constraint.operand_no()
                ? constraints->GetOperandLayoutConstraint(user, i)
                : nullptr;
        if (sib != nullptr && sib->mandatory() &&
            sib->shape_layout().shape().IsArray() &&
            sib->shape_layout().shape().dimensions().size() == operand_rank) {
          consider_mandatory(sib->shape_layout().layout(), sib->priority());
        }
      }
      ShapeUtil::ForEachSubshape(
          user->shape(),
          [&](const Shape& subshape, const ShapeIndex& shape_index) {
            if (subshape.IsArray() &&
                subshape.dimensions().size() == operand_rank &&
                dataflow_analysis_->ValueIsDefinedAt(user, shape_index)) {
              const BufferLayoutConstraint* buf = GetBufferLayoutConstraint(
                  dataflow_analysis_->GetValueDefinedAt(user, shape_index));
              if (buf != nullptr && buf->mandatory()) {
                consider_mandatory(buf->layout(), buf->priority());
              }
            }
          });
      if (best_mandatory_layout != nullptr) {
        return SetArrayOperandLayout(
            *best_mandatory_layout, user, operand_constraint.operand_no(),
            /*mandatory=*/true, /*dfs=*/true, best_mandatory_priority);
      }
    }
    // Make sure all siblings have the same layout as the operand.
    for (int64_t operand_no = 0; operand_no < user->operand_count();
         ++operand_no) {
      if (operand_no == operand_constraint.operand_no()) {
        continue;
      }
      const HloInstruction* sibling = user->operand(operand_no);
      if (!sibling->shape().IsArray()) {
        continue;
      }
      const int64_t sibling_rank = sibling->shape().dimensions().size();
      if (sibling_rank <= 1) {
        continue;
      }
      if (operand_rank != sibling_rank) {
        continue;
      }
      ABSL_RETURN_IF_ERROR(SetArrayOperandLayout(
          new_layout, user, operand_no,
          /*mandatory=*/true, /*dfs=*/true, operand_constraint.priority()));
    }
    ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachSubshapeWithStatus(
        user->shape(),
        [&](const Shape& subshape,
            const ShapeIndex& shape_index) -> absl::Status {
          if (subshape.IsTuple()) {
            return absl::OkStatus();
          }
          if (subshape.dimensions().size() <= 1) {
            return absl::OkStatus();
          }

          // Assign the right layout to input fusion of higher rank reduce
          // operations.
          if (subshape.dimensions().size() !=
              operand->shape().dimensions().size()) {
            return absl::OkStatus();
          }
          if (!dataflow_analysis_->ValueIsDefinedAt(user, shape_index)) {
            return absl::OkStatus();
          }
          // TODO(b/67641796): Are there cases except fusion that use this code
          // path?
          const HloValue& buffer =
              dataflow_analysis_->GetValueDefinedAt(user, shape_index);
          ABSL_RETURN_IF_ERROR(SetBufferLayout(
              new_layout, buffer,
              preserve_non_mandatory_if_same_layout(buffer, new_layout,
                                                    /*default_mandatory=*/true),
              /*dfs=*/true, operand_constraint.priority()));
          return absl::OkStatus();
        }));
    if (!InstructionCanChangeLayoutInstance(user)) {
      return absl::OkStatus();
    }
  }
  ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachSubshapeWithStatus(
      user->shape(),
      [&](const Shape& subshape,
          const ShapeIndex& shape_index) -> absl::Status {
        if (subshape.IsTuple()) {
          return absl::OkStatus();
        }
        if (subshape.dimensions().size() <= 1) {
          return absl::OkStatus();
        }
        if (!dataflow_analysis_->ValueIsDefinedAt(user, shape_index)) {
          return absl::OkStatus();
        }
        const HloValue& buffer =
            dataflow_analysis_->GetValueDefinedAt(user, shape_index);
        std::unique_ptr<Layout> layout = ChooseOutputLayoutFromOperandLayout(
            operand_constraint.shape_layout().layout(), user,
            operand_constraint.operand_no());
        if (layout != nullptr) {
          ABSL_RETURN_IF_ERROR(SetBufferLayout(
              *layout, buffer,
              preserve_non_mandatory_if_same_layout(
                  buffer, *layout, OperandLayoutAlwaysPropagateForward(user)),
              /*dfs=*/InstructionShouldPropagateDepthFirst(*user),
              operand_constraint.priority()));
        }
        return absl::OkStatus();
      }));
  return absl::OkStatus();
}

absl::Status LayoutAssignment::PropagateBufferConstraintToOperands(
    const BufferLayoutConstraint& buffer_constraint,
    LayoutConstraints* constraints) {
  const HloValue& buffer = buffer_constraint.buffer();
  const HloInstruction* instruction = buffer.instruction();
  if (IsAtMostRank1(instruction->shape())) {
    return absl::OkStatus();
  }

  VLOG(5) << "PropagateBufferConstraintToOperands: "
          << buffer_constraint.ToString();

  const int64_t priority =
      std::max(current_priority_, buffer_constraint.priority());
  auto priority_for_operand = [&](int64_t op_no) {
    const OperandLayoutConstraint* existing_op_constraint =
        constraints->GetOperandLayoutConstraint(instruction, op_no);
    return existing_op_constraint != nullptr &&
                   existing_op_constraint->mandatory()
               ? std::max(priority, existing_op_constraint->priority())
               : priority;
  };
  int64_t op_begin = 0;
  int64_t op_end = instruction->operand_count();
  if (IsVariadicPairedCollective(instruction)) {
    const int64_t op_no =
        instruction->shape().IsArray()
            ? 0
            : (buffer.index().empty() ? -1 : buffer.index()[0]);
    if (op_no < 0 || op_no >= op_end) {
      return absl::OkStatus();
    }
    op_begin = op_no;
    op_end = op_no + 1;
  }
  if (!InstructionCanChangeLayoutInstance(instruction) && buffer.IsArray()) {
    const int64_t buffer_rank =
        LayoutUtil::MinorToMajor(buffer_constraint.layout()).size();
    const Layout* best_op_layout = nullptr;
    int64_t best_op_priority = -1;
    for (int64_t operand_no = op_begin; operand_no < op_end; ++operand_no) {
      const OperandLayoutConstraint* op_c =
          constraints->GetOperandLayoutConstraint(instruction, operand_no);
      if (op_c != nullptr && op_c->mandatory() &&
          op_c->shape_layout().shape().IsArray() &&
          op_c->shape_layout().shape().dimensions().size() == buffer_rank &&
          !Layout::Equal().MinorToMajorOnly()(op_c->shape_layout().layout(),
                                              buffer_constraint.layout()) &&
          ((!buffer_constraint.mandatory() &&
            !buffer_constraint.negotiated()) ||
           op_c->priority() > priority) &&
          (best_op_layout == nullptr || op_c->priority() > best_op_priority)) {
        best_op_layout = &op_c->shape_layout().layout();
        best_op_priority = op_c->priority();
      }
    }
    if (best_op_layout != nullptr) {
      return SetBufferLayout(*best_op_layout, buffer, /*mandatory=*/true,
                             /*dfs=*/true, best_op_priority);
    }
  }
  for (int64_t operand_no = op_begin; operand_no < op_end; ++operand_no) {
    const HloInstruction* operand = instruction->operand(operand_no);
    if (IsAtMostRank1(operand->shape())) {
      continue;
    }
    if (!InstructionCanChangeLayoutInstance(instruction)) {
      // Copy the layout to the operand.
      if (buffer.IsArray() && operand->shape().IsArray()) {
        if (operand->shape().dimensions().size() ==
            LayoutUtil::MinorToMajor(buffer_constraint.layout()).size()) {
          ABSL_RETURN_IF_ERROR(SetArrayOperandLayout(
              buffer_constraint.layout(), instruction, operand_no,
              /*mandatory=*/true, /*dfs=*/true, priority));
        } else if (instruction->opcode() == HloOpcode::kBitcastConvert) {
          Shape shape = instruction->shape();
          *shape.mutable_layout() = buffer_constraint.layout();
          if (operand->shape().dimensions().size() <
              instruction->shape().dimensions().size()) {
            shape = ShapeUtil::DeleteDimension(shape.dimensions().size() - 1,
                                               shape);
          } else {
            ShapeUtil::AppendMinorDimension(
                operand->shape().dimensions().back(), &shape);
          }
          ABSL_RETURN_IF_ERROR(
              SetArrayOperandLayout(shape.layout(), instruction, operand_no,
                                    /*mandatory=*/true, /*dfs=*/true,
                                    priority_for_operand(operand_no)));
        }
      }

    } else if (instruction->opcode() == HloOpcode::kBroadcast) {
      Layout layout =
          GetBroadcastLayoutFromOutput(buffer_constraint.layout(), instruction);
      ABSL_RETURN_IF_ERROR(SetArrayOperandLayout(
          layout, instruction, operand_no, /*mandatory=*/true,
          /*dfs=*/InstructionShouldPropagateDepthFirst(*instruction),
          priority_for_operand(operand_no)));
    } else {
      if (!buffer.IsTopLevel() ||
          !instruction->operand(operand_no)->shape().IsArray()) {
        continue;  // Don't touch buffers that are internal to a tuple.
      }
      VLOG(6) << "Propagating constraint to operand " << operand_no << " of "
              << instruction->ToShortString();
      std::unique_ptr<Layout> operand_layout =
          ChooseOperandLayoutFromOutputLayout(buffer_constraint.layout(),
                                              instruction, operand_no);
      if (operand_layout != nullptr) {
        const bool always_propagate_to_operands =
            OutputLayoutAlwaysPropagateToOperands(instruction);
        ABSL_RETURN_IF_ERROR(SetArrayOperandLayout(
            *operand_layout, instruction, operand_no,
            /*mandatory=*/always_propagate_to_operands,
            /*dfs=*/InstructionShouldPropagateDepthFirst(*instruction),
            always_propagate_to_operands ? priority_for_operand(operand_no)
                                         : priority));
      }
    }
  }
  return absl::OkStatus();
}

absl::Status LayoutAssignment::PropagateBufferConstraint(
    const BufferLayoutConstraint& buffer_constraint,
    LayoutConstraints* constraints) {
  // Only propagate array layouts.
  const HloValue& buffer = buffer_constraint.buffer();
  if (!buffer.IsArray()) {
    return absl::OkStatus();
  }
  ABSL_RETURN_IF_ERROR(
      PropagateBufferConstraintToOperands(buffer_constraint, constraints));
  return PropagateBufferConstraintToUses(buffer_constraint, constraints);
}

absl::Status LayoutAssignment::PropagateBufferConstraintToUses(
    const BufferLayoutConstraint& buffer_constraint,
    LayoutConstraints* constraints) {
  VLOG(5) << "PropagateBufferConstraintToUses: "
          << buffer_constraint.ToString();
  const HloValue& buffer = buffer_constraint.buffer();
  TF_RET_CHECK(buffer.IsArray());

  // In async computations that must contain only parameters and a root,
  // parameters must conform to the root's constraints, so do not propagate
  // any constraints from the parameter to the root to avoid promoting any root
  // constraints.
  if (buffer.instruction()->opcode() == HloOpcode::kParameter &&
      IsProtectedAsyncComputation(buffer.instruction()->parent())) {
    return absl::OkStatus();
  }

  // Propagate the layout to all array uses of the logical buffer. This skips
  // uses of the buffer where the buffer is the element of a tuple.
  for (const auto& user_operand_no : GetArrayUsesOfBuffer(buffer)) {
    const HloInstruction* user = user_operand_no.first;
    int64_t operand_no = user_operand_no.second;
    // Only add an operand constraint if the user does not forward the buffer
    // because this case is not handled is SetOperandLayout.
    if (!AnyOperandBufferForwarded(user, operand_no)) {
      ABSL_RETURN_IF_ERROR(SetArrayOperandLayout(
          buffer_constraint.layout(), user, operand_no, /*mandatory=*/false,
          /*dfs=*/true, buffer_constraint.priority()));
    }
  }

  // Propagate to backedges of kWhile.
  HloComputation* computation = buffer.instruction()->parent();
  auto callers = computation->caller_instructions();
  if (callers.size() != 1) {
    return absl::OkStatus();
  }
  const HloInstruction* parent = callers[0];
  if (parent->opcode() != HloOpcode::kWhile) {
    return absl::OkStatus();
  }
  for (HloInstruction* user : buffer.instruction()->users()) {
    if (user->parent()->root_instruction()->opcode() != HloOpcode::kTuple) {
      continue;
    }
    if (user->parent()->root_instruction() == user) {
      VLOG(3) << "Propagating layout through backedge"
              << buffer_constraint.layout().ToString();
      int64_t index = user->operand_index(buffer.instruction());

      const HloInstruction* inputs = user->parent()->parameter_instruction(0);

      ShapeIndex used_index = buffer.index();
      used_index.push_front(index);

      for (const HloValue* input_buffer :
           dataflow_analysis_->GetValueSet(inputs, used_index).values()) {
        ABSL_RETURN_IF_ERROR(SetBufferLayout(buffer_constraint.layout(),
                                             *input_buffer,
                                             /*mandatory=*/false));
      }
    }
  }
  return absl::OkStatus();
}

const BufferLayoutConstraint* LayoutAssignment::GetConstrainedLayoutAtIndex(
    const HloInstruction* instruction, const ShapeIndex& index) const {
  if (instruction == nullptr || !IsComputationIncluded(instruction->parent()) ||
      !ShapeUtil::IndexIsValid(instruction->shape(), index)) {
    return nullptr;
  }
  const Shape& subshape = ShapeUtil::GetSubshape(instruction->shape(), index);
  if (!subshape.IsArray()) {
    return nullptr;
  }
  const auto& values =
      dataflow_analysis_->GetValueSet(instruction, index).values();
  if (values.empty() || !values[0]->IsArray()) {
    return nullptr;
  }
  const BufferLayoutConstraint* first = GetBufferLayoutConstraint(*values[0]);
  if (first == nullptr ||
      first->layout().minor_to_major().size() != subshape.dimensions().size()) {
    return nullptr;
  }
  for (size_t i = 1; i < values.size(); ++i) {
    const BufferLayoutConstraint* next = GetBufferLayoutConstraint(*values[i]);
    if (next == nullptr ||
        !Layout::Equal().MinorToMajorOnly()(first->layout(), next->layout())) {
      return nullptr;
    }
  }
  return first;
}

absl::Status LayoutAssignment::ConstrainOrOverrideBuffersAtIndex(
    const HloInstruction* instruction, const ShapeIndex& index,
    const Layout& layout, bool dfs, int64_t priority,
    absl::flat_hash_map<HloValue::Id, int64_t>* override_counts, bool* changed,
    const HloInstruction* enforcing_user, bool allow_mandatory_override) {
  if (instruction == nullptr || !IsComputationIncluded(instruction->parent()) ||
      !ShapeUtil::IndexIsValid(instruction->shape(), index)) {
    return absl::OkStatus();
  }
  const Shape& subshape = ShapeUtil::GetSubshape(instruction->shape(), index);
  const int64_t rank = layout.minor_to_major().size();
  if (!subshape.IsArray() || subshape.dimensions().size() != rank) {
    return absl::OkStatus();
  }
  auto for_each_paired_output = [&](const HloInstruction* inst, int64_t op_no,
                                    auto&& fn) {
    auto visit = [&](const ShapeIndex& out_idx) {
      if (ShapeUtil::IndexIsValid(inst->shape(), out_idx) &&
          dataflow_analysis_->ValueIsDefinedAt(inst, out_idx)) {
        const Shape& out_sub = ShapeUtil::GetSubshape(inst->shape(), out_idx);
        if (out_sub.IsArray() && out_sub.dimensions().size() == rank) {
          fn(dataflow_analysis_->GetValueDefinedAt(inst, out_idx));
        }
      }
    };
    if (IsVariadicPairedCollective(inst)) {
      visit(inst->shape().IsArray() ? ShapeIndex() : ShapeIndex({op_no}));
    } else if (!InstructionCanChangeLayoutInstance(inst)) {
      ShapeUtil::ForEachSubshape(
          inst->shape(), [&](const Shape& out_sub, const ShapeIndex& out_idx) {
            if (out_sub.IsArray() && out_sub.dimensions().size() == rank) {
              visit(out_idx);
            }
          });
    }
  };
  auto bump_past_paired_outputs = [&](const HloInstruction* inst, int64_t op_no,
                                      int64_t base_priority) {
    int64_t result = base_priority;
    for_each_paired_output(inst, op_no, [&](const HloValue& out_buf) {
      if (const BufferLayoutConstraint* buf_c =
              GetBufferLayoutConstraint(out_buf)) {
        result = std::max(result, buf_c->priority() + 1);
      }
    });
    return result;
  };
  auto can_propagate_operand_override =
      [&](const HloInstruction* inst, int64_t op_no,
          const LayoutConstraints& inst_comp_constraints,
          int64_t sibling_min_priority, int64_t output_min_priority) {
        if (rank <= 1) {
          return true;
        }
        if (OperandLayoutAlwaysPropagateToSiblings(inst) &&
            HasConflictingMandatorySiblingOperand(inst, inst_comp_constraints,
                                                  layout, sibling_min_priority,
                                                  op_no)) {
          return false;
        }
        bool output_conflict = false;
        for_each_paired_output(inst, op_no, [&](const HloValue& out_buf) {
          const BufferLayoutConstraint* buf_c =
              GetBufferLayoutConstraint(out_buf);
          if (buf_c != nullptr && buf_c->mandatory() &&
              buf_c->priority() >= output_min_priority &&
              !Layout::Equal().MinorToMajorOnly()(buf_c->layout(), layout)) {
            output_conflict = true;
          }
        });
        return !output_conflict;
      };
  auto has_blocking_def_operand = [&](const HloInstruction* inst,
                                      const ShapeIndex& buf_index,
                                      int64_t max_priority) {
    if (rank <= 1 || InstructionCanChangeLayoutInstance(inst)) {
      return false;
    }
    const LayoutConstraints& def_constraints =
        computation_constraints(inst->parent());
    if (IsVariadicPairedCollective(inst)) {
      if (!inst->shape().IsArray() && buf_index.size() != 1) {
        return false;
      }
      const int64_t op_no = inst->shape().IsArray() ? 0 : buf_index[0];
      if (op_no < 0 || op_no >= inst->operand_count()) {
        return false;
      }
      const OperandLayoutConstraint* op_c =
          def_constraints.GetOperandLayoutConstraint(inst, op_no);
      return op_c != nullptr && op_c->mandatory() &&
             op_c->priority() > max_priority &&
             op_c->shape_layout().shape().IsArray() &&
             op_c->shape_layout().shape().dimensions().size() == rank &&
             !Layout::Equal().MinorToMajorOnly()(op_c->shape_layout().layout(),
                                                 layout);
    }
    return HasConflictingMandatorySiblingOperand(inst, def_constraints, layout,
                                                 max_priority + 1,
                                                 /*skip_operand_no=*/-1);
  };
  const HloValueSet& value_set =
      dataflow_analysis_->GetValueSet(instruction, index);
  for (const HloValue* buffer : value_set.values()) {
    if (!buffer->IsArray() || buffer->shape().dimensions().size() != rank ||
        (buffer->instruction()->opcode() == HloOpcode::kReduce &&
         buffer->instruction()->shape().IsTuple())) {
      continue;
    }
    const HloInstruction* def = buffer->instruction();
    const bool is_forced_entry_param =
        def->opcode() == HloOpcode::kParameter &&
        def->parent()->IsEntryComputation() &&
        ShapeUtil::IndexIsValid(saved_entry_computation_layout_.parameter_shape(
                                    def->parameter_number()),
                                buffer->index()) &&
        LayoutUtil::HasMinorToMajorSetInLayout(ShapeUtil::GetSubshape(
            saved_entry_computation_layout_.parameter_shape(
                def->parameter_number()),
            buffer->index()));
    const bool def_allows_mandatory_override =
        allow_mandatory_override && !is_forced_entry_param &&
        !IsSubcomputationOrAsyncInstruction(def);
    const BufferLayoutConstraint* existing = GetBufferLayoutConstraint(*buffer);
    if (existing == nullptr) {
      ABSL_RETURN_IF_ERROR(SetBufferLayout(layout, *buffer,
                                           /*mandatory=*/false, /*dfs=*/true,
                                           priority, enforcing_user));
      if (changed != nullptr && GetBufferLayoutConstraint(*buffer) != nullptr) {
        *changed = true;
      }
    } else if (override_counts != nullptr &&
               (!existing->mandatory() ||
                (existing->priority() < priority &&
                 (copy_disabled_while_computations_.contains(def->parent()) ||
                  def_allows_mandatory_override) &&
                 !IsHardLayoutConstrainedInstruction(def))) &&
               !Layout::Equal().MinorToMajorOnly()(existing->layout(),
                                                   layout)) {
      const int64_t new_priority = std::max(priority, existing->priority() + 1);
      if (has_blocking_def_operand(def, buffer->index(), new_priority)) {
        continue;
      }
      int64_t& override_count = (*override_counts)[buffer->id()];
      if (override_count >= kMaxLayoutProp) {
        continue;
      }
      ++override_count;
      const Layout existing_layout = existing->layout();
      ABSL_RETURN_IF_ERROR(SetBufferLayout(layout, *buffer,
                                           /*mandatory=*/true,
                                           /*dfs=*/dfs, new_priority,
                                           enforcing_user));
      for (auto [user, op_no] : GetArrayUsesOfBuffer(*buffer)) {
        if (!IsComputationIncluded(user->parent()) ||
            AnyOperandBufferForwarded(user, op_no) ||
            IsSubcomputationOrAsyncInstruction(user) ||
            IsRankChangingBitcastConvert(user, rank)) {
          continue;
        }
        const LayoutConstraints& user_comp_constraints =
            computation_constraints(user->parent());
        const OperandLayoutConstraint* op_constraint =
            user_comp_constraints.GetOperandLayoutConstraint(user, op_no);
        const BufferLayoutConstraint* user_constraint =
            GetConstrainedLayoutAtIndex(user, {});
        const bool user_allows_override =
            (copy_disabled_while_computations_.contains(user->parent()) ||
             allow_mandatory_override) &&
            !InstructionCanChangeLayoutInstance(user) &&
            !IsHardLayoutConstrainedInstruction(user);
        const bool user_has_echoed_non_mandatory_op =
            allow_mandatory_override &&
            InstructionCanChangeLayoutInstance(user) &&
            !IsHardLayoutConstrainedInstruction(user) &&
            op_constraint != nullptr && !op_constraint->mandatory() &&
            (user_constraint == nullptr || !user->shape().IsArray() ||
             ChooseOperandLayoutFromOutputLayout(user_constraint->layout(),
                                                 user, op_no) == nullptr);
        const bool can_override_op_constraint =
            op_constraint != nullptr &&
            (!op_constraint->mandatory() ||
             (user_constraint != nullptr && !user_constraint->mandatory()) ||
             user_allows_override);
        const bool is_pinned_root =
            user == user->parent()->root_instruction() &&
            ((user->parent()->IsEntryComputation() &&
              saved_entry_computation_layout_.result_layout()
                  .AnyMinorToMajorInLayoutIsSet() &&
              !allow_mandatory_override) ||
             pinned_result_computations_.contains(user->parent()));
        const int64_t op_override_priority =
            user_allows_override
                ? bump_past_paired_outputs(user, op_no, new_priority)
                : new_priority;
        if (can_override_op_constraint &&
            (CanOverrideOperandLayoutOnBufferOverride(user, op_no, layout,
                                                      existing_layout) ||
             user_has_echoed_non_mandatory_op) &&
            !is_pinned_root &&
            op_constraint->priority() < op_override_priority &&
            op_constraint->shape_layout().shape().IsArray() &&
            Layout::Equal().MinorToMajorOnly()(
                op_constraint->shape_layout().layout(), existing_layout) &&
            can_propagate_operand_override(
                user, op_no, user_comp_constraints,
                allow_mandatory_override ? new_priority : op_override_priority,
                op_override_priority)) {
          ABSL_RETURN_IF_ERROR(SetArrayOperandLayout(layout, user, op_no,
                                                     /*mandatory=*/true,
                                                     /*dfs=*/dfs,
                                                     op_override_priority));
          if (allow_mandatory_override && user_allows_override) {
            if (IsVariadicPairedCollective(user)) {
              const ShapeIndex paired_idx =
                  user->shape().IsArray() ? ShapeIndex() : ShapeIndex({op_no});
              ABSL_RETURN_IF_ERROR(ConstrainOrOverrideBuffersAtIndex(
                  user, paired_idx, layout, dfs, op_override_priority,
                  override_counts, changed, enforcing_user,
                  allow_mandatory_override));
            } else if (user->shape().IsArray() &&
                       user->shape().dimensions().size() == rank) {
              ABSL_RETURN_IF_ERROR(ConstrainOrOverrideBuffersAtIndex(
                  user, {}, layout, dfs, op_override_priority, override_counts,
                  changed, enforcing_user, allow_mandatory_override));
            }
          }
        }
      }
      if (allow_mandatory_override && def_allows_mandatory_override &&
          !InstructionCanChangeLayoutInstance(def) && def->shape().IsArray() &&
          buffer->index().empty() &&
          !HasConflictingMandatorySiblingOperand(
              def, computation_constraints(def->parent()), layout, new_priority,
              /*skip_operand_no=*/-1)) {
        for (int64_t op_no = 0; op_no < def->operand_count(); ++op_no) {
          const HloInstruction* op = def->operand(op_no);
          if (!op->shape().IsArray() ||
              op->shape().dimensions().size() != rank) {
            continue;
          }
          ABSL_RETURN_IF_ERROR(SetArrayOperandLayout(layout, def, op_no,
                                                     /*mandatory=*/true,
                                                     /*dfs=*/dfs,
                                                     new_priority));
          if (op->user_count() == 1) {
            ABSL_RETURN_IF_ERROR(ConstrainOrOverrideBuffersAtIndex(
                op, {}, layout, dfs, new_priority, override_counts, changed,
                def, allow_mandatory_override));
          }
        }
      }
      if (changed != nullptr) {
        *changed = true;
      }
    }
  }
  return absl::OkStatus();
}

bool LayoutAssignment::IsComputationIncluded(
    const HloComputation* computation) const {
  return computation != nullptr && !computation->IsFusionComputation() &&
         computation_layouts_.contains(computation);
}

bool LayoutAssignment::HasValueAt(const HloInstruction* instruction,
                                  const ShapeIndex& index) const {
  return GetConstrainedLayoutAtIndex(instruction, index) != nullptr;
}

absl::Status LayoutAssignment::PropagateAcrossEdge(
    const HloInstruction* src_instruction, const ShapeIndex& src_index,
    const HloInstruction* dst_instruction, const ShapeIndex& dst_index,
    bool allow_override, bool* changed) {
  const BufferLayoutConstraint* constraint =
      GetConstrainedLayoutAtIndex(src_instruction, src_index);
  if (constraint == nullptr) {
    return absl::OkStatus();
  }

  const HloComputation* computation = dst_instruction->parent();
  const HloInstruction* root = computation->root_instruction();

  // Some async computations must contain only parameter instructions and a
  // single root. When a parameter feeds the root, redirect to an operand
  // constraint on the root. The parameter buffers then follow the root's
  // accepted operand layouts.
  // Rank <= 1 shapes are constrained directly instead, because operand
  // constraints on them are never propagated back to the parameter buffers.
  bool redirect_to_root = dst_instruction->opcode() == HloOpcode::kParameter &&
                          !IsAtMostRank1(dst_instruction->shape()) &&
                          IsProtectedAsyncComputation(computation) &&
                          root->IsUserOf(dst_instruction);

  if (!redirect_to_root) {
    return ConstrainOrOverrideBuffersAtIndex(
        dst_instruction, dst_index, constraint->layout(), constraint->dfs(),
        constraint->priority(),
        allow_override ? &cross_comp_override_counts_ : nullptr, changed,
        src_instruction);
  }

  // Build operand_shape using the src instruction's buffer constraints.
  Shape operand_shape = dst_instruction->shape();
  bool all_leaves_constrained = true;
  int64_t priority = constraint->priority();
  ShapeUtil::ForEachMutableSubshape(
      &operand_shape, [&](Shape* subshape, const ShapeIndex& index) {
        if (!subshape->IsArray()) {
          return;
        }
        const BufferLayoutConstraint* leaf_constraint =
            GetConstrainedLayoutAtIndex(src_instruction, index);
        if (leaf_constraint == nullptr) {
          all_leaves_constrained = false;
          return;
        }
        *subshape->mutable_layout() = leaf_constraint->layout();
        priority = std::max(priority, leaf_constraint->priority());
      });

  // Operand constraints require layouts for every array leaf, so wait for
  // any missing constraints.
  if (!all_leaves_constrained) {
    return absl::OkStatus();
  }

  // Set the operand constraint for operands that use dst_instruction.
  const LayoutConstraints& constraints = computation_constraints(computation);
  for (int64_t operand_no : root->OperandIndices(dst_instruction)) {
    const OperandLayoutConstraint* existing =
        constraints.GetOperandLayoutConstraint(root, operand_no);
    // Keep existing mandatory constraints.
    if (existing != nullptr && existing->mandatory()) {
      continue;
    }
    const bool already_matches =
        existing != nullptr && existing->shape_layout().MatchesLayoutInShape(
                                   operand_shape, /*minor_to_major_only=*/true);

    // We still call SetOperandLayout when layouts match because it can raise
    // the priority.
    ABSL_RETURN_IF_ERROR(SetOperandLayout(operand_shape, root, operand_no,
                                          /*mandatory=*/false, /*dfs=*/true,
                                          priority));

    const OperandLayoutConstraint* updated =
        constraints.GetOperandLayoutConstraint(root, operand_no);

    if (changed != nullptr && !already_matches && updated != nullptr &&
        updated->shape_layout().MatchesLayoutInShape(
            operand_shape, /*minor_to_major_only=*/true)) {
      *changed = true;
    }
  }
  return absl::OkStatus();
}

const HloComputation* LayoutAssignment::PreferredConditionalBranch(
    const HloInstruction* conditional) const {
  return conditional->branch_computation(
      FindLargestConditionalBranch(conditional));
}

const HloInstruction* LayoutAssignment::PreferredWhileBoundarySource(
    const HloInstruction* while_inst, const ShapeIndex& index,
    const HloInstruction* fallback_source) {
  const HloComputation* body = while_inst->while_body();
  const HloComputation* condition = while_inst->while_condition();
  if (body != nullptr && condition != nullptr && !index.empty() &&
      IsComputationIncluded(body) && IsComputationIncluded(condition) &&
      copy_disabled_while_computations_.contains(body) &&
      body->num_parameters() == 1 && condition->num_parameters() == 1) {
    const HloInstruction* body_param = body->parameter_instruction(0);
    const HloInstruction* body_root = body->root_instruction();
    const HloInstruction* cond_param = condition->parameter_instruction(0);
    if (body_root != nullptr &&
        ShapeUtil::IndexIsValid(body_param->shape(), index) &&
        ShapeUtil::GetSubshape(body_param->shape(), index).IsArray() &&
        ShapeUtil::IndexIsValid(body_root->shape(), index) &&
        ShapeUtil::IndexIsValid(cond_param->shape(), index) &&
        dataflow_analysis_->GetValueSet(body_root, index).values() ==
            dataflow_analysis_->GetValueSet(body_param, index).values()) {
      absl::InlinedVector<Layout, 2> consumer_layouts;
      auto matches_minor_to_major = [](const Layout& lhs, const Layout& rhs) {
        return Layout::Equal().MinorToMajorOnly()(lhs, rhs);
      };
      auto add_layout = [&](const Layout& l) {
        if (!l.minor_to_major().empty() &&
            !absl::c_any_of(consumer_layouts, [&](const Layout& existing) {
              return matches_minor_to_major(existing, l);
            })) {
          consumer_layouts.push_back(l);
        }
      };
      for (const HloInstruction* loop_param : {body_param, cond_param}) {
        for (const HloUse& use :
             dataflow_analysis_->GetUniqueValueAt(loop_param, index)
                 .GetUses()) {
          if (use.instruction == body_root ||
              !IsComputationIncluded(use.instruction->parent())) {
            continue;
          }
          const ShapeLayout* required =
              computation_constraints(use.instruction->parent())
                  .OperandLayout(use.instruction, use.operand_number);
          if (required != nullptr &&
              ShapeUtil::IndexIsValid(required->shape(), use.operand_index)) {
            const Shape& sub =
                ShapeUtil::GetSubshape(required->shape(), use.operand_index);
            if (sub.IsArray() && LayoutUtil::HasMinorToMajorSetInLayout(sub)) {
              add_layout(sub.layout());
            }
          }
          ForEachCalledParameter(
              use.instruction, use.operand_number,
              [&](HloInstruction* callee_param) {
                if (const BufferLayoutConstraint* bc =
                        GetConstrainedLayoutAtIndex(callee_param,
                                                    use.operand_index)) {
                  add_layout(bc->layout());
                }
              },
              options());
        }
      }
      const HloInstruction* init_source =
          (while_inst->operand_count() > 0 &&
           IsComputationIncluded(while_inst->parent()) &&
           HasValueAt(while_inst->operand(0), index))
              ? while_inst->operand(0)
              : nullptr;
      const HloInstruction* caller_source =
          init_source != nullptr
              ? init_source
              : ((IsComputationIncluded(while_inst->parent()) &&
                  HasValueAt(while_inst, index))
                     ? while_inst
                     : fallback_source);
      if (consumer_layouts.size() == 1) {
        const Layout& wanted = consumer_layouts[0];
        for (const HloInstruction* candidate :
             {body_param, cond_param, caller_source}) {
          if (const BufferLayoutConstraint* bc =
                  GetConstrainedLayoutAtIndex(candidate, index);
              bc != nullptr &&
              Layout::Equal().MinorToMajorOnly()(bc->layout(), wanted)) {
            return candidate;
          }
        }
      } else if (consumer_layouts.size() > 1 && caller_source != nullptr) {
        if (const BufferLayoutConstraint* caller_bc =
                GetConstrainedLayoutAtIndex(caller_source, index);
            caller_bc != nullptr &&
            absl::c_any_of(consumer_layouts, [&](const Layout& l) {
              return matches_minor_to_major(caller_bc->layout(), l);
            })) {
          return caller_source;
        }
      }
    }
  }
  return HloDataflowPropagation::PreferredWhileBoundarySource(while_inst, index,
                                                              fallback_source);
}

void LayoutAssignment::ResetPropagationState() {
  cross_comp_override_counts_.clear();
}

absl::Status LayoutAssignment::FlushComputationPropagation() {
  return PropagateConstraints();
}

absl::Status LayoutAssignment::PropagateResultConstraint(
    const ComputationLayoutConstraint& layout_constraint,
    LayoutConstraints* constraints) {
  ShapeLayout result_layout =
      layout_constraint.computation_layout().result_layout();
  // Clear out memory space in layout for entry computation root. Host offloader
  // will do the analysis later and add back the memory space for host outputs.
  if (constraints->computation()->IsEntryComputation()) {
    ABSL_RETURN_IF_ERROR(ResetMemorySpaceInLayout(result_layout));
  }

  // Propagate the use constraint of the root instruction up to the logical
  // buffers which make up the result.
  return PropagateUseConstraintToDefs(
      result_layout, constraints->computation()->root_instruction(),
      constraints, current_priority_);
}

// Infers the layout of the array at the given index in the given instruction's
// output using points-to analysis. Precondition: The given instruction must
// not produce this array value (that is, the array is forwarded from the
// instruction's operands).
absl::StatusOr<Layout> LayoutAssignment::InferArrayLayout(
    const HloInstruction* instruction, const ShapeIndex& index) {
  if (const BufferLayoutConstraint* constraint =
          GetConstrainedLayoutAtIndex(instruction, index)) {
    return constraint->layout();
  }
  const auto& source_buffers =
      dataflow_analysis_->GetValueSet(instruction, index).values();
  TF_RET_CHECK(!source_buffers.empty());

  // Verify the layout is the same for every HloValue which this location
  // ('instruction' and 'index') points to.
  const Layout* first_buffer_layout = nullptr;
  for (const HloValue* source_buffer : source_buffers) {
    VLOG(5) << "Logical buffer: " << source_buffer->ToString() << "\n";
    auto* source_buffer_constraint = GetBufferLayoutConstraint(*source_buffer);
    if (source_buffer_constraint == nullptr) {
      // This should not happen because we've assigned layouts to all
      // instructions preceding this one.
      return Internal("HloValue %s does not have a layout",
                      source_buffer->ToString());
    }

    if (first_buffer_layout == nullptr) {
      first_buffer_layout = &source_buffer_constraint->layout();
    } else if (!Layout::Equal().MinorToMajorOnly()(
                   source_buffer_constraint->layout(), *first_buffer_layout)) {
      // The value set is ambiguous for this index and the different source
      // buffers have different layouts. This case is possible in valid XLA
      // computations because we do not propagate BufferLayoutConstraints to all
      // HloValues which may alias the constrained HloValue at some
      // point in the computation.
      return FailedPrecondition(
          "Array at index {%s} in instruction %s aliases buffers %s "
          "and %s which have different layouts",
          absl::StrJoin(index, ","), instruction->name(),
          source_buffers[0]->ToString(), source_buffer->ToString());
    }
  }

  TF_RET_CHECK(first_buffer_layout != nullptr);
  return *first_buffer_layout;
}

namespace {

// For fusion instructions, set the layout of each fused parameter instruction
// to match the layout of its corresponding fusion instruction operand. Also,
// set the layout of the fused root to match the layout of the fusion
// instruction itself.
absl::Status SetFusionLayouts(HloInstruction* fusion) {
  TF_RET_CHECK(fusion->opcode() == HloOpcode::kFusion);
  for (auto* fused_instruction :
       fusion->fused_instructions_computation()->MakeInstructionPostOrder()) {
    if (fused_instruction->opcode() == HloOpcode::kParameter) {
      const HloInstruction* fusion_operand =
          fusion->operand(fused_instruction->parameter_number());
      DCHECK(ShapeUtil::Compatible(fusion_operand->shape(),
                                   fused_instruction->shape()));
      ABSL_RETURN_IF_ERROR(LayoutUtil::CopyLayoutBetweenShapes(
          fusion_operand->shape(), fused_instruction->mutable_shape()));
    } else if (fused_instruction == fusion->fused_expression_root()) {
      // The layout of the root of the fused expression must match the fusion
      // instruction layout.
      DCHECK(
          ShapeUtil::Compatible(fusion->shape(), fused_instruction->shape()));
      ABSL_RETURN_IF_ERROR(LayoutUtil::CopyLayoutBetweenShapes(
          fusion->shape(), fused_instruction->mutable_shape()));
    } else if (fused_instruction->opcode() == HloOpcode::kGetTupleElement) {
      // A GTE inherits its layout from its operand (which should ultimately be
      // a parameter).
      ABSL_RETURN_IF_ERROR(LayoutUtil::CopyLayoutBetweenShapes(
          fused_instruction->operand(0)->shape().tuple_shapes(
              fused_instruction->tuple_index()),
          fused_instruction->mutable_shape()));
    } else if (fused_instruction->opcode() == HloOpcode::kConstant &&
               Cast<HloConstantInstruction>(fused_instruction)->HasLiteral()) {
      // Give constants the layout of their literal.
      ABSL_RETURN_IF_ERROR(LayoutUtil::CopyLayoutBetweenShapes(
          fused_instruction->literal().shape(),
          fused_instruction->mutable_shape()));
    } else if (fused_instruction->opcode() == HloOpcode::kConstant) {
      if (!LayoutUtil::HasLayout(fused_instruction->shape())) {
        LayoutUtil::SetToDefaultLayout(fused_instruction->mutable_shape());
      }
    } else if (fused_instruction->opcode() == HloOpcode::kInfeed) {
      // Nop; leave the infeed layout alone.
    } else if (!fusion->IsCustomFusion()) {
      // Other instructions don't have layouts inside of fusion nodes.
      // But do not clear layouts for other instructions in custom fusion nodes.
      LayoutUtil::ClearLayout(fused_instruction->mutable_shape());
    }
  }

  return absl::OkStatus();
}

// Copies operand layouts to the output subtrees that forward them, as
// identified by GetForwardedInputOutputPairs.
absl::Status SetForwardedOperandResultLayouts(HloInstruction* instruction) {
  for (const auto& [operand, output_prefix] :
       GetForwardedInputOutputPairs(instruction)) {
    const Shape& operand_subtree = ShapeUtil::GetSubshape(
        instruction->operand(operand.operand_number)->shape(),
        operand.operand_index);
    Shape* output_subtree = ShapeUtil::GetMutableSubshape(
        instruction->mutable_shape(), output_prefix);
    ABSL_RETURN_IF_ERROR(
        LayoutUtil::CopyLayoutBetweenShapes(operand_subtree, output_subtree));
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status LayoutAssignment::AssignLayouts(LayoutConstraints& constraints) {
  HloComputation* computation = constraints.computation();
  VLOG(2) << "Assigning layouts to computation: " << computation->name();

  XLA_VLOG_LINES(2, ToString(constraints));

  for (HloInstruction* instruction : computation->MakeInstructionPostOrder()) {
    if (instruction->opcode() == HloOpcode::kBitcast) {
      // bitcasts are inherently layout sensitive and so a bitcast instruction
      // present in the IR before layout assignment is a bug.
      return Internal(
          "Unexpected bitcast operation seen during layout assignment: %s.",
          instruction->ToString());
    }
    LayoutUtil::ClearLayout(instruction->mutable_shape());

    // Set the layouts of the array shapes this instruction defines as indicated
    // by the respective BufferLayoutConstraints. Any array shapes in the output
    // of the instruction which are not defined by the instruction (eg, array
    // elements in a Tuple instruction) will be assigned below via inference.
    for (const auto& [index, value_set] :
         dataflow_analysis_->GetInstructionValueSet(instruction)) {
      for (const HloValue* buffer : value_set.values()) {
        if (!buffer->shape().IsArray() ||
            buffer->instruction() != instruction) {
          continue;
        }
        auto* buffer_layout_constraint = GetBufferLayoutConstraint(*buffer);
        TF_RET_CHECK(buffer_layout_constraint != nullptr);
        Shape* buffer_subshape = ShapeUtil::GetMutableSubshape(
            instruction->mutable_shape(), buffer->index());
        *buffer_subshape->mutable_layout() = buffer_layout_constraint->layout();
      }
    }
    if (instruction->opcode() == HloOpcode::kConstant &&
        Cast<HloConstantInstruction>(instruction)->HasLiteral()) {
      // Clear the preassigned shape layout first so RelayoutConstant updates
      // the underlying literal when its layout differs from constant_shape.
      Shape constant_shape = instruction->shape();
      LayoutUtil::ClearLayout(instruction->mutable_shape());
      ShapeUtil::ForEachSubshape(
          constant_shape,
          [instruction](const Shape& subshape, const ShapeIndex& index) {
            if (subshape.IsArray() && subshape.has_layout()) {
              instruction->RelayoutConstant(subshape.layout(), index);
            }
          });
    }

    // Create a copy of an operand if the operand instruction's layout does not
    // match the use constraint (OperandLayoutConstraint). Do this before
    // assigning output layouts via aliases because inserted copies might
    // change the layouts we want to set on aliased outputs.
    for (int64_t operand_no = 0; operand_no < instruction->operand_count();
         ++operand_no) {
      const ShapeLayout* operand_layout =
          constraints.OperandLayout(instruction, operand_no);
      if (operand_layout != nullptr) {
        ABSL_RETURN_IF_ERROR(CopyOperandIfLayoutsDiffer(
            *operand_layout, instruction, operand_no));
      } else {
        VLOG(2) << "operand " << operand_no << " has no constraint";
      }
    }
    VLOG(3) << "Instruction after copies on operands:"
            << instruction->ToString() << "\n";

    // Copy operand layouts to forwarded outputs. Read layouts from current
    // operands because the dataflow analysis predates the copies inserted
    // above.
    ABSL_RETURN_IF_ERROR(SetForwardedOperandResultLayouts(instruction));
    VLOG(3) << "Instruction layout after forwarding:"
            << instruction->ToString();

    // Any remaining layouts in the output of the instruction must be
    // inferrable using points-to analysis.
    ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachMutableSubshapeWithStatus(
        instruction->mutable_shape(),
        [instruction, this](Shape* subshape, const ShapeIndex& index) {
          if (subshape->has_layout() || !subshape->IsArray()) {
            return absl::OkStatus();
          }
          // Set Layout of subshape to match layout of LogicalBuffer which
          // produces it.
          ABSL_ASSIGN_OR_RETURN(*subshape->mutable_layout(),
                                InferArrayLayout(instruction, index));
          return absl::OkStatus();
        }));
    VLOG(3) << "Instruction layout:" << instruction->ToString();

    if (instruction->opcode() == HloOpcode::kFusion) {
      ABSL_RETURN_IF_ERROR(SetFusionLayouts(instruction));
    }

    VLOG(3) << "Resulting instruction:" << instruction->ToString() << "\n";

    // Shape must be valid.
    ABSL_RETURN_IF_ERROR(
        ShapeUtil::ValidateShapeWithOptionalLayout(instruction->shape()));

    // Verify all layouts in the shape have been set.
    TF_RET_CHECK(LayoutUtil::HasLayout(instruction->shape()));
  }
  // Copy the root instruction's result if its layout does not match the result
  // layout constraint.
  if (constraints.ResultLayout() != nullptr &&
      constraints.ResultLayout()->AnyMinorToMajorInLayoutIsSet()) {
    Shape result_shape = constraints.ResultLayout()->shape();
    // A tuple can mix explicitly constrained and automatically chosen layouts.
    // Fill only the unconstrained leaves from the assigned root so that a
    // missing layout does not suppress copies for the constrained leaves.
    ShapeUtil::ForEachMutableSubshape(
        &result_shape, [&](Shape* subshape, const ShapeIndex& index) {
          if (subshape->IsArray() &&
              !LayoutUtil::HasMinorToMajorSetInLayout(*subshape)) {
            *subshape->mutable_layout() =
                ShapeUtil::GetSubshape(computation->root_instruction()->shape(),
                                       index)
                    .layout();
          }
        });
    ShapeLayout result_layout(result_shape);
    // Clear out memory space in layout. Host offloader will do the
    // analysis later.
    ABSL_RETURN_IF_ERROR(ResetMemorySpaceInLayout(result_layout));
    // Layout assignment at this point only does minor-to-major assignment so
    // tiling info should be ignored here for comparison.
    VLOG(5) << "Computation result layout needs root copying\n";
    if (!result_layout.MatchesLayoutInShape(
            computation->root_instruction()->shape(),
            /*minor_to_major_only=*/true)) {
      ABSL_ASSIGN_OR_RETURN(
          HloInstruction * new_root,
          CreateCopyWithNewLayout(result_layout.shape(),
                                  computation->root_instruction()));
      computation->set_root_instruction(new_root);
    } else {
      // Copy the tiling info/tail_padding_alignment_in_elements specified in
      // result layout.
      auto copy_tiling = [&result_layout](xla::Shape* subshape,
                                          const xla::ShapeIndex& index) {
        if (subshape->IsArray()) {
          const Shape& result_shape =
              ShapeUtil::GetSubshape(result_layout.shape(), index);
          if (!result_shape.layout().tiles().empty()) {
            subshape->mutable_layout()->mutable_tiles()->assign(
                result_shape.layout().tiles().begin(),
                result_shape.layout().tiles().end());
          }
          subshape->mutable_layout()->set_element_size_in_bits(
              result_shape.layout().element_size_in_bits());
          subshape->mutable_layout()->set_tail_padding_alignment_in_elements(
              result_shape.layout().tail_padding_alignment_in_elements());
        }
      };
      xla::ShapeUtil::ForEachMutableSubshape(
          computation->root_instruction()->mutable_shape(), copy_tiling);
    }
  }
  VLOG(5) << "Final computation layout:" << computation->name() << ":"
          << constraints.computation_constraint().ToString() << "\n";
  VLOG(5) << "Root instruction:" << computation->root_instruction()->ToString()
          << "\n";
  return absl::OkStatus();
}

void LayoutAssignment::CalculateComputationLayout(
    LayoutConstraints* constraints) {
  auto update_layout = [this](const HloInstruction* operand,
                              ShapeLayout* update,
                              const Shape* forced_reference_shape) {
    if (operand == nullptr || update == nullptr ||
        !ShapeUtil::Compatible(operand->shape(), update->shape())) {
      return;
    }
    ShapeUtil::ForEachSubshape(
        operand->shape(), [this, operand, update, forced_reference_shape](
                              const Shape& subshape, const ShapeIndex& index) {
          if (!subshape.IsArray()) {
            return;
          }
          const BufferLayoutConstraint* param_constraint =
              GetConstrainedLayoutAtIndex(operand, index);
          if (param_constraint == nullptr) {
            return;
          }
          const Shape& target_subshape =
              ShapeUtil::GetSubshape(update->shape(), index);
          const bool leaf_is_forced =
              forced_reference_shape != nullptr &&
              LayoutUtil::HasMinorToMajorSetInLayout(
                  ShapeUtil::GetSubshape(*forced_reference_shape, index));
          if (!LayoutUtil::HasMinorToMajorSetInLayout(target_subshape) ||
              (!leaf_is_forced &&
               !Layout::Equal().MinorToMajorOnly()(
                   target_subshape.layout(), param_constraint->layout()))) {
            VLOG(5) << index << ":" << param_constraint->layout().ToString()
                    << "\n";
            ResetLayoutPreservingMemorySpace(
                update, index,
                forced_reference_shape != nullptr
                    ? ShapeUtil::GetSubshape(*forced_reference_shape, index)
                    : target_subshape,
                param_constraint->layout());
          }
        });
  };

  const int64_t priority = current_priority_ + kSubcomputationPriorityBoost;
  HloComputation* computation = constraints->computation();
  const bool is_entry = computation->IsEntryComputation();
  ComputationLayoutConstraint* callee_constraint =
      constraints->mutable_computation_constraint();
  const std::optional<ComputationLayout> entry_ref =
      is_entry ? std::make_optional(*entry_computation_layout_) : std::nullopt;
  ComputationLayout callee_layout =
      is_entry ? *entry_ref : callee_constraint->computation_layout();

  if (!pinned_result_computations_.contains(computation)) {
    update_layout(computation->root_instruction(),
                  callee_layout.mutable_result_layout(),
                  is_entry ? &entry_ref->result_shape() : nullptr);
  }
  int64_t operand_no = 0;
  for (auto* operand : computation->parameter_instructions()) {
    update_layout(operand, callee_layout.mutable_parameter_layout(operand_no),
                  is_entry ? &entry_ref->parameter_shape(operand_no) : nullptr);
    ++operand_no;
  }

  VLOG(2) << "Set callee layout: " << computation->name() << ":"
          << callee_layout.ToString()
          << "; original priority = " << callee_constraint->priority() << "\n";
  callee_constraint->ResetComputationLayout(
      callee_layout, std::max<int64_t>(priority, callee_constraint->priority()),
      !is_entry || entry_ref->result_layout().AnyMinorToMajorInLayoutIsSet() ||
          callee_constraint->result_layout_is_set());
  if (is_entry) {
    *entry_computation_layout_ = constraints->computation_layout();
  }
}

void LayoutAssignment::InitUnconstrainedBuffers(
    absl::Span<HloComputation* const> computations) {
  absl::flat_hash_set<const HloComputation*> computation_set(
      computations.begin(), computations.end());
  for (const HloValue* buffer : dataflow_analysis_->values()) {
    if (buffer->IsArray() &&
        computation_set.contains(buffer->instruction()->parent())) {
      unconstrained_buffer_ids_.insert(buffer->id());
    }
  }
}

absl::Status LayoutAssignment::AddCustomCallConstraints(
    LayoutConstraints* constraints) {
  for (HloInstruction* instruction :
       constraints->computation()->MakeInstructionPostOrder()) {
    if (!IsLayoutConstrainedCustomCall(instruction)) {
      continue;
    }
    const HloCustomCallInstruction* custom_call =
        DynCast<HloCustomCallInstruction>(instruction);

    ABSL_RETURN_IF_ERROR(EnforceInstructionLayout(custom_call->shape(),
                                                  custom_call,
                                                  /*dfs=*/true,
                                                  /*allow_alias=*/true));
    if (custom_call->IsCustomCall("LayoutConstraint")) {
      ABSL_RETURN_IF_ERROR(
          EnforceOperandLayout(custom_call->shape(), custom_call, 0));
    } else {
      for (int64_t i = 0; i < custom_call->operand_count(); ++i) {
        if (AnyOperandBufferForwarded(custom_call, i)) {
          TF_RET_CHECK(AllOperandBuffersForwarded(custom_call, i))
              << "Partial alias of an operand is not supported";
        } else {
          ABSL_RETURN_IF_ERROR(EnforceOperandLayout(
              custom_call->operand_shapes_with_layout()[i], custom_call, i));
          if (instruction->operand(i)->opcode() == HloOpcode::kCopy) {
            ABSL_RETURN_IF_ERROR(EnforceOperandLayout(
                custom_call->operand_shapes_with_layout()[i],
                custom_call->operand(i), 0));
          }
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::Status LayoutAssignment::AssignLayoutsToUnconstrainedBuffers() {
  while (!unconstrained_buffer_ids_.empty()) {
    int unconstrained_count = unconstrained_buffer_ids_.size();

    // Arbitrarily pick the first unconstrained buffer and assign a layout.
    // Constants use their literal's layout; other buffers get a default layout.
    // unconstrained_buffer_ids_ has a stable sort based on HloValue::Id.
    const HloValue& buffer =
        dataflow_analysis_->GetValue(*unconstrained_buffer_ids_.begin());
    const HloInstruction* instruction = buffer.instruction();
    Layout new_layout =
        (instruction->opcode() == HloOpcode::kConstant &&
         Cast<HloConstantInstruction>(instruction)->HasLiteral())
            ? ShapeUtil::GetSubshape(instruction->literal().shape(),
                                     buffer.index())
                  .layout()
            : GetUnconstrainedLayout(buffer);
    ABSL_RETURN_IF_ERROR(SetBufferLayout(new_layout, buffer,
                                         /*mandatory=*/false));

    ABSL_RETURN_IF_ERROR(PropagateConstraints());

    // Verify progress is being made by checking that the number of
    // unconstrained buffers decreased.
    CHECK_LT(unconstrained_buffer_ids_.size(), unconstrained_count);
  }
  return absl::OkStatus();
}

namespace {

void CopyMemorySpace(const Shape& src, Shape* dst) {
  ShapeUtil::ForEachMutableSubshape(
      dst, [&](Shape* dst_subshape, const ShapeIndex& index) {
        const Shape& src_subshape = ShapeUtil::GetSubshape(src, index);
        if (src_subshape.IsArray() && src_subshape.has_layout()) {
          dst_subshape->mutable_layout()->set_memory_space(
              src_subshape.layout().memory_space());
        }
      });
}

}  // namespace

absl::Status LayoutAssignment::PropagateComputationLayouts(
    HloComputation* computation, ComputationLayout* computation_layout) {
  ComputationLayout computed_computation_layout(
      computation->ComputeProgramShape(),
      /*ignore_layouts=*/false);
  for (int64_t i = 0; i < computed_computation_layout.parameter_count(); ++i) {
    ShapeLayout* param_layout = computation_layout->mutable_parameter_layout(i);
    bool needs_assign = false;
    ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachSubshapeWithStatus(
        param_layout->shape(),
        [&](const Shape& subshape,
            const ShapeIndex& shape_index) -> absl::Status {
          if (!subshape.IsArray()) {
            return absl::OkStatus();
          }
          if (!LayoutUtil::HasMinorToMajorSetInLayout(subshape)) {
            needs_assign = true;
            return absl::OkStatus();
          }
          const auto& computed_subshape = ShapeUtil::GetSubshape(
              computed_computation_layout.parameter_shape(i), shape_index);
          if (!Layout::Equal().MinorToMajorOnly()(subshape.layout(),
                                                  computed_subshape.layout())) {
            return Internal(
                "Assigned parameter shape %s does not match layout of "
                "computation shape: %s",
                computed_computation_layout.ToString(),
                computation_layout->ToString());
          }
          return absl::OkStatus();
        }));
    if (needs_assign) {
      Shape new_shape = computed_computation_layout.parameter_shape(i);
      CopyMemorySpace(param_layout->shape(), &new_shape);
      *param_layout = ShapeLayout(new_shape);
      VLOG(4) << "Assigning layout to parameter " << i << " of computation "
              << computation->name() << ": " << param_layout->ToString();
    }
  }
  ShapeLayout* result_layout = computation_layout->mutable_result_layout();
  if (!result_layout->MinorToMajorInLayoutIsSet()) {
    Shape new_shape = computed_computation_layout.result_shape();
    CopyMemorySpace(result_layout->shape(), &new_shape);
    *result_layout = ShapeLayout(new_shape);
    VLOG(4) << "Assigning result layout of computation " << computation->name()
            << ": " << result_layout->ToString();
  } else {
    TF_RET_CHECK(
        Shape::Equal().IgnoreDynamicDimension().MinorToMajorOnlyInLayout()(
            computed_computation_layout.result_layout().shape(),
            result_layout->shape()));
  }
  return absl::OkStatus();
}

// Prepares the HLO module for layout assignment by modifying the graph to
// avoid layout conflicts and simplify propagation.
//
// Specifically, this method:
// 1. Adds copies to operands of instructions that alias inputs to outputs
//    (like Send and certain CustomCalls) when those operands have layout
//    constraints. This decouples the input and output layouts, avoiding
//    propagation conflicts that are difficult to resolve later due to
//    complex buffer aliasing.
// 2. Clones conditional branch computations that have multiple callsites.
//    This allows each conditional callsite to have independent layout
//    assignments for its branches, preventing conflicts if different
//    callsites require different layouts for the same branch.
absl::Status LayoutAssignment::PrepareHloForLayoutAssignment(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  std::vector<std::pair<HloInstruction*, int64_t>> operands_to_copy;
  for (HloComputation* computation : module->computations(execution_threads)) {
    for (HloInstruction* instruction : computation->instructions()) {
      // Add copy to the operand of Send instructions, since we cannot call
      // SetOperandLayout on Send instructions as it aliases its input to the
      // output.
      //
      // TODO(b/68493863): Remove this once we can call SetOperandLayout() on
      // the operand buffers that aliases with the output.
      if (instruction->opcode() == HloOpcode::kSend) {
        operands_to_copy.emplace_back(instruction, 0);
      } else if (IsLayoutConstrainedCustomCall(instruction)) {
        // If there is both a layout constraint on operands of a custom call,
        // and aliasing constraint between output and operand, then it is
        // simpler and safer to copy the operand before we assign layouts.
        // Copying the operand during layout assignment is complicated because
        // we may not update buffer aliasing information correctly at that
        // stage. If we don't copy before layout assignment, and the backend
        // imposes additional restraints on the operand (eg: if operand is a
        // dot), then attempting to make a copy during layout assignment may
        // still lead to wrong result due to incomplete propagation of buffer
        // aliasing information depending on ordering of constraints. We expect
        // that unnecessary copies may be optimized out by later passes.
        absl::flat_hash_set<int64_t> processed;
        for (const auto& output_operand_pair :
             instruction->output_operand_aliasing()) {
          int operand_no = output_operand_pair.second.first;
          if (!processed.contains(operand_no)) {
            operands_to_copy.emplace_back(instruction, operand_no);
            processed.insert(operand_no);
          }
        }
      }
    }
    for (const auto [instruction, operand_no] : operands_to_copy) {
      ABSL_RETURN_IF_ERROR(AddCopyForOperand(instruction, operand_no));
    }
    operands_to_copy.clear();
  }

  // Clone Conditional computations with multiple callsites, repeating until
  // nested shared conditional branches inside cloned outer branches are also
  // cloned.
  struct CloneRequest {
    HloInstruction* caller;
    HloComputation* computation;
  };
  std::vector<CloneRequest> clone_requests;
  while (true) {
    clone_requests.clear();
    for (HloComputation* computation :
         module->computations(execution_threads)) {
      auto caller_instructions = computation->caller_instructions();
      if (caller_instructions.size() <= 1) {
        continue;
      }
      std::vector<HloInstruction*> cond_callers;
      for (HloInstruction* caller : caller_instructions) {
        if (caller->opcode() == HloOpcode::kConditional) {
          cond_callers.push_back(caller);
        }
      }
      if (cond_callers.empty()) {
        continue;
      }
      absl::c_sort(cond_callers, HloPtrComparator{});
      // If all unique caller instructions are conditionals that we want to
      // clone, leave the first one using the original computation to avoid
      // redundant cloning and prevent the original computation from becoming
      // dead.
      size_t first_to_clone =
          caller_instructions.size() == cond_callers.size() ? 1 : 0;
      for (size_t i = first_to_clone; i < cond_callers.size(); ++i) {
        clone_requests.push_back({cond_callers[i], computation});
      }
    }
    if (clone_requests.empty()) {
      break;
    }
    for (const auto& request : clone_requests) {
      HloComputation* clone =
          module->AddEmbeddedComputation(request.computation->Clone());
      for (int64_t k = 0; k < request.caller->branch_count(); ++k) {
        if (request.computation == request.caller->branch_computation(k)) {
          request.caller->set_branch_computation(k, clone);
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::Status LayoutAssignment::VerifyEntryComputationLayout(
    const HloModule* module) const {
  const HloComputation* entry = module->entry_computation();
  TF_RET_CHECK(entry_computation_layout_->parameter_count() ==
               entry->num_parameters());
  for (int64_t i = 0; i < entry->num_parameters(); ++i) {
    TF_RET_CHECK(
        ShapeUtil::Compatible(entry_computation_layout_->parameter_shape(i),
                              entry->parameter_instruction(i)->shape()));
  }
  TF_RET_CHECK(ShapeUtil::Compatible(entry_computation_layout_->result_shape(),
                                     entry->root_instruction()->shape()));
  return absl::OkStatus();
}

absl::StatusOr<std::vector<HloComputation*>> LayoutAssignment::SetupPropagation(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  ABSL_ASSIGN_OR_RETURN(auto dataflow_analysis,
                        HloDataflowAnalysis::Run(
                            *module, /*ssa_form=*/false,
                            /*bitcast_defines_value=*/false, execution_threads,
                            /*propagate_through_calls=*/false,
                            /*precompute_uses=*/std::nullopt,
                            /*propagate_through_control_flow=*/false));
  SetDataflowAnalysis(std::move(dataflow_analysis));
  std::vector<HloComputation*> computations_to_work =
      module->MakeNonfusionComputations(execution_threads);
  HloComputation* entry = module->entry_computation();
  SynchronizeForcedInputOutputAliasing(module);
  const bool has_entry_layout =
      entry_computation_layout_->AnyMinorToMajorInLayoutIsSet();
  computation_layouts_.emplace(
      entry, std::make_unique<LayoutConstraints>(
                 entry, has_entry_layout ? entry_computation_layout_ : nullptr,
                 has_entry_layout ? LayoutConstraint::kGivenPriority
                                  : LayoutConstraint::kDefaultPriority));
  return computations_to_work;
}

void LayoutAssignment::SynchronizeForcedInputOutputAliasing(HloModule* module) {
  module->input_output_alias_config().ForEachAlias(
      [&](const ShapeIndex& output_index,
          const HloInputOutputAliasConfig::Alias& alias) {
        const auto param = alias.parameter_number;
        const auto& index = alias.parameter_index;
        const Shape& saved_param = ShapeUtil::GetSubshape(
            saved_entry_computation_layout_.parameter_shape(param), index);
        const Shape& saved_result = ShapeUtil::GetSubshape(
            saved_entry_computation_layout_.result_shape(), output_index);
        if (!saved_param.IsArray() || !saved_result.IsArray()) {
          return;
        }
        const bool param_is_forced =
            LayoutUtil::HasMinorToMajorSetInLayout(saved_param);
        const bool result_is_forced =
            LayoutUtil::HasMinorToMajorSetInLayout(saved_result);
        if (param_is_forced && !result_is_forced) {
          ResetLayoutPreservingMemorySpace(
              entry_computation_layout_->mutable_result_layout(), output_index,
              saved_result, saved_param.layout());
        } else if (!param_is_forced && result_is_forced) {
          ResetLayoutPreservingMemorySpace(
              entry_computation_layout_->mutable_parameter_layout(param), index,
              saved_param, saved_result.layout());
        }
      });
}

absl::Status LayoutAssignment::PropagateConstrainedInputOutputAliasing(
    HloModule* module, absl::Span<HloComputation* const> computations_to_work) {
  HloComputation* entry = module->entry_computation();
  bool any_propagated = false;
  absl::flat_hash_map<HloValue::Id, int64_t> override_counts;
  ABSL_RETURN_IF_ERROR(
      module->input_output_alias_config().ForEachAliasWithStatus(
          [&](const ShapeIndex& output_index,
              const HloInputOutputAliasConfig::Alias& alias) -> absl::Status {
            const int64_t param = alias.parameter_number;
            const ShapeIndex& index = alias.parameter_index;
            const HloInstruction* param_inst =
                entry->parameter_instruction(param);
            const HloInstruction* root_inst = entry->root_instruction();
            const BufferLayoutConstraint* param_c =
                GetConstrainedLayoutAtIndex(param_inst, index);
            const BufferLayoutConstraint* result_c =
                GetConstrainedLayoutAtIndex(root_inst, output_index);
            if ((param_c == nullptr && result_c == nullptr) ||
                (param_c != nullptr && result_c != nullptr &&
                 (Layout::Equal().MinorToMajorOnly()(param_c->layout(),
                                                     result_c->layout()) ||
                  (param_c->mandatory() && result_c->mandatory())))) {
              return absl::OkStatus();
            }
            bool use_result = false;
            if (param_c == nullptr) {
              use_result = true;
            } else if (result_c == nullptr) {
              use_result = false;
            } else if (result_c->mandatory() != param_c->mandatory()) {
              use_result = result_c->mandatory();
            } else {
              use_result = result_c->priority() >= param_c->priority();
            }
            const BufferLayoutConstraint* src_c =
                use_result ? result_c : param_c;
            Layout clean_layout = src_c->layout();
            clean_layout.set_memory_space(Layout::kDefaultMemorySpace);
            return ConstrainOrOverrideBuffersAtIndex(
                use_result ? param_inst : root_inst,
                use_result ? index : output_index, clean_layout, src_c->dfs(),
                src_c->priority(),
                (param_c != nullptr && result_c != nullptr) ? &override_counts
                                                            : nullptr,
                &any_propagated, /*enforcing_user=*/nullptr,
                /*allow_mandatory_override=*/param_c != nullptr &&
                    result_c != nullptr);
          }));
  if (any_propagated) {
    ABSL_RETURN_IF_ERROR(PropagateConstraints());
    ABSL_RETURN_IF_ERROR(HloDataflowPropagation::Run(computations_to_work));
  }
  return absl::OkStatus();
}

absl::Status LayoutAssignment::ResolveInputOutputAliasing(HloModule* module) {
  HloComputation* entry = module->entry_computation();
  LayoutConstraints* entry_constraints = mutable_computation_constraints(entry);
  ComputationLayout* entry_constraint =
      entry_constraints->mutable_computation_constraint()
          ->mutable_computation_layout();
  ComputationLayout pinned_entry = saved_entry_computation_layout_;
  absl::flat_hash_map<HloValue::Id, int64_t> override_counts;
  int64_t resolve_priority =
      std::max(current_priority_,
               MaxBufferPriorityAt(entry->root_instruction())) +
      1;
  for (const HloInstruction* param_inst : entry->parameter_instructions()) {
    resolve_priority =
        std::max(resolve_priority, MaxBufferPriorityAt(param_inst) + 1);
  }
  current_priority_ = resolve_priority;
  bool changed = false;
  ABSL_RETURN_IF_ERROR(
      module->input_output_alias_config().ForEachAliasWithStatus(
          [&](const ShapeIndex& output_index,
              const HloInputOutputAliasConfig::Alias& alias) -> absl::Status {
            const int64_t param = alias.parameter_number;
            const ShapeIndex& index = alias.parameter_index;
            const Shape& saved_param = ShapeUtil::GetSubshape(
                saved_entry_computation_layout_.parameter_shape(param), index);
            const Shape& saved_result = ShapeUtil::GetSubshape(
                saved_entry_computation_layout_.result_shape(), output_index);
            const bool param_is_forced =
                LayoutUtil::HasMinorToMajorSetInLayout(saved_param);
            const bool result_is_forced =
                LayoutUtil::HasMinorToMajorSetInLayout(saved_result);
            if (param_is_forced && result_is_forced) {
              return absl::OkStatus();
            }
            ABSL_ASSIGN_OR_RETURN(
                Layout param_layout,
                InferArrayLayout(entry->parameter_instruction(param), index));
            ABSL_ASSIGN_OR_RETURN(
                Layout result_layout,
                InferArrayLayout(entry->root_instruction(), output_index));
            const Layout& target_layout =
                param_is_forced ? saved_param.layout()
                                : (result_is_forced ? saved_result.layout()
                                                    : result_layout);
            ResetLayoutPreservingMemorySpace(
                pinned_entry.mutable_parameter_layout(param), index,
                saved_param, target_layout);
            ResetLayoutPreservingMemorySpace(
                pinned_entry.mutable_result_layout(), output_index,
                saved_result, target_layout);
            if (param_layout.minor_to_major() ==
                    target_layout.minor_to_major() &&
                result_layout.minor_to_major() ==
                    target_layout.minor_to_major()) {
              return absl::OkStatus();
            }
            changed = true;
            ResetLayoutPreservingMemorySpace(
                entry_constraint->mutable_result_layout(), output_index,
                saved_result, target_layout);
            Layout buffer_layout = target_layout;
            buffer_layout.set_memory_space(Layout::kDefaultMemorySpace);
            if (param_layout.minor_to_major() !=
                target_layout.minor_to_major()) {
              ABSL_RETURN_IF_ERROR(ConstrainOrOverrideBuffersAtIndex(
                  entry->parameter_instruction(param), index, buffer_layout,
                  /*dfs=*/true, current_priority_, &override_counts, nullptr,
                  /*enforcing_user=*/nullptr,
                  /*allow_mandatory_override=*/true));
            }
            if (result_layout.minor_to_major() !=
                    target_layout.minor_to_major() &&
                ShapeUtil::IndexIsValid(entry->root_instruction()->shape(),
                                        output_index) &&
                CanOverrideLocalRootAtIndex(entry->root_instruction(),
                                            output_index, entry)) {
              ABSL_RETURN_IF_ERROR(ConstrainOrOverrideBuffersAtIndex(
                  entry->root_instruction(), output_index, buffer_layout,
                  /*dfs=*/true, current_priority_, &override_counts,
                  /*changed=*/nullptr, /*enforcing_user=*/nullptr,
                  /*allow_mandatory_override=*/true));
            }
            return absl::OkStatus();
          }));
  if (changed) {
    pinned_result_computations_.erase(entry);
    entry_constraints->SetResultLayout(
        this, entry_constraint->result_layout().shape(), current_priority_);
    ABSL_RETURN_IF_ERROR(PropagateConstraints());
    *entry_computation_layout_ = pinned_entry;
    CalculateComputationLayout(entry_constraints);
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> LayoutAssignment::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // All layouts are reset then reassigned by this pass.
  VLOG(2) << "Running layout assignment on module " << module->name();
  Init();

  ABSL_RETURN_IF_ERROR(
      PrepareHloForLayoutAssignment(module, execution_threads));
  copy_disabled_while_computations_ =
      WhileUtil::GetCopyDisabledWhileLoopComputations(module);

  ABSL_RETURN_IF_ERROR(VerifyEntryComputationLayout(module));

  ABSL_ASSIGN_OR_RETURN(std::vector<HloComputation*> computations_to_work,
                        SetupPropagation(module, execution_threads));

  // Initialize constraints for all computations and walk all HloValues in
  // the module to populate unconstrained_buffer_ids_.
  for (HloComputation* computation : computations_to_work) {
    mutable_computation_constraints(computation);
  }
  InitUnconstrainedBuffers(computations_to_work);

  // Add mandatory, backend, and custom call constraints for all computations
  // and propagate constraints in a module level worklist pass.
  for (HloComputation* computation : computations_to_work) {
    LayoutConstraints* constraints =
        mutable_computation_constraints(computation);
    ABSL_RETURN_IF_ERROR(AddMandatoryConstraints(constraints));
    ABSL_RETURN_IF_ERROR(AddBackendConstraints(constraints));
    ABSL_RETURN_IF_ERROR(AddCustomCallConstraints(constraints));
  }

  ABSL_RETURN_IF_ERROR(PropagateConstraints());

  // Propagate constrained HloValues across computation boundaries into
  // unconstrained HloValues before assigning default layouts.
  ABSL_RETURN_IF_ERROR(HloDataflowPropagation::Run(computations_to_work));
  ABSL_RETURN_IF_ERROR(
      PropagateConstrainedInputOutputAliasing(module, computations_to_work));

  propagate_cross_computation_constraints_ = true;
  ABSL_RETURN_IF_ERROR(AssignLayoutsToUnconstrainedBuffers());
  propagate_cross_computation_constraints_ = false;

  for (HloComputation* computation : computations_to_work) {
    LayoutConstraints* constraints =
        mutable_computation_constraints(computation);
    ABSL_RETURN_IF_ERROR(AddSubcomputationLayoutConstraints(constraints));
    ABSL_RETURN_IF_ERROR(PropagateConstraints());
    CalculateComputationLayout(constraints);
  }
  current_priority_ += 1;
  ABSL_RETURN_IF_ERROR(ResolveInputOutputAliasing(module));

  // All logical buffers should have constraints at this point. All that
  // remains is assign the constraints to the buffers and infer layouts for
  // aliased buffers.
  for (auto* computation : computations_to_work) {
    LayoutConstraints* constraints =
        FindOrDie(computation_layouts_, computation).get();
    ABSL_RETURN_IF_ERROR(AssignLayouts(*constraints));
  }
  ABSL_RETURN_IF_ERROR(PropagateComputationLayouts(module->entry_computation(),
                                                   entry_computation_layout_));

  if constexpr (tsl::kIsDebugBuild) {
    // Before validation, update computation_layouts_ with the entry computation
    // layout since it might be modified during PropagateComputationLayouts()
    // above for AUTO layouts.
    *mutable_computation_constraints(module->entry_computation())
         ->mutable_computation_constraint()
         ->mutable_computation_layout() = *entry_computation_layout_;
    ABSL_RETURN_IF_ERROR(CheckLayouts(module, execution_threads));
  }

  return true;
}

/* static */
bool LayoutAssignment::InstructionCanChangeLayout(
    const HloInstruction* instruction) {
  switch (instruction->opcode()) {
    case HloOpcode::kAbs:
    case HloOpcode::kAcos:
    case HloOpcode::kAcosh:
    case HloOpcode::kAsin:
    case HloOpcode::kAsinh:
    case HloOpcode::kAdd:
    case HloOpcode::kAddDependency:
    case HloOpcode::kAnd:
    case HloOpcode::kAtan2:
    case HloOpcode::kAtanh:
    case HloOpcode::kBitcastConvert:
    case HloOpcode::kCeil:
    case HloOpcode::kClamp:
    case HloOpcode::kFma:
    case HloOpcode::kClz:
    case HloOpcode::kCompare:
    case HloOpcode::kComplex:
    case HloOpcode::kConcatenate:
    case HloOpcode::kConvert:
    case HloOpcode::kCos:
    case HloOpcode::kCosh:
    case HloOpcode::kAllGather:
    case HloOpcode::kAllGatherStart:
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kAllToAll:
    case HloOpcode::kCollectiveBroadcast:
    case HloOpcode::kCollectiveReduce:
    case HloOpcode::kCollectivePermute:
    case HloOpcode::kDivide:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kErf:
    case HloOpcode::kExp:
    case HloOpcode::kExp2:
    case HloOpcode::kExpm1:
    case HloOpcode::kFft:
    case HloOpcode::kFloor:
    case HloOpcode::kImag:
    case HloOpcode::kIsFinite:
    case HloOpcode::kLog:
    case HloOpcode::kLog1p:
    case HloOpcode::kLog2:
    case HloOpcode::kLogistic:
    case HloOpcode::kMap:
    case HloOpcode::kMaximum:
    case HloOpcode::kMinimum:
    case HloOpcode::kMultiply:
    case HloOpcode::kMulhi:
    case HloOpcode::kNegate:
    case HloOpcode::kNot:
    case HloOpcode::kOptimizationBarrier:
    case HloOpcode::kOr:
    case HloOpcode::kXor:
    case HloOpcode::kPad:
    case HloOpcode::kPower:
    case HloOpcode::kReal:
    case HloOpcode::kReducePrecision:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kRemainder:
    case HloOpcode::kReverse:
    case HloOpcode::kRoundNearestAfz:
    case HloOpcode::kRoundNearestEven:
    case HloOpcode::kRsqrt:
    case HloOpcode::kScatter:
    case HloOpcode::kSelect:
    case HloOpcode::kSelectAndScatter:
    case HloOpcode::kShiftLeft:
    case HloOpcode::kShiftRightArithmetic:
    case HloOpcode::kShiftRightLogical:
    case HloOpcode::kShuffle:
    case HloOpcode::kSign:
    case HloOpcode::kSin:
    case HloOpcode::kSinh:
    case HloOpcode::kSlice:
    case HloOpcode::kSort:
    case HloOpcode::kTopK:
    case HloOpcode::kSqrt:
    case HloOpcode::kCbrt:
    case HloOpcode::kSubtract:
    case HloOpcode::kStochasticConvert:
    case HloOpcode::kTan:
    case HloOpcode::kTanh:
    case HloOpcode::kPopulationCount:
    case HloOpcode::kTriangularSolve:
    case HloOpcode::kCholesky:
    case HloOpcode::kWhile:
    case HloOpcode::kSetDimensionSize:
    // AllReduce is variadic so it needs to be careful to assign the same layout
    // to the corresponding input argument and Tuple index.
    case HloOpcode::kAllReduce:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kAllReduceDone:
    case HloOpcode::kRaggedAllToAll:
    case HloOpcode::kScan:
      return false;
    case HloOpcode::kAsyncStart:
    case HloOpcode::kAsyncUpdate:
    case HloOpcode::kAsyncDone:
    case HloOpcode::kBatchNormGrad:
    case HloOpcode::kBatchNormInference:
    case HloOpcode::kBatchNormTraining:
    case HloOpcode::kBitcast:
    case HloOpcode::kBroadcast:
    case HloOpcode::kCall:
    case HloOpcode::kCollectivePermuteStart:
    case HloOpcode::kCollectivePermuteDone:
    case HloOpcode::kConditional:
    case HloOpcode::kConstant:
    case HloOpcode::kConvolution:
    case HloOpcode::kCopy:
    case HloOpcode::kCopyStart:
    case HloOpcode::kCopyDone:
    case HloOpcode::kDot:
    case HloOpcode::kFusion:
    case HloOpcode::kGather:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kInfeed:
    case HloOpcode::kIota:
    case HloOpcode::kOutfeed:
    case HloOpcode::kParameter:
    case HloOpcode::kPartitionId:
    case HloOpcode::kRaggedDot:
    case HloOpcode::kRecv:
    case HloOpcode::kRecvDone:
    case HloOpcode::kReduce:
    case HloOpcode::kReplicaId:
    case HloOpcode::kReshape:
    case HloOpcode::kDynamicReshape:
    case HloOpcode::kRng:
    case HloOpcode::kRngBitGenerator:
    case HloOpcode::kRngGetAndUpdateState:
    case HloOpcode::kDotGeneral:
    case HloOpcode::kScaledDot:
    case HloOpcode::kSend:
    case HloOpcode::kSendDone:
    case HloOpcode::kAfterAll:
    case HloOpcode::kTranspose:
    case HloOpcode::kTuple:
    case HloOpcode::kGetDimensionSize:
      return true;
    case HloOpcode::kCustomCall:
      return !instruction->IsCustomCall("LayoutConstraint") &&
             !instruction->IsCustomCall("MoveToHost") &&
             !instruction->IsCustomCall("MoveToDevice");
  }
}

/* static */
bool LayoutAssignment::IsAtMostRank1(const Shape& shape) {
  if (shape.IsArray()) {
    return shape.dimensions().size() <= 1;
  }
  if (shape.IsTuple()) {
    return absl::c_all_of(shape.tuple_shapes(), [](const Shape& subshape) {
      return IsAtMostRank1(subshape);
    });
  }
  return true;
}

void LayoutAssignment::Init() {
  copy_disabled_while_computations_.clear();
  computation_layouts_.clear();
  pinned_result_computations_.clear();
  ClearAddedConstraints();
  unconstrained_buffer_ids_.clear();
  buffer_constraints_.Clear();
  current_priority_ = LayoutConstraint::kBeginningPriority;
}

absl::Status LayoutAssignment::AddCopyForOperand(HloInstruction* instruction,
                                                 int64_t operand_number) {
  HloInstruction* operand = instruction->mutable_operand(operand_number);
  if (operand->opcode() != HloOpcode::kCopy || operand->user_count() > 1) {
    HloInstruction* copy =
        instruction->parent()->AddInstruction(HloInstruction::CreateUnary(
            operand->shape(), HloOpcode::kCopy, operand));
    SetupCopiedInstruction(*operand, copy, {});
    LayoutUtil::ClearLayout(copy->mutable_shape());
    ABSL_RETURN_IF_ERROR(instruction->ReplaceOperandWith(operand_number, copy));
  }
  return absl::OkStatus();
}

}  // namespace xla
