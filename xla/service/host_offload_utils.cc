/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/service/host_offload_utils.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout.h"
#include "xla/service/call_graph.h"
#include "xla/service/computation_layout.h"
#include "xla/service/memory_annotations.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/side_effect_util.h"
#include "xla/util.h"

namespace xla {
namespace host_offload_utils {

namespace {

using ::xla::memory_annotations::kMoveToDeviceCustomCallTarget;
using ::xla::memory_annotations::kMoveToHostCustomCallTarget;

std::optional<ShapeIndex> GetAliasedOutputShapeIndex(
    const HloInstruction* custom_call, int64_t operand_index,
    const ShapeIndex& operand_shape_index = {}) {
  if (custom_call->custom_call_target() == kMoveToDeviceCustomCallTarget ||
      custom_call->custom_call_target() == kMoveToHostCustomCallTarget) {
    // Does not define a new buffer.
    return ShapeIndex{};
  }
  // Check the custom call's output_to_operand_aliasing.
  for (const auto& alias : custom_call->output_operand_aliasing()) {
    if (alias.second.first == operand_index &&
        alias.second.second == operand_shape_index) {
      return alias.first;
    }
  }
  // By default, assume custom calls define new buffers.
  return std::nullopt;
}

}  // namespace

absl::StatusOr<std::vector<InstructionAndShapeIndex>> GetSuccessors(
    const InstructionAndShapeIndex& instruction_and_shape_index,
    const CallGraph& call_graph) {
  std::vector<InstructionAndShapeIndex> result;
  HloInstruction* instruction = instruction_and_shape_index.instruction;
  if (instruction->IsRoot()) {
    // Successor of the root is the call instruction(s).
    const std::vector<HloInstruction*> callers =
        call_graph.GetComputationCallers(instruction->parent());
    for (HloInstruction* caller : callers) {
      result.push_back({caller, instruction_and_shape_index.shape_index});
    }
  }
  for (HloInstruction* user : instruction->users()) {
    if (user->opcode() == HloOpcode::kTuple ||
        (user->opcode() == HloOpcode::kSort && user->shape().IsTuple())) {
      auto operand_indices = user->OperandIndices(instruction);
      for (const auto i : operand_indices) {
        auto tmp_shape_index = instruction_and_shape_index.shape_index;
        tmp_shape_index.push_front(i);
        result.push_back({user, std::move(tmp_shape_index)});
      }
    } else if (user->opcode() == HloOpcode::kGetTupleElement) {
      ShapeIndex tmp_shape_index = instruction_and_shape_index.shape_index;
      if (tmp_shape_index.empty()) {
        // The instruction itself produces the tuple (e.g. a variadic reduce),
        // so the whole tuple is on host and every element read from it is a
        // successor.
        result.push_back({user, std::move(tmp_shape_index)});
      } else if (tmp_shape_index.front() == user->tuple_index()) {
        // This GTE is for the buffer we're tracking.
        tmp_shape_index.pop_front();
        result.push_back({user, std::move(tmp_shape_index)});
      }
    } else if (user->opcode() == HloOpcode::kCall) {
      auto operand_indices = user->OperandIndices(instruction);
      CHECK(user->called_computations().size() == 1)
          << "Expect call to only have one called computation.";
      for (const auto i : operand_indices) {
        HloComputation* called_computation =
            user->called_computations().front();
        HloInstruction* parameter_instruction =
            called_computation->parameter_instruction(i);
        result.push_back(
            {parameter_instruction, instruction_and_shape_index.shape_index});
      }
    } else if (user->opcode() == HloOpcode::kWhile) {
      auto operand_indices = user->OperandIndices(instruction);
      HloComputation* while_body_computation = user->while_body();
      HloComputation* while_condition_computation = user->while_condition();
      for (const auto i : operand_indices) {
        HloInstruction* parameter_instruction =
            while_body_computation->parameter_instruction(i);
        result.push_back(
            {parameter_instruction, instruction_and_shape_index.shape_index});

        HloInstruction* condition_instruction =
            while_condition_computation->parameter_instruction(i);
        result.push_back(
            {condition_instruction, instruction_and_shape_index.shape_index});
      }
    } else if (user->opcode() == HloOpcode::kConditional) {
      auto operand_indices = user->OperandIndices(instruction);
      for (const int64_t index : operand_indices) {
        CHECK(user->branch_computations().size() >= index)
            << "Not enough branch computations for conditional";
        HloComputation* branch_computation =
            user->branch_computation(index - 1);
        HloInstruction* parameter_instruction =
            branch_computation->parameter_instruction(0);
        result.push_back(
            {parameter_instruction, instruction_and_shape_index.shape_index});
      }
    } else if (user->opcode() == HloOpcode::kAsyncStart) {
      auto operand_indices = user->OperandIndices(instruction);
      CHECK(user->called_computations().size() == 1)
          << "Expect async-start to only have one called computation.";
      for (const auto i : operand_indices) {
        HloComputation* called_computation =
            user->called_computations().front();
        HloInstruction* parameter_instruction =
            called_computation->parameter_instruction(i);
        result.push_back(
            {parameter_instruction, instruction_and_shape_index.shape_index});
      }
    } else if (user->opcode() == HloOpcode::kCustomCall) {
      const auto operand_indices = user->OperandIndices(instruction);
      absl::flat_hash_set<ShapeIndex> seen_output_indices;
      for (const auto i : operand_indices) {
        if (std::optional<ShapeIndex> output_shape_index =
                GetAliasedOutputShapeIndex(
                    user, i, instruction_and_shape_index.shape_index)) {
          if (!seen_output_indices.insert(*output_shape_index).second) {
            return absl::InternalError(
                "Found multiple operands of a custom call that reuse the same "
                "output buffer.");
          }
          result.push_back({user, *std::move(output_shape_index)});
        }
      }
    } else {
      result.push_back({user, instruction_and_shape_index.shape_index});
    }
  }
  return result;
}

std::vector<InstructionAndShapeIndex> GetPredecessors(
    const InstructionAndShapeIndex& instruction_and_shape_index,
    const CallGraph& call_graph, std::optional<int64_t> operand_index) {
  std::vector<InstructionAndShapeIndex> result;
  HloInstruction* instruction = instruction_and_shape_index.instruction;
  if (instruction->opcode() == HloOpcode::kGetTupleElement) {
    const int64_t index = instruction->tuple_index();
    auto tmp_shape_index = instruction_and_shape_index.shape_index;
    tmp_shape_index.push_front(index);
    result.push_back({instruction->mutable_operand(0), tmp_shape_index});
  } else if (instruction->opcode() == HloOpcode::kTuple ||
             (instruction->opcode() == HloOpcode::kSort &&
              instruction->shape().IsTuple())) {
    CHECK(!instruction_and_shape_index.shape_index.empty())
        << "Did not store an index before encountering a tuple.";
    auto tmp_shape_index = instruction_and_shape_index.shape_index;
    const int64_t index = tmp_shape_index.front();
    tmp_shape_index.pop_front();
    result.push_back({instruction->mutable_operand(index), tmp_shape_index});
  } else if (instruction->opcode() == HloOpcode::kCall) {
    // Predecessor of a call is its computation's root instruction.
    CHECK(instruction->called_computations().size() == 1)
        << "Expect call to only have one called computation.";
    HloComputation* called_computation =
        instruction->called_computations().front();
    result.push_back({called_computation->root_instruction(),
                      instruction_and_shape_index.shape_index});
  } else if (instruction->opcode() == HloOpcode::kParameter) {
    const std::vector<HloInstruction*> callers =
        call_graph.GetComputationCallers(instruction->parent());
    absl::flat_hash_set<HloInstruction*> unique_callers(callers.begin(),
                                                        callers.end());
    for (HloInstruction* caller : unique_callers) {
      if (caller->opcode() == HloOpcode::kConditional) {
        bool found_computation = false;
        for (int64_t i = 0; i < caller->branch_computations().size(); ++i) {
          if (caller->branch_computation(i) == instruction->parent()) {
            found_computation = true;
            // Operand 0 is the predicate/index, so the input to the i-th branch
            // computation is operand (i + 1).
            result.push_back({caller->mutable_operand(i + 1),
                              instruction_and_shape_index.shape_index});
          }
        }
        CHECK(found_computation) << "Computation not found in conditional";
      } else {
        result.push_back(
            {caller->mutable_operand(instruction->parameter_number()),
             instruction_and_shape_index.shape_index});
      }
    }
  } else if (instruction->opcode() == HloOpcode::kDynamicSlice) {
    result.push_back({instruction->mutable_operand(operand_index.value_or(0)),
                      instruction_and_shape_index.shape_index});
  } else if (instruction->opcode() == HloOpcode::kDynamicUpdateSlice) {
    // Ensure that we are only following the base data operand (index 0).
    CHECK(!operand_index.has_value() || *operand_index == 0);
    result.push_back({instruction->mutable_operand(0),
                      instruction_and_shape_index.shape_index});
  } else if (instruction->opcode() == HloOpcode::kWhile) {
    HloComputation* while_body_computation = instruction->while_body();
    result.push_back({while_body_computation->root_instruction(),
                      instruction_and_shape_index.shape_index});
  } else if (instruction->opcode() == HloOpcode::kPad) {
    result.push_back({instruction->mutable_operand(0),
                      instruction_and_shape_index.shape_index});
  } else if (instruction->opcode() == HloOpcode::kSend) {
    // Explicitly handle Send, which has 2 operands (data, token).
    // We follow the data path (operand 0).
    result.push_back({instruction->mutable_operand(0),
                      instruction_and_shape_index.shape_index});
  } else if (instruction->opcode() == HloOpcode::kConditional) {
    for (HloComputation* computation : instruction->called_computations()) {
      result.push_back({computation->root_instruction(),
                        instruction_and_shape_index.shape_index});
    }
  } else if (instruction->opcode() == HloOpcode::kCustomCall &&
             !operand_index.has_value() &&
             !instruction->output_operand_aliasing().empty()) {
    for (const auto& alias : instruction->output_operand_aliasing()) {
      if (alias.first == instruction_and_shape_index.shape_index) {
        result.push_back({instruction->mutable_operand(alias.second.first),
                          alias.second.second});
      }
    }
  } else {
    if (!operand_index.has_value()) {
      CHECK_EQ(instruction->operands().size(), 1)
          << "Expected instruction to have 1 operand. Found: "
          << instruction->ToString();
    }
    result.push_back({instruction->mutable_operand(operand_index.value_or(0)),
                      instruction_and_shape_index.shape_index});
  }
  return result;
}

bool IsValidDuringPureMemoryOffload(const HloInstruction* instruction) {
  static constexpr std::array allowed_opcodes = {
      HloOpcode::kGetTupleElement,
      HloOpcode::kBitcast,
      HloOpcode::kTuple,
      HloOpcode::kCall,
      HloOpcode::kWhile,
      HloOpcode::kConditional,
      HloOpcode::kParameter,
      HloOpcode::kOptimizationBarrier,
      HloOpcode::kAsyncStart,
      HloOpcode::kAsyncDone,
      HloOpcode::kCustomCall,
      HloOpcode::kSend,
      HloOpcode::kRecv,
      HloOpcode::kSendDone,
      HloOpcode::kRecvDone};
  return absl::c_linear_search(allowed_opcodes, instruction->opcode());
}

bool operator==(const InstructionAndShapeIndex& lhs,
                const InstructionAndShapeIndex& rhs) {
  return lhs.instruction == rhs.instruction &&
         lhs.shape_index == rhs.shape_index;
}

std::string InstructionAndShapeIndex::ToString() const {
  return absl::StrFormat("{Instr: %s, ShapeIndex: %s}", instruction->name(),
                         shape_index.ToString());
}

bool IsHostAsyncStart(const HloInstruction* instruction) {
  return instruction->opcode() == HloOpcode::kAsyncStart &&
         instruction->async_execution_thread() == HloInstruction::kHostThread;
}

bool IsSynchronousCopyFromOrToHost(const HloInstruction* instruction) {
  if (instruction->opcode() != HloOpcode::kCopy) {
    return false;
  }
  if (!instruction->shape().has_layout() ||
      !instruction->operand(0)->shape().has_layout()) {
    // Host offloading copies do not exist without layouts.
    return false;
  }
  const int64_t copy_memory_space =
      instruction->shape().layout().memory_space();
  const int64_t operand_memory_space =
      instruction->operand(0)->shape().layout().memory_space();
  return (copy_memory_space == Layout::kHostMemorySpace &&
          operand_memory_space != Layout::kHostMemorySpace) ||
         (copy_memory_space != Layout::kHostMemorySpace &&
          operand_memory_space == Layout::kHostMemorySpace);
}

bool ComputeTypeIsHost(const HloInstruction* hlo_instruction) {
  return hlo_instruction->get_frontend_attribute(kXlaComputeTypeAttr) ==
         kXlaComputeTypeHost;
}

void SetHostComputeFrontendAttribute(HloInstruction& host_instruction) {
  host_instruction.add_frontend_attribute(kXlaComputeTypeAttr,
                                          kXlaComputeTypeHost);
}

bool IsMoveToHostWithDynamicUpdateSlice(const HloInstruction* instr) {
  if (!instr->IsCustomCall(kMoveToHostCustomCallTarget)) {
    return false;
  }

  std::vector<const HloInstruction*> to_check = {instr};
  absl::flat_hash_set<const HloInstruction*> visited;

  while (!to_check.empty()) {
    const HloInstruction* current = to_check.back();
    to_check.pop_back();

    auto [_, inserted] = visited.insert(current);
    if (!inserted) {
      continue;
    }
    for (const HloInstruction* user : current->users()) {
      if (user->opcode() == HloOpcode::kDynamicUpdateSlice) {
        return true;
      }
      if (HloPredicateIsOp<HloOpcode::kReshape, HloOpcode::kBroadcast,
                           HloOpcode::kTranspose>(user)) {
        to_check.push_back(user);
      }
    }
  }
  return false;
}

bool IsMoveToDeviceWithDynamicSlice(const HloInstruction* instr) {
  if (!instr->IsCustomCall(kMoveToDeviceCustomCallTarget)) {
    return false;
  }

  std::vector<const HloInstruction*> to_check = {instr};
  absl::flat_hash_set<const HloInstruction*> visited;

  while (!to_check.empty()) {
    const HloInstruction* current = to_check.back();
    to_check.pop_back();

    auto [_, inserted] = visited.insert(current);
    if (!inserted) {
      continue;
    }
    for (const HloInstruction* operand : current->operands()) {
      if (operand->opcode() == HloOpcode::kDynamicSlice) {
        return true;
      }
      if (HloPredicateIsOp<HloOpcode::kReshape, HloOpcode::kBroadcast,
                           HloOpcode::kTranspose>(operand)) {
        to_check.push_back(operand);
      }
    }
  }
  return false;
}

namespace {

// Recursively finds GTE indices used in DS/DUS index operands.
absl::flat_hash_set<int64_t> FindTupleIndicesInOperand(
    const HloInstruction* operand) {
  absl::flat_hash_set<int64_t> indices;

  if (operand->opcode() == HloOpcode::kGetTupleElement) {
    indices.insert(operand->tuple_index());
  } else if (operand->opcode() == HloOpcode::kCopy &&
             operand->operand_count() == 1) {
    auto copy_indices = FindTupleIndicesInOperand(operand->operand(0));
    indices.insert(copy_indices.begin(), copy_indices.end());
  } else if (operand->opcode() == HloOpcode::kAdd ||
             operand->opcode() == HloOpcode::kSubtract ||
             operand->opcode() == HloOpcode::kMultiply ||
             operand->opcode() == HloOpcode::kDivide) {
    for (int i = 0; i < operand->operand_count(); ++i) {
      auto op_indices = FindTupleIndicesInOperand(operand->operand(i));
      indices.insert(op_indices.begin(), op_indices.end());
    }
  }

  return indices;
}

}  // namespace

absl::flat_hash_set<int64_t> CollectDynamicVariableTupleIndices(
    const HloInstruction* while_loop) {
  absl::flat_hash_set<int64_t> tuple_indices;
  if (while_loop->opcode() != HloOpcode::kWhile || !while_loop->while_body()) {
    return tuple_indices;
  }

  bool has_host_offloading = false;
  for (const HloInstruction* instr : while_loop->while_body()->instructions()) {
    if (IsMoveToHostWithDynamicUpdateSlice(instr) ||
        IsMoveToDeviceWithDynamicSlice(instr)) {
      has_host_offloading = true;
      break;
    }
  }
  if (!has_host_offloading) {
    return tuple_indices;
  }

  for (const HloInstruction* instr : while_loop->while_body()->instructions()) {
    if (instr->opcode() != HloOpcode::kDynamicUpdateSlice &&
        instr->opcode() != HloOpcode::kDynamicSlice) {
      continue;
    }
    int first_index_operand =
        (instr->opcode() == HloOpcode::kDynamicUpdateSlice)
            ? Cast<HloDynamicUpdateSliceInstruction>(instr)
                  ->first_index_operand_number()
            : Cast<HloDynamicSliceInstruction>(instr)
                  ->first_index_operand_number();
    for (int i = first_index_operand; i < instr->operand_count(); ++i) {
      auto op_indices = FindTupleIndicesInOperand(instr->operand(i));
      tuple_indices.insert(op_indices.begin(), op_indices.end());
    }
  }
  return tuple_indices;
}

namespace {

using Node = InstructionAndShapeIndex;
using NodeList = std::vector<Node>;

struct Worklist {
  NodeList items;
  absl::flat_hash_set<Node> visited;
  size_t index = 0;

  explicit Worklist(NodeList seeds = {}) { PushAll(seeds); }
  void Push(Node item) {
    if (visited.insert(item).second) {
      items.push_back(std::move(item));
    }
  }
  void PushAll(const NodeList& list) {
    for (const Node& item : list) {
      Push(item);
    }
  }
  bool Empty() const { return index >= items.size(); }
  Node Pop() { return items[index++]; }
};

bool HasHostMemorySpace(const Shape& shape) {
  return shape.has_layout() &&
         shape.layout().memory_space() == Layout::kHostMemorySpace;
}

bool IsOnlyOperandAt(const HloInstruction* user, const HloInstruction* operand,
                     int64_t expected_index) {
  const auto indices = user->OperandIndices(operand);
  return indices.size() == 1 && indices.front() == expected_index;
}

// Returns true if `instr` forwards a buffer unchanged on the main execution
// thread, so a value about to be written to host may cross it on device.
bool ForwardsBufferUnchanged(const HloInstruction* instr,
                             const CallGraph& call_graph,
                             bool allow_while_condition = true) {
  if (instr->opcode() == HloOpcode::kReshape) {
    const Shape& operand_shape = instr->operand(0)->shape();
    return operand_shape.has_layout() && instr->shape().has_layout() &&
           ShapeUtil::ReshapeIsBitcast(operand_shape, instr->shape());
  }
  if (instr->opcode() == HloOpcode::kParameter) {
    const auto callers = call_graph.GetComputationCallers(instr->parent());
    return !instr->parent()->IsEntryComputation() && !callers.empty() &&
           absl::c_all_of(callers, [&](const HloInstruction* caller) {
             return caller->opcode() == HloOpcode::kCall ||
                    (caller->opcode() == HloOpcode::kWhile &&
                     (allow_while_condition ||
                      caller->while_body() == instr->parent()));
           });
  }
  return HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kCall,
                          HloOpcode::kCopy, HloOpcode::kGetTupleElement,
                          HloOpcode::kOptimizationBarrier, HloOpcode::kTuple,
                          HloOpcode::kWhile>(instr);
}

bool IsTrivialReduce(const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kReduce) {
    return false;
  }
  // A variadic reduce has a tuple shape; all elements share dimensions.
  const Shape& out = instr->shape().IsTuple() ? instr->shape().tuple_shapes(0)
                                              : instr->shape();
  return ShapeUtil::TrueNumDimensions(instr->operand(0)->shape()) ==
         ShapeUtil::TrueNumDimensions(out);
}

// Returns true if the buffer operand of `dus` originates from a broadcast, an
// AllocateBuffer, or a host-memory entry parameter (the forms
// HostOffloader::CreateAllocateBufferForDynamicUpdateSlice can place on host).
bool DynamicUpdateSliceBufferIsAllocated(HloInstruction* dus,
                                         const CallGraph& call_graph) {
  Worklist worklist({Node(dus->mutable_operand(0))});
  bool found = false;
  while (!worklist.Empty()) {
    const Node current = worklist.Pop();
    HloInstruction* instr = current.instruction;
    if (instr->opcode() == HloOpcode::kBroadcast ||
        instr->IsCustomCall("AllocateBuffer")) {
      found = true;
    } else if (instr->opcode() == HloOpcode::kParameter &&
               instr->parent()->IsEntryComputation()) {
      const auto& layout = instr->GetModule()->entry_computation_layout();
      if (!HasHostMemorySpace(ShapeUtil::GetSubshape(
              layout.parameter_shape(instr->parameter_number()),
              current.shape_index))) {
        return false;
      }
      found = true;
    } else if (instr->opcode() == HloOpcode::kDynamicUpdateSlice ||
               (instr->opcode() != HloOpcode::kReshape &&
                ForwardsBufferUnchanged(instr, call_graph,
                                        /*allow_while_condition=*/false))) {
      worklist.PushAll(GetPredecessors(current, call_graph));
    } else {
      return false;
    }
  }
  return found;
}

// Pushes all buffer-forwarding predecessors of `current` onto `worklist`,
// skipping edges already recorded in `moved_to_host_operands`. Returns true if
// any skipped edge matched `moved_to_host_operands`.
bool PushForwardedPredecessors(
    const Node& current, const CallGraph& call_graph,
    const MovedToHostOperands& moved_to_host_operands, Worklist& worklist) {
  bool hit_moved = false;
  auto push_or_moved = [&](const HloInstruction* user, int64_t operand_index,
                           Node pred) {
    if (user != nullptr && pred.shape_index.empty() &&
        moved_to_host_operands.contains({user, operand_index})) {
      hit_moved = true;
    } else {
      worklist.Push(std::move(pred));
    }
  };
  HloInstruction* instr = current.instruction;
  if (instr->opcode() == HloOpcode::kParameter) {
    for (HloInstruction* caller :
         call_graph.GetComputationCallers(instr->parent())) {
      if (caller->opcode() == HloOpcode::kWhile) {
        worklist.Push(
            {caller->while_body()->root_instruction(), current.shape_index});
      }
      const int64_t param_num = instr->parameter_number();
      push_or_moved(caller, param_num,
                    {caller->mutable_operand(param_num), current.shape_index});
    }
    return hit_moved;
  }
  if (instr->opcode() == HloOpcode::kWhile) {
    // A loop that runs zero times returns its initial value.
    push_or_moved(instr, 0, {instr->mutable_operand(0), current.shape_index});
  }
  const HloInstruction* edge_user =
      HloPredicateIsOp<HloOpcode::kWhile, HloOpcode::kCall>(instr) ? nullptr
                                                                   : instr;
  const int64_t op_idx =
      instr->opcode() == HloOpcode::kTuple ? current.shape_index.front() : 0;
  for (Node& pred : GetPredecessors(current, call_graph)) {
    push_or_moved(edge_user, op_idx, std::move(pred));
  }
  return hit_moved;
}

// Returns true if the buffer operand of `dus` already lives in host memory or
// originates from a MoveToHost annotation (active or already removed).
bool DynamicUpdateSliceBufferIsHostOrMoved(
    HloInstruction* dus, const CallGraph& call_graph,
    const MovedToHostOperands& moved_to_host_operands) {
  if (moved_to_host_operands.contains({dus, 0})) {
    return true;
  }
  Worklist worklist({Node(dus->mutable_operand(0))});
  while (!worklist.Empty()) {
    const Node current = worklist.Pop();
    HloInstruction* instr = current.instruction;
    if (instr->IsCustomCall(kMoveToHostCustomCallTarget) ||
        HasHostMemorySpace(
            ShapeUtil::GetSubshape(instr->shape(), current.shape_index))) {
      return true;
    }
    if (instr->opcode() == HloOpcode::kParameter &&
        instr->parent()->IsEntryComputation()) {
      const auto& layout = instr->GetModule()->entry_computation_layout();
      if (HasHostMemorySpace(ShapeUtil::GetSubshape(
              layout.parameter_shape(instr->parameter_number()),
              current.shape_index))) {
        return true;
      }
      continue;
    }
    if ((instr->opcode() != HloOpcode::kDynamicUpdateSlice &&
         !ForwardsBufferUnchanged(instr, call_graph)) ||
        (instr->opcode() == HloOpcode::kTuple && current.shape_index.empty())) {
      continue;
    }
    if (PushForwardedPredecessors(current, call_graph, moved_to_host_operands,
                                  worklist)) {
      return true;
    }
  }
  return false;
}

bool HoldsOnlyDataMovedToHostImpl(
    const Node& value, const CallGraph& call_graph,
    const MovedToHostOperands& moved_to_host_operands,
    std::vector<HloInstruction*>* inner_duses = nullptr) {
  Worklist worklist({value});
  bool found = false;
  while (!worklist.Empty()) {
    const Node current = worklist.Pop();
    HloInstruction* instr = current.instruction;
    if (instr->IsCustomCall(kMoveToHostCustomCallTarget)) {
      found = true;
      continue;
    }
    if (instr->IsCustomCall("AllocateBuffer") ||
        (instr->opcode() == HloOpcode::kBroadcast &&
         instr->operand(0)->opcode() == HloOpcode::kConstant &&
         ShapeUtil::IsEffectiveScalar(instr->operand(0)->shape()))) {
      continue;
    }
    if (instr->opcode() == HloOpcode::kDynamicUpdateSlice) {
      if (inner_duses != nullptr) {
        inner_duses->push_back(instr);
      }
      if (moved_to_host_operands.contains({instr, 1})) {
        found = true;
      } else {
        worklist.Push(Node(instr->mutable_operand(1)));
      }
    } else if (!ForwardsBufferUnchanged(instr, call_graph) ||
               (instr->opcode() == HloOpcode::kTuple &&
                current.shape_index.empty())) {
      return false;
    }
    found |= PushForwardedPredecessors(current, call_graph,
                                       moved_to_host_operands, worklist);
  }
  return found;
}

// Returns empty unless every forwarded path from `start` ends at the update
// operand of a dynamic-update-slice.
absl::StatusOr<NodeList> FindReceivingDuses(
    const Node& start, const CallGraph& call_graph,
    const MovedToHostOperands& moved_to_host_operands,
    bool through_in_place_updates) {
  if (through_in_place_updates &&
      DynamicUpdateSliceBufferIsHostOrMoved(start.instruction, call_graph,
                                            moved_to_host_operands)) {
    return NodeList{};
  }
  NodeList result;
  Worklist worklist({start});
  while (!worklist.Empty()) {
    const Node current = worklist.Pop();
    HloInstruction* instr = current.instruction;
    // GetSuccessors skips non-aliasing custom calls, which still read on
    // device.
    if ((instr->IsRoot() && instr->parent()->IsEntryComputation()) ||
        absl::c_any_of(instr->users(),
                       HloPredicateIsOp<HloOpcode::kCustomCall>)) {
      return NodeList{};
    }
    ABSL_ASSIGN_OR_RETURN(NodeList successors,
                          GetSuccessors(current, call_graph));
    if (instr->IsRoot()) {
      // A loop body root is also read by the next iteration.
      for (HloInstruction* caller :
           call_graph.GetComputationCallers(instr->parent())) {
        if (caller->opcode() == HloOpcode::kWhile &&
            caller->while_body() == instr->parent()) {
          for (HloComputation* comp :
               {caller->while_body(), caller->while_condition()}) {
            successors.emplace_back(comp->parameter_instruction(0),
                                    current.shape_index);
          }
        }
      }
    }
    for (const Node& successor : successors) {
      HloInstruction* user = successor.instruction;
      if (user->opcode() == HloOpcode::kDynamicUpdateSlice) {
        if (IsOnlyOperandAt(user, instr, 1)) {
          if (!absl::c_linear_search(result, successor)) {
            result.push_back(successor);
          }
          continue;
        }
        if (!through_in_place_updates || !IsOnlyOperandAt(user, instr, 0)) {
          return NodeList{};
        }
      } else if (!ForwardsBufferUnchanged(user, call_graph)) {
        return NodeList{};
      }
      worklist.Push(successor);
    }
  }
  return result;
}

}  // namespace

absl::StatusOr<std::vector<InstructionAndShapeIndex>>
GetOutermostStackingDynamicUpdateSlices(
    const InstructionAndShapeIndex& start, const CallGraph& call_graph,
    const MovedToHostOperands& moved_to_host_operands) {
  NodeList seeds = {start};
  if (start.instruction->opcode() != HloOpcode::kDynamicUpdateSlice) {
    ABSL_ASSIGN_OR_RETURN(
        seeds, FindReceivingDuses(start, call_graph, moved_to_host_operands,
                                  /*through_in_place_updates=*/false));
  }
  Worklist worklist(std::move(seeds));
  NodeList result;
  while (!worklist.Empty()) {
    const Node current = worklist.Pop();
    ABSL_ASSIGN_OR_RETURN(
        const NodeList outer,
        FindReceivingDuses(current, call_graph, moved_to_host_operands,
                           /*through_in_place_updates=*/true));
    bool can_lift = !outer.empty();
    for (size_t idx = 0; can_lift && idx < outer.size(); ++idx) {
      HloInstruction* outer_dus = outer[idx].instruction;
      std::vector<HloInstruction*> inner_duses;
      can_lift = DynamicUpdateSliceBufferIsAllocated(outer_dus, call_graph) &&
                 HoldsOnlyDataMovedToHostImpl(
                     Node(outer_dus->mutable_operand(1)), call_graph,
                     moved_to_host_operands, &inner_duses);
      // Every sibling DUS in the same block must also stay private until an
      // outer DUS so processing order cannot split the block across host and
      // device.
      for (HloInstruction* inner_dus : inner_duses) {
        if (can_lift && inner_dus != current.instruction) {
          ABSL_ASSIGN_OR_RETURN(
              const NodeList inner_outer,
              FindReceivingDuses(Node(inner_dus), call_graph,
                                 moved_to_host_operands,
                                 /*through_in_place_updates=*/true));
          can_lift = !inner_outer.empty();
        }
      }
    }
    if (can_lift) {
      worklist.PushAll(outer);
    } else {
      result.push_back(current);
    }
  }
  if (result.empty() &&
      start.instruction->opcode() == HloOpcode::kDynamicUpdateSlice) {
    result.push_back(start);
  }
  return result;
}

absl::StatusOr<bool> SliceLeadsToMoveToDeviceCustomCall(
    HloInstruction* slice, const CallGraph& call_graph) {
  const auto is_slice =
      HloPredicateIsOp<HloOpcode::kDynamicSlice, HloOpcode::kSlice>;
  CHECK(is_slice(slice)) << "Expected slice or dynamic-slice.";
  Worklist worklist({Node(slice)});
  while (!worklist.Empty()) {
    const Node current = worklist.Pop();
    HloInstruction* instr = current.instruction;
    if (instr->IsCustomCall(kMoveToDeviceCustomCallTarget)) {
      continue;
    }
    if (!is_slice(instr) && !IsTrivialReduce(instr) &&
        !(ForwardsBufferUnchanged(instr, call_graph) &&
          instr->opcode() != HloOpcode::kCall)) {
      LOG(WARNING) << "Host " << HloOpcodeString(slice->opcode()) << " "
                   << slice->name() << " does not reach MoveToDevice.";
      return false;
    }
    ABSL_ASSIGN_OR_RETURN(const NodeList successors,
                          GetSuccessors(current, call_graph));
    for (const Node& successor : successors) {
      if (is_slice(successor.instruction) &&
          !IsOnlyOperandAt(successor.instruction, instr, 0)) {
        // Check operand indices before visited deduplication so an index use of
        // a nested slice cannot hide behind a data use of the same slice.
        return false;
      }
      worklist.Push(successor);
    }
  }
  return true;
}

}  // namespace host_offload_utils
}  // namespace xla
