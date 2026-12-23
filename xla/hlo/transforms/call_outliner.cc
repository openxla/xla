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

#include "xla/hlo/transforms/call_outliner.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/logging.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

bool IsBeforeMarker(const HloInstruction* instruction) {
  return instruction->opcode() == HloOpcode::kCustomCall &&
         instruction->custom_call_target() == kCallMarkerBeforeTarget;
}

bool IsAfterMarker(const HloInstruction* instruction) {
  return instruction->opcode() == HloOpcode::kCustomCall &&
         instruction->custom_call_target() == kCallMarkerAfterTarget;
}

// Returns true if `root` and every instruction reachable from its operands are
// side-effect-free, free of control dependencies, and do not read parameters,
// calls, or call-marker boundaries.
bool IsPureZeroInputSubgraph(
    const HloInstruction* root,
    absl::flat_hash_map<const HloInstruction*, bool>& memo) {
  if (auto it = memo.find(root); it != memo.end()) {
    return it->second;
  }
  struct Frame {
    const HloInstruction* inst;
    int64_t next_operand = 0;
  };
  std::vector<Frame> stack = {{root, 0}};
  while (!stack.empty()) {
    Frame& top = stack.back();
    const HloInstruction* inst = top.inst;
    if (top.next_operand == 0) {
      if (inst->opcode() == HloOpcode::kParameter ||
          inst->opcode() == HloOpcode::kCall || IsBeforeMarker(inst) ||
          IsAfterMarker(inst) || inst->HasSideEffect() ||
          inst->HasControlDependencies()) {
        memo[inst] = false;
        stack.pop_back();
        continue;
      }
    } else if (!memo.at(inst->operand(top.next_operand - 1))) {
      memo[inst] = false;
      stack.pop_back();
      continue;
    }
    if (top.next_operand < inst->operand_count()) {
      const HloInstruction* op = inst->operand(top.next_operand++);
      auto it = memo.find(op);
      if (it == memo.end()) {
        stack.push_back({op, 0});
      } else if (!it->second) {
        memo[inst] = false;
        stack.pop_back();
      }
      continue;
    }
    memo[inst] = true;
    stack.pop_back();
  }
  return memo.at(root);
}

// Returns true if `instruction` is a pure external constant, iota, or unary
// layout/dtype/broadcast chain over an iota or scalar constant that can be
// safely cloned into an outlined computation. Bare top-level constants are also
// allowed to preserve existing outlining behavior, while constants inside
// compound chains must be scalar to avoid duplicating large literals.
bool CanCloneExternalOperand(const HloInstruction* instruction) {
  const HloInstruction* curr = instruction;
  for (int depth = 0;; ++depth) {
    if (curr->HasControlDependencies() || curr->HasSideEffect()) {
      return false;
    }
    switch (curr->opcode()) {
      case HloOpcode::kConstant:
        return depth == 0 || ShapeUtil::IsEffectiveScalar(curr->shape());
      case HloOpcode::kIota:
        return true;
      case HloOpcode::kBroadcast:
      case HloOpcode::kReshape:
      case HloOpcode::kBitcast:
      case HloOpcode::kConvert:
      case HloOpcode::kTranspose:
        if (curr->operand_count() != 1) {
          return false;
        }
        curr = curr->operand(0);
        continue;
      default:
        return false;
    }
  }
}

// Extracts the original computation name from the frontend attributes.
std::string GetMarkedComputationName(const HloInstruction* instruction) {
  return instruction->get_frontend_attribute(kCallMarkedComputationAttribute)
      .value_or("");
}

// Safely replaces all uses of a marker with its operands, reconstructing
// the tuple if the marker has a tuple shape and has been flattened or
// is otherwise shape-incompatible with its single operand. Returns the newly
// created tuple instruction, if any.
absl::StatusOr<HloInstruction*> ReplaceMarkerWithOperands(
    HloComputation* computation, HloInstruction* marker) {
  if (marker->shape().IsTuple()) {
    if (marker->operand_count() == 1 &&
        marker->shape() == marker->operand(0)->shape()) {
      ABSL_RETURN_IF_ERROR(
          marker->ReplaceAllUsesWith(marker->mutable_operand(0)));
      return nullptr;
    }
    // Reconstruct the tuple.
    std::vector<HloInstruction*> tuple_operands;
    tuple_operands.reserve(marker->operand_count());
    for (int i = 0; i < marker->operand_count(); ++i) {
      tuple_operands.push_back(marker->mutable_operand(i));
    }
    HloInstruction* new_tuple = computation->AddInstruction(
        HloInstruction::CreateTuple(tuple_operands));
    ABSL_RETURN_IF_ERROR(marker->ReplaceAllUsesWith(new_tuple));
    return new_tuple;
  }

  TF_RET_CHECK(marker->operand_count() == 1)
      << "Non-tuple marker must have exactly one operand, but has "
      << marker->operand_count();
  ABSL_RETURN_IF_ERROR(marker->ReplaceAllUsesWith(marker->mutable_operand(0)));
  return nullptr;
}

// Restores metadata, sharding, frontend attributes, and control dependencies
// from the before/after markers back to the newly created outlined call
// instruction.
absl::Status RestoreMetadataAndDependencies(HloInstruction* call_instruction,
                                            HloInstruction* innermost_before,
                                            HloInstruction* innermost_after) {
  // Restore instruction sharding from the 'after' marker.
  if (innermost_after->has_sharding()) {
    call_instruction->set_sharding(innermost_after->sharding());
  }

  // Restore HLO metadata from the 'after' marker.
  call_instruction->set_metadata(innermost_after->metadata());

  // Restore backend config from the 'after' marker.
  if (innermost_after->has_backend_config()) {
    call_instruction->set_raw_backend_config_string(
        innermost_after->raw_backend_config_string());
  }

  // Restore original instruction name if present.
  std::string instruction_name =
      innermost_after
          ->get_frontend_attribute(kCallMarkedInstructionNameAttribute)
          .value_or("");

  // Restore original frontend attributes from the 'after' marker (excluding the
  // internal marker attributes).
  FrontendAttributes attributes = innermost_after->frontend_attributes();
  attributes.mutable_map()->erase(kCallMarkedComputationAttribute.data());
  attributes.mutable_map()->erase(kCallMarkedInstructionNameAttribute.data());
  if (!attributes.map().empty()) {
    call_instruction->set_frontend_attributes(attributes);
  }

  if (!instruction_name.empty()) {
    call_instruction->SetAndSanitizeName(instruction_name);
  }

  // Restore control predecessors from the 'before' marker.
  std::vector<HloInstruction*> before_predecessors =
      innermost_before->control_predecessors();
  for (HloInstruction* pred : before_predecessors) {
    ABSL_RETURN_IF_ERROR(pred->AddControlDependencyTo(call_instruction));
    ABSL_RETURN_IF_ERROR(pred->RemoveControlDependencyTo(innermost_before));
  }

  // Restore control successors from the 'after' marker.
  std::vector<HloInstruction*> after_successors =
      innermost_after->control_successors();
  for (HloInstruction* succ : after_successors) {
    ABSL_RETURN_IF_ERROR(call_instruction->AddControlDependencyTo(succ));
    ABSL_RETURN_IF_ERROR(innermost_after->RemoveControlDependencyTo(succ));
  }

  return absl::OkStatus();
}

}  // namespace

void CallOutliner::InitializeParameters(
    const OutlineBlock& block, HloComputation::Builder& builder,
    std::vector<HloInstruction*>& new_parameters,
    std::vector<HloInstruction*>& old_operands) {
  new_parameters.reserve(block.before->operand_count());
  old_operands.reserve(block.before->operand_count());
  for (int i = 0; i < block.before->operand_count(); ++i) {
    HloInstruction* param =
        builder.AddInstruction(HloInstruction::CreateParameter(
            i, block.before->operand(i)->shape(), absl::StrCat("p", i)));
    new_parameters.push_back(param);
    old_operands.push_back(block.before->mutable_operand(i));
  }
}

HloInstruction* CallOutliner::CloneExternalOperand(
    HloInstruction* operand, HloComputation::Builder& builder) {
  std::vector<HloInstruction*> chain;
  HloInstruction* curr = operand;
  while (!original_to_outlined_map_.contains(curr)) {
    chain.push_back(curr);
    if (curr->operand_count() == 0) {
      break;
    }
    curr = curr->mutable_operand(0);
  }

  for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
    HloInstruction* inst = *it;
    HloInstruction* cloned = nullptr;
    if (inst->operand_count() == 0) {
      cloned = builder.AddInstruction(inst->Clone(/*suffix=*/""));
    } else {
      HloInstruction* mapped_op =
          original_to_outlined_map_.at(inst->mutable_operand(0));
      cloned = builder.AddInstruction(
          inst->CloneWithNewOperands(inst->shape(), {mapped_op}));
    }
    original_to_outlined_map_[inst] = cloned;
  }
  return original_to_outlined_map_.at(operand);
}

HloInstruction* CallOutliner::GetOrCreateMappedOperand(
    HloInstruction* operand, const OutlineBlock& block,
    HloComputation::Builder& builder,
    std::vector<HloInstruction*>& new_parameters,
    std::vector<HloInstruction*>& old_operands) {
  auto it = original_to_outlined_map_.find(operand);
  if (it != original_to_outlined_map_.end()) {
    return it->second;
  }
  if (operand->opcode() == HloOpcode::kGetTupleElement &&
      operand->operand(0) == block.before) {
    return new_parameters[operand->tuple_index()];
  }
  if (operand == block.before && !operand->shape().IsTuple()) {
    return new_parameters[0];
  }
  if (CanCloneExternalOperand(operand)) {
    return CloneExternalOperand(operand, builder);
  }
  // Capture externally defined values implicitly referenced in the block.
  int add_index = old_operands.size();
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          add_index, operand->shape(), absl::StrCat("extra_", add_index)));
  new_parameters.push_back(param);
  old_operands.push_back(operand);
  original_to_outlined_map_[operand] = param;
  return param;
}

absl::Status CallOutliner::ProcessInstruction(
    HloInstruction* instruction, const OutlineBlock& block,
    HloComputation::Builder& builder,
    std::vector<HloInstruction*>& new_parameters,
    std::vector<HloInstruction*>& old_operands) {
  if (instruction->opcode() == HloOpcode::kGetTupleElement &&
      instruction->operand(0) == block.before) {
    original_to_outlined_map_[instruction] =
        new_parameters[instruction->tuple_index()];
    return absl::OkStatus();
  }

  std::vector<HloInstruction*> new_operands;
  new_operands.reserve(instruction->operand_count());
  for (int i = 0; i < instruction->operand_count(); ++i) {
    HloInstruction* operand = instruction->mutable_operand(i);
    new_operands.push_back(GetOrCreateMappedOperand(
        operand, block, builder, new_parameters, old_operands));
  }

  HloInstruction* cloned = builder.AddInstruction(
      instruction->CloneWithNewOperands(instruction->shape(), new_operands));
  for (HloInstruction* pred : instruction->control_predecessors()) {
    if (block.body_set.contains(pred)) {
      ABSL_RETURN_IF_ERROR(
          original_to_outlined_map_.at(pred)->AddControlDependencyTo(cloned));
    } else if (pred == block.before && !block.before->shape().IsTuple() &&
               !new_parameters.empty()) {
      ABSL_RETURN_IF_ERROR(new_parameters[0]->AddControlDependencyTo(cloned));
    }
  }
  original_to_outlined_map_[instruction] = cloned;
  return absl::OkStatus();
}

absl::StatusOr<HloComputation*> CallOutliner::BuildOutlinedComputation(
    HloModule* module, const OutlineBlock& block,
    std::vector<HloInstruction*>& old_operands) {
  std::string computation_name = GetMarkedComputationName(block.after);
  if (computation_name.empty()) {
    computation_name = kDefaultOutlinedComputationName;
  }
  HloComputation::Builder builder(computation_name);

  std::vector<HloInstruction*> new_parameters;
  InitializeParameters(block, builder, new_parameters, old_operands);

  original_to_outlined_map_.clear();
  for (HloInstruction* instruction : block.body) {
    ABSL_RETURN_IF_ERROR(ProcessInstruction(instruction, block, builder,
                                            new_parameters, old_operands));
  }

  // If the outlined block has multiple outputs, the '_after' marker will have
  // a Tuple shape and multiple operands. We must reconstruct a Tuple inside
  // the outlined computation so that its output shape matches the Call
  // instruction's shape. Otherwise, we just return the mapped single operand.
  if (block.after->operand_count() > 1) {
    std::vector<HloInstruction*> mapped_outputs;
    mapped_outputs.reserve(block.after->operand_count());
    for (int i = 0; i < block.after->operand_count(); ++i) {
      mapped_outputs.push_back(
          GetOrCreateMappedOperand(block.after->mutable_operand(i), block,
                                   builder, new_parameters, old_operands));
    }
    HloInstruction* root_tuple =
        builder.AddInstruction(HloInstruction::CreateTuple(mapped_outputs));
    return module->AddEmbeddedComputation(builder.Build(root_tuple));
  }
  return module->AddEmbeddedComputation(builder.Build(
      GetOrCreateMappedOperand(block.after->mutable_operand(0), block, builder,
                               new_parameters, old_operands)));
}

CallOutliner::OutlineBlock CallOutliner::CollectBlockBody(
    HloInstruction* before, HloInstruction* after) {
  absl::flat_hash_set<HloInstruction*> body_set;
  const int64_t before_rank = instruction_rank_.at(before);
  absl::flat_hash_map<HloInstruction*, bool> depends_on_before;
  depends_on_before[before] = true;

  struct Frame {
    HloInstruction* inst;
    int64_t next_edge = 0;
  };
  std::vector<Frame> stack = {{after, 0}};
  while (!stack.empty()) {
    Frame& top = stack.back();
    HloInstruction* inst = top.inst;
    const int64_t op_count = inst->operand_count();
    const absl::Span<HloInstruction* const> ctrl_preds =
        inst->control_predecessors();
    const int64_t total_edges = op_count + ctrl_preds.size();
    if (top.next_edge < total_edges) {
      HloInstruction* child = top.next_edge < op_count
                                  ? inst->mutable_operand(top.next_edge)
                                  : ctrl_preds[top.next_edge - op_count];
      ++top.next_edge;
      if (depends_on_before.contains(child)) {
        continue;
      }
      if (child->opcode() == HloOpcode::kParameter ||
          instruction_rank_.at(child) < before_rank) {
        depends_on_before[child] = false;
        continue;
      }
      stack.push_back({child, 0});
      continue;
    }
    stack.pop_back();
    bool deps = absl::c_any_of(inst->operands(),
                               [&](const HloInstruction* op) {
                                 return depends_on_before.at(op);
                               }) ||
                absl::c_any_of(ctrl_preds, [&](const HloInstruction* pred) {
                  return depends_on_before.at(pred);
                });
    depends_on_before[inst] = deps;
    if (deps && inst != before && inst != after) {
      body_set.insert(inst);
    }
  }

  // Pull in pure zero-input subgraphs (e.g., constant broadcasts, iotas, causal
  // masks, exclusive AllocateBuffer) whose only consumers are inside the block,
  // regardless of operand evaluation order.
  absl::flat_hash_map<HloInstruction*, int64_t> remaining_users;
  std::vector<HloInstruction*> worklist(body_set.begin(), body_set.end());
  worklist.push_back(after);
  absl::flat_hash_set<HloInstruction*> seen_operands;

  while (!worklist.empty()) {
    HloInstruction* consumer = worklist.back();
    worklist.pop_back();

    seen_operands.clear();
    for (HloInstruction* op : consumer->mutable_operands()) {
      if (!seen_operands.insert(op).second || op == before ||
          body_set.contains(op)) {
        continue;
      }
      auto it = remaining_users.try_emplace(op, op->user_count()).first;
      if (--it->second == 0 && !op->IsRoot() &&
          IsPureZeroInputSubgraph(op, pure_memo_)) {
        body_set.insert(op);
        worklist.push_back(op);
      }
    }
  }

  std::vector<HloInstruction*> body(body_set.begin(), body_set.end());
  absl::c_sort(body, [&](const HloInstruction* a, const HloInstruction* b) {
    return instruction_rank_.at(a) < instruction_rank_.at(b);
  });
  return OutlineBlock{before, after, std::move(body), std::move(body_set)};
}

absl::StatusOr<HloInstruction*> CallOutliner::OutlineAndReplaceBlock(
    HloModule* module, HloComputation* computation,
    HloInstruction* innermost_before, HloInstruction* innermost_after) {
  OutlineBlock block = CollectBlockBody(innermost_before, innermost_after);

  std::vector<HloInstruction*> call_operands;
  ABSL_ASSIGN_OR_RETURN(HloComputation * outlined_computation,
                        BuildOutlinedComputation(module, block, call_operands));
  outlined_computation->SetExecutionThread(computation->execution_thread());
  VLOG(2) << "CallOutliner created outlined computation "
          << outlined_computation->name() << " in module " << module->name();

  HloInstruction* call_instruction =
      computation->AddInstruction(HloInstruction::CreateCall(
          outlined_computation->root_instruction()->shape(), call_operands,
          outlined_computation));
  instruction_rank_[call_instruction] = instruction_rank_.at(innermost_after);

  ABSL_RETURN_IF_ERROR(RestoreMetadataAndDependencies(
      call_instruction, innermost_before, innermost_after));

  // Preserve external control predecessors targeting instructions inside the
  // outlined body or `_after` itself by lifting them onto `call_instruction`.
  // (External control successors of the original call are already anchored on
  // `_after` by CallMarker and restored above, keeping `instruction_rank_`
  // acyclic.)
  auto lift_external_control_preds = [&](HloInstruction* inst) -> absl::Status {
    for (HloInstruction* pred : inst->control_predecessors()) {
      if (pred != innermost_before && pred != call_instruction &&
          !block.body_set.contains(pred)) {
        ABSL_RETURN_IF_ERROR(pred->AddControlDependencyTo(call_instruction));
      }
    }
    return absl::OkStatus();
  };
  for (HloInstruction* inst : block.body) {
    ABSL_RETURN_IF_ERROR(lift_external_control_preds(inst));
  }
  ABSL_RETURN_IF_ERROR(lift_external_control_preds(innermost_after));

  // Replace _after marker uses with the new call result.
  ABSL_RETURN_IF_ERROR(innermost_after->ReplaceAllUsesWith(call_instruction));

  // Replace _before marker uses.
  if (innermost_before->shape().IsTuple()) {
    // Mapping get-tuple-element directly to original operands.
    std::vector<HloInstruction*> before_uses = innermost_before->users();
    for (HloInstruction* use : before_uses) {
      if (use->opcode() == HloOpcode::kGetTupleElement) {
        int index = use->tuple_index();
        ABSL_RETURN_IF_ERROR(
            use->ReplaceAllUsesWith(innermost_before->mutable_operand(index)));
        ABSL_RETURN_IF_ERROR(use->SafelyDropAllControlDependencies());
        ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(use));
      }
    }
  }

  if (!innermost_before->IsDead()) {
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * new_tuple,
        ReplaceMarkerWithOperands(computation, innermost_before));
    if (new_tuple != nullptr) {
      instruction_rank_[new_tuple] = instruction_rank_.at(innermost_before);
    }
  }

  // Verify that markers are dead before removal.
  TF_RET_CHECK(innermost_after->IsDead()) << "innermost_after still has users";
  TF_RET_CHECK(innermost_before->IsDead())
      << "innermost_before still has users";

  // Cleanup after marker.
  if (innermost_after->parent() != nullptr) {
    ABSL_RETURN_IF_ERROR(innermost_after->SafelyDropAllControlDependencies());
    ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(innermost_after));
  }

  // Explicitly remove all instructions belonging to the outlined body from the
  // caller computation in reverse topological order.
  for (auto it = block.body.rbegin(); it != block.body.rend(); ++it) {
    HloInstruction* inst = *it;
    if (inst->parent() != nullptr && inst->IsDead()) {
      ABSL_RETURN_IF_ERROR(inst->SafelyDropAllControlDependencies());
      ABSL_RETURN_IF_ERROR(
          computation->RemoveInstructionAndUnusedOperands(inst));
    }
  }

  // Cleanup before marker.
  if (innermost_before->parent() != nullptr) {
    ABSL_RETURN_IF_ERROR(innermost_before->SafelyDropAllControlDependencies());
    ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(innermost_before));
  }

  return call_instruction;
}

void CallOutliner::HandleBeforeMarker(HloInstruction* instruction) {
  std::string name = GetMarkedComputationName(instruction);
  name_to_stack_indices_[name].push_back(stack_.size());
  stack_.push_back(instruction);
}

absl::StatusOr<bool> CallOutliner::HandleAfterMarker(
    HloModule* module, HloComputation* computation,
    HloInstruction* instruction) {
  std::string target_name = GetMarkedComputationName(instruction);
  auto it = name_to_stack_indices_.find(target_name);
  if (it == name_to_stack_indices_.end() || it->second.empty()) {
    return absl::InternalError(
        absl::StrCat("Found _after marker without matching _before marker for ",
                     target_name));
  }
  std::vector<int>& stack_index_vector = it->second;
  int target_index = stack_index_vector.back();

  if (stack_.size() - 1 > target_index) {
    std::string abandoned_name =
        GetMarkedComputationName(stack_[target_index + 1]);
    return absl::InternalError(absl::StrCat(
        "Found _after marker for ", target_name,
        " but nested _before marker for ", abandoned_name, " was not closed."));
  }

  HloInstruction* before = stack_.back();
  stack_.pop_back();

  stack_index_vector.pop_back();
  if (stack_index_vector.empty()) {
    name_to_stack_indices_.erase(it);
  }

  ABSL_RETURN_IF_ERROR(
      OutlineAndReplaceBlock(module, computation, before, instruction)
          .status());
  return true;
}

absl::StatusOr<bool> CallOutliner::OutlineComputation(
    HloModule* module, HloComputation* computation,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // We only outline calls in computations that are included in
  // `execution_threads`. Note that if we ever decide to
  // temporarily inline a call on a different execution thread to outline it
  // later, storing the execution thread on the marker won't work.
  if (!HloInstruction::IsThreadIncluded(computation->execution_thread(),
                                        execution_threads)) {
    return false;
  }

  const int64_t before_count = computation->instruction_count();

  stack_.clear();
  name_to_stack_indices_.clear();
  // Root the traversal at top-level `_after` markers (reverse post-order
  // filter) so nested and sibling `_before`/`_after` pairs are visited in
  // innermost-first order and unbalanced/overlapping markers are detected.
  // Block membership itself is computed by `CollectBlockBody` independently of
  // operand visit order.
  std::vector<HloInstruction*> post_order =
      computation->MakeInstructionPostOrder();
  instruction_rank_.clear();
  pure_memo_.clear();
  instruction_rank_.reserve(post_order.size());
  for (int64_t i = 0; i < post_order.size(); ++i) {
    instruction_rank_[post_order[i]] = i;
  }

  std::vector<HloInstruction*> root_after_markers;
  FunctionVisitor reachability(
      [](HloInstruction*) { return absl::OkStatus(); });
  for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
    if (IsAfterMarker(*it) && !reachability.DidVisit(**it)) {
      root_after_markers.push_back(*it);
      ABSL_RETURN_IF_ERROR(
          (*it)->Accept(&reachability, /*call_finish_visit=*/false));
    }
  }

  // The roots are visited in post-order, so that sibling blocks are outlined in
  // the order of the original calls.
  std::vector<HloInstruction*> instructions;
  instructions.reserve(computation->instruction_count());
  FunctionVisitor collector([&](HloInstruction* instruction) {
    instructions.push_back(instruction);
    return absl::OkStatus();
  });
  for (auto it = root_after_markers.rbegin(); it != root_after_markers.rend();
       ++it) {
    ABSL_RETURN_IF_ERROR(
        (*it)->Accept(&collector, /*call_finish_visit=*/false));
  }
  ABSL_RETURN_IF_ERROR(computation->Accept(&collector));

  bool mutated = false;
  for (HloInstruction* instruction : instructions) {
    // Skip instructions that have been removed from the parent computation.
    // This could happen when previous instruction in the post-order traversal
    // already outlined this instruction (ex: as operand in nested blocks).
    if (instruction->parent() == nullptr) {
      continue;
    }
    if (IsBeforeMarker(instruction)) {
      HandleBeforeMarker(instruction);
    } else if (IsAfterMarker(instruction)) {
      ABSL_ASSIGN_OR_RETURN(
          bool outlined, HandleAfterMarker(module, computation, instruction));
      mutated |= outlined;
    }
  }

  if (!stack_.empty()) {
    std::string abandoned_name = GetMarkedComputationName(stack_.front());
    return absl::InternalError(
        absl::StrCat("Found _before marker without matching _after marker for ",
                     abandoned_name));
  }

  if (mutated) {
    const int64_t after_count = computation->instruction_count();
    VLOG(2) << "Outlining stats for computation " << computation->name()
            << " in module " << module->name()
            << ": instructions before = " << before_count
            << ", after = " << after_count
            << ", diff = " << (after_count - before_count);
  }

  return mutated;
}

absl::StatusOr<bool> CallOutliner::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  const int64_t module_before_count = module->instruction_count();
  const int64_t module_before_comp_count = module->computation_count();
  bool mutated = false;

  // Copy computations to a vector to avoid iterator invalidation when we add
  // outlined computations to the module.
  std::vector<HloComputation*> computations(module->computations().begin(),
                                            module->computations().end());

  // Order in which we process computations does not matter because outlining
  // is local to each computation and does not affect the structure of other
  // existing computations (iff there are no cycles in the call graph).
  // We iterate over multiple computations because inlined module can
  // contain sub-computations for control flow (such as while loop bodies and
  // conditional branches) or due to partial inlining, any of which may contain
  // call markers.
  for (HloComputation* computation : computations) {
    ABSL_ASSIGN_OR_RETURN(
        bool computation_mutated,
        OutlineComputation(module, computation, execution_threads));
    mutated |= computation_mutated;
  }

  if (mutated) {
    int64_t module_after_count = module->instruction_count();
    int64_t module_after_comp_count = module->computation_count();
    VLOG(2) << "Outlining stats for module " << module->name()
            << ": instructions before = " << module_before_count
            << ", after = " << module_after_count
            << ", diff = " << (module_after_count - module_before_count)
            << "; computations before = " << module_before_comp_count
            << ", after = " << module_after_comp_count << ", diff = "
            << (module_after_comp_count - module_before_comp_count);
  }

  return mutated;
}

}  // namespace xla
