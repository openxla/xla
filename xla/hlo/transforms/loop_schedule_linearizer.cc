/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/hlo/transforms/loop_schedule_linearizer.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/frontend_attributes.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/graphcycles/graphcycles.h"
#include "xla/service/hlo_value.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {

namespace {

// Calculate ordering for HLO, for fast online checking of whether adding
// additional dependencies would create cycles.
class ComputationInstructionOrdering {
 public:
  explicit ComputationInstructionOrdering(const HloComputation& computation) {
    for (const HloInstruction* instr : computation.instructions()) {
      for (const HloInstruction* control_pred : instr->control_predecessors()) {
        CHECK(this->InsertEdge(*control_pred, *instr))
            << "Graph already contained a cycle";
      }

      for (int op_id = 0; op_id < instr->operand_count(); op_id++) {
        const HloInstruction* op = instr->operand(op_id);
        CHECK(this->InsertEdge(*op, *instr))
            << "Graph already contained a cycle";
      }
    }
  }

  int32_t NodeIdForInstruction(const HloInstruction& instr) {
    int32_t instruction_id = instr.unique_id();
    auto it = node_id_to_graph_id_.find(instruction_id);

    if (it != node_id_to_graph_id_.end()) {
      return it->second;
    }
    int32_t node_id = graph_cycles_.NewNode();
    node_id_to_graph_id_[instruction_id] = node_id;
    return node_id;
  }

  // Returns `false` if adding an edge would have introduced a cycle. Does not
  // add an edge in that case. Returns `true` otherwise.
  bool InsertEdge(const HloInstruction& source, const HloInstruction& dest) {
    int32_t source_id = NodeIdForInstruction(source);
    int32_t dest_id = NodeIdForInstruction(dest);
    return graph_cycles_.InsertEdge(source_id, dest_id);
  }

 private:
  absl::flat_hash_map<int32_t, int32_t> node_id_to_graph_id_;
  GraphCycles graph_cycles_;
};

bool IsWhileBodyParamBoundaryCopy(const HloInstruction* copy,
                                  const HloComputation* body) {
  if (body->num_parameters() == 0) {
    return false;
  }
  const HloInstruction* param = body->parameter_instruction(0);
  const HloInstruction* cur = copy->operand(0);
  while (cur->opcode() == HloOpcode::kGetTupleElement) {
    cur = cur->operand(0);
  }
  return cur == param;
}

bool IsWhileBodyRootBoundaryCopy(const HloInstruction* copy,
                                 const HloComputation* body) {
  const HloInstruction* root = body->root_instruction();
  if (copy == root) {
    return true;
  }
  if (root->opcode() != HloOpcode::kTuple) {
    return false;
  }
  absl::InlinedVector<const HloInstruction*, 8> worklist;
  absl::flat_hash_set<const HloInstruction*> visited;
  for (const HloInstruction* user : copy->users()) {
    if (user == root) {
      return true;
    }
    if (user->opcode() == HloOpcode::kTuple && visited.insert(user).second) {
      worklist.push_back(user);
    }
  }
  while (!worklist.empty()) {
    const HloInstruction* cur = worklist.back();
    worklist.pop_back();
    for (const HloInstruction* user : cur->users()) {
      if (user == root) {
        return true;
      }
      if (user->opcode() == HloOpcode::kTuple && visited.insert(user).second) {
        worklist.push_back(user);
      }
    }
  }
  return false;
}

bool IsAsyncCollectiveInstruction(
    const HloInstruction* instr,
    const std::function<bool(const HloInstruction*)>& is_extra_collective) {
  if (hlo_query::IsAsyncCollectiveStartOp(instr, /*include_send_recv=*/true) ||
      hlo_query::IsAsyncCollectiveDoneOp(instr, /*include_send_recv=*/true)) {
    return true;
  }
  if (instr->opcode() == HloOpcode::kAsyncUpdate &&
      hlo_query::IsCollectiveCommunicationOp(instr->async_wrapped_opcode())) {
    return true;
  }
  return is_extra_collective != nullptr && instr->IsAsynchronous() &&
         is_extra_collective(instr);
}

bool IsSyncCollectiveInstruction(
    const HloInstruction* instr,
    const std::function<bool(const HloInstruction*)>& is_extra_collective) {
  if (IsAsyncCollectiveInstruction(instr, is_extra_collective)) {
    return false;
  }
  if (hlo_query::IsCollectiveCommunicationOp(instr->opcode())) {
    return true;
  }
  return is_extra_collective != nullptr && !instr->IsAsynchronous() &&
         is_extra_collective(instr);
}

}  // namespace

std::function<bool(const HloInstruction*)>
MakeSkipSmallCollectiveLoopArrayCopyPredicate(
    std::function<bool(const HloInstruction*)> is_extra_collective,
    int64_t max_bytes) {
  if (max_bytes <= 0) {
    return [](const HloInstruction*) { return false; };
  }
  auto cache =
      std::make_shared<absl::flat_hash_map<const HloComputation*, bool>>();
  return [cache = std::move(cache),
          is_extra_collective = std::move(is_extra_collective),
          max_bytes](const HloInstruction* copy) -> bool {
    if (copy == nullptr || copy->opcode() != HloOpcode::kCopy ||
        copy->operand_count() == 0 ||
        !IsSmallStaticLoopArray(copy->shape(), max_bytes) ||
        !IsSmallStaticLoopArray(copy->operand(0)->shape(), max_bytes)) {
      return false;
    }
    const HloComputation* body = copy->parent();
    if (body == nullptr) {
      return false;
    }
    if (!IsWhileBodyRootBoundaryCopy(copy, body) &&
        !IsWhileBodyParamBoundaryCopy(copy, body)) {
      return false;
    }
    auto [it, inserted] = cache->emplace(body, false);
    if (inserted) {
      auto while_callers = body->caller_instructions(HloOpcode::kWhile);
      bool has_eligible_while_body_caller = false;
      for (const HloInstruction* w : while_callers) {
        if (w->while_body() != body) {
          continue;
        }
        if (frontend::HasDisableWhileLoopCopiesAttr(w)) {
          has_eligible_while_body_caller = false;
          break;
        }
        has_eligible_while_body_caller = true;
      }
      if (has_eligible_while_body_caller) {
        it->second = absl::c_any_of(
            body->instructions(), [&](const HloInstruction* inst) {
              return IsSyncCollectiveInstruction(inst, is_extra_collective) ||
                     IsAsyncCollectiveInstruction(inst, is_extra_collective);
            });
      }
    }
    return it->second;
  };
}

static absl::StatusOr<bool> AddControlEdgesForLoopWrites(
    HloInstruction* xla_while, HloAliasAnalysis& alias_analysis,
    bool skip_small_arrays, int64_t max_skipped_small_array_bytes) {
  HloDataflowAnalysis& dataflow = alias_analysis.dataflow_analysis();
  HloComputation* body = xla_while->while_body();
  HloInstruction* root = body->root_instruction();
  HloInstruction* input = body->parameter_instruction(0);

  bool changed = false;

  // Compute dependency ordering ourselves. The reason we don't reuse other
  // computations is because it is hard to extract the underlying graph from
  // those abstractions.
  ComputationInstructionOrdering ordering(*body);
  ShapeTree<bool> indices_to_copy(&xla_while->shape());

  for (auto& p : indices_to_copy) {
    const ShapeIndex& index = p.first;

    if (index.empty()) {
      continue;
    }

    if (dataflow.GetValueSet(root, index).values().size() > 1 ||
        dataflow.GetValueSet(input, index).values().size() > 1) {
      VLOG(2) << "Index " << index.ToString() << " is associated with multiple "
              << "values, not attempting to introduce stricter dependencies";
    } else {
      HloValue& value_at_root = dataflow.GetUniqueValueAt(root, index);
      HloValue& value_at_input = dataflow.GetUniqueValueAt(input, index);

      if (value_at_root.shape().IsTuple()) {
        // TODO(cheshire): For simplicity we currently do not handle nested
        // tuples, as we haven't seen them in the examples we care about.
        continue;
      }

      // When a while loop contains synchronous collectives (not yet converted
      // to async by AsyncCollectiveCreator) and copies are not disabled on the
      // loop, skip forcing read-before-write control edges on tiny loop-carried
      // arrays (e.g., a 4-byte s32[] index carried by CollectivePipeliner). A
      // tiny copy is trivial, while a hard control dependency from a pipelined
      // collective's DUS consumer to the next iteration's index serializes the
      // entire loop body behind the collective.
      if (skip_small_arrays &&
          IsSmallStaticLoopArray(value_at_input.shape(),
                                 max_skipped_small_array_bytes) &&
          IsSmallStaticLoopArray(value_at_root.shape(),
                                 max_skipped_small_array_bytes)) {
        continue;
      }

      // TODO(cheshire): This is too conservative and does not take aliasing
      // into account.
      HloInstruction* write = value_at_root.defining_instruction();

      for (const HloUse& use : value_at_input.GetUses()) {
        HloInstruction* read = use.instruction;

        if (read != write &&
            value_at_root != value_at_input

            // TODO(cheshire): Parents sometimes differ in case of e.g. nested
            // loops, where the value is read/written into in the inner loop.
            // For now we skip this case for simplicity (as the inner loop
            // performance is more important in any case)
            && read->parent() == write->parent()) {
          VLOG(2) << "Inside " << body->name() << ", index "
                  << index.ToString();
          if (!ordering.InsertEdge(*read, *write)) {
            VLOG(2) << "Not adding a control dependency from "
                    << read->ToShortString() << " to " << write->ToShortString()
                    << " as it would introduce a cycle";
            continue;
          }

          // Add control dependency if it does not already exist.
          if (!absl::c_linear_search(read->control_successors(), write)) {
            // Unless we want a copy, read should happen before write.
            ABSL_RETURN_IF_ERROR(read->AddControlDependencyTo(write));
            VLOG(2) << "Adding dependency: " << read->ToShortString()
                    << " before " << write->ToShortString();
            changed = true;
          }
        }
      }
    }
  }
  return changed;
}

absl::StatusOr<bool> LoopScheduleLinearizer::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // Constructing HloAliasAnalysis is expensive, so don't do it until we find at
  // least one kWhile op in the module.
  std::unique_ptr<HloAliasAnalysis> alias_analysis;

  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() != HloOpcode::kWhile) {
        continue;
      }

      // Skip loops that have async collectives, as the additional control deps
      // inserted by this pass can constrain scheduling and hamper compute
      // and communication overlap.
      const HloComputation* body = instruction->while_body();
      bool has_async_collectives =
          absl::c_any_of(body->instructions(), [&](const HloInstruction* inst) {
            return IsAsyncCollectiveInstruction(inst, is_extra_collective_);
          });

      if (has_async_collectives) {
        VLOG(2) << "Skipping " << instruction->name()
                << " since body has async collectives";
        continue;
      }

      if (alias_analysis == nullptr) {
        ABSL_ASSIGN_OR_RETURN(alias_analysis,
                              HloAliasAnalysis::Run(module, alias_info_));
      }
      const bool has_sync_collectives =
          absl::c_any_of(body->instructions(), [&](const HloInstruction* inst) {
            return IsSyncCollectiveInstruction(inst, is_extra_collective_);
          });
      const bool skip_small_arrays =
          max_skipped_small_array_bytes_ > 0 && has_sync_collectives &&
          !frontend::HasDisableWhileLoopCopiesAttr(instruction);
      ABSL_ASSIGN_OR_RETURN(bool updated_loop,
                            AddControlEdgesForLoopWrites(
                                instruction, *alias_analysis, skip_small_arrays,
                                max_skipped_small_array_bytes_));
      changed |= updated_loop;
    }
  }

  return changed;
}

}  // end namespace xla
