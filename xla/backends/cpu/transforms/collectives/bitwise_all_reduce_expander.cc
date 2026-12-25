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

#include "xla/backends/cpu/transforms/collectives/bitwise_all_reduce_expander.h"

#include <cstdint>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/collective_op_group_mode.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/reduction_kind_utils.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

absl::StatusOr<bool> Expand(HloAllReduceInstruction* all_reduce) {
  if (all_reduce->operand_count() != 1 || all_reduce->shape().is_dynamic() ||
      all_reduce->constrain_layout() ||
      !all_reduce->control_predecessors().empty() ||
      !all_reduce->control_successors().empty()) {
    return false;
  }
  HloComputation* reducer = all_reduce->to_apply();
  HloInstruction* root = reducer->root_instruction();
  const PrimitiveType type = all_reduce->shape().element_type();
  if ((!primitive_util::IsIntegralType(type) && type != PRED) ||
      reducer->instruction_count() != 3 || root->operand_count() != 2 ||
      root->operand(0) == root->operand(1) ||
      MatchReductionComputation(reducer).has_value()) {
    return false;
  }
  const HloOpcode op = root->opcode();
  if (op != HloOpcode::kAnd && op != HloOpcode::kOr && op != HloOpcode::kXor) {
    return false;
  }

  ABSL_ASSIGN_OR_RETURN(auto mode, GetCollectiveOpGroupMode(all_reduce));
  const auto& config = all_reduce->GetModule()->config();
  ABSL_ASSIGN_OR_RETURN(
      auto group_sizes,
      GetParticipantCountsForReplicaGroups(config.replica_count(),
                                           config.num_partitions(),
                                           all_reduce->replica_groups(), mode));
  if (group_sizes.empty() || group_sizes.front() <= 0 ||
      !absl::c_all_of(group_sizes, [&](int64_t size) {
        return size == group_sizes.front();
      })) {
    return false;
  }

  auto* computation = all_reduce->parent();
  const auto dims = all_reduce->shape().dimensions();
  std::vector<int64_t> gathered_dims;
  gathered_dims.reserve(dims.size() + 1);
  gathered_dims.push_back(1);
  gathered_dims.insert(gathered_dims.end(), dims.begin(), dims.end());
  auto* reshaped = computation->AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(type, gathered_dims), all_reduce->mutable_operand(0)));
  gathered_dims[0] = group_sizes.front();
  auto* gathered = computation->AddInstruction(HloInstruction::CreateAllGather(
      ShapeUtil::MakeShape(type, gathered_dims), {reshaped}, 0,
      all_reduce->device_list(), /*constrain_layout=*/false,
      all_reduce->channel_id(), all_reduce->use_global_device_ids()));
  gathered->set_metadata(all_reduce->metadata());
  auto* identity = computation->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::Zero(type)));
  if (op == HloOpcode::kAnd) {
    identity = computation->AddInstruction(
        HloInstruction::CreateUnary(identity->shape(), HloOpcode::kNot, identity));
  }
  ABSL_RETURN_IF_ERROR(computation->ReplaceWithNewInstruction(
      all_reduce, HloInstruction::CreateReduce(all_reduce->shape(), gathered,
                                               identity, {0}, reducer)));
  return true;
}

}  // namespace

absl::StatusOr<bool> BitwiseAllReduceExpander::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* instruction : computation->MakeInstructionPostOrder()) {
      if (instruction->opcode() != HloOpcode::kAllReduce) {
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(
          bool expanded, Expand(Cast<HloAllReduceInstruction>(instruction)));
      changed |= expanded;
    }
  }
  return changed;
}

}  // namespace xla::cpu
