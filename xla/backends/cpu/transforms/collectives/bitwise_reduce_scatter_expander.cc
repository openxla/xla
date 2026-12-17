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

#include "xla/backends/cpu/transforms/collectives/bitwise_reduce_scatter_expander.h"

#include <cstdint>
#include <optional>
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

absl::StatusOr<bool> Expand(HloReduceScatterInstruction* scatter) {
  if (scatter->operand_count() != 1 || !scatter->shape().IsArray() ||
      scatter->shape().is_dynamic() ||
      scatter->operand(0)->shape().is_dynamic() || scatter->constrain_layout() ||
      !scatter->control_predecessors().empty() ||
      !scatter->control_successors().empty()) {
    return false;
  }
  const PrimitiveType type = scatter->shape().element_type();
  HloComputation* reducer = scatter->to_apply();
  const HloInstruction* root = reducer->root_instruction();
  const bool byte_sized_integer =
      primitive_util::IsIntegralType(type) && primitive_util::BitWidth(type) >= 8;
  if ((!byte_sized_integer && type != PRED) ||
      reducer->instruction_count() != 3 || root->operand_count() != 2 ||
      root->operand(0) == root->operand(1) ||
      root->operand(0)->opcode() != HloOpcode::kParameter ||
      root->operand(1)->opcode() != HloOpcode::kParameter ||
      MatchReductionComputation(reducer).has_value()) {
    return false;
  }
  const HloOpcode op = root->opcode();
  if (op != HloOpcode::kAnd && op != HloOpcode::kOr && op != HloOpcode::kXor) {
    return false;
  }

  ABSL_ASSIGN_OR_RETURN(auto mode, GetCollectiveOpGroupMode(scatter));
  ABSL_ASSIGN_OR_RETURN(
      auto exchange_mode,
      GetCollectiveOpGroupMode(scatter->channel_id().has_value(), std::nullopt));
  const auto& config = scatter->GetModule()->config();
  // With one replica, explicit flattened IDs equal partition IDs in the
  // same order. For multiple replicas the groupings are not interchangeable.
  const bool flattened_partitions =
      mode == CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID &&
      config.replica_count() == 1 && !scatter->replica_groups().empty();
  if (mode != exchange_mode && !flattened_partitions) {
    return false;
  }
  ABSL_ASSIGN_OR_RETURN(
      auto group_sizes,
      GetParticipantCountsForReplicaGroups(config.replica_count(),
                                           config.num_partitions(),
                                           scatter->replica_groups(), mode));
  if (group_sizes.empty() || group_sizes.front() <= 0 ||
      !absl::c_all_of(group_sizes, [&](int64_t size) {
        return size == group_sizes.front();
      })) {
    return false;
  }

  HloComputation* computation = scatter->parent();
  HloInstruction* input = scatter->mutable_operand(0);
  const int64_t dimension = scatter->scatter_dimension();
  const int64_t group_size = group_sizes.front();
  if (group_size == 1) {
    ABSL_RETURN_IF_ERROR(computation->ReplaceWithNewInstruction(
        scatter, HloInstruction::CreateReshape(scatter->shape(), input)));
    return true;
  }

  // Each rank receives its own output slice from every peer. Expose the
  // sender index as a new axis so the reduction only reads local data.
  auto* exchanged = computation->AddInstruction(
      HloInstruction::CreateAllToAll(
          input->shape(), {input}, scatter->device_list(),
          /*constrain_layout=*/false, scatter->channel_id(), dimension),
      &scatter->metadata(), &scatter->frontend_attributes());
  auto dimensions = scatter->shape().dimensions();
  std::vector<int64_t> sender_dimensions(dimensions.begin(), dimensions.end());
  sender_dimensions.insert(sender_dimensions.begin() + dimension, group_size);
  auto* senders = computation->AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(type, sender_dimensions), exchanged));
  auto* identity = computation->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::Zero(type)));
  if (op == HloOpcode::kAnd) {
    identity = computation->AddInstruction(
        HloInstruction::CreateUnary(identity->shape(), HloOpcode::kNot, identity));
  }
  ABSL_RETURN_IF_ERROR(computation->ReplaceWithNewInstruction(
      scatter, HloInstruction::CreateReduce(scatter->shape(), senders, identity,
                                             {dimension}, reducer)));
  return true;
}

}  // namespace

absl::StatusOr<bool> BitwiseReduceScatterExpander::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    if (computation->IsAsyncComputation()) {
      continue;
    }
    for (HloInstruction* instruction : computation->MakeInstructionPostOrder()) {
      if (auto* scatter = DynCast<HloReduceScatterInstruction>(instruction)) {
        ABSL_ASSIGN_OR_RETURN(bool expanded, Expand(scatter));
        changed |= expanded;
      }
    }
  }
  return changed;
}

}  // namespace xla::cpu
