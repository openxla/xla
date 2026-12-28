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

#include "xla/hlo/utils/hlo_passthrough_utils.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/status_macros.h"

namespace xla {
namespace {

// Transfers `passthrough`'s control dependencies before it is removed.
//
// REQUIRES:
// - `passthrough` is not null and belongs to a computation.
// - `passthrough->operand_count() >= 1`.
absl::Status TransferPassthroughControlDeps(
    HloInstruction* passthrough, PassthroughScheduleOrder schedule_order) {
  if (!passthrough->HasControlDependencies()) {
    return absl::OkStatus();
  }
  HloComputation* computation = passthrough->parent();
  HloInstruction* operand = passthrough->mutable_operand(0);
  std::vector<HloInstruction*> control_predecessors(
      passthrough->control_predecessors().begin(),
      passthrough->control_predecessors().end());
  std::vector<HloInstruction*> control_successors(
      passthrough->control_successors().begin(),
      passthrough->control_successors().end());
  ABSL_RETURN_IF_ERROR(passthrough->DropAllControlDeps());

  // Fast path: when there are no control predecessors, `operand -> succ` is
  // guaranteed acyclic and forward in any valid schedule because
  // `operand -> passthrough -> succ` already held.
  if (control_predecessors.empty()) {
    for (HloInstruction* succ : control_successors) {
      ABSL_RETURN_IF_ERROR(operand->AddControlDependencyTo(succ));
    }
    return absl::OkStatus();
  }

  absl::flat_hash_map<const HloInstruction*, int64_t> sched_pos;
  if (schedule_order == PassthroughScheduleOrder::kPreserve) {
    HloModule* module = computation->parent();
    if (module != nullptr && module->has_schedule() &&
        module->schedule().is_computation_scheduled(computation)) {
      int64_t idx = 0;
      for (const HloInstruction* inst :
           module->schedule().sequence(computation).instructions()) {
        sched_pos.emplace(inst, idx++);
      }
    }
  }
  auto is_forward = [&](const HloInstruction* from, const HloInstruction* to) {
    if (sched_pos.empty()) {
      return true;
    }
    auto from_it = sched_pos.find(from);
    auto to_it = sched_pos.find(to);
    return from_it != sched_pos.end() && to_it != sched_pos.end() &&
           from_it->second < to_it->second;
  };

  // Built after dropping `passthrough`'s edges so paths through `passthrough`
  // do not mask cycles. Move every acyclic (and schedule forward when
  // `kPreserve`) predecessor onto `operand`, and attach `operand` to
  // successors. Any predecessor that cannot move onto `operand` is relayed onto
  // `passthrough`'s control successors and data users instead, which it already
  // preceded through `passthrough`.
  std::unique_ptr<HloReachabilityMap> reachability =
      HloReachabilityMap::Build(computation);
  auto add_edge = [&](HloInstruction* from,
                      HloInstruction* to) -> absl::Status {
    if (from == to || reachability->IsReachable(from, to) ||
        reachability->IsReachable(to, from) || !is_forward(from, to)) {
      return absl::OkStatus();
    }
    ABSL_RETURN_IF_ERROR(from->AddControlDependencyTo(to));
    reachability->UpdateReachabilityThroughInstruction(to);
    return absl::OkStatus();
  };
  std::vector<HloInstruction*> skipped_preds;
  for (HloInstruction* pred : control_predecessors) {
    if (pred == operand) {
      continue;
    }
    if (!reachability->IsReachable(operand, pred) &&
        is_forward(pred, operand)) {
      ABSL_RETURN_IF_ERROR(add_edge(pred, operand));
    } else {
      skipped_preds.push_back(pred);
    }
  }
  for (HloInstruction* succ : control_successors) {
    ABSL_RETURN_IF_ERROR(add_edge(operand, succ));
  }
  for (HloInstruction* pred : skipped_preds) {
    for (HloInstruction* succ : control_successors) {
      ABSL_RETURN_IF_ERROR(add_edge(pred, succ));
    }
    for (HloInstruction* user : passthrough->users()) {
      ABSL_RETURN_IF_ERROR(add_edge(pred, user));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status TransferAndRemovePassthroughs(
    absl::Span<HloInstruction* absl_nonnull const> passthroughs,
    PassthroughScheduleOrder schedule_order) {
  for (HloInstruction* passthrough : passthroughs) {
    TF_RET_CHECK(passthrough->operand_count() >= 1 &&
                 passthrough->parent() != nullptr);
    HloComputation* comp = passthrough->parent();
    HloInstruction* operand = passthrough->mutable_operand(0);
    ABSL_RETURN_IF_ERROR(
        TransferPassthroughControlDeps(passthrough, schedule_order));
    // Rewire each operand slot directly rather than calling
    // `ReplaceAllUsesWith` so `kFusion` users with repeated operands do not
    // deduplicate operands and shift indices or mutate fused bodies.
    if (passthrough->IsRoot()) {
      comp->set_root_instruction(operand);
    }
    std::vector<HloInstruction*> users(passthrough->users().begin(),
                                       passthrough->users().end());
    for (HloInstruction* user : users) {
      for (int64_t op_num : user->OperandIndices(passthrough)) {
        ABSL_RETURN_IF_ERROR(user->ReplaceOperandWith(op_num, operand));
      }
    }
    if (schedule_order == PassthroughScheduleOrder::kPreserve) {
      HloModule* module = comp->parent();
      if (module != nullptr && module->has_schedule() &&
          module->schedule().is_computation_scheduled(comp)) {
        module->schedule().remove_instruction(comp, passthrough);
      }
    }
    VLOG(1) << "Removing passthrough instruction: " << passthrough->name()
            << " from computation: " << comp->name();
    ABSL_RETURN_IF_ERROR(comp->ForceRemoveInstruction(passthrough));
  }
  return absl::OkStatus();
}

}  // namespace xla
