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

#include "xla/hlo/transforms/simplifiers/degenerate_dimension_rewriter.h"

#include <optional>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/transforms/simplifiers/hlo_rewrite_utils.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

bool IsCandidate(HloOpcode opc, const HloInstruction* hlo) {
  return opc != HloOpcode::kCopy &&
         (HloInstruction::IsOpElementwise(opc) || opc == HloOpcode::kMap) &&
         hlo->shape().IsArray() && hlo->shape().is_static() &&
         ShapeUtil::HasDegenerateDimensions(hlo->shape()) &&
         !ShapeUtil::IsEffectiveScalar(hlo->shape()) &&
         IsTrivialElementwise(*hlo);
}
bool HasCandidate(const HloComputation* c) {
  for (const HloInstructionInfo& i : c->instructions_with_info()) {
    if (IsCandidate(i.opcode(), i.inst())) {
      return true;
    }
  }
  return false;
}

}  // namespace

absl::StatusOr<bool> DegenerateDimensionRewriter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (const auto& computation :
       module->MakeNonfusionComputations(execution_threads)) {
    if (!HasCandidate(computation)) {
      continue;
    }
    HloComputation::CachingPostOrder cpo(computation);

    for (HloInstruction* hlo : cpo.PostOrder()) {
      if (IsCandidate(hlo->opcode(), hlo)) {
        Shape shape_to_use = ShapeUtil::DropDegenerateDimensions(hlo->shape());

        absl::flat_hash_set<HloInstruction*> finds;
        if (std::optional<Shape> target_shape =
                FindElementwiseSubgraphSurroundedByReshapesAndBroadcasts(
                    hlo, shape_to_use, &finds)) {
          if (!ConsumeFuel(name(), [&] {
                return absl::StrCat("Removing degenerate dimensions for ",
                                    hlo->ToString());
              })) {
            continue;
          }
          absl::flat_hash_map<HloInstruction*, HloInstruction*> replacements;
          HloInstruction* replaced =
              ReplaceElementwiseGroupSurroundedByReshapesAndBroadcasts(
                  shape_to_use, hlo, computation, &replacements);
          ABSL_ASSIGN_OR_RETURN(HloInstruction * reshaped_hlo,
                                MakeReshapeHlo(hlo->shape(), replaced));
          for (HloInstruction* pred : hlo->control_predecessors()) {
            ABSL_RETURN_IF_ERROR(pred->AddControlDependencyTo(replaced));
          }
          for (HloInstruction* succ : hlo->control_successors()) {
            ABSL_RETURN_IF_ERROR(reshaped_hlo->AddControlDependencyTo(succ));
          }
          ABSL_RETURN_IF_ERROR(hlo->DropAllControlDeps());
          ABSL_RETURN_IF_ERROR(
              computation->ReplaceInstruction(hlo, reshaped_hlo));
          cpo.RecordChange(true);
          changed = true;
        }
      }
    }
  }
  if (changed && module->has_schedule()) {
    ABSL_RETURN_IF_ERROR(module->schedule().Update(execution_threads));
  }
  return changed;
}

}  // namespace xla
