/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/copy_fusion.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/analysis/reduction_utils.h"
#include "xla/codegen/ir_emission_utils.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/call_graph.h"
#include "xla/service/hlo_buffer.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_description.h"

namespace xla {
namespace gpu {
namespace {

struct FusionRewrite {
  HloInstruction* fusion;
  std::vector<HloInstruction*> copies;
  std::vector<HloInstruction*> other_users;
};

void AddBufferIds(const HloAliasAnalysis& alias_analysis,
                  const HloInstruction* instr,
                  absl::flat_hash_set<HloBuffer::Id>& ids) {
  ShapeUtil::ForEachLeafShape(
      instr->shape(), [&](const Shape&, const ShapeIndex& index) {
        for (const HloBuffer* buffer :
             alias_analysis.ComputeBuffersAt(instr, index)) {
          ids.insert(buffer->id());
        }
      });
}

absl::Status CollectCopyFusions(
    HloModule* module, HloComputation* computation,
    const se::DeviceDescription& device_description,
    const AliasInfo* alias_info,
    std::unique_ptr<HloAliasAnalysis>& alias_analysis,
    std::vector<FusionRewrite>& rewrites) {
  std::vector<HloInstruction*> defs_before_uses =
      computation->MakeInstructionPostOrder();

  for (HloInstruction* hlo : defs_before_uses) {
    if (hlo->IsDead() || hlo->IsRoot() ||
        HloPredicateIsNotOp<HloOpcode::kFusion>(hlo) || hlo->IsCustomFusion()) {
      continue;
    }
    if ((hlo->shape().IsTuple() && !hlo->IsMultiOutputFusion()) ||
        ShapeUtil::IsNestedTuple(hlo->shape()) ||
        (hlo->IsMultiOutputFusion() &&
         absl::c_any_of(hlo->users(),
                        HloPredicateIsNotOp<HloOpcode::kGetTupleElement>))) {
      continue;
    }
    std::vector<std::pair<HloInstruction*, HloInstruction*>> candidate_copies;
    std::vector<HloInstruction*> other_users;
    HloComputation* fused_computation = hlo->fused_instructions_computation();
    HloInstruction* root = fused_computation->root_instruction();
    if (IsReductionFromOrToContiguousDimensions(FindNonTrivialHero(*root),
                                                device_description) ||
        HloPredicateIsOp<HloOpcode::kScatter, HloOpcode::kSort>(root) ||
        (hlo->IsMultiOutputFusion() &&
         absl::c_all_of(root->operands(),
                        HloPredicateIsOp<HloOpcode::kSlice>))) {
      continue;
    }
    for (HloInstruction* user : hlo->users()) {
      HloInstruction* copy_user = user;
      // Skip get-tuple-element ops.
      if (HloPredicateIsOp<HloOpcode::kGetTupleElement>(copy_user) &&
          copy_user->user_count() == 1) {
        if (copy_user->HasControlDependencies() ||
            IsReductionFromOrToContiguousDimensions(
                FindNonTrivialHero(*(root->operand(copy_user->tuple_index()))),
                device_description)) {
          other_users.push_back(user);
          continue;
        }
        copy_user = copy_user->users()[0];
      }
      // Skip bitcast ops that keep the bitwidth.
      if (HloPredicateIsOp<HloOpcode::kBitcast>(copy_user) &&
          copy_user->user_count() == 1 &&
          !copy_user->HasControlDependencies() &&
          hlo_instruction_utils::KeepsBitwidth(*copy_user)) {
        copy_user = copy_user->users()[0];
      }
      if (HloPredicateIsOp<HloOpcode::kCopy>(copy_user) &&
          copy_user->shape() == copy_user->operand(0)->shape() &&
          !copy_user->shape().IsTuple() &&
          !copy_user->HasControlDependencies() &&
          FusionFitsInBudget(*hlo, *copy_user, device_description)) {
        candidate_copies.emplace_back(copy_user, user);
      } else {
        other_users.push_back(user);
      }
    }
    if (candidate_copies.empty()) {
      continue;
    }
    auto fusion_adaptor = HloFusionAdaptor::ForComputation(fused_computation);
    auto dynamic_update_slices =
        GetOutputDefiningDynamicUpdateSlices(fusion_adaptor->GetRoots());
    // Skip dynamic update slice fusions which might be emitted in-place.
    if (!dynamic_update_slices.empty() &&
        (HloPredicateIsNotOp<HloOpcode::kTuple>(root) ||
         dynamic_update_slices.size() == root->shape().tuple_shapes().size())) {
      continue;
    }

    // Lazy-initialize the alias analysis.
    if (alias_analysis == nullptr) {
      TF_RET_CHECK(alias_info != nullptr);
      ABSL_ASSIGN_OR_RETURN(alias_analysis,
                            HloAliasAnalysis::Run(module, alias_info));
    }

    // Collect all buffers already read or written by the fusion (its operands,
    // existing outputs, and any copies already selected to fold in). A copy
    // that aliases any of these buffers cannot be folded without introducing a
    // read-write or write-write race inside the fusion kernel.
    absl::flat_hash_set<HloBuffer::Id> forbidden_buffers;
    AddBufferIds(*alias_analysis, hlo, forbidden_buffers);
    for (const HloInstruction* operand : hlo->operands()) {
      AddBufferIds(*alias_analysis, operand, forbidden_buffers);
    }

    std::vector<HloInstruction*> copies;
    for (auto [copy, direct_user] : candidate_copies) {
      std::vector<const HloBuffer*> copy_buffers =
          alias_analysis->ComputeBuffersAt(copy, {});
      // Skip copies that alias any of the fusion's operands or existing
      // outputs.
      if (absl::c_any_of(copy_buffers, [&](const HloBuffer* buffer) {
            return forbidden_buffers.contains(buffer->id());
          })) {
        other_users.push_back(direct_user);
        continue;
      }

      // Mark the copy's buffers as forbidden for subsequent copies.
      for (const HloBuffer* buffer : copy_buffers) {
        forbidden_buffers.insert(buffer->id());
      }
      copies.push_back(copy);
    }
    if (copies.empty()) {
      continue;
    }

    int64_t num_outputs =
        hlo->IsMultiOutputFusion() ? root->operand_count() : int64_t{1};
    int64_t total_outputs = num_outputs + copies.size();

    if (total_outputs > MaxOperandsAndOutputsPerFusion()) {
      VLOG(1) << "Skipping fusion as it would exceed "
                 "MaxOperandsAndOutputsPerFusion(): "
              << total_outputs << " > " << MaxOperandsAndOutputsPerFusion();
      continue;
    }

    rewrites.push_back({hlo, std::move(copies), std::move(other_users)});
  }
  return absl::OkStatus();
}

absl::Status ApplyCopyFusions(const HloModule* module,
                              const std::vector<FusionRewrite>& rewrites) {
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module);
  for (const FusionRewrite& rewrite : rewrites) {
    HloInstruction* hlo = rewrite.fusion;
    HloComputation* computation = hlo->parent();
    HloComputation* fused_computation = hlo->fused_instructions_computation();
    HloInstruction* root = fused_computation->root_instruction();
    int64_t num_outputs =
        hlo->IsMultiOutputFusion() ? root->operand_count() : int64_t{1};

    HloInstruction::InstructionVector tuple_elements;
    tuple_elements.reserve(rewrite.copies.size() + num_outputs);
    if (hlo->IsMultiOutputFusion()) {
      for (HloInstruction* operand : root->operands()) {
        tuple_elements.push_back(operand);
      }
    } else {
      tuple_elements.push_back(root);
    }

    for (HloInstruction* copy : rewrite.copies) {
      HloInstruction* user = copy;
      std::vector<HloInstruction*> operand_chain;
      operand_chain.push_back(user);
      while (user->operand(0) != hlo) {
        user = user->mutable_operand(0);
        operand_chain.push_back(user);
      }
      HloInstruction* clone_operand = root;
      if (hlo->IsMultiOutputFusion()) {
        clone_operand = root->mutable_operand(user->tuple_index());
        CHECK_EQ(operand_chain.back()->opcode(), HloOpcode::kGetTupleElement);
        operand_chain.pop_back();
      }
      for (int64_t i = operand_chain.size() - 1; i >= 0; --i) {
        HloInstruction* user = operand_chain[i];
        clone_operand = fused_computation->AddInstruction(
            user->CloneWithNewOperands(user->shape(), {clone_operand}));
      }
      tuple_elements.push_back(clone_operand);
    }

    HloInstruction* new_root = fused_computation->AddInstruction(
        HloInstruction::CreateTuple(tuple_elements));
    fused_computation->set_root_instruction(new_root,
                                            /*accept_different_shape=*/true);
    // Creates a new original value for the fusion instruction and the new root
    // of the fused computation.
    if (hlo->original_value() != nullptr) {
      std::shared_ptr<xla::OriginalValue> new_original_value =
          xla::OriginalValue::CreateFromInstruction(new_root);
      new_root->set_original_value(new_original_value);
      hlo->set_original_value(new_original_value);
    }
    *hlo->mutable_shape() = new_root->shape();
    for (HloInstruction* caller :
         call_graph->GetComputationCallers(fused_computation)) {
      if (caller->opcode() == HloOpcode::kFusion) {
        if (caller->has_sharding()) {
          caller->clear_sharding();
        }
      }
    }

    if (HloPredicateIsOp<HloOpcode::kTuple>(root)) {
      ABSL_RETURN_IF_ERROR(fused_computation->RemoveInstruction(root));
    } else {
      auto get_tuple_element_root = computation->AddInstruction(
          HloInstruction::CreateGetTupleElement(hlo, 0));
      ABSL_RETURN_IF_ERROR(hlo->ReplaceAllUsesWithDifferentShape(
          rewrite.other_users, get_tuple_element_root));
    }
    for (int64_t i = 0; i < rewrite.copies.size(); ++i) {
      auto get_tuple_element = computation->AddInstruction(
          HloInstruction::CreateGetTupleElement(hlo, num_outputs + i));
      ABSL_RETURN_IF_ERROR(computation->ReplaceInstruction(rewrite.copies[i],
                                                           get_tuple_element));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<bool> CopyFusion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // HloAliasAnalysis is expensive, so we only create it if there are any
  // eligible rewrites.
  std::unique_ptr<HloAliasAnalysis> alias_analysis;

  // Collect all eligible rewrites before mutating the module so that a single
  // HloAliasAnalysis remains valid across all computations and chained fusions.
  std::vector<FusionRewrite> rewrites;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    ABSL_RETURN_IF_ERROR(CollectCopyFusions(module, computation,
                                            device_description_, alias_info_,
                                            alias_analysis, rewrites));
  }
  if (rewrites.empty()) {
    return false;
  }

  ABSL_RETURN_IF_ERROR(ApplyCopyFusions(module, rewrites));
  return true;
}

}  // namespace gpu
}  // namespace xla
