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

#include "xla/backends/gpu/hlo/transforms/dynamic_slice_fusion_rewriter_v2.h"

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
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
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/analysis/gpu_memory_space_assignment.h"
#include "xla/backends/gpu/hlo/transforms/dynamic_slice_fusion.h"
#include "xla/backends/gpu/hlo/utils/dynamic_slicing_utils.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/transforms/simplifiers/while_loop_simplifier.h"
#include "xla/layout.h"
#include "xla/literal_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

//===----------------------------------------------------------------------===//
// Data structures
//===----------------------------------------------------------------------===//

// A hero operand path: slice → noops → hero. Describes a Slice or
// DynamicSlice instruction feeding the hero through zero or more no-op
// instructions (bitcasts, GTEs).
struct SlicedParameter {
  // Index of the operand in the hero instruction.
  int64_t operand_number = 0;

  // The Slice or DynamicSlice instruction at the start of the chain.
  HloInstruction* slice = nullptr;

  // Bitcasts/GTEs between the slice and the hero (topological order).
  std::vector<HloInstruction*> noops;

  // Transparent barriers/single-tuple wrappers skipped between `slice` and
  // `hero` (`skipped_node -> underlying_source_node`).
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> bypassed;
};

// A hero result path: hero → [GTE] → [bitcasts] → DUS. Describes how one hero
// output flows through an optional GTE and bitcasts into a DynamicUpdateSlice
// that writes it into a target buffer. The `noops` vector holds the full chain
// (GTE first, then bitcasts). For passthrough results (tuple outputs without
// DUS), update_slice is nullptr and noops contains only the GTE.
//
// For flat tuple-producing heroes, there is one SlicedResult per tuple element.
struct SlicedResult {
  // Flat tuple element index within the hero's output shape. Matches
  // DynamicSliceFusion::Result::result_number. 0 for non-tuple heroes.
  int64_t result_number = 0;

  // Instructions between the hero output and the DUS: GTE (for tuple heroes)
  // followed by bitcasts. Empty when the leaf has no users in the original HLO
  // (dead output) or for non-tuple heroes without bitcasts.
  std::vector<HloInstruction*> noops;

  // The DynamicUpdateSlice at the end of the chain. nullptr for passthrough
  // results (tuple outputs that don't flow through a DUS).
  HloInstruction* update_slice = nullptr;

  // When a hero output (or a trailing bitcast chain from it) has additional
  // read-only users besides the unique DUS chain, `redirect_branch` is that
  // fork instruction and `(dus_edge_user, dus_edge_operand_index)` identifies
  // the single edge continuing into `update_slice`. After rewriting the hero +
  // DUS into a dynamic-slice fusion, all other users of `redirect_branch` are
  // redirected to a `dynamic-slice` (with optional inverse `bitcast`) reading
  // the updated slice directly from the fusion output buffer.
  HloInstruction* redirect_branch = nullptr;
  HloInstruction* dus_edge_user = nullptr;
  int64_t dus_edge_operand_index = 0;
};

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

bool IsNoOp(const HloInstruction* instr) {
  return HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kGetTupleElement>(
      instr);
}

bool IsSlicingBoundary(const HloInstruction* instr) {
  return HloPredicateIsOp<HloOpcode::kSlice, HloOpcode::kDynamicSlice,
                          HloOpcode::kDynamicUpdateSlice>(instr);
}

bool HasDynamicSliceConfig(const HloInstruction* instr) {
  auto config = instr->backend_config<GpuBackendConfig>();
  if (!config.ok()) {
    return false;
  }
  return config->has_dynamic_slice_config();
}

bool IsAlignedSlice(const HloInstruction* instr) {
  if (!IsContiguousSlice(*instr)) {
    return false;
  }

  const Shape& slice_shape = instr->opcode() == HloOpcode::kDynamicUpdateSlice
                                 ? instr->operand(1)->shape()
                                 : instr->shape();

  auto byte_strides = ShapeUtil::ByteStrides(slice_shape);
  if (!byte_strides.has_value()) {
    return false;
  }

  int64_t slice_bytes = ShapeUtil::ByteSizeOfElements(slice_shape);
  return slice_bytes % kXlaAllocatedBufferAlignBytes == 0;
}

const HloInstruction* StripBitcasts(const HloInstruction* instr) {
  while (instr->opcode() == HloOpcode::kBitcast) {
    instr = instr->operand(0);
  }
  return instr;
}

bool HasSupportedShapes(const HloInstruction* hero) {
  // Only array operands and results can be sliced, and fusion cost analysis
  // cannot count elements of token-typed fusion operands.
  for (const HloInstruction* operand : hero->operands()) {
    if (!operand->shape().IsArray()) {
      LOG(WARNING) << "DynamicSliceFusionRewriterV2: skipping " << hero->name()
                   << " because operand " << operand->name()
                   << " is not an array";
      return false;
    }
  }
  if (!hero->shape().IsArray() && !hero->shape().IsTuple()) {
    LOG(WARNING) << "DynamicSliceFusionRewriterV2: skipping " << hero->name()
                 << " because its result is not an array or tuple";
    return false;
  }
  if (hero->shape().IsTuple()) {
    for (const Shape& tuple_shape : hero->shape().tuple_shapes()) {
      if (tuple_shape.IsTuple()) {
        LOG(WARNING) << "DynamicSliceFusionRewriterV2: skipping "
                     << hero->name()
                     << " because nested tuple results are not supported";
        return false;
      }
      if (!tuple_shape.IsArray()) {
        LOG(WARNING) << "DynamicSliceFusionRewriterV2: skipping "
                     << hero->name()
                     << " because a tuple result element is not an array";
        return false;
      }
    }
    absl::flat_hash_set<int64_t> seen_tuple_indices;
    for (const HloInstruction* user : hero->users()) {
      const auto* gte = DynCast<HloGetTupleElementInstruction>(user);
      if (gte == nullptr) {
        LOG(WARNING) << "DynamicSliceFusionRewriterV2: skipping "
                     << hero->name()
                     << " because tuple result has non-GTE user "
                     << user->name();
        return false;
      }
      if (!seen_tuple_indices.insert(gte->tuple_index()).second) {
        LOG(WARNING) << "DynamicSliceFusionRewriterV2: skipping "
                     << hero->name() << " because tuple result has duplicate "
                     << "GTE user for index " << gte->tuple_index();
        return false;
      }
    }
  }
  if (const auto* callable = DynCast<HloCallableInstruction>(hero)) {
    for (const auto& [output_index, operand_pair] :
         callable->output_to_operand_aliasing()) {
      int64_t op_idx = operand_pair.first;
      for (int64_t i = 0; i < hero->operand_count(); ++i) {
        if (i != op_idx && StripBitcasts(hero->operand(i)) ==
                               StripBitcasts(hero->operand(op_idx))) {
          LOG(WARNING) << "DynamicSliceFusionRewriterV2: skipping "
                       << hero->name() << " because aliased operand " << op_idx
                       << " shares instruction with operand " << i;
          return false;
        }
      }
    }
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Resolve sliced parameters
//===----------------------------------------------------------------------===//

using OptLevel = DynamicSliceFusionRewriterV2::OptLevel;
using Predicate = DynamicSliceFusionRewriterV2::Predicate;
using CaptureSlice = DynamicSliceFusionRewriterV2::CaptureSlice;
using CaptureUpdateSlice = DynamicSliceFusionRewriterV2::CaptureUpdateSlice;

std::optional<SlicedParameter> ResolveSlicedParameter(
    int64_t operand_number, HloInstruction* operand, OptLevel opt_level,
    bool look_through_single_array_opt_barrier) {
  HloInstruction* current = operand;
  const bool allow_any_tuple_barrier = (opt_level == OptLevel::kO2);
  const bool allow_single_barrier =
      allow_any_tuple_barrier || look_through_single_array_opt_barrier;

  // Walk backward through no-ops to find the slice. In O2 mode, look through
  // tuple→GTE barriers of any arity and array opt-barriers. When
  // `look_through_single_array_opt_barrier` is set (without O2), only look
  // through array-shaped `opt-barrier`s and single-element
  // `tuple -> opt-barrier -> get-tuple-element` towers (preserving multi-leaf
  // tuple fences). Skipped barriers are recorded in `bypassed` so
  // BuildFusionPlan/CreateFusionBody can bridge past them without mutating the
  // parent computation.
  std::vector<HloInstruction*> noops;
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> bypassed;
  int64_t steps = 0;
  while (steps++ < 128 &&
         (IsNoOp(current) ||
          (allow_single_barrier &&
           current->opcode() == HloOpcode::kOptimizationBarrier &&
           current->shape().IsArray() && !current->HasControlDependencies()))) {
    if (current->opcode() == HloOpcode::kOptimizationBarrier) {
      HloInstruction* src = current->mutable_operand(0);
      bypassed.emplace(current, src);
      current = src;
      continue;
    }
    if (allow_single_barrier &&
        current->opcode() == HloOpcode::kGetTupleElement) {
      // Collect a chain of GTEs, then try to resolve through
      // opt-barriers and tuples back to the original operand.
      std::vector<int64_t> indices;
      HloInstruction* probe = current;
      bool valid = true;
      while (probe->opcode() == HloOpcode::kGetTupleElement) {
        if (!allow_any_tuple_barrier && probe->HasControlDependencies()) {
          valid = false;
          break;
        }
        indices.push_back(
            Cast<HloGetTupleElementInstruction>(probe)->tuple_index());
        probe = probe->mutable_operand(0);
      }
      // Skip through optimization barriers (they pass tuples through
      // unchanged).
      while (valid && probe->opcode() == HloOpcode::kOptimizationBarrier) {
        if (!allow_any_tuple_barrier && probe->HasControlDependencies()) {
          valid = false;
          break;
        }
        probe = probe->mutable_operand(0);
      }
      // Walk the tuple chain: each index peels one tuple layer.
      bool resolved = valid;
      for (auto it = indices.rbegin(); resolved && it != indices.rend(); ++it) {
        if (probe->opcode() != HloOpcode::kTuple) {
          resolved = false;
          break;
        }
        if (!allow_any_tuple_barrier &&
            (probe->operand_count() != 1 || probe->HasControlDependencies())) {
          resolved = false;
          break;
        }
        if (*it < 0 || *it >= probe->operand_count()) {
          resolved = false;
          break;
        }
        probe = probe->mutable_operand(*it);
      }
      if (resolved) {
        bypassed.emplace(current, probe);
        current = probe;
        continue;
      }
    }
    noops.push_back(current);
    current = current->mutable_operand(0);
  }

  if (auto* slice = DynCast<HloSliceInstruction>(current)) {
    if (!IsAlignedSlice(slice)) {
      return std::nullopt;
    }
    absl::c_reverse(noops);
    return SlicedParameter{operand_number, slice, std::move(noops),
                           std::move(bypassed)};
  }

  if (auto* ds = DynCast<HloDynamicSliceInstruction>(current)) {
    if (!HasDynamicSliceConfig(ds)) {
      return std::nullopt;
    }
    if (!IsAlignedSlice(ds)) {
      return std::nullopt;
    }
    absl::c_reverse(noops);
    return SlicedParameter{operand_number, ds, std::move(noops),
                           std::move(bypassed)};
  }

  return std::nullopt;
}

std::vector<SlicedParameter> ResolveSlicedParameters(
    HloInstruction* hero, OptLevel opt_level,
    bool look_through_single_array_opt_barrier,
    const CaptureSlice& capture_slice) {
  std::vector<SlicedParameter> result;
  for (int64_t i = 0; i < hero->operand_count(); ++i) {
    HloInstruction* operand = hero->mutable_operand(i);
    auto param = ResolveSlicedParameter(i, operand, opt_level,
                                        look_through_single_array_opt_barrier);
    if (!param.has_value()) {
      continue;
    }
    if (!capture_slice(hero, i, param->slice)) {
      continue;
    }
    result.push_back(std::move(*param));
  }
  return result;
}

//===----------------------------------------------------------------------===//
// Resolve sliced results
//===----------------------------------------------------------------------===//

std::optional<SlicedResult> ResolveSlicedResult(HloInstruction* user) {
  HloInstruction* current = user;

  // Walk forward through no-ops to find the DUS.
  std::vector<HloInstruction*> noops;
  while (IsNoOp(current)) {
    if (current->user_count() != 1) {
      return std::nullopt;
    }
    noops.push_back(current);
    current = current->users().front();
  }

  auto* dus = DynCast<HloDynamicUpdateSliceInstruction>(current);
  if (dus == nullptr) {
    return std::nullopt;
  }

  if (!HasDynamicSliceConfig(dus)) {
    return std::nullopt;
  }

  if (!IsAlignedSlice(dus)) {
    return std::nullopt;
  }

  // DUS must flow into the root: either IS the root, or feeds root tuple.
  HloComputation* parent = dus->parent();
  HloInstruction* root = parent->root_instruction();
  if (dus != root) {
    if (root->opcode() != HloOpcode::kTuple) {
      return std::nullopt;
    }
    bool feeds_root =
        absl::c_any_of(root->operands(),
                       [dus](const HloInstruction* op) { return op == dus; });
    if (!feeds_root) {
      return std::nullopt;
    }
  }

  return SlicedResult{0, std::move(noops), dus};
}

// Finds the GTE user of `hero` that extracts the given tuple index.
HloInstruction* FindGte(HloInstruction* hero, int64_t tuple_index) {
  for (HloInstruction* user : hero->users()) {
    auto* gte = DynCast<HloGetTupleElementInstruction>(user);
    if (gte != nullptr && gte->tuple_index() == tuple_index) {
      return gte;
    }
  }
  return nullptr;
}

// Returns true if `target` can reach any node in `roots` via operand or control
// edges inside the same computation.
bool IsAncestorOfAny(const HloInstruction* target,
                     absl::Span<const HloInstruction* const> roots) {
  std::vector<const HloInstruction*> stack;
  absl::flat_hash_set<const HloInstruction*> visited;
  for (const HloInstruction* root : roots) {
    if (root == target) {
      return true;
    }
    if (visited.insert(root).second) {
      stack.push_back(root);
    }
  }
  while (!stack.empty()) {
    const HloInstruction* cur = stack.back();
    stack.pop_back();
    for (const HloInstruction* pred : cur->operands()) {
      if (pred == target) {
        return true;
      }
      if (visited.insert(pred).second) {
        stack.push_back(pred);
      }
    }
    for (const HloInstruction* pred : cur->control_predecessors()) {
      if (pred == target) {
        return true;
      }
      if (visited.insert(pred).second) {
        stack.push_back(pred);
      }
    }
  }
  return false;
}

bool IsAliasedOperand(const HloInstruction* instr, int64_t operand_index) {
  const auto* callable = DynCast<HloCallableInstruction>(instr);
  if (callable == nullptr) {
    return false;
  }
  for (const auto& [output_index, op_pair] :
       callable->output_to_operand_aliasing()) {
    if (op_pair.first == operand_index) {
      return true;
    }
  }
  return false;
}

bool IsAliasedHeroOutput(const HloInstruction* hero,
                         std::optional<int64_t> tuple_index) {
  const auto* callable = DynCast<HloCallableInstruction>(hero);
  if (callable == nullptr) {
    return false;
  }
  for (const auto& [output_index, op_pair] :
       callable->output_to_operand_aliasing()) {
    if (!tuple_index.has_value()) {
      return true;
    }
    if (output_index.empty() || output_index[0] == *tuple_index) {
      return true;
    }
  }
  return false;
}

// Returns true if `fusion` may mutate its operand `op_idx` in place (via
// `dynamic-update-slice` or `scatter` on any scatter operand).
bool FusionModifiesOperandInPlace(const HloInstruction* fusion,
                                  int64_t op_idx) {
  const HloComputation* body = fusion->fused_instructions_computation();
  const HloInstruction* param = body->parameter_instruction(op_idx);
  std::vector<const HloInstruction*> stack = {param};
  absl::flat_hash_set<const HloInstruction*> visited = {param};
  while (!stack.empty()) {
    const HloInstruction* cur = stack.back();
    stack.pop_back();
    for (const HloInstruction* user : cur->users()) {
      if (user->opcode() == HloOpcode::kDynamicUpdateSlice &&
          user->operand(0) == cur) {
        return true;
      }
      if (user->opcode() == HloOpcode::kScatter &&
          absl::c_linear_search(
              Cast<HloScatterInstruction>(user)->scatter_operands(), cur)) {
        return true;
      }
      if ((user->opcode() == HloOpcode::kBitcast ||
           user->opcode() == HloOpcode::kReshape) &&
          visited.insert(user).second) {
        stack.push_back(user);
      }
    }
  }
  return false;
}

// Returns true when replacing the operand `(user, op_idx)` with a read-only
// `dynamic-slice` (plus optional `bitcast`) from the DUS output buffer can be
// fused without introducing a new D2D copy or corrupting the saved buffer.
bool IsSafeRedirectableConsumer(const HloInstruction* user, int64_t op_idx,
                                const HloInstruction* hero,
                                const HloInstruction* dus,
                                const Predicate& hero_predicate,
                                int depth = 0) {
  if (depth > 8 || user == hero || user == dus) {
    return false;
  }
  if (user->opcode() == HloOpcode::kBitcast ||
      user->opcode() == HloOpcode::kReshape) {
    if (user->IsRoot() || user->HasControlDependencies() ||
        user->user_count() == 0) {
      return false;
    }
    for (const HloInstruction* next : user->users()) {
      for (int64_t next_idx = 0; next_idx < next->operand_count(); ++next_idx) {
        if (next->operand(next_idx) == user &&
            !IsSafeRedirectableConsumer(next, next_idx, hero, dus,
                                        hero_predicate, depth + 1)) {
          return false;
        }
      }
    }
    return true;
  }
  if (user->HasSideEffect()) {
    return false;
  }
  if (hero_predicate(user)) {
    // Reject in-place aliased consumers that could corrupt the buffer slice
    // saved by the DUS.
    return !IsAliasedOperand(user, op_idx);
  }
  if (user->opcode() == HloOpcode::kFusion) {
    return (user->fusion_kind() == HloInstruction::FusionKind::kLoop ||
            user->fusion_kind() == HloInstruction::FusionKind::kInput) &&
           !IsAliasedOperand(user, op_idx) &&
           !FusionModifiesOperandInPlace(user, op_idx);
  }
  if (user->IsElementwise() && user->opcode() != HloOpcode::kCopy) {
    return true;
  }
  return HloPredicateIsOp<HloOpcode::kSlice, HloOpcode::kBroadcast,
                          HloOpcode::kTranspose, HloOpcode::kPad,
                          HloOpcode::kConcatenate, HloOpcode::kReduce>(user);
}

bool FusionForwardsOperandToOutput(const HloInstruction* fusion,
                                   int64_t op_idx) {
  const HloComputation* body = fusion->fused_instructions_computation();
  if (body == nullptr || op_idx < 0 || op_idx >= body->num_parameters()) {
    return true;
  }
  const HloInstruction* param = body->parameter_instruction(op_idx);
  std::vector<const HloInstruction*> stack = {param};
  absl::flat_hash_set<const HloInstruction*> visited = {param};
  while (!stack.empty()) {
    const HloInstruction* cur = stack.back();
    stack.pop_back();
    if (cur->IsRoot()) {
      return true;
    }
    for (const HloInstruction* user : cur->users()) {
      if (user->opcode() == HloOpcode::kTuple && user->IsRoot()) {
        return true;
      }
      if (HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape,
                           HloOpcode::kTuple, HloOpcode::kGetTupleElement,
                           HloOpcode::kOptimizationBarrier, HloOpcode::kSlice,
                           HloOpcode::kDynamicSlice>(user)) {
        if (user->opcode() == HloOpcode::kDynamicSlice &&
            user->operand(0) != cur) {
          continue;
        }
        if (visited.insert(user).second) {
          stack.push_back(user);
        }
      }
    }
  }
  return false;
}

bool IsSafeReadOnlyCarryUser(const HloInstruction* user, int64_t op_idx,
                             const HloInstruction* hero,
                             const HloInstruction* dus, int depth = 0) {
  if (depth > 8 || user == hero || user == dus || user->IsRoot()) {
    return false;
  }
  if (user->opcode() == HloOpcode::kBitcast ||
      user->opcode() == HloOpcode::kReshape) {
    if (user->HasControlDependencies() || user->user_count() == 0) {
      return false;
    }
    for (const HloInstruction* next : user->users()) {
      for (int64_t next_idx = 0; next_idx < next->operand_count(); ++next_idx) {
        if (next->operand(next_idx) == user &&
            !IsSafeReadOnlyCarryUser(next, next_idx, hero, dus, depth + 1)) {
          return false;
        }
      }
    }
    return true;
  }
  // Every non-bitcast user reading the carry buffer must finish before `hero`
  // executes so rewriting `hero + DUS` in place introduces no RAW/WAR hazard.
  if (!IsAncestorOfAny(user, {hero})) {
    return false;
  }
  if (user->opcode() == HloOpcode::kSlice ||
      (user->opcode() == HloOpcode::kDynamicSlice && op_idx == 0)) {
    if (user->HasControlDependencies()) {
      return false;
    }
    // Also ensure all downstream consumers of a bare slice (including chains
    // routed through bitcasts/reshapes) execute before `hero` so the slice
    // cannot be shared with a late non-ancestor user or fused past `hero`.
    auto all_users_precede_hero = [&](const HloInstruction* root) {
      std::vector<const HloInstruction*> worklist = {root};
      absl::flat_hash_set<const HloInstruction*> visited = {root};
      int steps = 0;
      while (!worklist.empty()) {
        if (++steps > 64) {
          return false;
        }
        const HloInstruction* cur = worklist.back();
        worklist.pop_back();
        if (cur->IsRoot() || cur->HasControlDependencies()) {
          return false;
        }
        for (const HloInstruction* next : cur->users()) {
          if (next == hero) {
            continue;
          }
          if (HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape,
                               HloOpcode::kTuple, HloOpcode::kGetTupleElement,
                               HloOpcode::kOptimizationBarrier>(next)) {
            if (visited.insert(next).second) {
              worklist.push_back(next);
            }
            continue;
          }
          if (!IsAncestorOfAny(next, {hero})) {
            return false;
          }
        }
      }
      return true;
    };
    return all_users_precede_hero(user);
  }
  if (user->opcode() == HloOpcode::kFusion) {
    if (user->fusion_kind() == HloInstruction::FusionKind::kLoop ||
        user->fusion_kind() == HloInstruction::FusionKind::kInput) {
      return !IsAliasedOperand(user, op_idx) &&
             !FusionModifiesOperandInPlace(user, op_idx) &&
             !FusionForwardsOperandToOutput(user, op_idx);
    }
    if (user->fusion_kind() == HloInstruction::FusionKind::kCustom &&
        GetCustomFusionConfigName(user) == kDynamicSliceFusionConfigName) {
      const HloComputation* body = user->fused_instructions_computation();
      const HloInstruction* param = body->parameter_instruction(op_idx);
      const HloInstruction* fused_hero = DynamicSliceFusion::FindHero(body);
      if (fused_hero == nullptr) {
        return false;
      }
      std::vector<const HloInstruction*> stack = {param};
      absl::flat_hash_set<const HloInstruction*> visited = {param};
      while (!stack.empty()) {
        const HloInstruction* cur = stack.back();
        stack.pop_back();
        if (cur->IsRoot()) {
          return false;
        }
        for (const HloInstruction* next : cur->users()) {
          if (next == fused_hero) {
            for (int64_t hi = 0; hi < fused_hero->operand_count(); ++hi) {
              if (fused_hero->operand(hi) == cur &&
                  IsAliasedOperand(fused_hero, hi)) {
                return false;
              }
            }
            continue;
          }
          if (next->opcode() == HloOpcode::kDynamicUpdateSlice &&
              next->operand(0) == cur) {
            return false;
          }
          if (HloPredicateIsOp<HloOpcode::kSlice, HloOpcode::kDynamicSlice,
                               HloOpcode::kBitcast, HloOpcode::kReshape>(
                  next)) {
            if (next->opcode() == HloOpcode::kDynamicSlice &&
                next->operand(0) != cur) {
              return false;
            }
            if (visited.insert(next).second) {
              stack.push_back(next);
            }
            continue;
          }
          return false;
        }
      }
      return true;
    }
  }
  return false;
}

bool HasSingleUserCarryBuffer(const HloInstruction* carry_buf,
                              const HloInstruction* hero,
                              const HloInstruction* dus,
                              bool allow_ancestor_carry_users) {
  const HloInstruction* cur = carry_buf;
  const HloInstruction* child = dus;
  int64_t child_op_idx = 0;
  while (true) {
    if (cur->IsRoot()) {
      return false;
    }
    if (cur->user_count() != 1) {
      if (!allow_ancestor_carry_users) {
        return false;
      }
      for (const HloInstruction* u : cur->users()) {
        for (int64_t op_idx = 0; op_idx < u->operand_count(); ++op_idx) {
          if (u->operand(op_idx) != cur) {
            continue;
          }
          if (u == child && op_idx == child_op_idx) {
            continue;
          }
          if (!IsSafeReadOnlyCarryUser(u, op_idx, hero, dus)) {
            return false;
          }
        }
      }
    }
    if (cur->opcode() == HloOpcode::kBitcast) {
      child = cur;
      child_op_idx = 0;
      cur = cur->operand(0);
      continue;
    }
    break;
  }
  if (const auto* gte = DynCast<HloGetTupleElementInstruction>(cur)) {
    const HloInstruction* tuple = gte->operand(0);
    if (tuple->IsRoot()) {
      return false;
    }
    int64_t same_idx_users = 0;
    for (const HloInstruction* u : tuple->users()) {
      const auto* other_gte = DynCast<HloGetTupleElementInstruction>(u);
      if (other_gte == nullptr) {
        return false;
      }
      if (other_gte->tuple_index() == gte->tuple_index()) {
        ++same_idx_users;
      }
    }
    if (same_idx_users != 1) {
      return false;
    }
  }
  return true;
}

// Checks whether a fork node `branch` (`user_count >= 2`) feeds a single
// eligible root-feeding DUS (on operand 1) plus only safe read-only consumers.
// If so, returns the corresponding `SlicedResult` (with `noops` containing the
// chain from `branch` to the DUS; caller prepends any prefix noops including
// `branch`).
std::optional<SlicedResult> ResolveMultiUserDusFromBranch(
    HloInstruction* branch, HloInstruction* hero,
    std::optional<int64_t> tuple_index, const Predicate& hero_predicate,
    bool allow_ancestor_carry_users) {
  if (branch->user_count() < 2 || branch->IsRoot() ||
      branch->HasControlDependencies() ||
      ShapeUtil::IsZeroElementArray(branch->shape()) ||
      IsAliasedHeroOutput(hero, tuple_index)) {
    return std::nullopt;
  }

  std::optional<SlicedResult> found_dus;
  HloInstruction* dus_edge_user = nullptr;
  int64_t dus_edge_op_idx = 0;
  int64_t dus_edge_count = 0;

  for (HloInstruction* user : branch->users()) {
    for (int64_t op_idx = 0; op_idx < user->operand_count(); ++op_idx) {
      if (user->operand(op_idx) != branch) {
        continue;
      }
      if (user->opcode() == HloOpcode::kDynamicUpdateSlice) {
        if (op_idx != 1) {
          // If `branch` feeds the target buffer or offset of a DUS, bail out.
          return std::nullopt;
        }
        std::optional<SlicedResult> sliced = ResolveSlicedResult(user);
        if (!sliced.has_value()) {
          return std::nullopt;
        }
        ++dus_edge_count;
        if (dus_edge_count > 1) {
          return std::nullopt;
        }
        found_dus = std::move(*sliced);
        dus_edge_user = user;
        dus_edge_op_idx = op_idx;
        continue;
      }
      if (user->opcode() == HloOpcode::kBitcast && user->user_count() == 1) {
        if (std::optional<SlicedResult> sliced = ResolveSlicedResult(user)) {
          HloInstruction* dus = sliced->update_slice;
          HloInstruction* chain_tail =
              sliced->noops.empty() ? branch : sliced->noops.back();
          if (dus->operand(1) == chain_tail) {
            ++dus_edge_count;
            if (dus_edge_count > 1) {
              return std::nullopt;
            }
            found_dus = std::move(*sliced);
            dus_edge_user = user;
            dus_edge_op_idx = op_idx;
          } else {
            return std::nullopt;
          }
        }
      }
    }
  }

  if (!found_dus.has_value() || dus_edge_count != 1) {
    return std::nullopt;
  }

  HloInstruction* dus = found_dus->update_slice;
  if (dus->HasControlDependencies() ||
      ShapeUtil::IsZeroElementArray(dus->operand(1)->shape())) {
    return std::nullopt;
  }
  for (const HloInstruction* noop : found_dus->noops) {
    if (noop->opcode() != HloOpcode::kBitcast ||
        noop->HasControlDependencies()) {
      return std::nullopt;
    }
  }

  HloComputation* parent = dus->parent();
  HloInstruction* root = parent->root_instruction();
  if (dus == root) {
    if (dus->user_count() != 0) {
      return std::nullopt;
    }
  } else if (dus->user_count() != 1 || root->opcode() != HloOpcode::kTuple ||
             absl::c_count(root->operands(), dus) != 1) {
    return std::nullopt;
  }

  const HloInstruction* carry_buf = dus->operand(0);
  if (carry_buf == branch || carry_buf == hero ||
      !HasSingleUserCarryBuffer(carry_buf, hero, dus,
                                allow_ancestor_carry_users)) {
    return std::nullopt;
  }

  // Ensure layout memory spaces agree and shapes are static so the
  // dynamic-slice replacement preserves exact shape and memory space.
  const Shape& update_shape = dus->operand(1)->shape();
  if (dus->shape().is_dynamic() || update_shape.is_dynamic() ||
      branch->shape().is_dynamic()) {
    return std::nullopt;
  }
  if (dus->shape().has_layout() && update_shape.has_layout() &&
      dus->shape().layout().memory_space() !=
          update_shape.layout().memory_space()) {
    return std::nullopt;
  }
  if (branch->shape().has_layout() && update_shape.has_layout() &&
      branch->shape().layout().memory_space() !=
          update_shape.layout().memory_space()) {
    return std::nullopt;
  }
  if (ShapeUtil::ElementsIn(branch->shape()) !=
          ShapeUtil::ElementsIn(update_shape) ||
      branch->shape().element_type() != update_shape.element_type()) {
    return std::nullopt;
  }

  // Verify every non-DUS user edge is safe and read-only.
  for (const HloInstruction* user : branch->users()) {
    for (int64_t op_idx = 0; op_idx < user->operand_count(); ++op_idx) {
      if (user->operand(op_idx) != branch) {
        continue;
      }
      if (user == dus_edge_user && op_idx == dus_edge_op_idx) {
        continue;
      }
      if (!IsSafeRedirectableConsumer(user, op_idx, hero, dus,
                                      hero_predicate)) {
        return std::nullopt;
      }
    }
  }

  // Ensure redirecting non-DUS consumers through `dynamic-slice(dus_out)`
  // cannot introduce a dependency cycle.
  std::vector<const HloInstruction*> dus_deps;
  dus_deps.reserve(dus->operand_count() - 1);
  dus_deps.push_back(dus->operand(0));
  for (int64_t k = 2; k < dus->operand_count(); ++k) {
    dus_deps.push_back(dus->operand(k));
  }
  if (IsAncestorOfAny(hero, dus_deps)) {
    return std::nullopt;
  }

  found_dus->redirect_branch = branch;
  found_dus->dus_edge_user = dus_edge_user;
  found_dus->dus_edge_operand_index = dus_edge_op_idx;
  return found_dus;
}

// Walks forward from `gte` to find a DUS chain (single-user, or multi-user with
// safe read-only consumers when `redirect_multi_user_dus` is true). If found,
// returns a SlicedResult with the GTE (and any shared prefix bitcasts)
// prepended into `noops`.
std::optional<SlicedResult> ResolveLeafDus(HloInstruction* gte,
                                           HloInstruction* hero,
                                           int64_t tuple_index,
                                           const Predicate& hero_predicate,
                                           bool redirect_multi_user_dus,
                                           bool allow_ancestor_carry_users) {
  if (gte->user_count() == 1) {
    HloInstruction* user = gte->users().front();
    if (auto sliced = ResolveSlicedResult(user)) {
      sliced->noops.insert(sliced->noops.begin(), gte);
      return sliced;
    }
  }
  if (!redirect_multi_user_dus) {
    return std::nullopt;
  }

  // Walk past any single-user bitcast prefix to locate a multi-user fork node
  // (e.g., `gte -> shared_bc -> {bc_dus -> dus, consumer}`).
  std::vector<HloInstruction*> prefix_noops = {gte};
  HloInstruction* branch = gte;
  while (branch->user_count() == 1) {
    HloInstruction* next = branch->users().front();
    if (next->opcode() != HloOpcode::kBitcast ||
        next->HasControlDependencies()) {
      return std::nullopt;
    }
    prefix_noops.push_back(next);
    branch = next;
  }
  if (gte->HasControlDependencies()) {
    return std::nullopt;
  }
  std::optional<SlicedResult> sliced = ResolveMultiUserDusFromBranch(
      branch, hero, tuple_index, hero_predicate, allow_ancestor_carry_users);
  if (!sliced.has_value()) {
    return std::nullopt;
  }
  sliced->noops.insert(sliced->noops.begin(), prefix_noops.begin(),
                       prefix_noops.end());
  return sliced;
}

// Resolves the sliced result for a non-tuple hero.
std::vector<SlicedResult> ResolveNonTupleSlicedResult(
    HloInstruction* hero, const CaptureUpdateSlice& capture_update_slice,
    const Predicate& hero_predicate, bool redirect_multi_user_dus,
    bool allow_ancestor_carry_users) {
  if (hero->user_count() == 1) {
    HloInstruction* user = hero->users().front();
    if (auto sliced = ResolveSlicedResult(user)) {
      if (capture_update_slice(hero, std::nullopt, sliced->update_slice)) {
        return std::vector<SlicedResult>{std::move(*sliced)};
      }
      return {};
    }
  }
  if (!redirect_multi_user_dus) {
    return {};
  }

  std::vector<HloInstruction*> prefix_noops;
  HloInstruction* branch = hero;
  while (branch->user_count() == 1) {
    HloInstruction* next = branch->users().front();
    if (next->opcode() != HloOpcode::kBitcast ||
        next->HasControlDependencies()) {
      return {};
    }
    prefix_noops.push_back(next);
    branch = next;
  }
  if (std::optional<SlicedResult> sliced = ResolveMultiUserDusFromBranch(
          branch, hero, std::nullopt, hero_predicate,
          allow_ancestor_carry_users)) {
    if (capture_update_slice(hero, std::nullopt, sliced->update_slice)) {
      sliced->noops.insert(sliced->noops.begin(), prefix_noops.begin(),
                           prefix_noops.end());
      return std::vector<SlicedResult>{std::move(*sliced)};
    }
  }
  return {};
}

// Resolves sliced results for a flat tuple-producing hero. Returns one
// SlicedResult per tuple element.
std::vector<SlicedResult> ResolveTupleSlicedResults(
    HloInstruction* hero, const CaptureUpdateSlice& capture_update_slice,
    const Predicate& hero_predicate, bool redirect_multi_user_dus,
    bool allow_ancestor_carry_users) {
  const int64_t tuple_size = hero->shape().tuple_shapes().size();

  struct LeafInfo {
    int64_t result_number;
    HloInstruction* gte;
    std::optional<SlicedResult> sliced_update;
  };

  std::vector<LeafInfo> leaf_infos;
  leaf_infos.reserve(tuple_size);
  for (int64_t i = 0; i < tuple_size; ++i) {
    HloInstruction* gte = FindGte(hero, i);
    std::optional<SlicedResult> sliced_update;
    if (gte != nullptr) {
      sliced_update =
          ResolveLeafDus(gte, hero, i, hero_predicate, redirect_multi_user_dus,
                         allow_ancestor_carry_users);
    }
    leaf_infos.push_back({i, gte, std::move(sliced_update)});
  }

  std::vector<SlicedResult> result;
  result.reserve(tuple_size);
  for (auto& info : leaf_infos) {
    if (info.sliced_update.has_value() &&
        capture_update_slice(hero, info.result_number,
                             info.sliced_update->update_slice)) {
      info.sliced_update->result_number = info.result_number;
      result.push_back(std::move(*info.sliced_update));
      continue;
    }

    SlicedResult passthrough;
    passthrough.result_number = info.result_number;
    if (info.gte != nullptr) {
      passthrough.noops.push_back(info.gte);
    }
    result.push_back(std::move(passthrough));
  }
  return result;
}

std::vector<SlicedResult> ResolveSlicedResults(
    HloInstruction* hero, const CaptureUpdateSlice& capture_update_slice,
    const Predicate& hero_predicate, bool redirect_multi_user_dus,
    bool allow_ancestor_carry_users) {
  if (hero->shape().IsTuple()) {
    return ResolveTupleSlicedResults(hero, capture_update_slice, hero_predicate,
                                     redirect_multi_user_dus,
                                     allow_ancestor_carry_users);
  }
  return ResolveNonTupleSlicedResult(hero, capture_update_slice, hero_predicate,
                                     redirect_multi_user_dus,
                                     allow_ancestor_carry_users);
}

void FilterAliasedParametersAndResults(
    HloInstruction* hero, std::vector<SlicedParameter>& sliced_params,
    std::vector<SlicedResult>& sliced_results) {
  auto find_sliced_param = [&](int64_t op_idx) -> const SlicedParameter* {
    for (const SlicedParameter& param : sliced_params) {
      if (param.operand_number == op_idx) {
        return &param;
      }
    }
    return nullptr;
  };

  // External bitcasts remain separate fusion operands that CopyInsertion can
  // separate. Only accesses through the same fusion parameter conflict here.
  auto fusion_operand = [&](int64_t op_idx) -> const HloInstruction* {
    if (const SlicedParameter* param = find_sliced_param(op_idx)) {
      return param->slice->operand(0);
    }
    return hero->operand(op_idx);
  };

  auto find_sliced_result = [&](int64_t leaf_idx) -> SlicedResult* {
    for (SlicedResult& res : sliced_results) {
      if (res.result_number == leaf_idx) {
        return &res;
      }
    }
    return nullptr;
  };

  const auto* callable = DynCast<HloCallableInstruction>(hero);
  if (callable != nullptr && !callable->output_to_operand_aliasing().empty()) {
    for (const auto& [output_index, operand_pair] :
         callable->output_to_operand_aliasing()) {
      int64_t op_idx = operand_pair.first;
      int64_t leaf_idx = output_index.empty() ? 0 : output_index[0];
      const SlicedParameter* aliased_param = find_sliced_param(op_idx);
      SlicedResult* res = find_sliced_result(leaf_idx);

      if (res != nullptr && res->update_slice != nullptr) {
        const HloInstruction* dus = res->update_slice;
        const HloInstruction* dus_target = dus->operand(0);

        bool can_capture_dus =
            !absl::c_any_of(sliced_results, [&](const SlicedResult& other) {
              return other.result_number != leaf_idx &&
                     other.update_slice != nullptr &&
                     other.update_slice->operand(0) == dus_target;
            });
        for (int64_t i = 0; i < hero->operand_count(); ++i) {
          if (i != op_idx && fusion_operand(i) == dus_target) {
            can_capture_dus = false;
            break;
          }
        }
        if (can_capture_dus && fusion_operand(op_idx) == dus_target) {
          if (aliased_param != nullptr) {
            const HloInstruction* slice = aliased_param->slice;
            auto slice_config = DynamicSliceFusion::ResolveSliceConfig(slice);
            auto update_config = DynamicSliceFusion::ResolveSliceConfig(dus);
            // Equal byte extents preserve the runtime's offset clamping.
            can_capture_dus =
                slice_config.has_value() && update_config.has_value() &&
                *slice_config == *update_config &&
                ShapeUtil::ByteSizeOfElements(slice->operand(0)->shape()) ==
                    ShapeUtil::ByteSizeOfElements(dus->shape()) &&
                ShapeUtil::ByteSizeOfElements(slice->shape()) ==
                    ShapeUtil::ByteSizeOfElements(dus->operand(1)->shape());
          } else {
            can_capture_dus = false;
          }
        }
        if (!can_capture_dus) {
          if (hero->shape().IsTuple()) {
            res->update_slice = nullptr;
            res->redirect_branch = nullptr;
            res->dus_edge_user = nullptr;
            res->noops.resize(1);
          } else {
            sliced_results.clear();
            res = nullptr;
          }
        }
      }

      if ((res == nullptr || res->update_slice == nullptr) &&
          aliased_param == nullptr) {
        const HloInstruction* target = hero->operand(op_idx);
        std::erase_if(sliced_params, [&](const SlicedParameter& param) {
          return param.operand_number != op_idx &&
                 param.slice->operand(0) == target;
        });
      }
    }
  }

  // Aliased sliced operands are redirected by `ThunkEmitter` to their paired
  // output leaf buffers (`DeviceToDeviceCopyThunk` prepended before the hero
  // whenever the aliased operand and output leaf differ in buffer allocation),
  // so they do not read the original operand allocation concurrently with the
  // hero's other DUS writes. All other reads (including on non-aliased heroes
  // where `output_to_operand_aliasing()` is empty, such as cuBLASLt matmul or
  // FFI calls) must not share the same underlying buffer with a captured DUS,
  // or overlapping dynamic slice offsets would cause concurrent read/write
  // aliasing corruption inside the `kCustom` fusion.
  absl::flat_hash_set<const HloInstruction*> remaining_reads;
  for (int64_t i = 0; i < hero->operand_count(); ++i) {
    bool redirected = callable != nullptr && find_sliced_param(i) != nullptr &&
                      absl::c_any_of(callable->output_to_operand_aliasing(),
                                     [&](const auto& alias) {
                                       return alias.second.first == i;
                                     });
    if (!redirected) {
      remaining_reads.insert(fusion_operand(i));
    }
  }
  bool dropped_non_tuple_dus = false;
  for (SlicedResult& result : sliced_results) {
    if (result.update_slice != nullptr &&
        remaining_reads.contains(result.update_slice->operand(0))) {
      if (hero->shape().IsTuple()) {
        result.update_slice = nullptr;
        result.redirect_branch = nullptr;
        result.dus_edge_user = nullptr;
        result.noops.resize(1);
      } else {
        dropped_non_tuple_dus = true;
      }
    }
  }
  if (dropped_non_tuple_dus) {
    sliced_results.clear();
  }
}

//===----------------------------------------------------------------------===//
// Resolve offset expressions
//===----------------------------------------------------------------------===//

// Follows `instr` operands to collect instructions that define dynamic (update)
// slice offset expression: scalar operations computing integer offsets.
void AddOffsetExpressionInstructions(
    HloInstruction* instr, std::vector<HloInstruction*>& clone_instructions,
    absl::flat_hash_set<HloInstruction*>& clone_instruction_set,
    absl::flat_hash_set<HloInstruction*>& offset_instruction_set) {
  if (HloPredicateIsOp<HloOpcode::kConstant, HloOpcode::kParameter>(instr) ||
      IsSlicingBoundary(instr) || !DynamicSliceFusion::Offset::IsExpr(instr)) {
    return;
  }

  if (!clone_instruction_set.insert(instr).second) {
    return;
  }

  offset_instruction_set.insert(instr);
  for (HloInstruction* operand : instr->operands()) {
    AddOffsetExpressionInstructions(operand, clone_instructions,
                                    clone_instruction_set,
                                    offset_instruction_set);
  }

  clone_instructions.push_back(instr);
}

void AddDynamicSliceOffsetExpressionInstructions(
    HloInstruction* instr, int64_t first_offset_operand,
    std::vector<HloInstruction*>& clone_instructions,
    absl::flat_hash_set<HloInstruction*>& clone_instruction_set,
    absl::flat_hash_set<HloInstruction*>& offset_instruction_set) {
  for (int64_t i = first_offset_operand; i < instr->operand_count(); ++i) {
    AddOffsetExpressionInstructions(instr->mutable_operand(i),
                                    clone_instructions, clone_instruction_set,
                                    offset_instruction_set);
  }
}

//===----------------------------------------------------------------------===//
// Build fusion plan
//===----------------------------------------------------------------------===//

// Complete plan for creating a dynamic-slice fusion from a hero instruction.
// Contains all instructions to include in the fusion body and the external
// operands to pass to the fusion.
struct DynamicSliceFusionPlan {
  // External operands needed by cloned instructions. These are operands not
  // cloned into the fusion body, such as original buffers and scalar offset
  // expression leaves.
  std::vector<HloInstruction*> external_operands;

  // All instructions to clone into the fusion body, in dependency order. This
  // includes offset expression interiors, slices, noops, the hero, result
  // noops, and DUS instructions. CreateFusionBody builds the final root from
  // these cloned instructions.
  std::vector<HloInstruction*> clone_instructions;

  // Per-(instruction, operand_index) overrides used when creating the fusion
  // body and scanning external operands so transparent bypassed barriers are
  // bridged without mutating instructions in the parent computation.
  absl::flat_hash_map<std::pair<const HloInstruction*, int64_t>,
                      HloInstruction*>
      operand_overrides;
};

HloInstruction* ResolveBypassedOperand(
    const absl::flat_hash_map<const HloInstruction*, HloInstruction*>& bypassed,
    HloInstruction* operand) {
  HloInstruction* cur = operand;
  int64_t hops = 0;
  while (hops++ < 128) {
    auto it = bypassed.find(cur);
    if (it == bypassed.end()) {
      break;
    }
    cur = it->second;
  }
  return cur;
}

std::optional<DynamicSliceFusionPlan> BuildFusionPlan(
    HloInstruction* hero, absl::Span<const SlicedParameter> sliced_params,
    absl::Span<const SlicedResult> sliced_results) {
  bool has_any_slice = !sliced_params.empty() ||
                       absl::c_any_of(sliced_results, [](const auto& r) {
                         return r.update_slice != nullptr;
                       });
  if (!has_any_slice) {
    return std::nullopt;
  }

  // Record operand overrides for bypassed optimization-barrier / tuple-GTE
  // bridges so `external_operands` discovery and `CreateFusionBody` see a
  // connected graph without mutating `hero` or its `noops` in the outer
  // computation.
  absl::flat_hash_map<std::pair<const HloInstruction*, int64_t>,
                      HloInstruction*>
      operand_overrides;
  for (const SlicedParameter& param : sliced_params) {
    HloInstruction* chain_output =
        param.noops.empty() ? param.slice : param.noops.back();
    if (chain_output != hero->operand(param.operand_number)) {
      operand_overrides[{hero, param.operand_number}] = chain_output;
    }
    if (!param.bypassed.empty()) {
      for (HloInstruction* noop : param.noops) {
        HloInstruction* resolved =
            ResolveBypassedOperand(param.bypassed, noop->mutable_operand(0));
        if (resolved != noop->operand(0)) {
          operand_overrides[{noop, 0}] = resolved;
        }
      }
    }
  }
  auto effective_operand = [&](HloInstruction* instr,
                               int64_t op_idx) -> HloInstruction* {
    auto it = operand_overrides.find({instr, op_idx});
    if (it != operand_overrides.end()) {
      return it->second;
    }
    return instr->mutable_operand(op_idx);
  };

  // Instructions to clone into the fusion body, in dependency order.
  std::vector<HloInstruction*> clone_instructions;
  // Membership set for clone_instructions, used to avoid duplicate clones.
  absl::flat_hash_set<HloInstruction*> clone_instruction_set;
  // Subset of cloned instructions that are part of index offset expressions.
  absl::flat_hash_set<HloInstruction*> offset_instruction_set;

  // Instructions whose operands are scanned, in order, to discover external
  // operands that become fusion parameters.
  std::vector<HloInstruction*> external_operand_scan_roots;

  auto add_clone_instruction = [&](HloInstruction* instr) {
    if (clone_instruction_set.insert(instr).second) {
      clone_instructions.push_back(instr);
    }
  };

  // Add sliced parameter paths (topological: slice → noops → hero).
  for (const SlicedParameter& param : sliced_params) {
    if (param.slice->opcode() == HloOpcode::kDynamicSlice) {
      AddDynamicSliceOffsetExpressionInstructions(
          param.slice, 1, clone_instructions, clone_instruction_set,
          offset_instruction_set);
    }
    add_clone_instruction(param.slice);
    external_operand_scan_roots.push_back(param.slice);
    for (HloInstruction* noop : param.noops) {
      add_clone_instruction(noop);
      external_operand_scan_roots.push_back(noop);
    }
  }

  add_clone_instruction(hero);
  external_operand_scan_roots.push_back(hero);

  // Add sliced result paths (topological: hero → noops → DUS).
  // For passthrough results (no DUS), add the GTE chain so the hero output
  // is accessible inside the fusion.
  for (const auto& result : sliced_results) {
    for (HloInstruction* noop : result.noops) {
      add_clone_instruction(noop);
      external_operand_scan_roots.push_back(noop);
    }
    if (result.update_slice != nullptr) {
      AddDynamicSliceOffsetExpressionInstructions(
          result.update_slice, 2, clone_instructions, clone_instruction_set,
          offset_instruction_set);
      add_clone_instruction(result.update_slice);
      external_operand_scan_roots.push_back(result.update_slice);
    }
  }

  // Sink constants that are part of offset expressions into the fusion body
  // instead of capturing them as parameters. Other constants must remain fusion
  // parameters because the dynamic-slice fusion emitter expects hero operands
  // and DUS targets to be backed by fusion parameters.
  auto is_offset_use = [&](HloInstruction* instr, int64_t operand_index) {
    if (offset_instruction_set.contains(instr)) {
      return true;
    }
    return (instr->opcode() == HloOpcode::kDynamicSlice &&
            operand_index >= 1) ||
           (instr->opcode() == HloOpcode::kDynamicUpdateSlice &&
            operand_index >= 2);
  };

  std::vector<HloInstruction*> offset_constants;
  absl::flat_hash_set<HloInstruction*> offset_constant_set;
  absl::flat_hash_set<HloInstruction*> non_offset_constant_set;

  for (HloInstruction* instr : clone_instructions) {
    for (int64_t i = 0; i < instr->operand_count(); ++i) {
      HloInstruction* operand = effective_operand(instr, i);
      if (!HloPredicateIsOp<HloOpcode::kConstant>(operand)) {
        continue;
      }
      if (is_offset_use(instr, i)) {
        if (offset_constant_set.insert(operand).second) {
          offset_constants.push_back(operand);
        }
      } else {
        non_offset_constant_set.insert(operand);
      }
    }
  }

  std::vector<HloInstruction*> constants;
  for (HloInstruction* constant : offset_constants) {
    if (!non_offset_constant_set.contains(constant) &&
        clone_instruction_set.insert(constant).second) {
      constants.push_back(constant);
    }
  }

  clone_instructions.insert(clone_instructions.begin(), constants.begin(),
                            constants.end());

  // Collect external operands by scanning cloned slice/hero/update path
  // instructions in order. Recurse only through cloned offset expressions, so
  // their scalar leaves become fusion parameters without disturbing the
  // buffer-first parameter order.
  std::vector<HloInstruction*> external_operands;
  absl::flat_hash_set<HloInstruction*> external_operand_set;
  absl::flat_hash_set<HloInstruction*> visited_offset_instruction_set;

  auto collect_external_operand = [&](auto& self, HloInstruction* operand) {
    // Any non-cloned operand is external to the fusion body and must become a
    // fusion parameter.
    if (!clone_instruction_set.contains(operand)) {
      if (external_operand_set.insert(operand).second) {
        external_operands.push_back(operand);
      }
      return;
    }
    // Only cloned offset expressions are transparent for this traversal; other
    // cloned instructions are already represented inside the fusion body.
    if (!offset_instruction_set.contains(operand)) {
      return;
    }
    if (!visited_offset_instruction_set.insert(operand).second) {
      return;
    }
    // Recurse through offset expressions to find scalar leaves.
    for (HloInstruction* offset_operand : operand->operands()) {
      self(self, offset_operand);
    }
  };

  for (HloInstruction* instr : external_operand_scan_roots) {
    for (int64_t i = 0; i < instr->operand_count(); ++i) {
      collect_external_operand(collect_external_operand,
                               effective_operand(instr, i));
    }
  }

  return DynamicSliceFusionPlan{std::move(external_operands),
                                std::move(clone_instructions),
                                std::move(operand_overrides)};
}

//===----------------------------------------------------------------------===//
// Create fusion
//===----------------------------------------------------------------------===//

std::unique_ptr<HloComputation> CreateFusionBody(
    const DynamicSliceFusionPlan& plan,
    absl::Span<const SlicedResult> sliced_results, HloInstruction* hero) {
  HloComputation::Builder builder("dynamic-slice-fusion");

  absl::flat_hash_map<const HloInstruction*, HloInstruction*> instr_mapping;
  instr_mapping.reserve(plan.external_operands.size() +
                        plan.clone_instructions.size());

  // Create fusion parameters for external operands.
  for (const HloInstruction* operand : plan.external_operands) {
    int64_t index = instr_mapping.size();
    instr_mapping[operand] =
        builder.AddInstruction(HloInstruction::CreateParameter(
            index, operand->shape(), absl::StrCat("p", index)));
  }

  auto mapped_operands = [&](HloInstruction* instr) {
    absl::InlinedVector<HloInstruction*, 4> operands;
    operands.reserve(instr->operand_count());
    for (int64_t i = 0; i < instr->operand_count(); ++i) {
      HloInstruction* operand = instr->mutable_operand(i);
      auto it = plan.operand_overrides.find({instr, i});
      if (it != plan.operand_overrides.end()) {
        operand = it->second;
      }
      operands.push_back(instr_mapping.at(operand));
    }
    return operands;
  };

  // Clone instructions in topological order.
  for (HloInstruction* instr : plan.clone_instructions) {
    instr_mapping[instr] = builder.AddInstruction(
        instr->CloneWithNewOperands(instr->shape(), mapped_operands(instr)));
  }

  // Build root tuple when there are multiple results (DUS and/or passthrough).
  if (sliced_results.size() > 1) {
    HloInstruction* cloned_hero = instr_mapping.at(hero);
    std::vector<HloInstruction*> tuple_operands;
    tuple_operands.reserve(sliced_results.size());
    for (const auto& result : sliced_results) {
      if (result.update_slice != nullptr) {
        tuple_operands.push_back(instr_mapping.at(result.update_slice));
      } else if (!result.noops.empty()) {
        tuple_operands.push_back(instr_mapping.at(result.noops.back()));
      } else {
        // Dead output: create a GTE from the cloned hero to extract this tuple
        // element so the fusion output has a buffer slot for it.
        tuple_operands.push_back(
            builder.AddInstruction(HloInstruction::CreateGetTupleElement(
                cloned_hero, result.result_number)));
      }
    }
    builder.AddInstruction(HloInstruction::CreateTuple(tuple_operands));
  }

  return builder.Build();
}

// Constraints belong to the buffers visible to allocation, not just the cloned
// call. Slices share their source allocation; DUS results share their
// destination. A conflicting merge requires keeping the original, separately
// allocated slices.
absl::StatusOr<std::optional<FrontendAttributes>> FusionMemorySpaces(
    const HloInstruction* hero, const HloComputation* body) {
  FrontendAttributes attributes;
  auto operand_attr = hero->get_frontend_attribute(kOperandsMemorySpacesAttr);
  auto result_attr = hero->get_frontend_attribute(kResultsMemorySpacesAttr);
  if (!operand_attr.has_value() && !result_attr.has_value()) {
    return attributes;
  }

  const HloInstruction* cloned_hero = DynamicSliceFusion::FindHero(body);
  TF_RET_CHECK(cloned_hero != nullptr);
  // Only buffer indices are needed here. Offset expressions can depend on
  // module flags unavailable until the candidate body is attached.
  constexpr auto kOffsetResolution =
      DynamicSliceFusion::OffsetResolution::kOptional;
  ABSL_ASSIGN_OR_RETURN(auto outputs, DynamicSliceFusion::ResolveResults(
                                          cloned_hero, kOffsetResolution));
  std::map<int64_t, int64_t> operands;
  std::map<int64_t, int64_t> results;
  auto merge = [](std::map<int64_t, int64_t>& spaces, int64_t index,
                  MemorySpaceColor color) {
    if (color == MemorySpaceColor::kDefault) {
      return true;
    }
    auto [it, inserted] =
        spaces.try_emplace(index, static_cast<int64_t>(color));
    return inserted || it->second == static_cast<int64_t>(color);
  };
  auto merge_result = [&](int64_t index, MemorySpaceColor color) {
    const auto& output = outputs[index];
    return merge(results, output.result_number, color) &&
           (!output.parameter_number.has_value() ||
            merge(operands, *output.parameter_number, color));
  };

  if (operand_attr.has_value()) {
    ABSL_ASSIGN_OR_RETURN(auto spaces,
                          ParseIndexMemorySpacePairs(*operand_attr));
    for (auto [index, color] : spaces) {
      if (index < 0 || index >= cloned_hero->operand_count()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid operand memory-space index: ", index));
      }
      ABSL_ASSIGN_OR_RETURN(
          auto parameter, DynamicSliceFusion::ResolveParameter(
                              cloned_hero->operand(index), kOffsetResolution));
      if (!merge(operands, parameter.parameter_number, color)) {
        return std::nullopt;
      }
      // Copy-thunk lowering redirects aliased operands to the result buffer.
      // The operand's memory requirement must hold at that destination too.
      if (const auto* callable = DynCast<HloCallableInstruction>(cloned_hero)) {
        for (const auto& [output_index, operand_index] :
             callable->output_to_operand_aliasing()) {
          if (operand_index.first == index &&
              !merge_result(output_index.empty() ? 0 : output_index[0],
                            color)) {
            return std::nullopt;
          }
        }
      }
    }
  }
  if (result_attr.has_value()) {
    ABSL_ASSIGN_OR_RETURN(auto spaces,
                          ParseIndexMemorySpacePairs(*result_attr));
    for (auto [index, color] : spaces) {
      if (index < 0 || index >= outputs.size()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Invalid result memory-space index: ", index));
      }
      if (!merge_result(index, color)) {
        return std::nullopt;
      }
    }
  }

  auto matches_layout = [](const Shape& shape, int64_t color) {
    if (!shape.has_layout() || shape.layout().memory_space() == 0) {
      return true;
    }
    auto layout_color = AsMemorySpaceColor(shape.layout().memory_space());
    return layout_color.ok() && static_cast<int64_t>(*layout_color) == color;
  };
  for (auto [index, color] : operands) {
    if (!matches_layout(body->parameter_instruction(index)->shape(), color)) {
      return std::nullopt;
    }
  }
  const Shape& root_shape = body->root_instruction()->shape();
  for (auto [index, color] : results) {
    const Shape& shape =
        root_shape.IsTuple() ? root_shape.tuple_shapes(index) : root_shape;
    if (!matches_layout(shape, color)) {
      return std::nullopt;
    }
  }

  for (const auto& [name, spaces] :
       {std::pair{kOperandsMemorySpacesAttr, &operands},
        std::pair{kResultsMemorySpacesAttr, &results}}) {
    if (!spaces->empty()) {
      (*attributes.mutable_map())[std::string(name)] = absl::StrCat(
          "{", absl::StrJoin(*spaces, ",", absl::PairFormatter(":")), "}");
    }
  }
  return attributes;
}

absl::Status SetDynamicSliceFusionBackendConfig(HloInstruction* fusion) {
  GpuBackendConfig gpu_config;
  FusionBackendConfig& backend_config =
      *gpu_config.mutable_fusion_backend_config();
  backend_config.set_kind("__custom_fusion");
  xtile::CustomFusionConfig config;
  config.set_name(kDynamicSliceFusionConfigName);
  *backend_config.mutable_custom_fusion_config() = config;
  return fusion->set_backend_config(std::move(gpu_config));
}

//===----------------------------------------------------------------------===//
// Rewrite sync hero
//===----------------------------------------------------------------------===//

absl::StatusOr<bool> RewriteHero(
    HloModule* module, HloInstruction* hero,
    absl::Span<const SlicedParameter> sliced_params,
    absl::Span<const SlicedResult> sliced_results) {
  for (const SlicedResult& result : sliced_results) {
    const HloInstruction* replaced = result.update_slice;
    if (replaced == nullptr && !result.noops.empty()) {
      replaced = result.noops.back();
    }
    if (replaced != nullptr && replaced->HasControlDependencies()) {
      return false;
    }
  }

  auto plan = BuildFusionPlan(hero, sliced_params, sliced_results);
  if (!plan.has_value()) {
    return false;
  }

  // Defensive cycle guard: rewriting `hero + DUS` into a single fusion requires
  // that `hero` is not an ancestor of any external operand of that fusion.
  if (absl::c_any_of(
          sliced_results,
          [](const SlicedResult& r) { return r.redirect_branch != nullptr; }) &&
      IsAncestorOfAny(hero, std::vector<const HloInstruction*>(
                                plan->external_operands.begin(),
                                plan->external_operands.end()))) {
    return false;
  }

  std::unique_ptr<HloComputation> body =
      CreateFusionBody(*plan, sliced_results, hero);
  ABSL_ASSIGN_OR_RETURN(auto memory_spaces,
                        FusionMemorySpaces(hero, body.get()));
  if (!memory_spaces.has_value()) {
    return false;
  }
  HloComputation* fusion_body =
      module->AddComputationAndUnifyNamesAndIds(std::move(body), false);

  HloComputation* parent = hero->parent();
  HloInstruction* fusion = parent->AddInstruction(
      HloInstruction::CreateFusion(fusion_body->root_instruction()->shape(),
                                   HloInstruction::FusionKind::kCustom,
                                   plan->external_operands, fusion_body));
  module->SetAndUniquifyInstrName(fusion, "dynamic_slice_fusion");
  ABSL_RETURN_IF_ERROR(SetDynamicSliceFusionBackendConfig(fusion));
  ABSL_RETURN_IF_ERROR(fusion->CopyAllControlDepsFrom(hero));
  ABSL_RETURN_IF_ERROR(hero->DropAllControlDeps());

  auto redirect_other_users = [&](const SlicedResult& res,
                                  HloInstruction* new_carry) -> absl::Status {
    if (res.redirect_branch == nullptr) {
      return absl::OkStatus();
    }
    HloInstruction* dus = res.update_slice;
    HloInstruction* branch = res.redirect_branch;
    const Shape& slice_shape = dus->operand(1)->shape();
    std::vector<HloInstruction*> start_indices;
    start_indices.reserve(dus->operand_count() - 2);
    for (int64_t k = 2; k < dus->operand_count(); ++k) {
      start_indices.push_back(dus->mutable_operand(k));
    }
    HloInstruction* ds =
        parent->AddInstruction(HloInstruction::CreateDynamicSlice(
            slice_shape, new_carry, start_indices, slice_shape.dimensions()));
    module->SetAndUniquifyInstrName(ds, "ds_from_dus");
    ds->set_metadata(dus->metadata());
    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig dus_cfg,
                          dus->backend_config<GpuBackendConfig>());
    if (dus_cfg.has_dynamic_slice_config()) {
      GpuBackendConfig ds_cfg;
      *ds_cfg.mutable_dynamic_slice_config() = dus_cfg.dynamic_slice_config();
      ABSL_RETURN_IF_ERROR(ds->set_backend_config(std::move(ds_cfg)));
    }
    if (dus->operand(1)->has_sharding()) {
      ds->set_sharding(dus->operand(1)->sharding());
    } else if (branch->has_sharding() &&
               ShapeUtil::Equal(ds->shape(), branch->shape())) {
      ds->set_sharding(branch->sharding());
    }
    HloInstruction* replacement = ds;
    if (!ShapeUtil::Equal(ds->shape(), branch->shape())) {
      replacement = parent->AddInstruction(
          HloInstruction::CreateBitcast(branch->shape(), ds));
      replacement->set_metadata(branch->metadata());
      if (branch->has_sharding()) {
        replacement->set_sharding(branch->sharding());
      }
    }
    if (branch->original_value() != nullptr) {
      replacement->set_original_value(branch->original_value());
    }
    std::vector<HloInstruction*> users(branch->users().begin(),
                                       branch->users().end());
    for (HloInstruction* user : users) {
      for (int64_t op_idx = 0; op_idx < user->operand_count(); ++op_idx) {
        if (user->operand(op_idx) != branch) {
          continue;
        }
        if (user == res.dus_edge_user && op_idx == res.dus_edge_operand_index) {
          continue;
        }
        ABSL_RETURN_IF_ERROR(user->ReplaceOperandWith(op_idx, replacement));
      }
    }
    return absl::OkStatus();
  };

  const bool hero_has_side_effect = hero->HasSideEffect();
  const bool hero_is_tuple = hero->shape().IsTuple();

  if (sliced_results.size() > 1) {
    bool any_result_replaced = false;
    for (int64_t i = 0; i < sliced_results.size(); ++i) {
      auto* gte = parent->AddInstruction(
          HloInstruction::CreateGetTupleElement(fusion, i));
      if (sliced_results[i].update_slice != nullptr) {
        ABSL_RETURN_IF_ERROR(redirect_other_users(sliced_results[i], gte));
        ABSL_RETURN_IF_ERROR(
            parent->ReplaceInstruction(sliced_results[i].update_slice, gte));
        any_result_replaced = true;
      } else if (!sliced_results[i].noops.empty()) {
        HloInstruction* original_leaf = sliced_results[i].noops.back();
        ABSL_RETURN_IF_ERROR(parent->ReplaceInstruction(original_leaf, gte));
        any_result_replaced = true;
      }
    }
    if (!any_result_replaced) {
      ABSL_RETURN_IF_ERROR(parent->ReplaceInstruction(hero, fusion));
    } else if (hero_has_side_effect) {
      ABSL_RETURN_IF_ERROR(parent->RemoveInstructionAndUnusedOperands(hero));
    }
  } else if (sliced_results.size() == 1) {
    if (sliced_results[0].update_slice != nullptr) {
      ABSL_RETURN_IF_ERROR(redirect_other_users(sliced_results[0], fusion));
      ABSL_RETURN_IF_ERROR(
          parent->ReplaceInstruction(sliced_results[0].update_slice, fusion));
      if (hero_has_side_effect) {
        ABSL_RETURN_IF_ERROR(parent->RemoveInstructionAndUnusedOperands(hero));
      }
    } else if (hero_is_tuple && !sliced_results[0].noops.empty()) {
      ABSL_RETURN_IF_ERROR(
          parent->ReplaceInstruction(sliced_results[0].noops.back(), fusion));
      if (hero_has_side_effect) {
        ABSL_RETURN_IF_ERROR(parent->RemoveInstructionAndUnusedOperands(hero));
      }
    } else {
      ABSL_RETURN_IF_ERROR(parent->ReplaceInstruction(hero, fusion));
    }
  } else {
    ABSL_RETURN_IF_ERROR(parent->ReplaceInstruction(hero, fusion));
  }

  hlo_instruction_utils::UpdateFrontendAttributes(
      fusion, std::move(*memory_spaces),
      {kOperandsMemorySpacesAttr, kResultsMemorySpacesAttr});

  return true;
}

// Removes orphaned bitcast chains created when clearing a redundant `while`
// loop output slot so the underlying `hero` output loses the root-tuple edge
// immediately before `ResolveSlicedResults` inspects it.
absl::Status PruneDeadBitcastChain(HloComputation* comp,
                                   HloInstruction* instr) {
  HloInstruction* cur = instr;
  while (cur != nullptr && cur->opcode() == HloOpcode::kBitcast &&
         cur->user_count() == 0 && !cur->IsRoot() &&
         !cur->HasControlDependencies()) {
    HloInstruction* next = cur->mutable_operand(0);
    ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(cur));
    cur = next;
  }
  return absl::OkStatus();
}

const HloInstruction* StripBitcastsAndCopies(const HloInstruction* instr) {
  while (instr->opcode() == HloOpcode::kBitcast ||
         instr->opcode() == HloOpcode::kCopy) {
    instr = instr->operand(0);
  }
  return instr;
}

bool IsScalarZeroConstant(const HloInstruction* instr) {
  const HloInstruction* base = StripBitcastsAndCopies(instr);
  if (base->opcode() != HloOpcode::kConstant ||
      !ShapeUtil::IsEffectiveScalar(base->shape())) {
    return false;
  }
  auto val = LiteralUtil::LiteralAsScalarInt64(base->literal());
  return val.has_value() && *val == 0;
}

std::optional<int64_t> MaxRepresentableNonNegativeIv(PrimitiveType type) {
  switch (type) {
    case S8:
      return std::numeric_limits<int8_t>::max();
    case U8:
      return std::numeric_limits<uint8_t>::max();
    case S16:
      return std::numeric_limits<int16_t>::max();
    case U16:
      return std::numeric_limits<uint16_t>::max();
    case S32:
      return std::numeric_limits<int32_t>::max();
    case U32:
      return static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    case S64:
    case U64:
      return std::numeric_limits<int64_t>::max();
    default:
      return std::nullopt;
  }
}

// Rewrites unread last-iteration `while` loop carry outputs (`slot_c`) that
// duplicate the slice written by a single-step axis-0 `dynamic-update-slice`
// tape (`slot_t`) into a static `slice(while_out[slot_t], [last_iv:last_iv+1])`
// right after the loop. Because `slot_c` is never read in `cond` or `body` and
// the loop runs `n >= 1` iterations stepping `+step` (`step > 0`), the final
// slice value at `last_iv = init + (n - 1) * step` is bit-identical to
// `while_out[slot_c]`.
// Returns the unique IDs of redirected `kWhile` instructions so the caller can
// look them up safely after hero rewrites without caching raw pointers.
absl::StatusOr<absl::flat_hash_set<int64_t>>
RedirectRedundantWhileLastSliceOutputs(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  absl::flat_hash_set<int64_t> redirected_while_ids;
  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
      if (instr->opcode() != HloOpcode::kWhile || instr->IsRoot() ||
          instr->HasControlDependencies() || !instr->shape().IsTuple()) {
        continue;
      }
      if (absl::c_any_of(instr->users(), [](const HloInstruction* u) {
            return u->opcode() != HloOpcode::kGetTupleElement;
          })) {
        continue;
      }
      auto cfg = instr->backend_config<WhileLoopBackendConfig>();
      if (!cfg.ok() || !cfg->has_known_trip_count() ||
          !cfg->has_known_init_step() || !cfg->has_known_induction_variable() ||
          !cfg->dynamic_variables().empty()) {
        continue;
      }
      const int64_t trip_count = cfg->known_trip_count().n();
      const int64_t init_val = cfg->known_init_step().init();
      const int64_t step_val = cfg->known_init_step().step();
      const int64_t iv_idx = cfg->known_induction_variable().tuple_index();
      const int64_t tuple_size = instr->shape().tuple_shapes().size();
      if (trip_count <= 0 || step_val <= 0 || init_val < 0 || iv_idx < 0 ||
          iv_idx >= tuple_size) {
        continue;
      }
      // Guard overflow/wraparound in the induction variable's actual element
      // type (`s8`/`s16`/`s32`/`s64`/`u8`/`u16`/`u32`/`u64`), not just
      // `int64_t`, so DUS clamping matches the static post-loop `slice`.
      const Shape& iv_shape = instr->shape().tuple_shapes(iv_idx);
      if (!iv_shape.IsArray() || !ShapeUtil::IsEffectiveScalar(iv_shape)) {
        continue;
      }
      std::optional<int64_t> max_iv =
          MaxRepresentableNonNegativeIv(iv_shape.element_type());
      if (!max_iv.has_value() || init_val > *max_iv) {
        continue;
      }
      if (trip_count - 1 > (*max_iv - init_val) / step_val) {
        continue;
      }
      const int64_t last_iv = init_val + (trip_count - 1) * step_val;

      HloComputation* body = instr->while_body();
      HloComputation* cond = instr->while_condition();
      if (body->caller_instructions().size() != 1 ||
          cond->caller_instructions().size() != 1) {
        continue;
      }
      HloInstruction* body_root = body->root_instruction();
      if (body_root->opcode() != HloOpcode::kTuple ||
          body_root->operand_count() != tuple_size) {
        continue;
      }
      HloInstruction* body_param = body->parameter_instruction(0);
      HloInstruction* cond_param = cond->parameter_instruction(0);
      auto all_gte_users = [](const HloInstruction* p) {
        return absl::c_all_of(p->users(), [](const HloInstruction* u) {
          return u->opcode() == HloOpcode::kGetTupleElement;
        });
      };
      if (!all_gte_users(body_param) || !all_gte_users(cond_param)) {
        continue;
      }

      absl::flat_hash_set<int64_t> read_indices;
      for (const HloInstruction* u : body_param->users()) {
        read_indices.insert(u->tuple_index());
      }
      for (const HloInstruction* u : cond_param->users()) {
        read_indices.insert(u->tuple_index());
      }

      // Collect eligible axis-0 `dynamic-update-slice` tape roots.
      struct TapeSlot {
        int64_t slot_t;
        HloInstruction* dus;
        const HloInstruction* base_val;
      };
      std::vector<TapeSlot> tapes;
      for (int64_t t = 0; t < tuple_size; ++t) {
        if (t == iv_idx) {
          continue;
        }
        HloInstruction* r_t = body_root->mutable_operand(t);
        if (r_t->opcode() != HloOpcode::kDynamicUpdateSlice ||
            r_t->HasControlDependencies() || r_t->user_count() != 1 ||
            absl::c_count(body_root->operands(), r_t) != 1 ||
            !HasDynamicSliceConfig(r_t) || !IsAlignedSlice(r_t)) {
          continue;
        }
        const HloInstruction* param_t = r_t->operand(0);
        if (param_t->opcode() != HloOpcode::kGetTupleElement ||
            param_t->operand(0) != body_param || param_t->tuple_index() != t) {
          continue;
        }
        const Shape& tape_shape = param_t->shape();
        const Shape& upd_shape = r_t->operand(1)->shape();
        const int64_t rank = tape_shape.dimensions().size();
        if (rank < 1 || tape_shape.is_dynamic() || upd_shape.is_dynamic() ||
            last_iv >= tape_shape.dimensions(0) ||
            upd_shape.dimensions(0) != 1) {
          continue;
        }
        bool full_minor_dims = true;
        for (int64_t d = 1; d < rank; ++d) {
          if (upd_shape.dimensions(d) != tape_shape.dimensions(d)) {
            full_minor_dims = false;
            break;
          }
        }
        if (!full_minor_dims) {
          continue;
        }
        const HloInstruction* idx0 = StripBitcastsAndCopies(r_t->operand(2));
        if (idx0->opcode() != HloOpcode::kGetTupleElement ||
            idx0->operand(0) != body_param || idx0->tuple_index() != iv_idx) {
          continue;
        }
        bool rest_zero = true;
        for (int64_t d = 1; d < rank; ++d) {
          if (!IsScalarZeroConstant(r_t->operand(2 + d))) {
            rest_zero = false;
            break;
          }
        }
        if (!rest_zero) {
          continue;
        }
        tapes.push_back({t, r_t, StripBitcasts(r_t->operand(1))});
      }
      if (tapes.empty()) {
        continue;
      }

      bool redirected_this_while = false;
      for (int64_t c = 0; c < tuple_size; ++c) {
        if (c == iv_idx || read_indices.contains(c)) {
          continue;
        }
        HloInstruction* r_c = body_root->mutable_operand(c);
        if (r_c->HasControlDependencies() ||
            absl::c_count(body_root->operands(), r_c) != 1) {
          continue;
        }
        const HloInstruction* rc_base = StripBitcasts(r_c);
        const TapeSlot* matched_tape = nullptr;
        for (const TapeSlot& tape : tapes) {
          if (tape.slot_t != c && tape.base_val == rc_base) {
            matched_tape = &tape;
            break;
          }
        }
        if (matched_tape == nullptr) {
          continue;
        }
        const Shape& tape_shape =
            instr->shape().tuple_shapes(matched_tape->slot_t);
        const Shape& carry_shape = instr->shape().tuple_shapes(c);
        if (carry_shape.is_dynamic() ||
            carry_shape.element_type() != tape_shape.element_type() ||
            !tape_shape.has_layout() || !carry_shape.has_layout()) {
          continue;
        }
        const Shape& upd_shape = matched_tape->dus->operand(1)->shape();
        if (!upd_shape.has_layout()) {
          continue;
        }
        if (tape_shape.layout().memory_space() !=
            carry_shape.layout().memory_space()) {
          continue;
        }
        Shape slice_shape = tape_shape;
        slice_shape.set_dimensions(0, 1);
        // Require `upd_shape == slice_shape` (dimensions AND physical layout)
        // so the axis-0 DUS writes `upd` without any logical-vs-physical
        // transpose, preserving `bitcast` raw-byte equivalence.
        if (!ShapeUtil::Equal(upd_shape, slice_shape)) {
          continue;
        }
        if (ShapeUtil::ElementsIn(slice_shape) !=
            ShapeUtil::ElementsIn(carry_shape)) {
          continue;
        }
        if (!ShapeUtil::Equal(slice_shape, carry_shape) &&
            !ShapeUtil::ReshapeIsBitcast(slice_shape, carry_shape)) {
          continue;
        }

        // Collect all outer GTEs reading slot `c`. Only reuse an existing
        // `slot_t` GTE that has no control dependencies so replacing `out_c`
        // cannot introduce an HLO dependency cycle via `out_t`'s control edges.
        // Still inspect all existing `slot_t` GTE users for dim-0 tiled
        // sharding before allowing the rewrite.
        std::vector<HloInstruction*> outer_c_gtes;
        HloInstruction* outer_t_gte = nullptr;
        const HloInstruction* existing_t_sharding_source = nullptr;
        bool outer_t_has_tiled_dim0 = false;
        for (HloInstruction* u : instr->users()) {
          if (u->tuple_index() == c) {
            outer_c_gtes.push_back(u);
          } else if (u->tuple_index() == matched_tape->slot_t) {
            if (u->has_sharding()) {
              if (u->sharding().IsTiled() &&
                  u->sharding().tile_assignment().dim(0) > 1) {
                outer_t_has_tiled_dim0 = true;
              }
              if (existing_t_sharding_source == nullptr) {
                existing_t_sharding_source = u;
              }
            }
            if (outer_t_gte == nullptr && !u->HasControlDependencies()) {
              outer_t_gte = u;
            }
          }
        }
        bool has_ctrl = absl::c_any_of(outer_c_gtes, [](HloInstruction* g) {
          return g->HasControlDependencies() || g->IsRoot();
        });
        if (has_ctrl) {
          continue;
        }

        if (!outer_c_gtes.empty()) {
          // Do not drop sharding if the tape is tiled on axis 0, since a
          // static size-1 axis-0 slice cannot directly preserve a dim-0 tiled
          // sharding without changing the sharding dimension/replication.
          if (instr->has_sharding() && instr->sharding().IsTuple()) {
            const HloSharding tape_sharding = instr->sharding().GetSubSharding(
                instr->shape(), {matched_tape->slot_t});
            if (tape_sharding.IsTiled() &&
                tape_sharding.tile_assignment().dim(0) > 1) {
              continue;
            }
          }
          if (outer_t_has_tiled_dim0) {
            continue;
          }
          if (outer_t_gte == nullptr) {
            outer_t_gte =
                comp->AddInstruction(HloInstruction::CreateGetTupleElement(
                    tape_shape, instr, matched_tape->slot_t));
            if (instr->has_sharding() && instr->sharding().IsTuple()) {
              outer_t_gte->set_sharding(instr->sharding().GetSubSharding(
                  instr->shape(), {matched_tape->slot_t}));
            } else if (existing_t_sharding_source != nullptr) {
              outer_t_gte->set_sharding(existing_t_sharding_source->sharding());
            }
          }
          const int64_t rank = tape_shape.dimensions().size();
          std::vector<int64_t> starts(rank, 0);
          std::vector<int64_t> limits(tape_shape.dimensions().begin(),
                                      tape_shape.dimensions().end());
          std::vector<int64_t> strides(rank, 1);
          starts[0] = last_iv;
          limits[0] = last_iv + 1;
          HloInstruction* sliced =
              comp->AddInstruction(HloInstruction::CreateSlice(
                  slice_shape, outer_t_gte, starts, limits, strides));
          module->SetAndUniquifyInstrName(sliced, "while_last_slice");
          if (outer_t_gte->has_sharding()) {
            sliced->set_sharding(outer_t_gte->sharding());
          }
          HloInstruction* replacement = sliced;
          if (!ShapeUtil::Equal(slice_shape, carry_shape)) {
            replacement = comp->AddInstruction(
                HloInstruction::CreateBitcast(carry_shape, sliced));
          }
          for (HloInstruction* gte_c : outer_c_gtes) {
            if (gte_c->has_sharding() && !replacement->has_sharding()) {
              replacement->set_sharding(gte_c->sharding());
            }
            if (gte_c->original_value() != nullptr &&
                replacement->original_value() == nullptr) {
              replacement->set_original_value(gte_c->original_value());
            }
            ABSL_RETURN_IF_ERROR(comp->ReplaceInstruction(gte_c, replacement));
          }
        }

        HloInstruction* pass_c = body->AddInstruction(
            HloInstruction::CreateGetTupleElement(carry_shape, body_param, c));
        if (body_param->has_sharding() && body_param->sharding().IsTuple()) {
          pass_c->set_sharding(
              body_param->sharding().GetSubSharding(body_param->shape(), {c}));
        } else if (r_c->has_sharding()) {
          pass_c->set_sharding(r_c->sharding());
        }
        ABSL_RETURN_IF_ERROR(body_root->ReplaceOperandWith(c, pass_c));
        ABSL_RETURN_IF_ERROR(PruneDeadBitcastChain(body, r_c));
        redirected_this_while = true;
      }
      if (redirected_this_while) {
        redirected_while_ids.insert(instr->unique_id());
      }
    }
  }
  return redirected_while_ids;
}

}  // namespace

//===----------------------------------------------------------------------===//
// RunImpl
//===----------------------------------------------------------------------===//

absl::StatusOr<bool> DynamicSliceFusionRewriterV2::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;

  absl::flat_hash_set<int64_t> redirected_while_ids;
  if (options_.redirect_multi_user_dus &&
      options_.redirect_while_last_slice_outputs) {
    ABSL_ASSIGN_OR_RETURN(
        redirected_while_ids,
        RedirectRedundantWhileLastSliceOutputs(module, execution_threads));
    changed |= !redirected_while_ids.empty();
  }

  std::vector<HloComputation*> computations =
      module->MakeNonfusionComputations(execution_threads);
  for (HloComputation* computation : computations) {
    std::vector<HloInstruction*> heroes;
    for (HloInstruction* candidate : computation->MakeInstructionPostOrder()) {
      if (!options_.predicate(candidate)) {
        continue;
      }
      if (candidate->opcode() == HloOpcode::kAsyncStart) {
        return absl::InvalidArgumentError(absl::StrCat(
            "DynamicSliceFusionRewriterV2 predicate must not match "
            "async-start instructions, but matched: ",
            candidate->name()));
      }
      if (HasSupportedShapes(candidate)) {
        heroes.push_back(candidate);
      }
    }

    for (HloInstruction* hero : heroes) {
      auto sliced_params = ResolveSlicedParameters(
          hero, options_.opt_level,
          options_.look_through_single_array_opt_barrier,
          options_.capture_slice);
      auto sliced_results = ResolveSlicedResults(
          hero, options_.capture_update_slice, options_.predicate,
          options_.redirect_multi_user_dus,
          options_.allow_ancestor_carry_users);
      FilterAliasedParametersAndResults(hero, sliced_params, sliced_results);
      ABSL_ASSIGN_OR_RETURN(
          bool hero_changed,
          RewriteHero(module, hero, sliced_params, sliced_results));
      changed |= hero_changed;
    }
  }

  if (!redirected_while_ids.empty()) {
    for (HloComputation* comp :
         module->MakeNonfusionComputations(execution_threads)) {
      for (HloInstruction* while_op : comp->MakeInstructionPostOrder()) {
        if (while_op->opcode() != HloOpcode::kWhile ||
            !redirected_while_ids.contains(while_op->unique_id())) {
          continue;
        }
        // Only prune dead loop slots when unsharded (`TryRemoveDeadWhileParams`
        // does not preserve `HloSharding` across cloned while/init/root ops),
        // `dynamic_variables` is empty, and the induction variable sits at
        // tuple index 0 so `CopyBackendConfigFrom` keeps
        // `known_induction_variable` aligned.
        if (while_op->has_sharding() || while_op->operand(0)->has_sharding() ||
            while_op->while_body()->parameter_instruction(0)->has_sharding() ||
            while_op->while_body()->root_instruction()->has_sharding() ||
            while_op->while_condition()
                ->parameter_instruction(0)
                ->has_sharding()) {
          continue;
        }
        auto cfg = while_op->backend_config<WhileLoopBackendConfig>();
        if (!cfg.ok() || !cfg->has_known_induction_variable() ||
            cfg->known_induction_variable().tuple_index() != 0 ||
            !cfg->dynamic_variables().empty()) {
          continue;
        }
        ABSL_ASSIGN_OR_RETURN(bool removed_dead,
                              TryRemoveDeadWhileParams(while_op));
        changed |= removed_dead;
      }
    }
  }

  return changed;
}

}  // namespace xla::gpu
