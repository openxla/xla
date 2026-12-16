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

#include "xla/hlo/transforms/simplifiers/call_producer_sinker.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/hlo/transforms/simplifiers/call_simplification_utils.h"
#include "xla/hlo/transforms/simplifiers/hlo_cse.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using LayoutUpdateFn = CallProducerSinker::LayoutUpdateFn;
using ExpandableHeightMemo = absl::flat_hash_map<const HloInstruction*, int>;
using GteMap = absl::flat_hash_map<int64_t, std::vector<HloInstruction*>>;
using TupleLeavesMap =
    absl::flat_hash_map<int64_t, std::vector<HloInstruction*>>;
using InstMap = absl::flat_hash_map<HloInstruction*, HloInstruction*>;

constexpr int kMaxExpandableExprDepth = 14;
// Minimum byte size of an activation tensor to consider sinking (64 KiB) unless
// all of its leaves are already producer parameters.
constexpr int64_t kMinSunkProducerBytes = 64 * 1024;
constexpr absl::string_view kLayoutConstraintCustomCallTarget =
    "LayoutConstraint";

// Adapts `shape` to match `target_shape`'s layout when both are arrays with
// layouts, identical dimensions, and identical memory space. On element-type
// mismatch with differing minor-to-major order, builds a dense layout with
// `target_shape`'s order and invokes `update_layout` (if non-null) for tiling.
Shape WithUpdatedLayoutIfSameDims(const LayoutUpdateFn& update_layout,
                                  Shape shape, const Shape& target_shape) {
  if (!shape.IsArray() || !target_shape.IsArray() || !shape.has_layout() ||
      !target_shape.has_layout() ||
      !ShapeUtil::SameDimensions(shape, target_shape) ||
      shape.layout().memory_space() != target_shape.layout().memory_space()) {
    return shape;
  }
  if (shape.element_type() == target_shape.element_type()) {
    *shape.mutable_layout() = target_shape.layout();
  } else if (shape.layout().minor_to_major() !=
             target_shape.layout().minor_to_major()) {
    const int64_t memory_space = shape.layout().memory_space();
    *shape.mutable_layout() =
        LayoutUtil::MakeLayout(target_shape.layout().minor_to_major());
    shape.mutable_layout()->set_memory_space(memory_space);
    if (update_layout != nullptr) {
      update_layout(&shape);
    }
  }
  return shape;
}

HloInstruction* MatchShapeLayoutIfSameDims(const LayoutUpdateFn& update_layout,
                                           HloInstruction* value,
                                           const Shape& target_shape,
                                           HloComputation* computation) {
  if (!value->shape().has_layout()) {
    return value;
  }
  Shape new_shape =
      WithUpdatedLayoutIfSameDims(update_layout, value->shape(), target_shape);
  if (!LayoutUtil::Equal(value->shape().layout(), new_shape.layout())) {
    return computation->AddInstruction(
        HloInstruction::CreateUnary(new_shape, HloOpcode::kCopy, value));
  }
  return value;
}

bool IsEffectiveScalarConstant(const HloInstruction* inst) {
  return inst->opcode() == HloOpcode::kConstant &&
         ShapeUtil::IsEffectiveScalar(inst->shape());
}

bool IsSliceableProducerOp(const HloInstruction* inst) {
  return inst->opcode() != HloOpcode::kParameter &&
         inst->opcode() != HloOpcode::kConstant && inst->shape().IsArray() &&
         !inst->HasControlDependencies() && !inst->HasSideEffect();
}

// Pure `kCopy` of a sliceable producer op that `kSlice` can peel through so
// the underlying producer becomes the shared leaf.
bool IsSliceableCopyOfProducer(const HloInstruction* inst) {
  return inst->opcode() == HloOpcode::kCopy && inst->shape().IsArray() &&
         !inst->HasControlDependencies() && !inst->HasSideEffect() &&
         IsSliceableProducerOp(inst->operand(0));
}

// Computes the bottom-up expandable expression height of `inst` in
// `[0, kMaxExpandableExprDepth]`, or `-1` if `inst` is not expandable.
// Memoized per instruction for linear-time DAG traversal and depth-consistent
// leaf/internal classification across all paths.
int ExpandableExprHeight(const HloInstruction* inst,
                         ExpandableHeightMemo& memo) {
  if (auto it = memo.find(inst); it != memo.end()) {
    return it->second;
  }
  if (!inst->shape().IsArray() || inst->HasControlDependencies() ||
      inst->HasSideEffect()) {
    return memo[inst] = -1;
  }
  auto next_height = [&](const HloInstruction* op) {
    int h = ExpandableExprHeight(op, memo);
    return (h >= 0 && h < kMaxExpandableExprDepth) ? h + 1 : -1;
  };
  int result = -1;
  switch (inst->opcode()) {
    case HloOpcode::kConstant:
      result = IsEffectiveScalarConstant(inst) ? 0 : -1;
      break;
    case HloOpcode::kBroadcast:
      result = std::max(0, next_height(inst->operand(0)));
      break;
    case HloOpcode::kConvert:
      if (ShapeUtil::ByteSizeOf(inst->operand(0)->shape()) <
          ShapeUtil::ByteSizeOf(inst->shape())) {
        result = std::max(0, next_height(inst->operand(0)));
      }
      break;
    case HloOpcode::kCos:
    case HloOpcode::kSin:
    case HloOpcode::kTanh:
    case HloOpcode::kCopy:
      result = next_height(inst->operand(0));
      break;
    case HloOpcode::kCustomCall:
      if (!inst->IsCustomCall(kLayoutConstraintCustomCallTarget) ||
          inst->operand_count() != 1) {
        break;
      }
      [[fallthrough]];
    case HloOpcode::kBitcast:
    case HloOpcode::kReshape: {
      const HloInstruction* op0 = inst->operand(0);
      int h = next_height(op0);
      result = h >= 0 ? h : (op0->opcode() == HloOpcode::kParameter ? 0 : -1);
      break;
    }
    case HloOpcode::kSlice: {
      const HloInstruction* op0 = inst->operand(0);
      int h = next_height(op0);
      result =
          h >= 0
              ? h
              : ((IsSliceableProducerOp(op0) || IsSliceableCopyOfProducer(op0))
                     ? 0
                     : -1);
      break;
    }
    case HloOpcode::kMultiply:
    case HloOpcode::kAdd:
    case HloOpcode::kSubtract:
    case HloOpcode::kDivide:
      if (primitive_util::IsFloatingPointType(inst->shape().element_type())) {
        int max_h = 0;
        for (const HloInstruction* op : inst->operands()) {
          int h = next_height(op);
          if (h < 0) {
            max_h = -1;
            break;
          }
          max_h = std::max(max_h, h);
        }
        result = max_h;
      }
      break;
    default:
      break;
  }
  return memo[inst] = result;
}

bool ShouldExpandChild(const HloInstruction* parent,
                       const HloInstruction* child,
                       ExpandableHeightMemo& memo) {
  int child_h = ExpandableExprHeight(child, memo);
  return child_h >= 0 && child_h < ExpandableExprHeight(parent, memo);
}

std::vector<HloInstruction*> CollectExpandableLeaves(
    HloInstruction* root, ExpandableHeightMemo& memo) {
  std::vector<HloInstruction*> leaves;
  absl::flat_hash_set<const HloInstruction*> visited_internal;
  absl::flat_hash_set<HloInstruction*> seen_leaves;
  auto dfs = [&](auto&& self, HloInstruction* inst) -> void {
    if (!visited_internal.insert(inst).second ||
        IsEffectiveScalarConstant(inst)) {
      return;
    }
    for (HloInstruction* op : inst->operands()) {
      if (ShouldExpandChild(inst, op, memo)) {
        self(self, op);
      } else {
        HloInstruction* leaf = (inst->opcode() == HloOpcode::kSlice &&
                                IsSliceableCopyOfProducer(op))
                                   ? op->mutable_operand(0)
                                   : op;
        if (seen_leaves.insert(leaf).second) {
          leaves.push_back(leaf);
        }
      }
    }
  };
  dfs(dfs, root);
  return leaves;
}

// Reconstructs the expandable expression rooted at `inst` inside `callee_bwd`,
// binding leaves via `leaf_to_bwd_param` and adapting toward
// `target_root_shape`. Structural ops (`kBitcast`, `kSlice`, `kReshape`,
// `kCopy`, `LayoutConstraint`) preserve their original op/operand layouts and
// adapt only at their output boundary; cloned ops clear `frontend_attributes`.
HloInstruction* CloneExpandableExprToConsumer(
    const LayoutUpdateFn& update_layout, HloInstruction* inst,
    HloComputation* callee_bwd, const InstMap& leaf_to_bwd_param,
    const Shape& target_root_shape, ExpandableHeightMemo& memo,
    InstMap& cloned_cache) {
  if (auto it = cloned_cache.find(inst); it != cloned_cache.end()) {
    return MatchShapeLayoutIfSameDims(update_layout, it->second,
                                      target_root_shape, callee_bwd);
  }
  if (auto it = leaf_to_bwd_param.find(inst); it != leaf_to_bwd_param.end()) {
    return MatchShapeLayoutIfSameDims(update_layout, it->second,
                                      target_root_shape, callee_bwd);
  }
  if (IsEffectiveScalarConstant(inst)) {
    HloInstruction* cloned = callee_bwd->AddInstruction(inst->Clone());
    cloned->set_frontend_attributes(FrontendAttributes());
    cloned_cache[inst] = cloned;
    return MatchShapeLayoutIfSameDims(update_layout, cloned, target_root_shape,
                                      callee_bwd);
  }
  const bool preserve_op_layout =
      inst->opcode() == HloOpcode::kBitcast ||
      inst->opcode() == HloOpcode::kSlice ||
      inst->opcode() == HloOpcode::kReshape ||
      inst->opcode() == HloOpcode::kCopy ||
      inst->IsCustomCall(kLayoutConstraintCustomCallTarget);
  Shape cloned_shape =
      preserve_op_layout ? inst->shape()
                         : WithUpdatedLayoutIfSameDims(
                               update_layout, inst->shape(), target_root_shape);
  std::vector<HloInstruction*> new_operands;
  new_operands.reserve(inst->operand_count());
  for (HloInstruction* op : inst->operands()) {
    const Shape& child_target =
        (preserve_op_layout || inst->opcode() == HloOpcode::kBroadcast)
            ? op->shape()
            : cloned_shape;
    HloInstruction* new_op =
        (ShouldExpandChild(inst, op, memo) ||
         (inst->opcode() == HloOpcode::kSlice && IsSliceableCopyOfProducer(op)))
            ? CloneExpandableExprToConsumer(update_layout, op, callee_bwd,
                                            leaf_to_bwd_param, child_target,
                                            memo, cloned_cache)
            : MatchShapeLayoutIfSameDims(update_layout,
                                         leaf_to_bwd_param.at(op), child_target,
                                         callee_bwd);
    new_operands.push_back(new_op);
  }
  HloInstruction* cloned = callee_bwd->AddInstruction(
      inst->CloneWithNewOperands(cloned_shape, new_operands));
  cloned->set_frontend_attributes(FrontendAttributes());
  cloned_cache[inst] = cloned;
  return MatchShapeLayoutIfSameDims(update_layout, cloned, target_root_shape,
                                    callee_bwd);
}

struct SunkEdgeCandidate {
  HloInstruction* call_fwd;
  int64_t fwd_tuple_index;
  HloInstruction* bwd_edge;
  HloInstruction* call_bwd;
  std::vector<int64_t> target_bwd_params;
};

struct ResolvedSunkEdge {
  SunkEdgeCandidate candidate;
  HloComputation* producer_callee;
  HloInstruction* expr;
  std::vector<HloInstruction*> leaves;
  std::vector<HloInstruction*> entry_leaf_vals;
};

using SunkEdgesByBwd =
    absl::flat_hash_map<HloInstruction*, std::vector<ResolvedSunkEdge>>;

// Partitioning key for producer callees; `is_also_consumer` isolates call sites
// that also receive sunk expressions so consumer-phase splitting cannot
// interfere with producer-only callers sharing the same callee.
struct ProducerSinkKey {
  std::vector<int64_t> sunk_indices;
  bool is_also_consumer = false;

  bool operator==(const ProducerSinkKey& other) const {
    return sunk_indices == other.sunk_indices &&
           is_also_consumer == other.is_also_consumer;
  }
};

struct ConsumerSunkItemPlan {
  HloComputation* producer_callee;
  int64_t producer_call_group_id;
  int64_t fwd_tuple_index;
  Shape bwd_edge_shape;
  std::vector<int64_t> target_bwd_params;
  std::vector<int64_t> leaf_existing_bwd_params;

  bool operator==(const ConsumerSunkItemPlan& other) const {
    return producer_callee == other.producer_callee &&
           producer_call_group_id == other.producer_call_group_id &&
           fwd_tuple_index == other.fwd_tuple_index &&
           ShapeUtil::Equal(bwd_edge_shape, other.bwd_edge_shape) &&
           target_bwd_params == other.target_bwd_params &&
           leaf_existing_bwd_params == other.leaf_existing_bwd_params;
  }
};

using ConsumerSinkPlan = std::vector<ConsumerSunkItemPlan>;

TupleLeavesMap FindExpandableTupleLeaves(HloInstruction* root_fwd,
                                         ExpandableHeightMemo& memo) {
  TupleLeavesMap result;
  if (root_fwd->opcode() != HloOpcode::kTuple || root_fwd->has_sharding() ||
      root_fwd->user_count() > 0) {
    return result;
  }
  for (int64_t k = 0; k < root_fwd->operand_count(); ++k) {
    HloInstruction* inst = root_fwd->mutable_operand(k);
    if (inst->opcode() == HloOpcode::kCopy ||
        ExpandableExprHeight(inst, memo) < 0) {
      continue;
    }
    std::vector<HloInstruction*> leaves = CollectExpandableLeaves(inst, memo);
    if (ShapeUtil::ByteSizeOf(inst->shape()) >= kMinSunkProducerBytes ||
        absl::c_all_of(leaves, [](const HloInstruction* leaf) {
          return leaf->opcode() == HloOpcode::kParameter;
        })) {
      result.try_emplace(k, std::move(leaves));
    }
  }
  return result;
}

std::optional<SunkEdgeCandidate> TryMatchSunkEdgeForOutput(
    HloInstruction* call_fwd, int64_t tuple_idx, const GteMap& gtes_by_index,
    const absl::flat_hash_set<const HloComputation*>& simplifiable_callees) {
  auto gte_it = gtes_by_index.find(tuple_idx);
  if (gte_it == gtes_by_index.end() || gte_it->second.size() != 1) {
    return std::nullopt;
  }
  HloInstruction* gte = gte_it->second[0];
  if (gte->HasControlDependencies() || gte->user_count() != 1) {
    return std::nullopt;
  }
  HloInstruction* bwd_edge = gte;
  HloInstruction* call_bwd = gte->users()[0];
  if (call_bwd->opcode() == HloOpcode::kCopy &&
      !call_bwd->HasControlDependencies() && !call_bwd->has_sharding() &&
      call_bwd->user_count() == 1) {
    bwd_edge = call_bwd;
    call_bwd = call_bwd->users()[0];
  }
  if (call_bwd == call_fwd || call_bwd->opcode() != HloOpcode::kCall ||
      !simplifiable_callees.contains(call_bwd->to_apply())) {
    return std::nullopt;
  }
  HloComputation* callee_bwd = call_bwd->to_apply();
  std::vector<int64_t> target_bwd_params;
  for (int64_t param_idx = 0; param_idx < call_bwd->operand_count();
       ++param_idx) {
    if (call_bwd->operand(param_idx) != bwd_edge) {
      continue;
    }
    HloInstruction* old_param = callee_bwd->parameter_instruction(param_idx);
    if (old_param->IsDead() || old_param == callee_bwd->root_instruction() ||
        !ShapeUtil::Compatible(old_param->shape(), bwd_edge->shape()) ||
        old_param->HasControlDependencies() || old_param->has_sharding()) {
      // Every use of `bwd_edge` on `call_bwd` must be replaceable; otherwise
      // `bwd_edge` stays live at the boundary and cannot be pruned.
      return std::nullopt;
    }
    target_bwd_params.push_back(param_idx);
  }
  if (target_bwd_params.empty()) {
    return std::nullopt;
  }
  return SunkEdgeCandidate{call_fwd, tuple_idx, bwd_edge, call_bwd,
                           std::move(target_bwd_params)};
}

bool FeedsConsumerCall(
    const HloInstruction* gte,
    const absl::flat_hash_set<const HloInstruction*>& consumer_calls) {
  for (const HloInstruction* user : gte->users()) {
    if (consumer_calls.contains(user)) {
      return true;
    }
    if ((user->opcode() == HloOpcode::kCopy ||
         user->opcode() == HloOpcode::kConvert) &&
        absl::c_any_of(user->users(), [&](const HloInstruction* u) {
          return consumer_calls.contains(u);
        })) {
      return true;
    }
  }
  return false;
}

// Filters `candidate_edges` to connected components that strictly reduce
// boundary bytes. Edges sharing a sunk instruction or newly-added non-parameter
// leaf are grouped via Union-Find so multi-slice shared-leaf families amortize
// leaf cost while isolated expanding slices cannot ride on unrelated wins.
std::vector<SunkEdgeCandidate> FilterByteReducingCandidates(
    HloInstruction* root_fwd, const GteMap& gtes_by_index,
    const TupleLeavesMap& leaves_by_index,
    absl::Span<const SunkEdgeCandidate> candidate_edges) {
  absl::flat_hash_set<int64_t> sunk_indices;
  absl::flat_hash_set<const HloInstruction*> consumer_calls;
  for (const SunkEdgeCandidate& edge : candidate_edges) {
    sunk_indices.insert(edge.fwd_tuple_index);
    consumer_calls.insert(edge.call_bwd);
  }

  absl::flat_hash_set<const HloInstruction*> kept_root_ops;
  absl::flat_hash_set<const HloInstruction*> bwd_consumed_root_ops;
  for (int64_t j = 0; j < root_fwd->operand_count(); ++j) {
    auto it = gtes_by_index.find(j);
    if (!sunk_indices.contains(j) && it != gtes_by_index.end() &&
        !it->second.empty()) {
      const HloInstruction* root_op = root_fwd->operand(j);
      kept_root_ops.insert(root_op);
      if (absl::c_any_of(it->second, [&](const HloInstruction* gte) {
            return FeedsConsumerCall(gte, consumer_calls);
          })) {
        bwd_consumed_root_ops.insert(root_op);
      }
    }
  }

  const size_t n = candidate_edges.size();
  std::vector<size_t> parent(n);
  absl::c_iota(parent, 0);
  auto find_root = [&](size_t x) {
    while (parent[x] != x) {
      x = parent[x] = parent[parent[x]];
    }
    return x;
  };
  auto unite = [&](size_t a, size_t b) { parent[find_root(b)] = find_root(a); };

  absl::flat_hash_map<const HloInstruction*, size_t> owner_by_inst;
  absl::flat_hash_map<const HloInstruction*, size_t> owner_by_leaf;
  for (size_t i = 0; i < n; ++i) {
    const SunkEdgeCandidate& edge = candidate_edges[i];
    const HloInstruction* inst = root_fwd->operand(edge.fwd_tuple_index);
    if (auto [it, inserted] = owner_by_inst.emplace(inst, i); !inserted) {
      unite(it->second, i);
    }
    const int64_t inst_bytes = ShapeUtil::ByteSizeOf(inst->shape());
    for (const HloInstruction* leaf :
         leaves_by_index.at(edge.fwd_tuple_index)) {
      if (leaf->opcode() == HloOpcode::kParameter) {
        continue;
      }
      const bool live = ShapeUtil::ByteSizeOf(leaf->shape()) > inst_bytes
                            ? bwd_consumed_root_ops.contains(leaf)
                            : kept_root_ops.contains(leaf);
      if (!live) {
        if (auto [it, inserted] = owner_by_leaf.emplace(leaf, i); !inserted) {
          unite(it->second, i);
        }
      }
    }
  }

  std::vector<int64_t> net_saved_bytes_by_comp(n, 0);
  for (const auto& [inst, edge_idx] : owner_by_inst) {
    net_saved_bytes_by_comp[find_root(edge_idx)] +=
        ShapeUtil::ByteSizeOf(inst->shape());
  }
  for (const auto& [leaf, edge_idx] : owner_by_leaf) {
    net_saved_bytes_by_comp[find_root(edge_idx)] -=
        ShapeUtil::ByteSizeOf(leaf->shape());
  }

  std::vector<SunkEdgeCandidate> accepted;
  for (size_t i = 0; i < n; ++i) {
    if (net_saved_bytes_by_comp[find_root(i)] > 0) {
      accepted.push_back(candidate_edges[i]);
    }
  }
  return accepted;
}

// Exposes `leaf` in `entry` for every caller in `callers`. Parameter leaves
// forward the caller's existing operand directly; non-parameter leaves reuse an
// existing non-sunk tuple element or append a new element to `root_fwd`.
InstMap ExposeProducerLeafForCallers(
    HloInstruction* leaf, HloInstruction* root_fwd, int64_t orig_tuple_size,
    absl::Span<HloInstruction* const> callers, HloComputation* entry,
    const absl::flat_hash_set<int64_t>& sunk_set,
    absl::flat_hash_map<HloInstruction*, GteMap>& gtes_by_call) {
  InstMap entry_vals;
  entry_vals.reserve(callers.size());
  if (leaf->opcode() == HloOpcode::kParameter) {
    int64_t param_no = leaf->parameter_number();
    for (HloInstruction* call_fwd : callers) {
      entry_vals[call_fwd] = call_fwd->mutable_operand(param_no);
    }
    return entry_vals;
  }

  for (int64_t j = 0; j < orig_tuple_size; ++j) {
    if (!sunk_set.contains(j) && root_fwd->operand(j) == leaf) {
      for (HloInstruction* call_fwd : callers) {
        std::vector<HloInstruction*>& gtes = gtes_by_call[call_fwd][j];
        auto it = absl::c_find_if(gtes, [](const HloInstruction* g) {
          return !g->HasControlDependencies();
        });
        HloInstruction* gte = nullptr;
        if (it != gtes.end()) {
          gte = *it;
        } else {
          gte = entry->AddInstruction(
              HloInstruction::CreateGetTupleElement(call_fwd, j));
          gtes.push_back(gte);
        }
        entry_vals[call_fwd] = gte;
      }
      return entry_vals;
    }
  }

  int64_t new_j = root_fwd->operand_count();
  root_fwd->AppendOperand(leaf);
  ShapeUtil::AppendShapeToTuple(leaf->shape(), root_fwd->mutable_shape());
  root_fwd->set_original_value(nullptr);
  for (HloInstruction* call_fwd : callers) {
    CHECK(!call_fwd->IsRoot() &&
          absl::c_all_of(call_fwd->users(),
                         [](const HloInstruction* u) {
                           return u->opcode() == HloOpcode::kGetTupleElement;
                         }))
        << call_fwd->ToString();
    ShapeUtil::AppendShapeToTuple(leaf->shape(), call_fwd->mutable_shape());
    call_fwd->set_original_value(nullptr);
    HloInstruction* gte = entry->AddInstruction(
        HloInstruction::CreateGetTupleElement(call_fwd, new_j));
    gtes_by_call[call_fwd][new_j].push_back(gte);
    entry_vals[call_fwd] = gte;
  }
  return entry_vals;
}

ConsumerSinkPlan BuildConsumerSinkPlan(
    HloInstruction* call_bwd, const SunkEdgesByBwd& sunk_edges_by_bwd) {
  ConsumerSinkPlan plan;
  auto it = sunk_edges_by_bwd.find(call_bwd);
  if (it == sunk_edges_by_bwd.end()) {
    return plan;
  }
  absl::flat_hash_set<const HloInstruction*> sunk_edges;
  for (const ResolvedSunkEdge& edge : it->second) {
    sunk_edges.insert(edge.candidate.bwd_edge);
  }
  absl::flat_hash_map<const HloInstruction*, absl::InlinedVector<int64_t, 2>>
      non_sunk_operands;
  for (int64_t i = 0; i < call_bwd->operand_count(); ++i) {
    if (!sunk_edges.contains(call_bwd->operand(i))) {
      non_sunk_operands[call_bwd->operand(i)].push_back(i);
    }
  }

  HloComputation* callee_bwd = call_bwd->to_apply();
  absl::flat_hash_map<const HloInstruction*, int64_t> producer_group_ids;
  plan.reserve(it->second.size());
  for (const ResolvedSunkEdge& edge : it->second) {
    int64_t group_id =
        producer_group_ids
            .try_emplace(edge.candidate.call_fwd, producer_group_ids.size())
            .first->second;
    std::vector<int64_t> existing_params;
    existing_params.reserve(edge.leaves.size());
    for (size_t i = 0; i < edge.leaves.size(); ++i) {
      int64_t match = -1;
      if (auto op_it = non_sunk_operands.find(edge.entry_leaf_vals[i]);
          op_it != non_sunk_operands.end()) {
        for (int64_t param_idx : op_it->second) {
          if (ShapeUtil::Equal(
                  callee_bwd->parameter_instruction(param_idx)->shape(),
                  edge.leaves[i]->shape())) {
            match = param_idx;
            break;
          }
        }
      }
      existing_params.push_back(match);
    }
    plan.push_back(ConsumerSunkItemPlan{
        edge.producer_callee, group_id, edge.candidate.fwd_tuple_index,
        edge.candidate.bwd_edge->shape(), edge.candidate.target_bwd_params,
        std::move(existing_params)});
  }
  return plan;
}

bool IsReplaceableCopyUser(const HloInstruction* user,
                           const Shape& expected_shape) {
  return user->opcode() == HloOpcode::kCopy &&
         !user->HasControlDependencies() &&
         ShapeUtil::Equal(user->shape(), expected_shape);
}

struct DeferredInstructionReplacement {
  HloInstruction* target;
  HloInstruction* replacement;
};

// Consumer replacements are deferred until all subgroups finish cloning so
// chained `call_a -> call_b -> call_c` sinking does not mutate `call_b`'s
// producer expressions before `call_c` clones them.
struct DeferredConsumerUpdates {
  HloComputation* callee_bwd = nullptr;
  std::vector<DeferredInstructionReplacement> copy_replacements;
  std::vector<DeferredInstructionReplacement> param_replacements;
};

Shape SelectConsumerTargetShape(const HloComputation* callee_bwd,
                                const ConsumerSunkItemPlan& item) {
  for (int64_t param_idx : item.target_bwd_params) {
    const HloInstruction* old_param =
        callee_bwd->parameter_instruction(param_idx);
    if (old_param->user_count() >= 1) {
      const Shape& copy_shape = old_param->users()[0]->shape();
      if (absl::c_all_of(old_param->users(), [&](const HloInstruction* user) {
            return IsReplaceableCopyUser(user, copy_shape);
          })) {
        return copy_shape;
      }
    }
  }
  return item.bwd_edge_shape;
}

DeferredConsumerUpdates PrepareConsumerSinkPlanForSubgroup(
    const LayoutUpdateFn& update_layout, const CalleeCallersGroup& sub_group,
    absl::Span<const ConsumerSunkItemPlan> plan,
    const SunkEdgesByBwd& sunk_edges_by_bwd,
    ExpandableHeightMemo& height_memo) {
  HloComputation* callee_bwd = sub_group.callee;
  DeferredConsumerUpdates updates;
  updates.callee_bwd = callee_bwd;
  const std::vector<ResolvedSunkEdge>& first_caller_edges =
      sunk_edges_by_bwd.at(sub_group.callers[0]);
  absl::flat_hash_map<const HloInstruction*, InstMap> leaf_to_param_by_prod;
  absl::flat_hash_map<const HloInstruction*, InstMap> cloned_cache_by_prod;

  for (size_t item_idx = 0; item_idx < plan.size(); ++item_idx) {
    const ConsumerSunkItemPlan& item = plan[item_idx];
    const ResolvedSunkEdge& rep_edge = first_caller_edges[item_idx];
    const HloInstruction* call_fwd = rep_edge.candidate.call_fwd;
    InstMap& leaf_to_bwd_param = leaf_to_param_by_prod[call_fwd];

    for (size_t leaf_idx = 0; leaf_idx < rep_edge.leaves.size(); ++leaf_idx) {
      HloInstruction* leaf = rep_edge.leaves[leaf_idx];
      if (leaf_to_bwd_param.contains(leaf)) {
        continue;
      }
      if (int64_t existing = item.leaf_existing_bwd_params[leaf_idx];
          existing >= 0) {
        leaf_to_bwd_param[leaf] = callee_bwd->parameter_instruction(existing);
      } else {
        int64_t new_param_no = callee_bwd->num_parameters();
        leaf_to_bwd_param[leaf] =
            callee_bwd->AddParameter(HloInstruction::CreateParameter(
                new_param_no, leaf->shape(),
                absl::StrCat("sunk_param_", new_param_no)));
        for (HloInstruction* call_bwd : sub_group.callers) {
          call_bwd->AppendOperand(sunk_edges_by_bwd.at(call_bwd)[item_idx]
                                      .entry_leaf_vals[leaf_idx]);
        }
      }
    }

    Shape target_shape = SelectConsumerTargetShape(callee_bwd, item);

    HloInstruction* cloned_inst = CloneExpandableExprToConsumer(
        update_layout, rep_edge.expr, callee_bwd, leaf_to_bwd_param,
        target_shape, height_memo, cloned_cache_by_prod[call_fwd]);
    for (int64_t param_idx : item.target_bwd_params) {
      HloInstruction* old_param = callee_bwd->parameter_instruction(param_idx);
      if (!ShapeUtil::Compatible(old_param->shape(), cloned_inst->shape()) ||
          old_param->HasControlDependencies()) {
        continue;
      }
      int64_t replaced_copies = 0;
      for (HloInstruction* user : old_param->users()) {
        if (IsReplaceableCopyUser(user, cloned_inst->shape())) {
          updates.copy_replacements.push_back({user, cloned_inst});
          ++replaced_copies;
        }
      }
      if (old_param->user_count() > replaced_copies) {
        HloInstruction* replacement =
            ShapeUtil::Equal(old_param->shape(), cloned_inst->shape())
                ? cloned_inst
                : callee_bwd->AddInstruction(HloInstruction::CreateUnary(
                      old_param->shape(), HloOpcode::kCopy, cloned_inst));
        updates.param_replacements.push_back({old_param, replacement});
      }
    }
  }
  return updates;
}

// Result of Phase 1 discovery, indexing byte-reducing producer->consumer edges
// (`fwd` = producer call, `bwd` = consumer call).
struct DiscoveredSunkEdges {
  // Maps each producer `kCall` to its `get-tuple-element` users grouped by
  // tuple index, reused in Phase 2 to avoid rescanning `entry`.
  absl::flat_hash_map<HloInstruction*, GteMap> gtes_by_call;
  // Accepted sinking candidates grouped by their producer (`fwd`) `kCall`.
  absl::flat_hash_map<HloInstruction*, std::vector<SunkEdgeCandidate>>
      sunk_edges_by_fwd;
  // All consumer (`bwd`) `kCall`s receiving at least one sunk edge; used in
  // Phase 2 so producer calls that are also consumers aren't grouped with pure
  // producers during callee splitting.
  absl::flat_hash_set<HloInstruction*> all_consumer_calls;
};

// Phase 1: Discovery — find expandable producer outputs, match eligible
// consumer edges, and keep byte-reducing connected components.
// Example (starting HLO, `fwd` = producer block, `bwd` = consumer block):
//   fwd(p0: bf16[1024,512]) {
//     act = bf16[1024,512] negate(p0)
//     up  = f32[1024,512] convert(act)
//     ROOT out = (f32[1024,512]) tuple(up)
//   }
//   bwd(q0: f32[1024,512]) {
//     ROOT r = f32[1024,512] multiply(q0, q0)
//   }
//   ENTRY main(x: bf16[1024,512]) {
//     call_fwd = (f32[1024,512]) call(x), to_apply=fwd
//     g = f32[1024,512] get-tuple-element(call_fwd), index=0
//     ROOT call_bwd = f32[1024,512] call(g), to_apply=bwd
//   }
// Discovers edge: (call_fwd, tuple_idx=0, expr=`up`, leaf=`act`) ->
// (call_bwd, param=0), since replacing f32[1024,512] (2 MiB) with
// bf16[1024,512] (1 MiB) saves boundary bytes. Does not mutate HLO.
DiscoveredSunkEdges DiscoverSunkEdges(
    absl::Span<const CalleeCallersGroup> groups,
    ExpandableHeightMemo& height_memo) {
  absl::flat_hash_set<const HloComputation*> simplifiable_callees;
  for (const CalleeCallersGroup& group : groups) {
    simplifiable_callees.insert(group.callee);
  }

  DiscoveredSunkEdges discovered;
  for (const CalleeCallersGroup& group : groups) {
    HloInstruction* root_fwd = group.callee->root_instruction();
    TupleLeavesMap leaves_by_index =
        FindExpandableTupleLeaves(root_fwd, height_memo);
    if (leaves_by_index.empty()) {
      continue;
    }
    for (HloInstruction* call_fwd : group.callers) {
      if (call_fwd->IsRoot() ||
          absl::c_any_of(call_fwd->users(), [](const HloInstruction* user) {
            return user->opcode() != HloOpcode::kGetTupleElement;
          })) {
        continue;
      }
      GteMap& gtes_by_index = discovered.gtes_by_call[call_fwd];
      gtes_by_index.clear();
      for (HloInstruction* user : call_fwd->users()) {
        gtes_by_index[user->tuple_index()].push_back(user);
      }

      std::vector<SunkEdgeCandidate> candidates;
      for (int64_t k = 0; k < root_fwd->operand_count(); ++k) {
        if (!leaves_by_index.contains(k)) {
          continue;
        }
        if (std::optional<SunkEdgeCandidate> edge = TryMatchSunkEdgeForOutput(
                call_fwd, k, gtes_by_index, simplifiable_callees)) {
          candidates.push_back(*std::move(edge));
        }
      }
      if (candidates.empty()) {
        continue;
      }
      std::vector<SunkEdgeCandidate> accepted = FilterByteReducingCandidates(
          root_fwd, gtes_by_index, leaves_by_index, candidates);
      if (!accepted.empty()) {
        for (const SunkEdgeCandidate& edge : accepted) {
          discovered.all_consumer_calls.insert(edge.call_bwd);
        }
        discovered.sunk_edges_by_fwd[call_fwd] = std::move(accepted);
      }
    }
  }
  return discovered;
}

// Phase 2: Producer leaf exposure — split divergent producer callees and
// expose compact leaves in `entry` for each consumer edge.
// Continuing the example above (appends `act` to `fwd` and adds GTE):
//   fwd(p0: bf16[1024,512]) {
//     act = bf16[1024,512] negate(p0)
//     up  = f32[1024,512] convert(act)
//     ROOT out = (f32[1024,512], bf16[1024,512]) tuple(up, act)
//   }
//   ENTRY main(x: bf16[1024,512]) {
//     call_fwd = (f32[1024,512], bf16[1024,512]) call(x), to_apply=fwd
//     g = f32[1024,512] get-tuple-element(call_fwd), index=0
//     leaf = bf16[1024,512] get-tuple-element(call_fwd), index=1
//     ROOT call_bwd = f32[1024,512] call(g), to_apply=bwd
//   }
// Returns `sunk_edges_by_bwd[call_bwd]` pointing to `leaf` in `ENTRY`.
SunkEdgesByBwd ExposeProducerLeaves(
    HloComputation* entry, absl::Span<const CalleeCallersGroup> groups,
    const absl::flat_hash_map<HloInstruction*, std::vector<SunkEdgeCandidate>>&
        sunk_edges_by_fwd,
    const absl::flat_hash_set<HloInstruction*>& all_consumer_calls,
    absl::flat_hash_map<HloInstruction*, GteMap>& gtes_by_call,
    ExpandableHeightMemo& height_memo) {
  SunkEdgesByBwd sunk_edges_by_bwd;
  for (const CalleeCallersGroup& group : groups) {
    if (absl::c_none_of(group.callers, [&](HloInstruction* call) {
          return sunk_edges_by_fwd.contains(call);
        })) {
      continue;
    }
    const int64_t orig_tuple_size =
        group.callee->root_instruction()->operand_count();
    auto sub_groups =
        SplitCalleeByCallerKey(group, [&](HloInstruction* call_fwd) {
          ProducerSinkKey key;
          key.is_also_consumer = all_consumer_calls.contains(call_fwd);
          if (auto it = sunk_edges_by_fwd.find(call_fwd);
              it != sunk_edges_by_fwd.end()) {
            for (const SunkEdgeCandidate& edge : it->second) {
              key.sunk_indices.push_back(edge.fwd_tuple_index);
            }
          }
          return key;
        });

    for (const auto& [key, sub_group] : sub_groups) {
      if (key.sunk_indices.empty()) {
        continue;
      }
      HloInstruction* root_fwd = sub_group.callee->root_instruction();
      absl::flat_hash_set<int64_t> sunk_set(key.sunk_indices.begin(),
                                            key.sunk_indices.end());
      TupleLeavesMap leaves_by_idx;
      absl::flat_hash_map<const HloInstruction*, InstMap> leaf_entry_vals;
      for (int64_t tuple_idx : key.sunk_indices) {
        const std::vector<HloInstruction*>& leaves =
            leaves_by_idx
                .try_emplace(
                    tuple_idx,
                    CollectExpandableLeaves(
                        root_fwd->mutable_operand(tuple_idx), height_memo))
                .first->second;
        for (HloInstruction* leaf : leaves) {
          if (!leaf_entry_vals.contains(leaf)) {
            leaf_entry_vals[leaf] = ExposeProducerLeafForCallers(
                leaf, root_fwd, orig_tuple_size, sub_group.callers, entry,
                sunk_set, gtes_by_call);
          }
        }
      }

      for (HloInstruction* call_fwd : sub_group.callers) {
        for (const SunkEdgeCandidate& cand : sunk_edges_by_fwd.at(call_fwd)) {
          HloInstruction* expr =
              root_fwd->mutable_operand(cand.fwd_tuple_index);
          const std::vector<HloInstruction*>& leaves =
              leaves_by_idx.at(cand.fwd_tuple_index);
          std::vector<HloInstruction*> entry_vals;
          entry_vals.reserve(leaves.size());
          for (HloInstruction* leaf : leaves) {
            entry_vals.push_back(leaf_entry_vals.at(leaf).at(call_fwd));
          }
          sunk_edges_by_bwd[cand.call_bwd].push_back(ResolvedSunkEdge{
              cand, sub_group.callee, expr, leaves, std::move(entry_vals)});
        }
      }
    }
  }
  return sunk_edges_by_bwd;
}

// Phase 3a: Consumer sinking preparation — split divergent consumer callees
// and clone producer expressions without mutating consumer uses yet.
// Continuing the example above (adds `q1` + `sunk` to `bwd`, passes `leaf` at
// `call_bwd`, and records deferred replacement `q0 -> sunk`):
//   bwd(q0: f32[1024,512], q1: bf16[1024,512]) {
//     sunk = f32[1024,512] convert(q1)
//     ROOT r = f32[1024,512] multiply(q0, q0)  // still uses q0 until Phase 3b
//   }
//   ENTRY main(x: bf16[1024,512]) {
//     ...
//     ROOT call_bwd = f32[1024,512] call(g, leaf), to_apply=bwd
//   }
std::vector<DeferredConsumerUpdates> PrepareConsumerUpdates(
    const LayoutUpdateFn& update_layout, HloComputation* entry,
    const HloPredicate& call_filter, const SunkEdgesByBwd& sunk_edges_by_bwd,
    ExpandableHeightMemo& height_memo) {
  std::vector<DeferredConsumerUpdates> deferred_updates;
  for (const CalleeCallersGroup& group :
       CollectCallGroupsInPostOrder(entry, call_filter)) {
    if (absl::c_none_of(group.callers, [&](HloInstruction* call) {
          return sunk_edges_by_bwd.contains(call);
        })) {
      continue;
    }
    auto sub_groups =
        SplitCalleeByCallerKey(group, [&](HloInstruction* call_bwd) {
          return BuildConsumerSinkPlan(call_bwd, sunk_edges_by_bwd);
        });
    for (const auto& [plan, sub_group] : sub_groups) {
      if (plan.empty()) {
        continue;
      }
      deferred_updates.push_back(PrepareConsumerSinkPlanForSubgroup(
          update_layout, sub_group, plan, sunk_edges_by_bwd, height_memo));
    }
  }
  return deferred_updates;
}

// Phase 3b: Apply deferred consumer replacements and run layout-sensitive CSE.
// Continuing the example above (rewires `q0 -> sunk` and runs CSE):
//   bwd(q0: f32[1024,512], q1: bf16[1024,512]) {
//     sunk = f32[1024,512] convert(q1)
//     ROOT r = f32[1024,512] multiply(sunk, sunk)  // q0 is now dead
//   }
// Follow-up `CallBoundarySimplifier` then drops dead `q0`, `g`, and `up`.
absl::StatusOr<bool> ApplyDeferredConsumerUpdates(
    absl::Span<const DeferredConsumerUpdates> deferred_updates) {
  HloCSE cse(/*is_layout_sensitive=*/true);
  bool sunk_any = false;
  for (const DeferredConsumerUpdates& updates : deferred_updates) {
    bool sub_sunk = false;
    for (const DeferredInstructionReplacement& update :
         updates.copy_replacements) {
      ABSL_RETURN_IF_ERROR(
          update.target->ReplaceAllUsesWith(update.replacement));
      ABSL_RETURN_IF_ERROR(
          updates.callee_bwd->RemoveInstruction(update.target));
      sub_sunk = true;
    }
    for (const DeferredInstructionReplacement& update :
         updates.param_replacements) {
      if (update.target->user_count() > 0) {
        ABSL_RETURN_IF_ERROR(
            update.target->ReplaceAllUsesWith(update.replacement));
        sub_sunk = true;
      }
    }
    if (sub_sunk) {
      sunk_any = true;
      ABSL_RETURN_IF_ERROR(cse.RunOnComputation(updates.callee_bwd).status());
    }
  }
  return sunk_any;
}

const HloPassFactory* const kCallProducerSinkerRegistration =
    RegisterHloPassFactory<DefaultHloPassFactory<CallProducerSinker>>(
        CallProducerSinker::kName);

}  // namespace

absl::StatusOr<bool> CallProducerSinker::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  HloComputation* entry = module->entry_computation();
  if (entry == nullptr || !HloInstruction::IsThreadIncluded(
                              entry->execution_thread(), execution_threads)) {
    return false;
  }

  std::vector<CalleeCallersGroup> groups =
      CollectCallGroupsInPostOrder(entry, call_filter_);
  ExpandableHeightMemo height_memo;
  DiscoveredSunkEdges discovered = DiscoverSunkEdges(groups, height_memo);
  if (discovered.sunk_edges_by_fwd.empty()) {
    return false;
  }

  SunkEdgesByBwd sunk_edges_by_bwd = ExposeProducerLeaves(
      entry, groups, discovered.sunk_edges_by_fwd,
      discovered.all_consumer_calls, discovered.gtes_by_call, height_memo);
  std::vector<DeferredConsumerUpdates> deferred_updates =
      PrepareConsumerUpdates(update_layout_, entry, call_filter_,
                             sunk_edges_by_bwd, height_memo);
  ABSL_ASSIGN_OR_RETURN(bool sunk_any,
                        ApplyDeferredConsumerUpdates(deferred_updates));
  if (sunk_any && module->has_schedule()) {
    ABSL_RETURN_IF_ERROR(module->schedule().Update(execution_threads));
  }
  return sunk_any;
}

}  // namespace xla
