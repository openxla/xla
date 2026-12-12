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

#include "xla/backends/gpu/hlo/transforms/dot_bf16_demotion.h"

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/linked_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "tsl/platform/tensor_float_32_utils.h"
#include "xla/backends/gpu/hlo/transforms/dot_operand_converter.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

constexpr int kMaxProvenanceDepth = 64;
constexpr int kMaxConditionalCallDepth = 8;
constexpr int64_t kMaxExactConstantElements = 1024;

// Returns true if `instr` only moves the values of its single operand without
// changing them.
bool IsValuePreservingDataMovement(const HloInstruction* instr) {
  switch (instr->opcode()) {
    case HloOpcode::kBitcast:
    case HloOpcode::kBroadcast:
    case HloOpcode::kCopy:
    case HloOpcode::kReshape:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
      return instr->operand(0)->shape().element_type() ==
             instr->shape().element_type();
    default:
      return false;
  }
}

bool IsZeroCopyDataMovement(const HloInstruction* instr) {
  switch (instr->opcode()) {
    case HloOpcode::kBitcast:
    case HloOpcode::kReshape:
      return instr->operand(0)->shape().element_type() ==
             instr->shape().element_type();
    default:
      return false;
  }
}

HloInstruction* StripZeroCopyDataMovement(HloInstruction* instr) {
  while (IsZeroCopyDataMovement(instr)) {
    instr = instr->mutable_operand(0);
  }
  return instr;
}

// Returns true if `instr` is a direct `convert<f32>(bf16)` with matching
// non-type shape (and no control dependencies), so its BF16 source can be
// reused directly without allocating any new buffer.
bool IsFreeBf16Bypass(const HloInstruction* instr) {
  return instr->opcode() == HloOpcode::kConvert &&
         !instr->HasControlDependencies() && instr->shape().IsArray() &&
         instr->shape().element_type() == F32 &&
         instr->operand(0)->shape().element_type() == BF16 &&
         ShapeUtil::Equal(instr->operand(0)->shape(),
                          ShapeUtil::ChangeElementType(instr->shape(), BF16));
}

bool IsBf16ExactLeaf(const HloInstruction* instr) {
  if (!instr->shape().IsArray() || instr->shape().element_type() != F32) {
    return false;
  }
  switch (instr->opcode()) {
    case HloOpcode::kConvert:
      return primitive_util::CastPreservesValues(
          instr->operand(0)->shape().element_type(), BF16);
    case HloOpcode::kReducePrecision: {
      const auto* rp = Cast<HloReducePrecisionInstruction>(instr);
      return rp->exponent_bits() <= primitive_util::ExponentWidth(BF16) &&
             rp->mantissa_bits() <= primitive_util::SignificandWidth(BF16) - 1;
    }
    default:
      return false;
  }
}

// Proves whether every element of an F32 array value is exactly representable
// in BF16 (lower 16 mantissa bits are zero), propagating through value-
// preserving ops, tuples, and `kConditional` branches.
class Bf16ExactnessAnalyzer {
 public:
  Bf16ExactnessAnalyzer() {
    frames_.reserve(kMaxConditionalCallDepth + 1);
    frames_.emplace_back();
  }

  bool IsExact(const HloInstruction* instr) {
    return IsExactImpl(instr, /*index=*/{}, /*frame_idx=*/0, /*depth=*/0);
  }

 private:
  struct Frame {
    const HloInstruction* param = nullptr;
    const HloInstruction* arg = nullptr;
    int caller_frame_idx = -1;
    absl::flat_hash_map<std::pair<const HloInstruction*, ShapeIndex>, bool>
        memo;
  };

  bool IsExactImpl(const HloInstruction* instr, const ShapeIndex& index,
                   int frame_idx, int depth) {
    if (depth > kMaxProvenanceDepth ||
        !ShapeUtil::IndexIsValid(instr->shape(), index)) {
      return false;
    }
    const Shape& subshape = ShapeUtil::GetSubshape(instr->shape(), index);
    if (!subshape.IsArray() || subshape.element_type() != F32) {
      return false;
    }
    std::pair<const HloInstruction*, ShapeIndex> key(instr, index);
    if (auto it = frames_[frame_idx].memo.find(key);
        it != frames_[frame_idx].memo.end()) {
      return it->second;
    }
    const bool result = ComputeIsExact(instr, index, frame_idx, depth);
    frames_[frame_idx].memo.emplace(std::move(key), result);
    return result;
  }

  bool ComputeIsExact(const HloInstruction* instr, const ShapeIndex& index,
                      int frame_idx, int depth) {
    if (instr->opcode() == HloOpcode::kParameter) {
      if (frame_idx > 0 && instr == frames_[frame_idx].param) {
        return IsExactImpl(frames_[frame_idx].arg, index,
                           frames_[frame_idx].caller_frame_idx, depth + 1);
      }
      return false;
    }
    if (instr->opcode() == HloOpcode::kGetTupleElement) {
      ShapeIndex parent_index = index;
      parent_index.push_front(instr->tuple_index());
      return IsExactImpl(instr->operand(0), parent_index, frame_idx, depth + 1);
    }
    if (instr->opcode() == HloOpcode::kConditional) {
      if (static_cast<int>(frames_.size()) > kMaxConditionalCallDepth ||
          instr->branch_count() == 0) {
        return false;
      }
      for (int32_t b = 0; b < instr->branch_count(); ++b) {
        const HloComputation* branch = instr->branch_computation(b);
        if (branch->num_parameters() != 1) {
          return false;
        }
        frames_.push_back(Frame{branch->parameter_instruction(0),
                                instr->operand(b + 1), frame_idx, /*memo=*/{}});
        const bool branch_exact =
            IsExactImpl(branch->root_instruction(), index,
                        static_cast<int>(frames_.size()) - 1, depth + 1);
        frames_.pop_back();
        if (!branch_exact) {
          return false;
        }
      }
      return true;
    }
    if (instr->opcode() == HloOpcode::kConstant) {
      const Shape& subshape = ShapeUtil::GetSubshape(instr->shape(), index);
      if (!subshape.is_static() ||
          ShapeUtil::ElementsIn(subshape) > kMaxExactConstantElements) {
        return false;
      }
      return absl::c_all_of(instr->literal().data<float>(index), [](float v) {
        return (absl::bit_cast<uint32_t>(v) & 0xFFFFu) == 0;
      });
    }

    if (!index.empty()) {
      switch (instr->opcode()) {
        case HloOpcode::kTuple: {
          const int64_t tuple_idx = index.front();
          if (tuple_idx < 0 || tuple_idx >= instr->operand_count()) {
            return false;
          }
          ShapeIndex child_index = index;
          child_index.pop_front();
          return IsExactImpl(instr->operand(tuple_idx), child_index, frame_idx,
                             depth + 1);
        }
        case HloOpcode::kCopy:
        case HloOpcode::kOptimizationBarrier:
          return IsExactImpl(instr->operand(0), index, frame_idx, depth + 1);
        default:
          return false;
      }
    }

    switch (instr->opcode()) {
      case HloOpcode::kConvert: {
        const PrimitiveType src_type =
            instr->operand(0)->shape().element_type();
        return primitive_util::CastPreservesValues(src_type, BF16) ||
               (src_type == F32 &&
                IsExactImpl(instr->operand(0), {}, frame_idx, depth + 1));
      }
      case HloOpcode::kReducePrecision:
        return IsBf16ExactLeaf(instr);
      case HloOpcode::kBitcast:
      case HloOpcode::kBroadcast:
      case HloOpcode::kCopy:
      case HloOpcode::kDynamicSlice:
      case HloOpcode::kGather:
      case HloOpcode::kOptimizationBarrier:
      case HloOpcode::kReshape:
      case HloOpcode::kReverse:
      case HloOpcode::kSlice:
      case HloOpcode::kTranspose:
        return instr->operand(0)->shape().IsArray() &&
               instr->operand(0)->shape().element_type() == F32 &&
               IsExactImpl(instr->operand(0), {}, frame_idx, depth + 1);
      case HloOpcode::kSelect:
        return IsExactImpl(instr->operand(1), {}, frame_idx, depth + 1) &&
               IsExactImpl(instr->operand(2), {}, frame_idx, depth + 1);
      case HloOpcode::kMinimum:
      case HloOpcode::kMaximum:
      case HloOpcode::kPad:
      case HloOpcode::kDynamicUpdateSlice:
        return IsExactImpl(instr->operand(0), {}, frame_idx, depth + 1) &&
               IsExactImpl(instr->operand(1), {}, frame_idx, depth + 1);
      case HloOpcode::kConcatenate:
        return absl::c_all_of(instr->operands(), [&](const HloInstruction* op) {
          return IsExactImpl(op, {}, frame_idx, depth + 1);
        });
      case HloOpcode::kReduce: {
        const auto* reduce = Cast<HloReduceInstruction>(instr);
        if (reduce->input_count() != 1) {
          return false;
        }
        const HloComputation* to_apply = reduce->to_apply();
        const HloInstruction* root = to_apply->root_instruction();
        if (to_apply->num_parameters() != 2 ||
            (root->opcode() != HloOpcode::kMinimum &&
             root->opcode() != HloOpcode::kMaximum)) {
          return false;
        }
        const HloInstruction* p0 = to_apply->parameter_instruction(0);
        const HloInstruction* p1 = to_apply->parameter_instruction(1);
        if (!((root->operand(0) == p0 && root->operand(1) == p1) ||
              (root->operand(0) == p1 && root->operand(1) == p0))) {
          return false;
        }
        return IsExactImpl(reduce->inputs()[0], {}, frame_idx, depth + 1) &&
               IsExactImpl(reduce->init_values()[0], {}, frame_idx, depth + 1);
      }
      default:
        return false;
    }
  }

  std::vector<Frame> frames_;
};

bool IsEligibleF32Dot(const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kDot || instr->operand_count() != 2) {
    return false;
  }
  const PrimitiveType out = instr->shape().element_type();
  const PrecisionConfig& pc = instr->precision_config();
  return (out == F32 || out == BF16) &&
         instr->operand(0)->shape().element_type() == F32 &&
         instr->operand(1)->shape().element_type() == F32 &&
         pc.algorithm() == PrecisionConfig::ALG_UNSET &&
         absl::c_all_of(pc.operand_precision(),
                        [](int p) { return p <= PrecisionConfig::HIGH; });
}

struct OperandInfo {
  HloInstruction* operand = nullptr;
  HloInstruction* root = nullptr;
  bool is_narrowed = false;
  std::vector<HloInstruction*> non_free_nodes;
};

// Walks the unary data-movement chain from `operand` to its producing root.
// If the root is a BF16-exact leaf, records all non-free nodes on the chain.
// Otherwise, if the root is provably BF16-exact (e.g. across `kConditional` or
// multi-operand value-preserving ops), marks it for narrowing `convert<bf16>`
// so the component-level HBM guard can decide profitability.
std::optional<OperandInfo> AnalyzeOperand(HloInstruction* operand,
                                          Bf16ExactnessAnalyzer& exactness) {
  OperandInfo info;
  info.operand = operand;
  HloInstruction* cur = operand;
  while (IsValuePreservingDataMovement(cur)) {
    info.non_free_nodes.push_back(cur);
    cur = cur->mutable_operand(0);
  }
  info.root = cur;
  if (IsBf16ExactLeaf(cur)) {
    if (!IsFreeBf16Bypass(cur)) {
      info.non_free_nodes.push_back(cur);
    }
    return info;
  }
  if (cur->HasControlDependencies() || !exactness.IsExact(cur)) {
    return std::nullopt;
  }
  info.is_narrowed = true;
  return info;
}

HloInstruction* DemoteOperandToBf16(
    HloInstruction* operand,
    absl::flat_hash_map<HloInstruction*, HloInstruction*>& cache) {
  std::vector<HloInstruction*> chain;
  HloInstruction* cur = operand;
  while (!cache.contains(cur) && IsValuePreservingDataMovement(cur)) {
    chain.push_back(cur);
    cur = cur->mutable_operand(0);
  }
  HloInstruction* demoted = nullptr;
  if (auto it = cache.find(cur); it != cache.end()) {
    demoted = it->second;
  } else {
    const Shape bf16_shape = ShapeUtil::ChangeElementType(cur->shape(), BF16);
    if (IsFreeBf16Bypass(cur)) {
      demoted = cur->mutable_operand(0);
    } else {
      HloInstruction* source =
          (cur->opcode() == HloOpcode::kConvert && IsBf16ExactLeaf(cur))
              ? cur->mutable_operand(0)
              : cur;
      demoted = cur->AddInstruction(
          HloInstruction::CreateConvert(bf16_shape, source));
    }
    cache[cur] = demoted;
  }
  for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
    HloInstruction* instr = *it;
    demoted = instr->AddInstruction(instr->CloneWithNewOperands(
        ShapeUtil::ChangeElementType(instr->shape(), BF16), {demoted}));
    cache[instr] = demoted;
  }
  return demoted;
}

absl::StatusOr<bool> RunOnComputation(HloComputation* comp) {
  Bf16ExactnessAnalyzer exactness;
  absl::linked_hash_set<HloInstruction*> candidate_dots;
  absl::flat_hash_map<HloInstruction*, std::array<OperandInfo, 2>> dot_operands;
  absl::flat_hash_map<HloInstruction*, std::vector<HloInstruction*>> dot_nodes;
  absl::flat_hash_map<HloInstruction*, std::vector<HloInstruction*>>
      node_to_dots;
  absl::linked_hash_set<HloInstruction*> active_nodes;

  for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
    if (!IsEligibleF32Dot(instr)) {
      continue;
    }
    std::optional<OperandInfo> lhs =
        AnalyzeOperand(instr->mutable_operand(0), exactness);
    if (!lhs.has_value()) {
      continue;
    }
    std::optional<OperandInfo> rhs =
        AnalyzeOperand(instr->mutable_operand(1), exactness);
    if (!rhs.has_value()) {
      continue;
    }
    candidate_dots.insert(instr);
    std::vector<HloInstruction*> nodes;
    nodes.reserve(lhs->non_free_nodes.size() + rhs->non_free_nodes.size());
    for (const OperandInfo* op : {&*lhs, &*rhs}) {
      for (HloInstruction* node : op->non_free_nodes) {
        nodes.push_back(node);
        active_nodes.insert(node);
        node_to_dots[node].push_back(instr);
      }
    }
    dot_nodes.emplace(instr, std::move(nodes));
    dot_operands.emplace(
        instr, std::array<OperandInfo, 2>{std::move(*lhs), std::move(*rhs)});
  }
  if (candidate_dots.empty()) {
    return false;
  }

  // Prune any dot whose non-free chain is also kept alive in F32 (by root,
  // control dependencies, a non-candidate consumer, or a pruned candidate dot).
  absl::flat_hash_set<HloInstruction*> blocked;
  std::deque<HloInstruction*> queue;
  auto mark_blocked = [&](HloInstruction* node) {
    if (blocked.insert(node).second) {
      queue.push_back(node);
    }
  };
  for (HloInstruction* node : active_nodes) {
    if (node->IsRoot() || node->HasControlDependencies() ||
        absl::c_any_of(node->users(), [&](HloInstruction* user) {
          return !candidate_dots.contains(user) && !active_nodes.contains(user);
        })) {
      mark_blocked(node);
    }
  }
  while (!queue.empty()) {
    HloInstruction* node = queue.front();
    queue.pop_front();
    for (HloInstruction* dot : node_to_dots[node]) {
      if (candidate_dots.erase(dot) != 0) {
        for (HloInstruction* dep : dot_nodes[dot]) {
          mark_blocked(dep);
        }
      }
    }
  }
  if (candidate_dots.empty()) {
    return false;
  }

  // Partition surviving candidate dots into connected components over shared
  // non-free nodes. Components that introduce a narrowing `convert<bf16>` on a
  // live F32 value are kept only when total materialized operand bytes do not
  // increase.
  absl::flat_hash_set<HloInstruction*> visited_dots;
  std::vector<HloInstruction*> dots_to_erase;
  for (HloInstruction* seed : candidate_dots) {
    if (!visited_dots.insert(seed).second) {
      continue;
    }
    std::vector<HloInstruction*> component_dots;
    absl::flat_hash_set<const HloInstruction*> component_dot_set;
    absl::flat_hash_set<const HloInstruction*> component_non_free;
    std::deque<HloInstruction*> bfs;
    bfs.push_back(seed);
    while (!bfs.empty()) {
      HloInstruction* dot = bfs.front();
      bfs.pop_front();
      component_dots.push_back(dot);
      component_dot_set.insert(dot);
      for (HloInstruction* node : dot_nodes[dot]) {
        if (component_non_free.insert(node).second) {
          for (HloInstruction* neighbor : node_to_dots[node]) {
            if (candidate_dots.contains(neighbor) &&
                visited_dots.insert(neighbor).second) {
              bfs.push_back(neighbor);
            }
          }
        }
      }
    }

    const bool has_narrowed =
        absl::c_any_of(component_dots, [&](HloInstruction* dot) {
          const auto& ops = dot_operands[dot];
          return ops[0].is_narrowed || ops[1].is_narrowed;
        });
    if (!has_narrowed) {
      continue;
    }

    bool all_static = true;
    int64_t added_bytes = 0;
    int64_t saved_bytes = 0;
    absl::flat_hash_set<const HloInstruction*> counted_added;
    absl::flat_hash_set<const HloInstruction*> counted_saved;
    auto bf16_bytes = [](const Shape& shape) -> int64_t {
      return ShapeUtil::ByteSizeOf(ShapeUtil::ChangeElementType(shape, BF16));
    };
    for (HloInstruction* dot : component_dots) {
      for (const OperandInfo& info : dot_operands[dot]) {
        HloInstruction* storage_op = StripZeroCopyDataMovement(info.operand);
        if (!info.root->shape().is_static() ||
            !storage_op->shape().is_static()) {
          all_static = false;
          break;
        }
        if (info.is_narrowed) {
          if (counted_added.insert(info.root).second) {
            added_bytes += bf16_bytes(info.root->shape());
          }
          if (storage_op != info.root &&
              counted_saved.insert(storage_op).second) {
            saved_bytes += ShapeUtil::ByteSizeOf(storage_op->shape()) -
                           bf16_bytes(storage_op->shape());
          }
        } else if (IsFreeBf16Bypass(info.root)) {
          if (storage_op == info.root) {
            if (!info.root->IsRoot() && !info.root->HasControlDependencies() &&
                absl::c_all_of(info.root->users(),
                               [&](const HloInstruction* user) {
                                 return component_dot_set.contains(user) ||
                                        component_non_free.contains(user);
                               }) &&
                counted_saved.insert(info.root).second) {
              saved_bytes += ShapeUtil::ByteSizeOf(info.root->shape());
            }
          } else if (counted_saved.insert(storage_op).second) {
            saved_bytes += ShapeUtil::ByteSizeOf(storage_op->shape()) -
                           bf16_bytes(storage_op->shape());
          }
        } else if (info.root->opcode() == HloOpcode::kReducePrecision) {
          if (storage_op == info.root) {
            if (counted_added.insert(info.root).second) {
              added_bytes += bf16_bytes(info.root->shape());
            }
          } else if (counted_saved.insert(storage_op).second) {
            saved_bytes += ShapeUtil::ByteSizeOf(storage_op->shape()) -
                           bf16_bytes(storage_op->shape());
          }
        } else {
          if (counted_saved.insert(storage_op).second) {
            saved_bytes += ShapeUtil::ByteSizeOf(storage_op->shape()) -
                           bf16_bytes(storage_op->shape());
          }
        }
      }
      if (!all_static) {
        break;
      }
    }
    if (!all_static || added_bytes > saved_bytes) {
      dots_to_erase.insert(dots_to_erase.end(), component_dots.begin(),
                           component_dots.end());
    }
  }
  for (HloInstruction* dot : dots_to_erase) {
    candidate_dots.erase(dot);
  }
  if (candidate_dots.empty()) {
    return false;
  }

  absl::flat_hash_map<HloInstruction*, HloInstruction*> demoted_cache;
  for (HloInstruction* dot : candidate_dots) {
    for (int i : {0, 1}) {
      HloInstruction* demoted =
          DemoteOperandToBf16(dot->mutable_operand(i), demoted_cache);
      ABSL_RETURN_IF_ERROR(dot->ReplaceOperandWithDifferentShape(i, demoted));
    }
  }

  // Clean up newly-dead F32 chain instructions in reverse post-order so
  // consumers are removed before producers.
  std::vector<HloInstruction*> post_order = comp->MakeInstructionPostOrder();
  for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
    HloInstruction* instr = *it;
    if (demoted_cache.contains(instr) && instr->IsDead() &&
        comp->IsSafelyRemovable(instr)) {
      ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(instr));
    }
  }
  return true;
}

}  // namespace

absl::StatusOr<bool> DotBf16Demotion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  if (!DotOperandConverter::SupportsBf16Dot(gpu_version_) ||
      !tsl::tensor_float_32_execution_enabled()) {
    return false;
  }
  bool changed = false;
  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    ABSL_ASSIGN_OR_RETURN(bool comp_changed, RunOnComputation(comp));
    changed |= comp_changed;
  }
  return changed;
}

}  // namespace xla::gpu
