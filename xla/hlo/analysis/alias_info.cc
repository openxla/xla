/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/hlo/analysis/alias_info.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/hlo_operand_index.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla {

namespace {

// Threshold up to which small alias pair collections are scanned or
// deduplicated linearly instead of allocating an absl::flat_hash_map or
// absl::flat_hash_set. Up to 8 entries fit in a cache line and avoid heap
// allocation overhead for typical fusions and custom calls, while switching to
// hash indexing above 8 bounds worst case lookup and dedup cost to O(1).
constexpr size_t kSmallAliasPairLinearThreshold = 8;

struct ShapeIndexHash {
  using is_transparent = void;

  size_t operator()(ShapeIndexView view) const { return absl::HashOf(view); }
};

struct ShapeIndexEq {
  using is_transparent = void;

  bool operator()(ShapeIndexView a, ShapeIndexView b) const { return a == b; }
};

struct AliasEntryView {
  ShapeIndexView output_index;
  int64_t operand_number;
  ShapeIndexView operand_index;

  template <typename H>
  friend H AbslHashValue(H h, const AliasEntryView& entry) {
    return H::combine(std::move(h), entry.output_index, entry.operand_number,
                      entry.operand_index);
  }

  friend bool operator==(const AliasEntryView& a, const AliasEntryView& b) {
    return a.operand_number == b.operand_number &&
           a.output_index == b.output_index &&
           a.operand_index == b.operand_index;
  }
};

bool IsShapeIndexPrefix(ShapeIndexView prefix, ShapeIndexView full) {
  return prefix.size() <= full.size() &&
         absl::c_equal(prefix, full.subspan(0, prefix.size()));
}

bool HasCompatibleLeafOrTupleKind(const Shape& operand_subshape,
                                  const Shape& output_subshape) {
  if (operand_subshape.IsTuple() != output_subshape.IsTuple() ||
      operand_subshape.IsToken() != output_subshape.IsToken() ||
      operand_subshape.IsOpaque() != output_subshape.IsOpaque() ||
      operand_subshape.IsBuffer() != output_subshape.IsBuffer() ||
      operand_subshape.IsArray() != output_subshape.IsArray()) {
    return false;
  }
  if (operand_subshape.IsArray()) {
    return Shape::Equal().IgnoreDynamicDimension().IgnoreLayout()(
        operand_subshape, output_subshape);
  }
  return true;
}

// Stores in place pairs with an optional output index lookup table when the
// pair count exceeds a small threshold, keeping per leaf fusion lookups O(1).
// Views in `by_output` point into `pairs`'s heap buffer; being move only keeps
// element addresses stable across outer map rehashes.
struct IndexedInPlacePairs {
  using OutputMap =
      absl::flat_hash_map<ShapeIndexView, absl::InlinedVector<size_t, 1>>;

  IndexedInPlacePairs() = default;
  IndexedInPlacePairs(const IndexedInPlacePairs&) = delete;
  IndexedInPlacePairs& operator=(const IndexedInPlacePairs&) = delete;
  IndexedInPlacePairs(IndexedInPlacePairs&&) noexcept = default;
  IndexedInPlacePairs& operator=(IndexedInPlacePairs&&) noexcept = default;

  std::vector<std::pair<HloOperandIndex, ShapeIndex>> pairs;
  std::unique_ptr<OutputMap> by_output;
};

}  // namespace

std::vector<std::pair<HloOperandIndex, ShapeIndex>>
AliasInfo::GetOutputSourceInPlaceInputOutputPairs(
    const HloInstruction* instruction) const {
  if (const auto* fusion = DynCast<HloFusionInstruction>(instruction)) {
    return GetFusionInstructionInPlaceInputOutputPairs(fusion);
  }
  return GetInPlaceInputOutputPairs(instruction);
}

// Returns in-place input/output pairs discovered from the fusion computation
// body. This does not include output_to_operand_aliasing annotations on
// `fusion` itself; GetInPlaceInputOutputPairs adds them for the public API.
std::vector<std::pair<HloOperandIndex, ShapeIndex>>
AliasInfo::GetFusionInstructionInPlaceInputOutputPairs(
    const HloFusionInstruction* fusion) const {
  std::vector<std::pair<HloOperandIndex, ShapeIndex>>
      in_place_input_output_pairs;
  // Follow HLO use-def chains through tuple and no-op indirections.
  auto follow_indirections = [&](const HloInstruction* instruction,
                                 ShapeIndex index) {
    std::tie(instruction, index) = FollowTupleIndirection(instruction, index);
    return FollowNoOpIndirection(instruction, index);
  };

  // Cache per output source and per nested fusion because a K leaf tuple can
  // resolve every leaf to the same instruction.
  absl::flat_hash_map<const HloInstruction*, IndexedInPlacePairs>
      output_source_pairs_cache;
  absl::flat_hash_map<const HloInstruction*, IndexedInPlacePairs>
      nested_fusion_pairs_cache;
  auto get_or_index = [&](absl::flat_hash_map<const HloInstruction*,
                                              IndexedInPlacePairs>& cache,
                          const HloInstruction* inst,
                          auto&& compute_pairs) -> const IndexedInPlacePairs& {
    auto [it, inserted] = cache.try_emplace(inst);
    if (inserted) {
      IndexedInPlacePairs& entry = it->second;
      entry.pairs = compute_pairs(inst);
      if (entry.pairs.size() > kSmallAliasPairLinearThreshold) {
        entry.by_output = std::make_unique<IndexedInPlacePairs::OutputMap>();
        entry.by_output->reserve(entry.pairs.size());
        for (size_t i = 0; i < entry.pairs.size(); ++i) {
          (*entry.by_output)[ShapeIndexView(entry.pairs[i].second)].push_back(
              i);
        }
      }
    }
    return it->second;
  };
  auto for_each_matching_pair = [&](const IndexedInPlacePairs& indexed,
                                    ShapeIndexView target_output_index,
                                    auto&& fn) {
    if (indexed.by_output != nullptr) {
      auto it = indexed.by_output->find(target_output_index);
      if (it == indexed.by_output->end()) {
        return;
      }
      for (size_t pair_idx : it->second) {
        fn(indexed.pairs[pair_idx].first);
      }
      return;
    }
    for (const auto& [input, output_index] : indexed.pairs) {
      if (output_index == target_output_index) {
        fn(input);
      }
    }
  };

  // Each of these leaves represents one array output of the fusion that might
  // be aliased with one of the fusion computation's array inputs (both could be
  // nested arbitrarily deep inside tuples).
  ShapeUtil::ForEachLeafShape(fusion->shape(), [&](const Shape& sub_shape,
                                                   const ShapeIndex& index) {
    // Start from the root instruction of the fusion computation and follow
    // indirections backwards to find the "output source", i.e. the instruction
    // that is the original source of the array output in question. If there is
    // no such indirection the "output source" will just be the fusion root
    // instruction itself.
    const HloInstruction* output_source_instruction =
        fusion->fused_expression_root();
    ShapeIndex output_source_index = index;
    std::tie(output_source_instruction, output_source_index) =
        follow_indirections(output_source_instruction, output_source_index);

    // The aliasing rules of the "output source" instruction determine the
    // aliasing rules for the entire fusion. If we can connect (following
    // indirections) the input of an "in-place" pair to one of the fusion's
    // inputs, and the output of this "in-place" pair to the fusion output in
    // question, then this fusion input and output must alias.
    const IndexedInPlacePairs& output_source_pairs =
        get_or_index(output_source_pairs_cache, output_source_instruction,
                     [&](const HloInstruction* inst) {
                       return GetOutputSourceInPlaceInputOutputPairs(inst);
                     });
    const size_t first_pair_for_leaf = in_place_input_output_pairs.size();
    absl::flat_hash_set<HloOperandIndex> seen_for_leaf;
    auto record_param = [&](const HloInstruction* source,
                            ShapeIndex source_index) {
      if (source->opcode() != HloOpcode::kParameter) {
        return;
      }
      HloOperandIndex candidate{source->parameter_number(),
                                std::move(source_index)};
      const size_t leaf_pair_count =
          in_place_input_output_pairs.size() - first_pair_for_leaf;
      if (leaf_pair_count < kSmallAliasPairLinearThreshold &&
          seen_for_leaf.empty()) {
        for (size_t i = first_pair_for_leaf;
             i < in_place_input_output_pairs.size(); ++i) {
          if (in_place_input_output_pairs[i].first == candidate) {
            return;
          }
        }
      } else {
        if (seen_for_leaf.empty()) {
          seen_for_leaf.reserve(leaf_pair_count + 1);
          for (size_t i = first_pair_for_leaf;
               i < in_place_input_output_pairs.size(); ++i) {
            seen_for_leaf.insert(in_place_input_output_pairs[i].first);
          }
        }
        if (!seen_for_leaf.insert(candidate).second) {
          return;
        }
      }
      in_place_input_output_pairs.emplace_back(std::move(candidate), index);
    };

    for_each_matching_pair(
        output_source_pairs, output_source_index,
        [&](const HloOperandIndex& input) {
          const HloInstruction* in_place_input_source =
              output_source_instruction->operand(input.operand_number);
          ShapeIndex in_place_input_index = input.operand_index;
          // Follow indirections backwards from the instruction input to try to
          // find a fusion parameter.
          std::tie(in_place_input_source, in_place_input_index) =
              follow_indirections(in_place_input_source, in_place_input_index);
          if (in_place_input_source->opcode() == HloOpcode::kFusion) {
            // Nested fusions can have aliasing that allows us to peephole
            // through to their producer.
            const HloInstruction* nested_fusion = in_place_input_source;
            const ShapeIndex nested_output_index =
                std::move(in_place_input_index);
            const IndexedInPlacePairs& nested_pairs =
                get_or_index(nested_fusion_pairs_cache, nested_fusion,
                             [&](const HloInstruction* inst) {
                               return GetInPlaceInputOutputPairs(inst);
                             });
            for_each_matching_pair(
                nested_pairs, nested_output_index,
                [&](const HloOperandIndex& nested_input) {
                  auto [nested_source, nested_index] = follow_indirections(
                      nested_fusion->operand(nested_input.operand_number),
                      nested_input.operand_index);
                  record_param(nested_source, std::move(nested_index));
                });
          } else {
            record_param(in_place_input_source,
                         std::move(in_place_input_index));
          }
        });
  });
  return in_place_input_output_pairs;
}

namespace {

std::vector<std::pair<HloOperandIndex, ShapeIndex>>
GetCustomCallInPlaceInputOutputPairs(
    const HloCustomCallInstruction* custom_call, bool include_tuple_pairs) {
  const HloInstruction* user = custom_call;
  const auto& aliasing_pairs = custom_call->output_to_operand_aliasing();
  if (aliasing_pairs.empty()) {
    return {};
  }
  auto is_valid_entry = [&](const auto& pair) {
    const ShapeIndex& output_shape_index = pair.first;
    const int64_t operand_index = pair.second.first;
    const ShapeIndex& operand_shape_index = pair.second.second;
    return ShapeUtil::IndexIsValid(user->shape(), output_shape_index) &&
           operand_index >= 0 && operand_index < user->operand_count() &&
           ShapeUtil::IndexIsValid(user->operand(operand_index)->shape(),
                                   operand_shape_index);
  };

  bool has_tuple_entry = false;
  for (const auto& pair : aliasing_pairs) {
    if (!is_valid_entry(pair)) {
      continue;
    }
    if (ShapeUtil::GetSubshape(user->shape(), pair.first).IsTuple() &&
        ShapeUtil::GetSubshape(user->operand(pair.second.first)->shape(),
                               pair.second.second)
            .IsTuple()) {
      has_tuple_entry = true;
      break;
    }
  }

  std::vector<std::pair<HloOperandIndex, ShapeIndex>> in_place_pairs;
  if (!has_tuple_entry) {
    in_place_pairs.reserve(aliasing_pairs.size());
    absl::flat_hash_set<AliasEntryView> seen_entries;
    if (aliasing_pairs.size() > kSmallAliasPairLinearThreshold) {
      seen_entries.reserve(aliasing_pairs.size());
    }
    for (const auto& pair : aliasing_pairs) {
      if (!is_valid_entry(pair)) {
        continue;
      }
      if (aliasing_pairs.size() > kSmallAliasPairLinearThreshold) {
        if (!seen_entries
                 .insert(AliasEntryView{pair.first, pair.second.first,
                                        pair.second.second})
                 .second) {
          continue;
        }
      } else if (aliasing_pairs.size() > 1) {
        if (absl::c_any_of(in_place_pairs, [&](const auto& existing) {
              return existing.second == pair.first &&
                     existing.first.operand_number == pair.second.first &&
                     existing.first.operand_index == pair.second.second;
            })) {
          continue;
        }
      }
      in_place_pairs.push_back(
          {HloOperandIndex{pair.second.first, pair.second.second}, pair.first});
    }
    return in_place_pairs;
  }

  using ClaimedOperandSet =
      absl::flat_hash_set<ShapeIndex, ShapeIndexHash, ShapeIndexEq>;
  using ExplicitOutputMap =
      absl::flat_hash_map<ShapeIndexView, std::optional<HloOperandIndex>>;

  // Lockstep DFS over (out_shape, op_shape). Returns true iff the subtree
  // matches recursively in structure/arity and leaf kinds with no descendant
  // output override or claimed operand node.
  auto expand_tuple_entry =
      [&](const ShapeIndex& output_shape_index, int64_t operand_index,
          const ShapeIndex& operand_shape_index,
          const ExplicitOutputMap* explicit_output_mappings,
          const ClaimedOperandSet* descendant_claimed_operands,
          std::vector<ShapeIndex>* claimed_roots_out) -> bool {
    const Shape& output_subshape =
        ShapeUtil::GetSubshape(user->shape(), output_shape_index);
    const Shape& operand_subshape = ShapeUtil::GetSubshape(
        user->operand(operand_index)->shape(), operand_shape_index);
    ShapeIndex cur_out = output_shape_index;
    ShapeIndex cur_op = operand_shape_index;

    auto dfs = [&](auto&& self, const Shape& out_shape,
                   const Shape& op_shape) -> bool {
      if (cur_out.size() > output_shape_index.size() &&
          explicit_output_mappings != nullptr) {
        if (auto it = explicit_output_mappings->find(ShapeIndexView(cur_out));
            it != explicit_output_mappings->end()) {
          return it->second.has_value() &&
                 it->second->operand_number == operand_index &&
                 it->second->operand_index == cur_op;
        }
      }
      if (descendant_claimed_operands != nullptr &&
          descendant_claimed_operands->contains(ShapeIndexView(cur_op))) {
        return false;
      }
      if (!HasCompatibleLeafOrTupleKind(op_shape, out_shape)) {
        return false;
      }
      if (!out_shape.IsTuple()) {
        if (claimed_roots_out != nullptr) {
          claimed_roots_out->push_back(cur_op);
        }
        if (include_tuple_pairs ||
            (!out_shape.IsOpaque() && !out_shape.IsToken())) {
          in_place_pairs.push_back(
              {HloOperandIndex{operand_index, cur_op}, cur_out});
        }
        return true;
      }

      const size_t out_count = out_shape.tuple_shapes().size();
      const size_t op_count = op_shape.tuple_shapes().size();
      bool all_children_intact = (out_count == op_count);
      const size_t min_count = std::min(out_count, op_count);
      const size_t saved_claimed_size =
          claimed_roots_out != nullptr ? claimed_roots_out->size() : 0;
      for (size_t i = 0; i < min_count; ++i) {
        cur_out.push_back(static_cast<int64_t>(i));
        cur_op.push_back(static_cast<int64_t>(i));
        const bool child_intact =
            self(self, out_shape.tuple_shapes(i), op_shape.tuple_shapes(i));
        cur_out.pop_back();
        cur_op.pop_back();
        all_children_intact &= child_intact;
      }
      if (all_children_intact) {
        if (claimed_roots_out != nullptr) {
          claimed_roots_out->resize(saved_claimed_size);
          claimed_roots_out->push_back(cur_op);
        }
        if (include_tuple_pairs) {
          in_place_pairs.push_back(
              {HloOperandIndex{operand_index, cur_op}, cur_out});
        }
      }
      return all_children_intact;
    };

    return dfs(dfs, output_subshape, operand_subshape);
  };

  // Single tuple entry fast path: no other entry can override it, so expand
  // directly without allocating override tracking sets.
  if (aliasing_pairs.size() == 1) {
    const auto& pair = aliasing_pairs.front();
    const Shape& output_subshape =
        ShapeUtil::GetSubshape(user->shape(), pair.first);
    const Shape& operand_subshape = ShapeUtil::GetSubshape(
        user->operand(pair.second.first)->shape(), pair.second.second);
    const int64_t reserve_count =
        include_tuple_pairs
            ? std::min(ShapeUtil::SubshapeCount(output_subshape),
                       ShapeUtil::SubshapeCount(operand_subshape))
            : std::min(ShapeUtil::GetLeafCount(output_subshape),
                       ShapeUtil::GetLeafCount(operand_subshape));
    in_place_pairs.reserve(reserve_count);
    expand_tuple_entry(pair.first, pair.second.first, pair.second.second,
                       /*explicit_output_mappings=*/nullptr,
                       /*descendant_claimed_operands=*/nullptr,
                       /*claimed_roots_out=*/nullptr);
    return in_place_pairs;
  }

  // Filter to valid entries, deduplicating exact (output, operand) entries
  // while preserving distinct operands that alias the same output index.
  struct ValidEntry {
    const ShapeIndex* output_index;
    int64_t operand_number;
    const ShapeIndex* operand_index;
    bool is_tuple_pair;
    bool operand_fully_claimed = false;
    ClaimedOperandSet descendant_claimed_operands;
  };
  std::vector<ValidEntry> valid_entries;
  valid_entries.reserve(aliasing_pairs.size());
  absl::flat_hash_set<AliasEntryView> seen_entries;
  seen_entries.reserve(aliasing_pairs.size());

  for (const auto& pair : aliasing_pairs) {
    if (!is_valid_entry(pair)) {
      continue;
    }
    if (!seen_entries
             .insert(AliasEntryView{pair.first, pair.second.first,
                                    pair.second.second})
             .second) {
      continue;
    }
    const int64_t operand_index = pair.second.first;
    const ShapeIndex& operand_shape_index = pair.second.second;
    const bool is_tuple_pair =
        ShapeUtil::GetSubshape(user->shape(), pair.first).IsTuple() &&
        ShapeUtil::GetSubshape(user->operand(operand_index)->shape(),
                               operand_shape_index)
            .IsTuple();
    valid_entries.push_back(
        {&pair.first, operand_index, &operand_shape_index, is_tuple_pair});
  }

  // Process deepest output indices first so each tuple entry sees only the
  // operand subshapes actually claimed by its strict descendant overrides and
  // the final intact mapping for every strict descendant output index.
  absl::c_stable_sort(valid_entries,
                      [](const ValidEntry& a, const ValidEntry& b) {
                        return a.output_index->size() > b.output_index->size();
                      });

  absl::flat_hash_map<ShapeIndexView, absl::InlinedVector<size_t, 1>>
      tuple_entries_by_output;
  for (size_t i = 0; i < valid_entries.size(); ++i) {
    if (valid_entries[i].is_tuple_pair) {
      tuple_entries_by_output[*valid_entries[i].output_index].push_back(i);
    }
  }

  auto record_claimed_for_ancestors =
      [&](const absl::InlinedVector<size_t, 2>& matching_ancestors,
          ShapeIndexView claimed_op) {
        for (size_t anc_idx : matching_ancestors) {
          ValidEntry& anc = valid_entries[anc_idx];
          if (anc.operand_fully_claimed) {
            continue;
          }
          const ShapeIndexView anc_op(*anc.operand_index);
          if (IsShapeIndexPrefix(claimed_op, anc_op)) {
            anc.operand_fully_claimed = true;
            anc.descendant_claimed_operands.clear();
          } else if (IsShapeIndexPrefix(anc_op, claimed_op)) {
            anc.descendant_claimed_operands.emplace(claimed_op);
          }
        }
      };

  ExplicitOutputMap explicit_output_mappings;
  explicit_output_mappings.reserve(valid_entries.size());
  auto record_explicit_output_result =
      [&](ShapeIndexView out_idx, std::optional<HloOperandIndex> intact_op) {
        auto [it, inserted] =
            explicit_output_mappings.try_emplace(out_idx, intact_op);
        if (!inserted) {
          it->second = std::nullopt;
        }
      };

  in_place_pairs.reserve(valid_entries.size());
  std::vector<ShapeIndex> claimed_roots;
  for (size_t entry_idx = 0; entry_idx < valid_entries.size(); ++entry_idx) {
    const ValidEntry& entry = valid_entries[entry_idx];
    const ShapeIndex& output_shape_index = *entry.output_index;
    const int64_t operand_index = entry.operand_number;
    const ShapeIndex& operand_shape_index = *entry.operand_index;

    // Precompute strict ancestor tuple entries sharing `operand_index` with
    // overlapping operand subtrees once per entry rather than per leaf.
    absl::InlinedVector<size_t, 2> matching_ancestors;
    for (size_t len = 0; len < output_shape_index.size(); ++len) {
      auto it = tuple_entries_by_output.find(
          ShapeIndexView(output_shape_index.data(), len));
      if (it == tuple_entries_by_output.end()) {
        continue;
      }
      for (size_t anc_idx : it->second) {
        const ValidEntry& anc = valid_entries[anc_idx];
        if (anc.operand_fully_claimed || anc.operand_number != operand_index) {
          continue;
        }
        const ShapeIndexView anc_op(*anc.operand_index);
        const ShapeIndexView entry_op(operand_shape_index);
        if (IsShapeIndexPrefix(anc_op, entry_op) ||
            IsShapeIndexPrefix(entry_op, anc_op)) {
          matching_ancestors.push_back(anc_idx);
        }
      }
    }

    if (!entry.is_tuple_pair) {
      record_claimed_for_ancestors(matching_ancestors, operand_shape_index);
      const Shape& output_subshape =
          ShapeUtil::GetSubshape(user->shape(), output_shape_index);
      const Shape& operand_subshape = ShapeUtil::GetSubshape(
          user->operand(operand_index)->shape(), operand_shape_index);
      const bool compatible =
          HasCompatibleLeafOrTupleKind(operand_subshape, output_subshape);
      record_explicit_output_result(
          output_shape_index,
          compatible ? std::optional<HloOperandIndex>(
                           HloOperandIndex{operand_index, operand_shape_index})
                     : std::nullopt);
      in_place_pairs.push_back(
          {HloOperandIndex{operand_index, operand_shape_index},
           output_shape_index});
      continue;
    }

    if (entry.operand_fully_claimed) {
      record_explicit_output_result(output_shape_index, std::nullopt);
      continue;
    }

    claimed_roots.clear();
    const bool intact = expand_tuple_entry(
        output_shape_index, operand_index, operand_shape_index,
        &explicit_output_mappings,
        entry.descendant_claimed_operands.empty()
            ? nullptr
            : &entry.descendant_claimed_operands,
        matching_ancestors.empty() ? nullptr : &claimed_roots);
    record_explicit_output_result(
        output_shape_index,
        intact ? std::optional<HloOperandIndex>(
                     HloOperandIndex{operand_index, operand_shape_index})
               : std::nullopt);
    for (const ShapeIndex& claimed_op : claimed_roots) {
      record_claimed_for_ancestors(matching_ancestors, claimed_op);
    }
  }
  return in_place_pairs;
}

}  // namespace

bool AliasInfo::MustAlias(const HloInstruction* operand,
                          const ShapeIndex& operand_index,
                          const HloInstruction* user,
                          const ShapeIndex& user_index) const {
  if (operand == nullptr || user == nullptr) {
    return false;
  }
  bool include_tuple_pairs = false;
  if (user->opcode() == HloOpcode::kCustomCall &&
      ShapeUtil::IndexIsValid(user->shape(), user_index)) {
    const Shape& user_subshape =
        ShapeUtil::GetSubshape(user->shape(), user_index);
    include_tuple_pairs = user_subshape.IsTuple() || user_subshape.IsOpaque() ||
                          user_subshape.IsToken();
  }
  for (const auto& [hlo_operand_index, user_shape_index] :
       GetInPlaceInputOutputPairsImpl(user, include_tuple_pairs)) {
    if (user->operand(hlo_operand_index.operand_number) == operand &&
        hlo_operand_index.operand_index == operand_index &&
        user_shape_index == user_index) {
      return true;
    }
  }
  return false;
}

std::vector<std::pair<HloOperandIndex, ShapeIndex>>
AliasInfo::GetInPlaceInputOutputPairs(const HloInstruction* user) const {
  return GetInPlaceInputOutputPairsImpl(user, /*include_tuple_pairs=*/false);
}

std::vector<std::pair<HloOperandIndex, ShapeIndex>>
AliasInfo::GetInPlaceInputOutputPairsImpl(const HloInstruction* user,
                                          bool include_tuple_pairs) const {
  if (std::optional<std::vector<std::pair<HloOperandIndex, ShapeIndex>>> hint =
          GetNonDefaultInPlaceInputOutputPairs(user)) {
    return *hint;
  }

  if (IsDefaultInPlaceOperation(user)) {
    int64_t num_in_place_operands = user->operand_count();
    const HloScatterInstruction* scatter = DynCast<HloScatterInstruction>(user);
    if (scatter) {
      num_in_place_operands = scatter->scatter_operand_count();
    } else if (user->opcode() == HloOpcode::kDynamicUpdateSlice) {
      num_in_place_operands = 1;
    }
    // Default handling: one operand shares buffer with single output.
    if (num_in_place_operands == 1) {
      return {{HloOperandIndex{0, {}}, {}}};
    }
    // Default handling: operand i shares buffer with output i.
    std::vector<std::pair<HloOperandIndex, ShapeIndex>> in_place_pairs;
    in_place_pairs.reserve(num_in_place_operands);
    for (int i = 0; i < num_in_place_operands; i++) {
      in_place_pairs.push_back({HloOperandIndex{i, {}}, {i}});
    }
    return in_place_pairs;
  }

  // Ops that require special handling.
  if (user->opcode() == HloOpcode::kCollectivePermute &&
      user->operands().size() == 4) {
    auto cp = Cast<HloCollectivePermuteInstruction>(user);
    if (!cp->inplace()) {
      return {};
    }
    if (user->operand(1)->shape().IsTuple()) {
      std::vector<std::pair<HloOperandIndex, ShapeIndex>> in_place_pairs(
          {{HloOperandIndex{1, {}}, {}}});
      for (int i = 0; i < user->operand(1)->shape().tuple_shapes().size();
           i++) {
        in_place_pairs.push_back({HloOperandIndex{1, {i}}, {i}});
      }
      return in_place_pairs;
    }
    return {{HloOperandIndex{1, {}}, {}}};
  }
  if (user->opcode() == HloOpcode::kCollectivePermuteStart &&
      user->operands().size() == 4) {
    auto cp = Cast<HloCollectivePermuteInstruction>(user);
    if (cp->inplace()) {
      if (user->operand(1)->shape().IsTuple()) {
        std::vector<std::pair<HloOperandIndex, ShapeIndex>> in_place_pairs(
            {{HloOperandIndex{1, {}}, {1}}});
        for (int i = 0; i < user->operand(1)->shape().tuple_shapes().size();
             i++) {
          in_place_pairs.push_back({HloOperandIndex{1, {i}}, {1, i}});
        }
        return in_place_pairs;
      }
      return {{HloOperandIndex{1, {}}, {1}}};
    } else {
      return {};
    }
  }
  if (user->opcode() == HloOpcode::kCall) {
    const auto* callable = Cast<HloCallableInstruction>(user);
    const auto& aliasing_pairs = callable->output_to_operand_aliasing();
    std::vector<std::pair<HloOperandIndex, ShapeIndex>> in_place_pairs;
    in_place_pairs.reserve(aliasing_pairs.size());
    for (const auto& pair : aliasing_pairs) {
      in_place_pairs.push_back(
          {HloOperandIndex{pair.second.first, pair.second.second}, pair.first});
    }
    return in_place_pairs;
  }
  if (user->opcode() == HloOpcode::kCustomCall) {
    return GetCustomCallInPlaceInputOutputPairs(
        Cast<HloCustomCallInstruction>(user), include_tuple_pairs);
  }
  if (user->opcode() == HloOpcode::kFusion) {
    const HloFusionInstruction* fusion = Cast<HloFusionInstruction>(user);
    const auto& aliasing_pairs = fusion->output_to_operand_aliasing();
    // WARNING: The users of fusion's output_to_operand_aliasing should be aware
    // that the annotated output-operand-aliasing pairs should not conflict with
    // those discovered by GetFusionInstructionInPlaceInputOutputPairs.
    // TODO (b/259460539): Make sure the annotated and discovered pairs do not
    // conflict (possibly through implementing a new pass)
    auto in_place_pairs = GetFusionInstructionInPlaceInputOutputPairs(fusion);
    if (!aliasing_pairs.empty()) {
      for (const auto& pair : aliasing_pairs) {
        ShapeIndex output_shape_index = pair.first;
        int64_t operand_index = pair.second.first;
        ShapeIndex operand_shape_index = pair.second.second;
        in_place_pairs.push_back(
            {HloOperandIndex{operand_index, {operand_shape_index}},
             output_shape_index});
      }
    }
    return in_place_pairs;
  }
  if (user->opcode() == HloOpcode::kAsyncStart) {
    const auto& aliasing_pairs =
        Cast<HloAsyncStartInstruction>(user)->output_to_operand_aliasing();
    std::vector<std::pair<HloOperandIndex, ShapeIndex>> in_place_pairs;

    // No operands bound, exit early or no aliasing, exit early.
    if (user->operands().empty() || aliasing_pairs.empty()) {
      return in_place_pairs;
    }

    in_place_pairs.reserve(aliasing_pairs.size());
    const Shape& async_shape = user->shape();
    CHECK(async_shape.IsTuple());
    CHECK_GE(ShapeUtil::TupleElementCount(async_shape), 2);
    const Shape& output_subshape = async_shape.tuple_shapes(1);
    for (const auto& pair : aliasing_pairs) {
      ShapeIndex output_shape_index = pair.first;
      int64_t operand_index = pair.second.first;
      ShapeIndex operand_shape_index = pair.second.second;

      // TODO(phui): Move this to verifier.
      CHECK(!output_shape_index.empty())
          << "output_shape_index should not be empty, it should not alias with "
             "the whole output tuple!";

      // Aliasing is for output_subshape, but output_subshape is not bound yet.
      if (output_shape_index[0] == 1 &&
          (output_subshape.IsTuple() &&
           output_subshape.tuple_shapes().empty())) {
        VLOG(1) << "aliasing config for output_subshape, but it is not bound "
                   "yet";
        continue;
      }

      if (!ShapeUtil::IndexIsValid(async_shape, output_shape_index)) {
        VLOG(1) << "output_shape_index (`" << output_shape_index.ToString()
                << "`) in aliasing config for async operations invalid "
                   "and ignored, reason:\n"
                << "it may not be bound yet";
        continue;
      }

      // This operand is not bound yet.
      if (operand_index >= user->operands().size()) {
        continue;
      }

      // TODO(phui): Move this to verifier.
      CHECK(ShapeUtil::IndexIsValid(user->operand(operand_index)->shape(),
                                    operand_shape_index));

      in_place_pairs.push_back(
          {HloOperandIndex{operand_index, {operand_shape_index}},
           output_shape_index});
    }
    return in_place_pairs;
  }

  if (user->opcode() == HloOpcode::kAsyncUpdate) {
    std::vector<std::pair<HloOperandIndex, ShapeIndex>> in_place_pairs;
    const Shape& async_shape = user->shape();
    CHECK(async_shape.IsTuple());
    CHECK_GE(ShapeUtil::TupleElementCount(async_shape), 2);
    const Shape& input_subshape = async_shape.tuple_shapes(0);
    CHECK(input_subshape.IsTuple());
    const Shape& output_subshape = async_shape.tuple_shapes(1);

    CHECK_GE(user->operand_count(), 1);

    // Add the aliasing pairs on the async-update.
    const auto& update_aliasing_pairs =
        Cast<HloAsyncUpdateInstruction>(user)->output_to_operand_aliasing();
    in_place_pairs.reserve(update_aliasing_pairs.size());
    for (const auto& pair : update_aliasing_pairs) {
      ShapeIndex output_shape_index = pair.first;
      int64_t operand_index = pair.second.first;
      ShapeIndex operand_shape_index = pair.second.second;
      in_place_pairs.push_back(
          {HloOperandIndex{operand_index, {operand_shape_index}},
           output_shape_index});
    }

    // When an async-update crosses a while loop boundary, async_chain_start()
    // may be null or outside the current scope. Safely return if unavailable.
    const HloInstruction* start = user->async_chain_start();
    if (start == nullptr || start->opcode() != HloOpcode::kAsyncStart) {
      return in_place_pairs;
    }
    const HloAsyncStartInstruction* async_start_inst =
        DynCast<HloAsyncStartInstruction>(start);
    if (async_start_inst == nullptr) {
      return in_place_pairs;
    }
    const auto& start_aliasing_pairs =
        Cast<HloAsyncStartInstruction>(start)->output_to_operand_aliasing();

    if (user->operand_count() == 1 || start_aliasing_pairs.empty()) {
      return in_place_pairs;
    }

    // Verify the chain operand is a valid async instruction with a reachable
    // start before retrieving its bound operands.
    const HloInstruction* op0 = user->operand(0);
    const HloAsyncInstruction* prev_async =
        (op0 != nullptr) ? DynCast<HloAsyncInstruction>(op0) : nullptr;
    if (prev_async == nullptr || prev_async->async_chain_start() == nullptr ||
        DynCast<HloAsyncStartInstruction>(prev_async->async_chain_start()) ==
            nullptr) {
      return in_place_pairs;
    }

    // Retrieve the aliasing pairs from the async-start.
    std::vector<const HloInstruction*> prev_bound_operands =
        hlo_instruction_utils::async::GetAsyncBoundOperands(prev_async);

    for (const auto& pair : start_aliasing_pairs) {
      ShapeIndex output_shape_index = pair.first;
      int64_t logical_operand_index = pair.second.first;
      ShapeIndex operand_shape_index = pair.second.second;

      // TODO(phui): Move this to verifier.
      CHECK(!output_shape_index.empty())
          << "output_shape_index should not be empty, it should not alias with "
             "the whole output tuple!";

      // Aliasing is for output_subshape, but output_subshape is not bound yet.
      if (output_shape_index[0] == 1 &&
          (output_subshape.IsTuple() &&
           output_subshape.tuple_shapes().empty())) {
        VLOG(1) << "aliasing config for output_subshape, but it is not bound "
                   "yet";
        continue;
      }

      if (!ShapeUtil::IndexIsValid(async_shape, output_shape_index)) {
        VLOG(1) << "output_shape_index (`" << output_shape_index.ToString()
                << "`) in aliasing config for async operations invalid "
                   "and ignored, reason:\n"
                << "it may not be bound yet";
        continue;
      }

      // The operand index for this async-update instruction.
      int64_t operand_index =
          logical_operand_index - prev_bound_operands.size() + 1;

      if (operand_index <= 0 || operand_index >= user->operand_count()) {
        // This operand is already bound or not bound yet, having been handled
        // in the previous ones or to be handled in the next ones.
        continue;
      }

      // TODO(phui): Move this to verifier.
      CHECK(ShapeUtil::IndexIsValid(user->operand(operand_index)->shape(),
                                    operand_shape_index));

      in_place_pairs.push_back(
          {HloOperandIndex{operand_index, {operand_shape_index}},
           output_shape_index});
    }

    return in_place_pairs;
  }

  if (user->opcode() == HloOpcode::kAsyncDone) {
    std::vector<std::pair<HloOperandIndex, ShapeIndex>> in_place_pairs;
    const Shape& prev_shape = user->operand(0)->shape();
    CHECK(prev_shape.IsTuple());
    CHECK_GE(ShapeUtil::TupleElementCount(prev_shape), 2);
    const Shape& prev_input_subshape = prev_shape.tuple_shapes(0);
    CHECK(prev_input_subshape.IsTuple());

    // Additional logic for late-bound result-to-parameter aliasing:
    const HloInstruction* start = user->async_chain_start();
    CHECK_EQ(start->opcode(), HloOpcode::kAsyncStart);
    const auto& aliasing_pairs =
        Cast<HloAsyncStartInstruction>(start)->output_to_operand_aliasing();

    for (const auto& pair : aliasing_pairs) {
      const ShapeIndex& start_output_index = pair.first;
      int64_t logical_param_number = pair.second.first;
      const ShapeIndex& param_subindex = pair.second.second;

      // We only care about result-to-parameter aliasing.
      if (!start_output_index.empty() && start_output_index[0] == 1) {
        ShapeIndex result_subindex(start_output_index.begin() + 1,
                                   start_output_index.end());
        if (!ShapeUtil::IndexIsValid(user->shape(), result_subindex)) {
          continue;
        }

        // Alias async-done output at {result_subindex}
        // with async-done operand 0 (the chain) at
        // {0, logical_param, param_subindex}.
        ShapeIndex chain_index = {0, logical_param_number};
        chain_index.insert(chain_index.end(), param_subindex.begin(),
                           param_subindex.end());

        in_place_pairs.push_back(
            {HloOperandIndex{0, chain_index}, result_subindex});
      } else {
        // TODO(phui): move this to verifier.
        LOG(INFO)
            << "output_index (`" << start_output_index.ToString()
            << "`) in aliasing config for async operations invalid "
               "and ignored, reason:\n"
            << "it should be an non-empty index pointing to output subshape "
               "({1,...})";
      }
    }
    return in_place_pairs;
  }
  if (user->opcode() == HloOpcode::kSetDimensionSize) {
    int64_t dimension = user->dimension();
    std::vector<std::pair<HloOperandIndex, ShapeIndex>> in_place_pairs;
    if (user->shape().is_dynamic_dimension(dimension) ==
        user->shape().is_dynamic_dimension(dimension)) {
      in_place_pairs.push_back({HloOperandIndex{0, {}}, {}});
    }
    return in_place_pairs;
  }
  if (user->opcode() == HloOpcode::kRaggedAllToAll) {
    return {{HloOperandIndex{1, {}}, {}}};
  }
  return {};
}

std::pair<const HloInstruction*, ShapeIndex> AliasInfo::FollowNoOpIndirection(
    const HloInstruction* instruction, ShapeIndex operand_index) const {
  while (operand_index.empty() && IsNoOpForAliasAnalysis(instruction)) {
    instruction = instruction->operand(0);
  }
  return {instruction, operand_index};
}

std::pair<const HloInstruction*, ShapeIndex> FollowTupleIndirection(
    const HloInstruction* instruction, ShapeIndex operand_index) {
  while (instruction->opcode() == HloOpcode::kTuple && !operand_index.empty()) {
    instruction = instruction->operand(operand_index.front());
    operand_index.pop_front();
  }
  while (instruction->opcode() == HloOpcode::kGetTupleElement) {
    operand_index.push_front(instruction->tuple_index());
    instruction = instruction->operand(0);
  }

  return {instruction, operand_index};
}

bool IsMatchingInPlaceDusReadSlice(const HloInstruction* slice,
                                   const HloInstruction* base_inst,
                                   const HloInstruction* dus,
                                   bool ignore_layout) {
  Shape::Equal shape_eq = Shape::Equal().IgnoreElementType();
  if (ignore_layout) {
    shape_eq.IgnoreLayout();
  }
  if (dus->opcode() != HloOpcode::kDynamicUpdateSlice ||
      slice->operand_count() == 0 || slice->operand(0) != base_inst ||
      slice->OperandIndices(base_inst).size() != 1 ||
      !shape_eq(base_inst->shape(), dus->operand(0)->shape()) ||
      !shape_eq(slice->shape(), dus->operand(1)->shape())) {
    return false;
  }
  if (slice->opcode() == HloOpcode::kDynamicSlice) {
    if (ShapeUtil::IsEffectiveScalar(slice->shape())) {
      return true;
    }
    if (dus->operand_count() != slice->operand_count() + 1) {
      return false;
    }
    for (int64_t i = 1; i < slice->operand_count(); ++i) {
      if (slice->operand(i) != dus->operand(i + 1)) {
        return false;
      }
    }
    return true;
  }
  if (slice->opcode() == HloOpcode::kSlice) {
    if (!absl::c_all_of(slice->slice_strides(),
                        [](int64_t stride) { return stride == 1; })) {
      return false;
    }
    if (ShapeUtil::IsEffectiveScalar(slice->shape())) {
      return true;
    }
    const int64_t rank = slice->shape().dimensions().size();
    if (dus->operand_count() != rank + 2) {
      return false;
    }
    for (int64_t d = 0; d < rank; ++d) {
      if (dus->operand(0)->shape().is_dynamic_dimension(d) ||
          dus->operand(1)->shape().is_dynamic_dimension(d)) {
        return false;
      }
      const HloInstruction* dus_idx = dus->operand(d + 2);
      if (dus_idx->opcode() != HloOpcode::kConstant ||
          !ShapeUtil::IsEffectiveScalar(dus_idx->shape())) {
        return false;
      }
      std::optional<int64_t> idx_val = dus_idx->literal().GetFirstInteger();
      if (!idx_val.has_value()) {
        return false;
      }
      const int64_t max_start = dus->operand(0)->shape().dimensions(d) -
                                dus->operand(1)->shape().dimensions(d);
      if (max_start < 0) {
        return false;
      }
      const int64_t clamped_start = std::clamp(*idx_val, int64_t{0}, max_start);
      if (clamped_start != slice->slice_starts(d)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

}  // namespace xla
