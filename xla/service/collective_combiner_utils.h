/* Copyright 2021 The OpenXLA Authors.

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

#ifndef XLA_SERVICE_COLLECTIVE_COMBINER_UTILS_H_
#define XLA_SERVICE_COLLECTIVE_COMBINER_UTILS_H_

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/errors.h"
#include "xla/xla_data.pb.h"

namespace xla {

// Returns the most frequent all-gather dim if it can be a valid gather dim
// for all shapes involved, else returns 0.
int64_t FindMostFrequentGatherDim(absl::Span<HloInstruction* const> to_combine);

// Merges frontend_attributes from all instructions, deduplicating keys.
// When two instructions have the same key with different values, the values
// are joined with a comma.
FrontendAttributes MergeFrontendAttributes(
    absl::Span<HloInstruction* const> to_combine);

// Merges metadata from all instructions. Uses the first instruction's metadata
// as a base, then extends source_line/source_end_line to cover all instructions
// from the same source file, and joins distinct op_names with commas.
OpMetadata MergeMetadata(absl::Span<HloInstruction* const> to_combine);

// Returns the longest common prefix shared by all `names`, trimmed back to the
// last '/' so a path component is never split. Returns "" when the names share
// no leading component. Used both to elide a shared op_name prefix when merging
// collectives and when reporting on a set of related collectives.
std::string CommonOpNamePrefix(absl::Span<const std::string> names);

// Combines instructions with matching keys together.
//
// Instructions are combined in topological post-order.
//
// `key_fn` should return equal keys for two instructions that might be combined
// together. Instructions will be combined until the threshold for output byte
// size or instruction count is reached.
template <typename K>
absl::StatusOr<bool> CombineInstructionsByKey(
    HloComputation* computation,
    absl::FunctionRef<std::optional<K>(const HloInstruction*)> key_fn,
    absl::FunctionRef<absl::Status(absl::Span<HloInstruction* const>)>
        combine_fn,
    int64_t combine_threshold_bytes, int64_t combine_threshold_count) {
  // Cache keys for each instruction and build sets of instructions with the
  // same key that might be combined together.
  absl::flat_hash_map<HloInstruction*, K> keys;
  absl::flat_hash_map<K, absl::flat_hash_set<HloInstruction*>> groups;
  int64_t num_combinable_groups = 0;

  for (HloInstruction* instruction : computation->instructions()) {
    std::optional<K> key = key_fn(instruction);
    if (key) {
      keys.insert({instruction, *key});
      auto& group_set = groups[*key];
      group_set.insert(instruction);
      if (group_set.size() == 2) {
        ++num_combinable_groups;
      }
    }
  }

  if (num_combinable_groups == 0) {
    return false;
  }

  auto erase_key = [&](auto key_it) {
    HloInstruction* inst = key_it->first;
    auto group_it = groups.find(key_it->second);
    if (group_it != groups.end()) {
      const bool was_combinable = group_it->second.size() > 1;
      group_it->second.erase(inst);
      if (was_combinable && group_it->second.size() <= 1) {
        --num_combinable_groups;
      }
    }
    keys.erase(key_it);
  };

  bool changed = false;
  // Only a combine can change the graph, so the reachability map and the post
  // order stay valid until then. A null map means they have to be rebuilt.
  // Collective (depth, height) for remaining keys stays valid across combines
  // whenever all instructions in a combined group share identical (depth,
  // height) and have no control dependencies.
  std::unique_ptr<HloReachabilityMap> reachability;
  std::vector<HloInstruction*> post_order;
  absl::flat_hash_map<const HloInstruction*, std::pair<int32_t, int32_t>>
      key_depth_height;
  bool depth_height_valid = false;

  auto is_collective_opcode = [](const HloInstruction* inst) {
    HloOpcode op = inst->opcode();
    if (op == HloOpcode::kAsyncStart) {
      op = inst->async_wrapped_opcode();
    }
    switch (op) {
      case HloOpcode::kAllGather:
      case HloOpcode::kAllGatherStart:
      case HloOpcode::kAllReduce:
      case HloOpcode::kAllReduceStart:
      case HloOpcode::kAllToAll:
      case HloOpcode::kCollectiveBroadcast:
      case HloOpcode::kCollectivePermute:
      case HloOpcode::kCollectivePermuteStart:
      case HloOpcode::kCollectiveReduce:
      case HloOpcode::kRaggedAllToAll:
      case HloOpcode::kReduceScatter:
        return true;
      default:
        return false;
    }
  };

  // Keys are removed after the instruction is combined (or never will be).
  while (num_combinable_groups > 0) {
    std::vector<HloInstruction*> to_combine;
    int64_t to_combine_bytes = 0;
    int32_t group_min_depth = 0;
    int32_t group_max_depth = 0;
    int32_t group_min_height = 0;
    int32_t group_max_height = 0;
    bool all_collective_opcodes = true;
    bool any_control_deps = false;
    absl::flat_hash_set<HloInstruction*>* group = nullptr;

    // Recompute reachability after every combine group because we can't
    // maintain a cross group topological order to be able to rely on the
    // transitive dependencies to detect cycles.
    if (reachability == nullptr) {
      reachability = HloReachabilityMap::Build(computation);
      post_order = computation->MakeInstructionPostOrder();
      if (!depth_height_valid) {
        const int32_t n = static_cast<int32_t>(post_order.size());
        absl::flat_hash_map<const HloInstruction*, int32_t> inst_to_idx;
        inst_to_idx.reserve(n);
        std::vector<uint8_t> is_coll(n, 0);
        std::vector<int32_t> key_indices;
        key_indices.reserve(keys.size());
        for (int32_t i = 0; i < n; ++i) {
          const HloInstruction* inst = post_order[i];
          inst_to_idx.emplace(inst, i);
          const bool in_keys = keys.contains(inst);
          if (in_keys) {
            key_indices.push_back(i);
          }
          if (in_keys || is_collective_opcode(inst)) {
            is_coll[i] = 1;
          }
        }
        std::vector<int32_t> depth(n, 0);
        std::vector<int32_t> edge_offsets;
        edge_offsets.reserve(n + 1);
        std::vector<int32_t> edge_preds;
        edge_preds.reserve(n * 2);
        for (int32_t i = 0; i < n; ++i) {
          edge_offsets.push_back(static_cast<int32_t>(edge_preds.size()));
          const HloInstruction* inst = post_order[i];
          int32_t d = 0;
          auto consider_pred = [&](const HloInstruction* pred) {
            auto pred_it = inst_to_idx.find(pred);
            if (pred_it != inst_to_idx.end()) {
              const int32_t p = pred_it->second;
              edge_preds.push_back(p);
              d = std::max(d, depth[p] + static_cast<int32_t>(is_coll[p]));
            }
          };
          for (const HloInstruction* operand : inst->operands()) {
            consider_pred(operand);
          }
          for (const HloInstruction* pred : inst->control_predecessors()) {
            consider_pred(pred);
          }
          depth[i] = d;
        }
        edge_offsets.push_back(static_cast<int32_t>(edge_preds.size()));

        std::vector<int32_t> height(n, 0);
        for (int32_t i = n - 1; i >= 0; --i) {
          const int32_t contrib = height[i] + static_cast<int32_t>(is_coll[i]);
          for (int32_t e = edge_offsets[i]; e < edge_offsets[i + 1]; ++e) {
            const int32_t p = edge_preds[e];
            if (contrib > height[p]) {
              height[p] = contrib;
            }
          }
        }

        key_depth_height.clear();
        key_depth_height.reserve(key_indices.size());
        for (const int32_t idx : key_indices) {
          key_depth_height.emplace(post_order[idx],
                                   std::make_pair(depth[idx], height[idx]));
        }
        depth_height_valid = true;
      }
    }

    for (HloInstruction* instruction : post_order) {
      auto it = keys.find(instruction);
      if (it == keys.end()) continue;

      // If this is the first instruction, set the active group (skipping
      // singleton groups that cannot combine with anything).
      if (to_combine.empty()) {
        auto& cand_group = groups.find(it->second)->second;
        if (cand_group.size() <= 1) {
          erase_key(it);
          continue;
        }
        group = &cand_group;
      }

      // Check instruction is in the active group.
      if (!group->contains(instruction)) {
        continue;
      }

      VLOG(1) << "Considering HLO " << instruction->ToString()
              << " with current set size of " << to_combine_bytes
              << " and current operand count of " << to_combine.size();

      // We do not handle ops that have more than one operand since that is
      // simpler and this pass is the only way to generate such ops.
      if (instruction->opcode() != HloOpcode::kAsyncStart &&
          instruction->operands().size() != 1) {
        VLOG(1) << "Skipping due to " << instruction->operands().size()
                << " operands";
        erase_key(it);
        continue;
      }

      TF_RET_CHECK(instruction->opcode() == HloOpcode::kAsyncStart ||
                   instruction->shape().IsArray());
      int64_t instruction_bytes =
          instruction->opcode() == HloOpcode::kAsyncStart
              ? ShapeUtil::ByteSizeOf(instruction->async_chain_done()->shape())
              : ShapeUtil::ByteSizeOf(instruction->shape());

      // If the instruction is greater than the threshold, then we can never
      // combine it with anything.
      if (instruction_bytes > combine_threshold_bytes) {
        VLOG(1) << "Size " << instruction_bytes << " above threshold.";
        erase_key(it);
        continue;
      }

      if (to_combine_bytes > combine_threshold_bytes - instruction_bytes) {
        VLOG(1) << "Combined size threshold exceeded.";
        break;
      }

      // We can't combine dependent instructions.
      bool is_reachable =
          absl::c_any_of(to_combine, [&](HloInstruction* to_combine_inst) {
            // We don't need a call to IsConnected() here because we iterate
            // through instructions in topological order, which implies that
            // IsReachable(instruction, to_combine_inst) would return false.
            bool reachable =
                reachability->IsReachable(to_combine_inst, instruction);
            if (reachable) {
              VLOG(2) << "<< Instruction {" << instruction->ToShortString()
                      << "} is reachable from {"
                      << to_combine_inst->ToShortString() << "}";
            }
            return reachable;
          });
      if (is_reachable) {
        VLOG(1) << "Instruction is reachable, skipping.";
        if (computation->parent()
                ->config()
                .debug_options()
                .xla_enable_enzyme_comms_opt()) {
          continue;
        }
        break;
      }

      // Avoid combining a deeper/later instruction from one parallel branch
      // with a shallower/earlier instruction from another independent branch
      // (when DFS post-order visits one branch to completion before starting
      // the next). Such a combine creates an artificial cross-branch dependency
      // that strictly lengthens the collective critical path and serializes
      // independent branches.
      const auto [inst_depth, inst_height] = key_depth_height.at(instruction);
      if (!to_combine.empty() && inst_depth < group_max_depth &&
          inst_height > group_max_height) {
        VLOG(1) << "Instruction " << instruction->ToShortString()
                << " (depth=" << inst_depth << ", height=" << inst_height
                << ") would serialize across independent branches with group "
                   "(depth="
                << group_max_depth << ", height=" << group_max_height
                << "), skipping.";
        if (computation->parent()
                ->config()
                .debug_options()
                .xla_enable_enzyme_comms_opt()) {
          continue;
        }
        break;
      }

      VLOG(1) << "Adding instruction to set.";
      if (to_combine.empty()) {
        group_min_depth = group_max_depth = inst_depth;
        group_min_height = group_max_height = inst_height;
      } else {
        group_min_depth = std::min(group_min_depth, inst_depth);
        group_max_depth = std::max(group_max_depth, inst_depth);
        group_min_height = std::min(group_min_height, inst_height);
        group_max_height = std::max(group_max_height, inst_height);
      }
      all_collective_opcodes &= is_collective_opcode(instruction);
      any_control_deps |= instruction->HasControlDependencies();
      to_combine.push_back(instruction);
      to_combine_bytes += instruction_bytes;
      erase_key(it);

      if (to_combine.size() >= combine_threshold_count) {
        VLOG(1) << "Combined count threshold reached.";
        break;
      }
    }

    if (to_combine.size() > 1) {
      ABSL_RETURN_IF_ERROR(combine_fn(to_combine));
      changed = true;
      // Free the stale map now, so that it is gone before the next one is
      // built.
      reachability.reset();
      if (!all_collective_opcodes || any_control_deps ||
          group_min_depth != group_max_depth ||
          group_min_height != group_max_height) {
        depth_height_valid = false;
      }
    }
  }

  return changed;
}

}  // namespace xla

#endif  // XLA_SERVICE_COLLECTIVE_COMBINER_UTILS_H_
