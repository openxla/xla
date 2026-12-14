/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/collectives/all_gather_combiner.h"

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
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_combiner_annotator.h"
#include "xla/backends/gpu/hlo/transforms/collectives/gpu_collective_combiner_utils.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/collectives/all_gather_combiner.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/shape_util.h"

namespace xla::gpu {
namespace {

std::optional<AllGatherCombiner::GroupKey> DefaultCombinerKey(
    const HloInstruction* instruction, bool combine_by_dim,
    bool combine_different_dtypes) {
  std::optional<AllGatherCombiner::GroupKey> key =
      AllGatherCombiner::CombineKey(instruction, combine_by_dim,
                                    combine_different_dtypes);
  if (!key.has_value()) {
    return std::nullopt;
  }
  // Don't combine pipelined and non-pipelined collectives.
  if (IsPipelinedCollective(*instruction)) {
    absl::StrAppend(&AllGatherCombiner::GetGroupKeyExtraArgs(*key),
                    " pipelined=true");
  }
  AppendFrontendAttributesToCombinerKey(
      instruction, AllGatherCombiner::GetGroupKeyExtraArgs(*key));
  return key;
}

// A combiner key to combine pipelined and synchronous collectives.
std::optional<AllGatherCombiner::GroupKey> CustomCombinerKey(
    const HloInstruction* instruction, bool combine_by_dim,
    bool combine_different_dtypes) {
  std::optional<AllGatherCombiner::GroupKey> key =
      AllGatherCombiner::CombineKey(instruction, combine_by_dim,
                                    combine_different_dtypes);
  if (!key.has_value()) {
    return std::nullopt;
  }
  if (IsPipelinedCollective(*instruction)) {
    absl::StrAppend(&AllGatherCombiner::GetGroupKeyExtraArgs(*key),
                    " pipelined=true");
    AppendFrontendAttributesToCombinerKey(
        instruction, AllGatherCombiner::GetGroupKeyExtraArgs(*key));
    return key;
  }
  if (IsCombinableSyncCollective(*instruction)) {
    absl::StrAppend(&AllGatherCombiner::GetGroupKeyExtraArgs(*key),
                    " sync=true");
    AppendFrontendAttributesToCombinerKey(
        instruction, AllGatherCombiner::GetGroupKeyExtraArgs(*key));
    return key;
  }
  return std::nullopt;
}

// Excludes grouping and control-flow instructions whose operands do not have to
// be live at the exact same kernel execution point.
bool IsEligibleCoConsumer(const HloInstruction* instr) {
  switch (instr->opcode()) {
    case HloOpcode::kTuple:
    case HloOpcode::kCall:
    case HloOpcode::kWhile:
    case HloOpcode::kConditional:
    case HloOpcode::kAsyncStart:
    case HloOpcode::kOptimizationBarrier:
      return false;
    default:
      return true;
  }
}

// Returns the unique non-bitcast consumer of `instruction` when all transitive
// uses (looking through bitcasts) feed the exact same eligible consumer op and
// neither `instruction` nor any intermediate bitcast has control successors.
const HloInstruction* GetUniqueEffectiveConsumer(
    const HloInstruction* instruction) {
  const HloInstruction* root = instruction->parent()->root_instruction();
  const HloInstruction* consumer = nullptr;
  std::vector<const HloInstruction*> worklist = {instruction};
  absl::flat_hash_set<const HloInstruction*> visited = {instruction};
  while (!worklist.empty()) {
    const HloInstruction* curr = worklist.back();
    worklist.pop_back();
    if (curr == root || curr->user_count() == 0 ||
        !curr->control_successors().empty()) {
      return nullptr;
    }
    for (const HloInstruction* user : curr->users()) {
      if (user->opcode() == HloOpcode::kBitcast) {
        if (visited.insert(user).second) {
          worklist.push_back(user);
        }
        continue;
      }
      if (!IsEligibleCoConsumer(user)) {
        return nullptr;
      }
      if (consumer == nullptr) {
        consumer = user;
      } else if (consumer != user) {
        return nullptr;
      }
    }
  }
  return consumer;
}

// Returns true for compute- or communication-heavy producers (GEMMs, convs,
// custom calls, collectives, control flow) whose presence between two sibling
// all-gathers' inputs means one collective could start materially earlier and
// overlap with the heavy work producing the other.
bool IsHeavyProducer(const HloInstruction* instr) {
  switch (instr->opcode()) {
    case HloOpcode::kDot:
    case HloOpcode::kConvolution:
    case HloOpcode::kWhile:
    case HloOpcode::kConditional:
    case HloOpcode::kCall:
      return true;
    case HloOpcode::kCustomCall:
      return !instr->IsCustomCall("AllocateBuffer");
    case HloOpcode::kFusion: {
      if (instr->fusion_kind() != HloInstruction::FusionKind::kCustom) {
        return false;
      }
      return absl::c_any_of(instr->fused_instructions(),
                            [](const HloInstruction* fused) {
                              return fused->opcode() == HloOpcode::kDot ||
                                     fused->opcode() == HloOpcode::kConvolution;
                            });
    }
    default:
      return hlo_query::IsCollectiveCommunicationOp(instr->opcode()) ||
             hlo_query::IsAsyncCollectiveStartOp(instr,
                                                 /*include_send_recv=*/true) ||
             hlo_query::IsAsyncCollectiveDoneOp(instr,
                                                /*include_send_recv=*/true);
  }
}

struct HeavyFrontier {
  static constexpr int64_t kMaxIds = 8;

  int64_t depth = 0;
  absl::InlinedVector<int64_t, kMaxIds> ids;
  bool overflow = false;

  void MergeFrom(int64_t pred_depth, absl::Span<const int64_t> pred_ids,
                 bool pred_overflow) {
    if (pred_depth < depth) {
      return;
    }
    if (pred_depth > depth) {
      depth = pred_depth;
      ids.assign(pred_ids.begin(), pred_ids.end());
      overflow = pred_overflow;
      return;
    }
    overflow |= pred_overflow;
    if (overflow) {
      ids.clear();
      return;
    }
    if (absl::MakeConstSpan(ids) == pred_ids) {
      return;
    }
    ids.insert(ids.end(), pred_ids.begin(), pred_ids.end());
    absl::c_sort(ids);
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (static_cast<int64_t>(ids.size()) > kMaxIds) {
      overflow = true;
      ids.clear();
    }
  }
};

bool ExceedsByteThreshold(absl::Span<HloInstruction* const> insts,
                          int64_t threshold_bytes) {
  int64_t remaining = threshold_bytes;
  for (const HloInstruction* inst : insts) {
    const int64_t inst_bytes = ShapeUtil::ByteSizeOf(inst->shape());
    if (inst_bytes > remaining) {
      return true;
    }
    remaining -= inst_bytes;
  }
  return false;
}

// Combines co-consumed, co-produced sibling all-gathers whose combined size
// exceeds `default_threshold_bytes` (for example, K and V all-gathers from a
// shared QKV projection feeding the same FlashAttention op). Because all
// outputs must already be simultaneously live at the shared consumer and their
// inputs share the same heavy-producer frontier, combining them adds no output
// peak-memory overhead and prevents overlap_limit=1 serialization.
absl::StatusOr<bool> CombineCoConsumedAllGathers(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    int64_t default_threshold_bytes, int64_t combine_threshold_count,
    bool combine_by_dim, bool combine_different_dtypes,
    bool combine_while_loops,
    absl::FunctionRef<absl::Status(absl::Span<HloInstruction* const>)>
        combine_fn) {
  if (default_threshold_bytes <= 0 || combine_threshold_count <= 1) {
    return false;
  }
  if (hlo_query::ContainsLayoutConstrainedCollective(*module,
                                                     HloOpcode::kAllGather)) {
    return false;
  }

  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    if (!combine_while_loops &&
        computation->GetUniqueCaller(HloOpcode::kWhile)) {
      continue;
    }

    absl::flat_hash_map<const HloInstruction*, size_t> consumer_index;
    std::vector<std::vector<HloInstruction*>> consumer_groups;
    absl::flat_hash_map<const HloInstruction*, size_t> inst_consumer;
    for (HloInstruction* inst : computation->instructions()) {
      if (inst->opcode() != HloOpcode::kAllGather ||
          inst->operand_count() != 1 || !inst->shape().IsArray()) {
        continue;
      }
      if (const HloInstruction* consumer = GetUniqueEffectiveConsumer(inst)) {
        auto [it, inserted] =
            consumer_index.emplace(consumer, consumer_groups.size());
        if (inserted) {
          consumer_groups.emplace_back();
        }
        consumer_groups[it->second].push_back(inst);
        inst_consumer.emplace(inst, it->second);
      }
    }

    bool has_large_group = false;
    for (const std::vector<HloInstruction*>& group : consumer_groups) {
      if (group.size() >= 2 &&
          ExceedsByteThreshold(group, default_threshold_bytes)) {
        has_large_group = true;
        break;
      }
    }
    if (!has_large_group) {
      continue;
    }

    const std::vector<HloInstruction*> post_order =
        computation->MakeInstructionPostOrder();
    const int32_t n = static_cast<int32_t>(post_order.size());
    absl::flat_hash_map<const HloInstruction*, int32_t> inst_to_idx;
    inst_to_idx.reserve(n);
    for (int32_t i = 0; i < n; ++i) {
      inst_to_idx.emplace(post_order[i], i);
    }

    std::vector<HeavyFrontier> frontiers(n);
    for (int32_t i = 0; i < n; ++i) {
      const HloInstruction* inst = post_order[i];
      HeavyFrontier& frontier = frontiers[i];
      auto consider_pred = [&](const HloInstruction* pred) {
        auto it = inst_to_idx.find(pred);
        if (it == inst_to_idx.end()) {
          return;
        }
        const HeavyFrontier& pred_frontier = frontiers[it->second];
        if (IsHeavyProducer(pred)) {
          const int64_t pred_id = pred->unique_id();
          frontier.MergeFrom(pred_frontier.depth + 1,
                             absl::MakeConstSpan(&pred_id, 1),
                             /*pred_overflow=*/false);
        } else {
          frontier.MergeFrom(pred_frontier.depth, pred_frontier.ids,
                             pred_frontier.overflow);
        }
      };
      for (const HloInstruction* operand : inst->operands()) {
        consider_pred(operand);
      }
      for (const HloInstruction* pred : inst->control_predecessors()) {
        consider_pred(pred);
      }
    }

    using BucketKey =
        std::tuple<size_t, AllGatherCombiner::GroupKey, int64_t,
                   absl::InlinedVector<int64_t, HeavyFrontier::kMaxIds>>;
    absl::flat_hash_map<BucketKey, size_t> bucket_index;
    std::vector<std::vector<HloInstruction*>> ordered_buckets;
    for (int32_t i = 0; i < n; ++i) {
      HloInstruction* inst = post_order[i];
      auto consumer_it = inst_consumer.find(inst);
      if (consumer_it == inst_consumer.end()) {
        continue;
      }
      if (consumer_groups[consumer_it->second].size() < 2) {
        continue;
      }
      const HeavyFrontier& frontier = frontiers[i];
      if (frontier.overflow) {
        continue;
      }
      std::optional<AllGatherCombiner::GroupKey> base_key =
          DefaultCombinerKey(inst, combine_by_dim, combine_different_dtypes);
      if (!base_key.has_value()) {
        continue;
      }
      BucketKey key{consumer_it->second, std::move(*base_key), frontier.depth,
                    frontier.ids};
      auto [it, inserted] =
          bucket_index.emplace(std::move(key), ordered_buckets.size());
      if (inserted) {
        ordered_buckets.emplace_back();
      }
      ordered_buckets[it->second].push_back(inst);
    }

    std::vector<std::vector<HloInstruction*>> eligible_buckets;
    for (std::vector<HloInstruction*>& bucket : ordered_buckets) {
      if (bucket.size() >= 2 &&
          ExceedsByteThreshold(bucket, default_threshold_bytes)) {
        eligible_buckets.push_back(std::move(bucket));
      }
    }
    if (eligible_buckets.empty()) {
      continue;
    }

    // Every instruction in a bucket has all outgoing data and control edges
    // terminating at the same unique effective consumer C, so every member of
    // the bucket already reaches C. Combining one bucket therefore creates no
    // new transitive reachability paths between instructions outside that
    // bucket and its intermediate bitcasts, so a single reachability map stays
    // valid across all disjoint buckets in this computation.
    std::unique_ptr<HloReachabilityMap> reachability =
        HloReachabilityMap::Build(computation);
    for (const std::vector<HloInstruction*>& bucket : eligible_buckets) {
      std::vector<HloInstruction*> remaining = bucket;
      while (remaining.size() >= 2) {
        std::vector<HloInstruction*> to_combine;
        std::vector<HloInstruction*> next_remaining;
        for (HloInstruction* inst : remaining) {
          if (static_cast<int64_t>(to_combine.size()) <
                  combine_threshold_count &&
              !absl::c_any_of(to_combine, [&](HloInstruction* prev) {
                return reachability->IsReachable(prev, inst);
              })) {
            to_combine.push_back(inst);
          } else {
            next_remaining.push_back(inst);
          }
        }
        if (to_combine.size() >= 2 &&
            ExceedsByteThreshold(to_combine, default_threshold_bytes)) {
          ABSL_RETURN_IF_ERROR(combine_fn(to_combine));
          changed = true;
        }
        if (next_remaining.size() == remaining.size()) {
          break;
        }
        remaining = std::move(next_remaining);
      }
    }
  }
  return changed;
}

}  // namespace

absl::StatusOr<bool> GpuAllGatherCombiner::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  auto post_combine = [](absl::Span<HloInstruction* const> to_combine,
                         HloInstruction* combined) {
    return MergeCollectiveBackendConfig(to_combine, combined);
  };

  // Combiner threshold is specified. Running parent pass code.
  if (combine_threshold_in_bytes_ != default_combine_threshold_in_bytes_) {
    return RunWithKeyCombiner(module, execution_threads, DefaultCombinerKey,
                              post_combine);
  }

  // Combiner threshold is not specified. We use heuristics.
  // We sequentially combine pipelined/synchronous collectives, co-consumed
  // sibling collectives, and finally the rest.

  bool changed = false;

  if (auto suggested_threshold = SuggestedCombinerThreshold(*module)) {
    combine_threshold_in_bytes_ = *suggested_threshold;
    ABSL_ASSIGN_OR_RETURN(bool combined,
                          RunWithKeyCombiner(module, execution_threads,
                                             CustomCombinerKey, post_combine));
    changed |= combined;
  }

  {
    auto combine_fn =
        [&](absl::Span<HloInstruction* const> to_combine) -> absl::Status {
      return CombineAllGathers(to_combine, combine_by_dim_, post_combine);
    };
    ABSL_ASSIGN_OR_RETURN(
        bool combined,
        CombineCoConsumedAllGathers(
            module, execution_threads, default_combine_threshold_in_bytes_,
            combine_threshold_count_, combine_by_dim_,
            combine_different_dtypes_, combine_while_loops_, combine_fn));
    changed |= combined;
  }

  // Use the default combiner thresholds after we combined pipelined,
  // synchronous, and co-consumed collectives.
  combine_threshold_in_bytes_ = default_combine_threshold_in_bytes_;
  ABSL_ASSIGN_OR_RETURN(bool combined,
                        RunWithKeyCombiner(module, execution_threads,
                                           DefaultCombinerKey, post_combine));
  changed |= combined;
  return changed;
}

}  // namespace xla::gpu
