/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/hlo/transforms/copy_removal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/layout.h"
#include "xla/service/call_graph.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_value.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"

namespace xla {
namespace {

struct InstructionInfo {
  absl::InlinedVector<HloInstruction*, 1> value_definitions;
  bool is_definition = false;
  // True if this entry represents a computation root position, whose live range
  // extends until the computation exits.
  bool is_root_position = false;
};

using InstructionEntry = std::pair<HloInstruction*, InstructionInfo>;
using ComputationRegion = std::vector<InstructionEntry>;
using LiveRangeRegions =
    std::vector<std::pair<const HloComputation*, ComputationRegion>>;

const InstructionInfo* FindInstruction(const LiveRangeRegions& regions,
                                       const HloInstruction* instr) {
  const int64_t comp_id = instr->parent()->unique_id();
  auto comp_it = std::lower_bound(regions.begin(), regions.end(), comp_id,
                                  [](const auto& entry, int64_t id) {
                                    return entry.first->unique_id() < id;
                                  });
  if (comp_it == regions.end() || comp_it->first != instr->parent()) {
    return nullptr;
  }
  const int64_t instr_id = instr->unique_id();
  const ComputationRegion& instrs = comp_it->second;
  auto it = std::lower_bound(instrs.begin(), instrs.end(), instr_id,
                             [](const InstructionEntry& entry, int64_t id) {
                               return entry.first->unique_id() < id;
                             });
  return (it != instrs.end() && it->first == instr) ? &it->second : nullptr;
}

bool OrBitVectors(absl::Span<const uint64_t> src, absl::Span<uint64_t> dst) {
  DCHECK_EQ(src.size(), dst.size());
  uint64_t changed = 0;
  for (size_t i = 0; i < dst.size(); ++i) {
    uint64_t prev = dst[i];
    uint64_t next = prev | src[i];
    dst[i] = next;
    changed |= ~prev & next;
  }
  return changed != 0;
}

bool TestBit(absl::Span<const uint64_t> bits, HloReachabilityMap::Index idx) {
  constexpr size_t kBitsPerWord = 64;
  return (bits[idx / kBitsPerWord] & (uint64_t{1} << (idx % kBitsPerWord))) !=
         0;
}

// Bitmask encoding the relative execution order of two instructions or regions.
enum RuntimeOrder : uint8_t {
  kNoOverlap = 0,
  kSameInstr = 1 << 0,
  kBeforeStart = 1 << 1,
  kAfterEnd = 1 << 2,
  kBeforeStartOrSameInstr = kBeforeStart | kSameInstr,
  kUnordered = kBeforeStart | kAfterEnd,
};

RuntimeOrder ToRuntimeOrder(HloOrdering::ExecutionConstraint constraint) {
  switch (constraint) {
    case HloOrdering::ExecutionConstraint::kIsSame:
      return kSameInstr;
    case HloOrdering::ExecutionConstraint::kRunBeforeEnd:
      return kBeforeStartOrSameInstr;
    case HloOrdering::ExecutionConstraint::kRunBeforeStart:
      return kBeforeStart;
    case HloOrdering::ExecutionConstraint::kRunAfter:
      return kAfterEnd;
    case HloOrdering::ExecutionConstraint::kRunExclusiveBefore:
    case HloOrdering::ExecutionConstraint::kRunExclusiveAfter:
      return kNoOverlap;
    case HloOrdering::ExecutionConstraint::kUnordered:
      return kUnordered;
  }
}

struct RegionRelation {
  bool overlap = false;
  bool intercept = false;
};

// Computes the runtime ordering relation of `range2` relative to `range1`,
// accumulating control dependencies needed to keep unordered instructions from
// overlapping.
class RelativeLocationAnalysis {
 public:
  RelativeLocationAnalysis(HloOrdering* ordering, const AliasInfo* alias_info,
                           const HloDataflowAnalysis* dataflow,
                           HloInstruction* elided_copy)
      : ordering_(ordering),
        pred_ordering_(dynamic_cast<PredecessorHloOrdering*>(ordering)),
        alias_info_(alias_info),
        dataflow_(dataflow),
        elided_copy_(elided_copy) {
    CHECK_NE(dataflow_, nullptr);
  }

  // Returns whether `range2` overlaps or intercepts `range1`. Stops early once
  // `stop_if` returns true; callers use this once interference is decided and
  // discard any uncommitted entries in `ctrl_deps_`.
  RegionRelation Analyze(
      const LiveRangeRegions& range1, const LiveRangeRegions& range2,
      const HloValue* range1_value,
      absl::FunctionRef<bool(const HloValue*, const HloValue*)> same_buffer,
      absl::FunctionRef<bool(RegionRelation)> stop_if) {
    struct RegionPair {
      const HloComputation* comp1;
      const ComputationRegion* instrs1;
      const HloComputation* comp2;
      const ComputationRegion* instrs2;
      size_t work;
    };
    std::vector<RegionPair> pairs;
    pairs.reserve(range1.size() * range2.size());
    for (const auto& [comp1, instrs1] : range1) {
      for (const auto& [comp2, instrs2] : range2) {
        if (ordering_->call_graph().Dominates(comp1, comp2)) {
          pairs.push_back({comp1, &instrs1, comp2, &instrs2,
                           instrs1.size() * instrs2.size()});
        }
      }
    }
    // Check smaller computation pairs first so interfering regions short
    // circuit before scanning large high fanout regions; control dependencies
    // are strictly per computation so reordering pairs is order independent.
    absl::c_sort(pairs, [](const RegionPair& a, const RegionPair& b) {
      return std::make_tuple(a.work, a.comp1->unique_id(),
                             a.comp2->unique_id()) <
             std::make_tuple(b.work, b.comp1->unique_id(),
                             b.comp2->unique_id());
    });

    RegionRelation result;
    std::vector<HloInstruction*> unordered_ops;
    for (const RegionPair& pair : pairs) {
      for (const InstructionEntry& entry2 : *pair.instrs2) {
        const bool can_modify =
            CanIntercept(entry2, range1, range1_value, same_buffer);
        uint8_t ordered_mask = kNoOverlap;
        bool ordered_intercept = false;
        bool unordered_intercept = false;
        unordered_ops.clear();

        for (const InstructionEntry& entry1 : *pair.instrs1) {
          auto [order, intercept] = CompareEntries(entry1, entry2, can_modify);
          // A computation root stays live until its computation exits, even
          // after `entry2.first` executes. Mark the overlap directly here
          // when `entry2.first` is nested inside `entry1.first->parent()`
          // rather than pushing an already-ordered root into `unordered_ops`.
          if (entry1.second.is_root_position && entry1.first != entry2.first &&
              order == kAfterEnd &&
              ordering_->call_graph().InstructionIsNestedIn(
                  entry2.first, entry1.first->parent())) {
            ordered_mask |= kUnordered;
            ordered_intercept |=
                AlwaysForceIntercept(entry2.first) || can_modify;
          } else if (order == kUnordered && entry1.first != entry2.first) {
            unordered_ops.push_back(entry1.first);
            unordered_intercept |= intercept;
          } else {
            ordered_mask |= order;
            ordered_intercept |= intercept;
          }
          RegionRelation early{true, result.intercept || ordered_intercept ||
                                         unordered_intercept};
          if ((ordered_mask & kUnordered) == kUnordered && stop_if(early)) {
            return early;
          }
        }

        if (!ForceRuntimeOrder(unordered_ops, entry2.first, ordered_mask,
                               same_buffer)) {
          result.overlap = true;
          result.intercept |= unordered_intercept;
        } else {
          result.overlap |= (ordered_mask & kUnordered) == kUnordered;
        }
        result.intercept |= ordered_intercept;
        if (stop_if(result)) {
          return result;
        }
      }
    }
    return result;
  }

  void CommitControlDependencies() {
    if (ctrl_deps_.empty()) {
      return;
    }
    CHECK_NE(pred_ordering_, nullptr);
    using EdgeList =
        std::vector<std::pair<const HloInstruction*, const HloInstruction*>>;
    std::vector<std::pair<HloComputation*, EdgeList>> updates;
    absl::flat_hash_map<HloComputation*, size_t> comp_index;
    for (const auto& [succ, preds] : ctrl_deps_) {
      DCHECK_NE(succ, elided_copy_);
      HloComputation* comp = succ->parent();
      auto [it, inserted] = comp_index.try_emplace(comp, updates.size());
      if (inserted) {
        updates.emplace_back(comp, EdgeList{});
      }
      EdgeList& comp_edges = updates[it->second].second;
      for (HloInstruction* pred : preds) {
        DCHECK_NE(pred, elided_copy_);
        CHECK_OK(pred->AddControlDependencyTo(succ));
        comp_edges.emplace_back(pred, succ);
      }
    }
    for (auto& [comp, comp_edges] : updates) {
      pred_ordering_->reachability_map(comp).AddReachabilityEdges(comp_edges);
    }
    for (const auto& [succ, preds] : ctrl_deps_) {
      for (HloInstruction* pred : preds) {
        DCHECK_EQ(ordering_->GetExecutionConstraint(succ, pred),
                  HloOrdering::ExecutionConstraint::kRunAfter);
      }
    }
  }

 private:
  using InstructionPair = std::pair<HloInstruction*, HloInstruction*>;

  // Returns whether `instr` must always be treated as an intercepting
  // instruction when its live range overlaps another value.
  static bool AlwaysForceIntercept(const HloInstruction* instr) {
    const HloOpcode op = instr->opcode();
    return HloDataflowAnalysis::IsAsynchronousOperationStart(op) ||
           HloDataflowAnalysis::IsAsynchronousOperationDone(op) ||
           op == HloOpcode::kCollectivePermute;
  }

  std::pair<RuntimeOrder, bool> CompareEntries(const InstructionEntry& entry1,
                                               const InstructionEntry& entry2,
                                               bool instr2_can_modify) {
    HloInstruction* use = entry1.first;
    HloInstruction* instr2 = entry2.first;
    RuntimeOrder order = ComputeRuntimeOrdering(instr2, use);
    if (order == kSameInstr) {
      // Distinct values defined by the same multi output instruction (such as a
      // fusion, custom call, reduce, scatter, sort, or while) are produced at
      // the same time and cannot share a buffer. Conditional results and branch
      // parameters are excluded because a branch can forward one buffer into
      // multiple tuple slots.
      if (entry1.second.is_definition && entry2.second.is_definition &&
          instr2->opcode() != HloOpcode::kConditional &&
          (instr2->opcode() != HloOpcode::kParameter ||
           instr2->parent()
               ->caller_instructions(HloOpcode::kConditional)
               .empty())) {
        return {kUnordered, true};
      }
      // CopyRemover::ValuesInterfere rejects merging ranges whenever a
      // remaining instruction has a cross-range use and definition that cannot
      // share a buffer, so any surviving use/definition pair at the same
      // instruction can safely execute in place (use before definition).
      if (entry1.second.is_definition != entry2.second.is_definition) {
        order = entry1.second.is_definition ? kBeforeStart : kAfterEnd;
      }
    }
    const bool forced_intercept = order != kAfterEnd && order != kNoOverlap &&
                                  AlwaysForceIntercept(instr2);
    if (entry1.second.value_definitions.empty() || !instr2_can_modify) {
      return {order, forced_intercept};
    }
    for (HloInstruction* def : entry1.second.value_definitions) {
      if (def->opcode() == HloOpcode::kParameter &&
          use == use->parent()->root_instruction()) {
        return {order, true};
      }
      // Writes inside a while body do not intercept an outer def/use chain.
      if (use->parent() == def->parent() &&
          ((def->opcode() == HloOpcode::kWhile &&
            instr2->parent() == def->while_body() && order == kBeforeStart) ||
           (use->opcode() == HloOpcode::kWhile &&
            instr2->parent() == use->while_body() &&
            ComputeRuntimeOrdering(def, instr2) == kBeforeStart))) {
        continue;
      }
      if (!forced_intercept && (order == kBeforeStart || order == kUnordered)) {
        RuntimeOrder def_order = ComputeRuntimeOrdering(instr2, def);
        if (def_order == kAfterEnd || def_order == kUnordered) {
          return {order, true};
        }
      }
    }
    return {order, forced_intercept};
  }

  // Redirects control dependency endpoints off `elided_copy_` onto its
  // surviving operand, users, and control neighbors so removing `elided_copy_`
  // does not drop an ordering constraint that suppressed downstream edges.
  bool ForEachResolvedEdge(
      HloInstruction* pred, HloInstruction* succ,
      absl::FunctionRef<bool(HloInstruction*, HloInstruction*)> visitor) const {
    if (succ == elided_copy_) {
      if (!visitor(pred, elided_copy_)) {
        return false;
      }
      if (elided_copy_->users().empty() &&
          elided_copy_->control_successors().empty()) {
        return false;
      }
      const HloReachabilityMap& rmap =
          pred_ordering_->reachability_map(elided_copy_->parent());
      absl::InlinedVector<HloInstruction*, 4> targets;
      targets.reserve(elided_copy_->users().size() +
                      elided_copy_->control_successors().size());
      for (HloInstruction* user : elided_copy_->users()) {
        targets.push_back(user);
      }
      for (HloInstruction* ctrl_succ : elided_copy_->control_successors()) {
        if (!absl::c_linear_search(targets, ctrl_succ)) {
          targets.push_back(ctrl_succ);
        }
      }
      // Visit earlier consumers first so `RecordForcedOrder` skips downstream
      // consumers already covered transitively.
      absl::c_sort(targets,
                   [&](const HloInstruction* a, const HloInstruction* b) {
                     return rmap.GetIndex(a) < rmap.GetIndex(b);
                   });
      for (HloInstruction* target : targets) {
        if (!visitor(pred, target)) {
          return false;
        }
      }
      return true;
    }
    if (pred == elided_copy_) {
      if (elided_copy_ == elided_copy_->parent()->root_instruction()) {
        return false;
      }
      const HloReachabilityMap& rmap =
          pred_ordering_->reachability_map(elided_copy_->parent());
      absl::InlinedVector<HloInstruction*, 4> sources;
      sources.reserve(1 + elided_copy_->control_predecessors().size());
      sources.push_back(elided_copy_->mutable_operand(0));
      for (HloInstruction* ctrl_pred : elided_copy_->control_predecessors()) {
        if (!absl::c_linear_search(sources, ctrl_pred)) {
          sources.push_back(ctrl_pred);
        }
      }
      // Visit deeper predecessors first so `RecordForcedOrder` skips ancestors
      // that already reach `succ` through a deeper source.
      absl::c_sort(sources,
                   [&](const HloInstruction* a, const HloInstruction* b) {
                     return rmap.GetIndex(a) > rmap.GetIndex(b);
                   });
      for (HloInstruction* source : sources) {
        if (!visitor(source, succ)) {
          return false;
        }
      }
      return true;
    }
    return visitor(pred, succ);
  }

  bool ForceRuntimeOrder(
      absl::Span<HloInstruction* const> unordered_ops, HloInstruction* instr2,
      uint8_t desired,
      absl::FunctionRef<bool(const HloValue*, const HloValue*)> same_buffer) {
    if (unordered_ops.empty()) {
      return true;
    }
    if (pred_ordering_ == nullptr ||
        (desired != kBeforeStart && desired != kAfterEnd) ||
        unordered_ops[0]->parent() != instr2->parent()) {
      return false;
    }
    const bool instr2_first = (desired == kBeforeStart);
    auto can_order = [this, same_buffer](HloInstruction* pred,
                                         HloInstruction* succ) {
      if (pred == pred->parent()->root_instruction()) {
        return false;
      }
      if (succ->opcode() != HloOpcode::kCopy) {
        return true;
      }
      const HloValueSet& copy_src_values =
          dataflow_->GetValueSet(succ->operand(0));
      return !absl::c_any_of(
          alias_info_->GetInPlaceInputOutputPairs(pred), [&](const auto& pair) {
            for (const HloValue* out_val :
                 dataflow_->GetValueSet(pred, pair.second).values()) {
              for (const HloValue* copy_val : copy_src_values.values()) {
                if (same_buffer(out_val, copy_val)) {
                  return true;
                }
              }
            }
            return false;
          });
    };
    for (HloInstruction* instr1 : unordered_ops) {
      HloInstruction* pred = instr2_first ? instr2 : instr1;
      HloInstruction* succ = instr2_first ? instr1 : instr2;
      if (!ForEachResolvedEdge(pred, succ, can_order)) {
        return false;
      }
    }
    for (HloInstruction* instr1 : unordered_ops) {
      HloInstruction* pred = instr2_first ? instr2 : instr1;
      HloInstruction* succ = instr2_first ? instr1 : instr2;
      ForEachResolvedEdge(pred, succ,
                          [this](HloInstruction* p, HloInstruction* s) {
                            if (s != elided_copy_) {
                              RecordForcedOrder(p, s);
                            }
                            return true;
                          });
    }
    return true;
  }

  bool CanIntercept(const InstructionEntry& entry,
                    const LiveRangeRegions& region,
                    const HloValue* region_value,
                    absl::FunctionRef<bool(const HloValue*, const HloValue*)>
                        same_buffer) const {
    HloInstruction* instr = entry.first;
    if (!entry.second.is_definition) {
      for (const auto& pair : alias_info_->GetInPlaceInputOutputPairs(instr)) {
        for (const HloValue* out_val :
             dataflow_->GetValueSet(instr, pair.second).values()) {
          if (same_buffer(out_val, region_value)) {
            return true;
          }
        }
      }
      return false;
    }
    if (instr->opcode() == HloOpcode::kCopy) {
      const InstructionInfo* info = FindInstruction(region, instr);
      return !(info != nullptr && !info->value_definitions.empty() &&
               ShapeUtil::Equal(instr->shape(), instr->operand(0)->shape()));
    }
    switch (instr->opcode()) {
      case HloOpcode::kParameter:
      case HloOpcode::kTuple:
      case HloOpcode::kGetTupleElement:
      case HloOpcode::kWhile:
      case HloOpcode::kCall:
      case HloOpcode::kConditional:
        return false;
      default:
        return true;
    }
  }

  // All ancestors in the combined static + tentative graph that reach
  // `succ_idx` along a path containing at least one tentative control edge.
  struct ForcedTarget {
    HloReachabilityMap::Index succ_idx;
    std::vector<uint64_t> ancestors;
  };

  // Returns true if `a_idx` reaches `b_idx` in `comp` using at least one
  // tentative control edge, including paths ending with existing DAG edges.
  bool ForcedPrecedes(const HloReachabilityMap& rmap,
                      const HloComputation* comp,
                      HloReachabilityMap::Index a_idx,
                      HloReachabilityMap::Index b_idx) const {
    auto it = forced_targets_.find(comp);
    if (it == forced_targets_.end()) {
      return false;
    }
    for (const ForcedTarget& target : it->second) {
      if (rmap.IsReachable(target.succ_idx, b_idx) &&
          TestBit(target.ancestors, a_idx)) {
        return true;
      }
    }
    return false;
  }

  void RecordForcedOrder(HloInstruction* pred, HloInstruction* succ) {
    const HloComputation* comp = succ->parent();
    const HloReachabilityMap& rmap = pred_ordering_->reachability_map(comp);
    const HloReachabilityMap::Index pred_idx = rmap.GetIndex(pred);
    const HloReachabilityMap::Index succ_idx = rmap.GetIndex(succ);
    if (rmap.IsReachable(pred_idx, succ_idx) ||
        ForcedPrecedes(rmap, comp, pred_idx, succ_idx)) {
      return;
    }
    DCHECK(!rmap.IsReachable(succ_idx, pred_idx) &&
           !ForcedPrecedes(rmap, comp, succ_idx, pred_idx));
    ctrl_deps_[succ].push_back(pred);

    std::vector<ForcedTarget>& targets = forced_targets_[comp];
    size_t succ_pos = targets.size();
    for (size_t i = 0; i < targets.size(); ++i) {
      if (targets[i].succ_idx == succ_idx) {
        succ_pos = i;
        break;
      }
    }
    if (succ_pos == targets.size()) {
      targets.push_back(
          {succ_idx, std::vector<uint64_t>(rmap.words_per_bitset(), 0)});
    }
    bool changed = rmap.OrReachabilityInto(
        pred_idx, absl::MakeSpan(targets[succ_pos].ancestors));
    for (size_t i = 0; i < targets.size(); ++i) {
      if (i != succ_pos && rmap.IsReachable(targets[i].succ_idx, pred_idx)) {
        changed |= OrBitVectors(targets[i].ancestors,
                                absl::MakeSpan(targets[succ_pos].ancestors));
      }
    }
    if (!changed) {
      return;
    }
    for (size_t i = 0; i < targets.size(); ++i) {
      if (i != succ_pos && (rmap.IsReachable(succ_idx, targets[i].succ_idx) ||
                            TestBit(targets[i].ancestors, succ_idx))) {
        OrBitVectors(targets[succ_pos].ancestors,
                     absl::MakeSpan(targets[i].ancestors));
      }
    }
  }

  RuntimeOrder ComputeRuntimeOrdering(HloInstruction* a, HloInstruction* b) {
    if (a == b) {
      return kSameInstr;
    }
    if (pred_ordering_ != nullptr && a->parent() == b->parent()) {
      const HloComputation* comp = a->parent();
      const HloReachabilityMap& rmap = pred_ordering_->reachability_map(comp);
      const HloReachabilityMap::Index ia = rmap.GetIndex(a);
      const HloReachabilityMap::Index ib = rmap.GetIndex(b);
      if (rmap.IsReachable(ia, ib) ||
          (!forced_targets_.empty() && ForcedPrecedes(rmap, comp, ia, ib))) {
        return kBeforeStart;
      }
      if (rmap.IsReachable(ib, ia) ||
          (!forced_targets_.empty() && ForcedPrecedes(rmap, comp, ib, ia))) {
        return kAfterEnd;
      }
      return kUnordered;
    }
    const InstructionPair key{a, b};
    auto it = saved_relations_.find(key);
    if (it != saved_relations_.end()) {
      return it->second;
    }
    RuntimeOrder rel = ToRuntimeOrder(ordering_->GetExecutionConstraint(a, b));
    saved_relations_.emplace(key, rel);
    return rel;
  }

  HloOrdering* ordering_;
  PredecessorHloOrdering* pred_ordering_;
  const AliasInfo* alias_info_;
  // Non-owning, non-null pointer to the dataflow analysis used to resolve value
  // sets for passthrough and in-place instructions.
  const HloDataflowAnalysis* dataflow_;
  // The copy instruction currently being evaluated for elision.
  HloInstruction* elided_copy_;
  absl::flat_hash_map<InstructionPair, RuntimeOrder> saved_relations_;
  HloInstructionMap<std::vector<HloInstruction*>> ctrl_deps_;
  absl::flat_hash_map<const HloComputation*, std::vector<ForcedTarget>>
      forced_targets_;
};

}  // namespace

CopyRemover::CopyRemover(
    const HloModule& module, const HloAliasAnalysis& alias_analysis,
    const AliasInfo* alias_info, HloOrdering* ordering,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    std::optional<int64_t> view_color)
    : dataflow_(alias_analysis.dataflow_analysis()),
      alias_info_(alias_info),
      ordering_(ordering),
      buffer_union_find_(alias_analysis.buffers().size()),
      view_color_(view_color) {
  // Assign postorder instruction ids (parameters first, callees before callers)
  // as a strict weak ordering tie breaker for sorting buffer values.
  absl::flat_hash_map<int64_t, int64_t> instruction_ids;
  int64_t id = 0;
  absl::flat_hash_set<HloComputation*> visited;
  std::function<void(HloComputation*)> assign_ids = [&](HloComputation* comp) {
    if (!visited.insert(comp).second) {
      return;
    }
    for (HloInstruction* param : comp->parameter_instructions()) {
      instruction_ids[param->unique_id()] = id++;
    }
    const HloInstructionSequence* seq = ordering->SequentialOrder(*comp);
    std::vector<HloInstruction*> instructions =
        seq != nullptr ? seq->instructions() : comp->MakeInstructionPostOrder();
    for (HloInstruction* instr : instructions) {
      if (instr->opcode() == HloOpcode::kParameter) {
        continue;
      }
      if (instr->opcode() == HloOpcode::kWhile) {
        assign_ids(instr->while_condition());
        assign_ids(instr->while_body());
      } else {
        for (HloComputation* called : instr->called_computations()) {
          assign_ids(called);
        }
      }
      instruction_ids[instr->unique_id()] = id++;
    }
  };

  if (module.has_entry_computation()) {
    assign_ids(module.entry_computation());
  }
  // Skip the expensive MakeComputationSorted() call when the DFS from the entry
  // computation already visited every computation in `execution_threads`, since
  // `assign_ids` immediately returns for already-visited computations.
  if (absl::c_any_of(
          module.computations(execution_threads),
          [&](HloComputation* comp) { return !visited.contains(comp); })) {
    for (HloComputation* comp :
         module.MakeComputationSorted(execution_threads)) {
      assign_ids(comp);
    }
  }

  auto get_id = [&](const HloValue* v) -> int64_t {
    const HloInstruction* def = v->defining_instruction();
    return def->parent()->IsDeadComputation()
               ? 0
               : instruction_ids.at(def->unique_id());
  };

  absl::flat_hash_map<const HloValue*, ValueNode*> value_to_node;
  int next_buf_id = 0;
  for (const HloBuffer& buffer : alias_analysis.buffers()) {
    if (buffer.values().at(0)->defining_instruction()->IsFused()) {
      continue;
    }
    std::vector<const HloValue*> values = buffer.values();
    absl::c_sort(values, [this, &get_id](const HloValue* a, const HloValue* b) {
      if (a == b) {
        return false;
      }
      const bool a_before_b = get_id(a) < get_id(b);
      const HloValue* first = a_before_b ? a : b;
      const HloValue* second = a_before_b ? b : a;
      if (ordering_->IsDefinedBefore(*first, *second)) {
        return a_before_b;
      }
      if (ordering_->IsDefinedBefore(*second, *first)) {
        return !a_before_b;
      }
      return a_before_b;
    });

    ValueNode* head = nullptr;
    ValueNode* tail = nullptr;
    for (const HloValue* value : values) {
      ValueNode* node = &nodes_.emplace_back(value);
      value_to_node[value] = node;
      node->uses.reserve(value->GetUses().size());
      for (const HloUse& use : value->GetUses()) {
        node->uses.push_back(&use);
      }
      if (view_color_.has_value()) {
        AddViewUses(value, node);
      }
      if (tail == nullptr) {
        head = node;
      } else {
        tail->next = node;
        node->prev = tail;
      }
      tail = node;
    }
    if (head == nullptr || tail == nullptr) {
      continue;
    }
    const int buf_id = next_buf_id++;
    for (const HloValue* value : values) {
      value_to_buffer_[value] = buf_id;
    }
    tail->next = head;
    head->prev = tail;
    value_lists_.insert(head);
  }

  for (HloComputation* comp : module.MakeNonfusionComputations()) {
    for (HloInstruction* instr : comp->instructions()) {
      if (instr->opcode() != HloOpcode::kCopy) {
        continue;
      }
      const HloValueSet& src_values = dataflow_.GetValueSet(instr->operand(0));
      if (src_values.values().size() == 1) {
        copy_map_[instr] = {
            value_to_node.at(&src_values.GetUniqueValue()),
            value_to_node.at(&dataflow_.GetUniqueValueAt(instr))};
      }
    }
  }

  XLA_VLOG_LINES(3, ToString());
  DCHECK_OK(Verify());
}

void CopyRemover::AddViewUses(const HloValue* value, ValueNode* node) {
  auto is_view = [this](const HloInstruction* op) {
    return op->shape().IsArray() && op->shape().has_layout() &&
           op->shape().layout().memory_space() == *view_color_;
  };
  if (is_view(value->defining_instruction())) {
    return;
  }
  absl::flat_hash_set<const HloInstruction*> visited;
  std::vector<const HloInstruction*> worklist;
  for (const HloUse& use : value->GetUses()) {
    if (use.operand_number == 0 && is_view(use.instruction) &&
        visited.insert(use.instruction).second) {
      worklist.push_back(use.instruction);
    }
  }
  while (!worklist.empty()) {
    const HloInstruction* view = worklist.back();
    worklist.pop_back();
    for (HloInstruction* user : view->users()) {
      if ((is_view(user) && (user->opcode() == HloOpcode::kBitcast ||
                             user->opcode() == HloOpcode::kCopy)) ||
          dataflow_.IsPassthrough(user)) {
        if (visited.insert(user).second) {
          worklist.push_back(user);
        }
        continue;
      }
      for (int64_t i = 0; i < user->operand_count(); ++i) {
        if (user->operand(i) == view) {
          const HloUse& use = view_uses_.emplace_back(user, i, ShapeIndex{});
          view_uses_by_pointer_.insert(&use);
          node->uses.push_back(&use);
        }
      }
    }
  }
}

absl::Status CopyRemover::Verify() const {
  for (const ValueNode* head : value_lists_) {
    const ValueNode* p = head;
    do {
      TF_RET_CHECK(p->prev->next == p);
      TF_RET_CHECK(p->next->prev == p);
      if (auto it = copy_map_.find(p->value->defining_instruction());
          it != copy_map_.end()) {
        TF_RET_CHECK(it->second.dest == p);
      }
      for (const HloUse* use : p->uses) {
        if (use->instruction->opcode() == HloOpcode::kCopy && !IsViewUse(use)) {
          if (auto it = copy_map_.find(use->instruction);
              it != copy_map_.end()) {
            TF_RET_CHECK(it->second.src == p);
          }
        }
      }
      p = p->next;
    } while (p != head);
  }
  return absl::OkStatus();
}

bool CopyRemover::TryElideCopy(
    const HloInstruction* copy,
    bool insert_post_scheduling_control_dependencies,
    const std::function<bool(const HloInstruction* copy)>&
        should_skip_removal) {
  VLOG(2) << "Trying to remove " << copy->name();
  if (should_skip_removal != nullptr && should_skip_removal(copy)) {
    VLOG(2) << copy->name() << " skipped by should_skip_removal.";
    return false;
  }
  auto copy_it = copy_map_.find(copy);
  if (copy_it == copy_map_.end()) {
    VLOG(2) << copy->name() << " is not removable (not in copy map).";
    return false;
  }
  if (!ShapeUtil::Equal(copy->shape(), copy->operand(0)->shape())) {
    VLOG(2) << copy->name() << " is not removable (shape/layout mismatch).";
    return false;
  }
  ValueNode* src = copy_it->second.src;
  ValueNode* dest = copy_it->second.dest;
  // Constants occupy read-only buffers and cannot share a buffer with any
  // surviving non-copy value (including through forwarding wrappers, async
  // computations, or loops).
  if (src->value->defining_instruction()->opcode() == HloOpcode::kConstant &&
      !SameBuffer(src->value, dest->value) &&
      (src->next != src || dest->next != dest)) {
    VLOG(2) << copy->name() << " copies a constant into a multi-value buffer.";
    return false;
  }

  // Check every (s, d) pair across the boundary because LiveRangeBefore is not
  // transitive when values span nonoverlapping computations (such as sibling
  // conditional branches).
  auto all_before = [&](ValueNode* a, ValueNode* b) {
    for (ValueNode* d = b; d != nullptr; d = Next(*d)) {
      for (ValueNode* s = a; s != nullptr; s = Prev(*s)) {
        if (!LiveRangeBefore(*s, *d)) {
          return false;
        }
      }
    }
    return true;
  };
  auto add_control_deps = [](ValueNode* a, ValueNode* b) {
    if (a == nullptr || b == nullptr) {
      return;
    }
    HloInstruction* dst_instr = b->value->instruction();
    for (const HloUse* use : a->uses) {
      if (use->instruction->parent() == dst_instr->parent() &&
          use->instruction != dst_instr) {
        CHECK_OK(use->instruction->AddControlDependencyTo(dst_instr));
      }
    }
  };
  auto dest_substitution_breaks_range = [&](const ValueNode* def_range) {
    for (const HloUse* use : dest->uses) {
      if (IsViewUse(use) || use->instruction == copy) {
        continue;
      }
      const ValueNode* p = def_range;
      do {
        if (p != dest &&
            !CanShareSameInstructionBuffer(copy, dest, *use, *p->value)) {
          return true;
        }
        p = p->next;
      } while (p != def_range);
    }
    return false;
  };
  auto can_merge = [&](ValueNode* before1, ValueNode* after1,
                       ValueNode* before2, ValueNode* after2,
                       bool dest_spliced_into_src) {
    if (all_before(before1, after1) && all_before(before2, after2)) {
      if (dest_substitution_breaks_range(src) ||
          (!SameBuffer(src->value, dest->value) &&
           dest_substitution_breaks_range(dest))) {
        VLOG(2) << copy->name()
                << " substitution would invalidate in-place sharing.";
        return false;
      }
      if (insert_post_scheduling_control_dependencies) {
        add_control_deps(before1, after1);
        add_control_deps(before2, after2);
      }
      return true;
    }
    if (dataflow_.UnwrapPassthrough(copy->operand(0))->opcode() ==
        HloOpcode::kBroadcast) {
      VLOG(2) << copy->name() << " copies a broadcast and is not ordered.";
      return false;
    }
    if (ValuesInterfere(src, dest, dest_spliced_into_src,
                        dest->value->defining_instruction())) {
      VLOG(2) << copy->name() << " rejected by region interference analysis.";
      return false;
    }
    return true;
  };

  // Given source buffer {s_0, ..., s_n} and destination buffer {d_0, ..., d_m},
  // two interbuffer merges yield a valid linear order after dropping the copy:
  //   1) `dest` is d_0 (copied from s_x): {s_0..s_x, d_1..d_m, s_{x+1}..s_n},
  //      requiring {s_0..s_x} before {d_1..d_m} and {d_0..d_m} before
  //      {s_{x+1}..s_n}.
  //   2) `src` is s_n (copied into d_y): {d_0..d_{y-1}, s_0..s_n,
  //      d_{y+1}..d_m}, requiring {d_0..d_{y-1}} before {s_0..s_n} and
  //      {s_0..s_n} before {d_{y+1}..d_m}.
  if (src->next == dest) {
    // Source and destination already occupy adjacent slots in the same buffer.
  } else if (IsHead(*dest)) {
    // Keep the copy if it feeds a variadic scatter that also reads src so
    // shared operands do not alias in place.
    auto is_variadic_scatter = [](const HloInstruction* op) {
      const HloInstruction* root =
          op->opcode() == HloOpcode::kFusion ? op->fused_expression_root() : op;
      return root->opcode() == HloOpcode::kScatter && root->shape().IsTuple();
    };
    if (ValueNode* next = Next(*dest); next != nullptr) {
      const HloInstruction* consumer = next->value->defining_instruction();
      if (is_variadic_scatter(consumer) &&
          absl::c_any_of(src->uses, [consumer](const HloUse* use) {
            return use->instruction == consumer;
          })) {
        VLOG(2) << copy->name() << " feeds a variadic scatter sharing src.";
        return false;
      }
    }
    if (!can_merge(src, Next(*dest), dest->prev, Next(*src),
                   /*dest_spliced_into_src=*/true)) {
      return false;
    }
    SpliceAfter(dest, src);
  } else if (IsTail(*src)) {
    if (!can_merge(Prev(*dest), src->next, src, Next(*dest),
                   /*dest_spliced_into_src=*/false)) {
      return false;
    }
    SpliceAfter(src->next, Prev(*dest));
  } else {
    // Elide copies between nonadjacent slots in the same buffer when all
    // intervening values follow the copy's uses (such as sibling branches).
    ValueNode* n = src->next;
    while (n != src && n != dest) {
      n = n->next;
    }
    if (n != dest) {
      VLOG(2) << copy->name()
              << " copies middle of source buffer to middle of dest buffer.";
      return false;
    }
    ValueNode merged(src->value);
    merged.prev = &merged;
    merged.next = &merged;
    merged.uses = dest->uses;
    merged.root_positions = dest->root_positions;
    for (n = src->next; n != dest; n = n->next) {
      if (!LiveRangeBefore(merged, *n)) {
        VLOG(2) << copy->name()
                << " interferes with intervening value in same buffer.";
        return false;
      }
    }
  }

  RemoveCopyValue(dest, src);
  VLOG(2) << "Elided " << copy->name();
  DCHECK_OK(Verify());
  return true;
}

void CopyRemover::RemoveCopyValue(ValueNode* copy_node,
                                  ValueNode* operand_node) {
  HloInstruction* copy = copy_node->value->defining_instruction();
  CHECK_EQ(copy->opcode(), HloOpcode::kCopy);
  CHECK_NE(operand_node, copy_node);
  if (value_lists_.erase(copy_node) > 0) {
    value_lists_.insert(copy_node->next);
  }
  // Transfer computation root positions (remapping the elided ROOT copy itself
  // to its operand, which becomes the new ROOT after ReplaceAllUsesWith) to
  // `operand_node` so LiveRangeBefore and ForceRuntimeOrder see the live root.
  for (HloInstruction* root_instr : copy_node->root_positions) {
    HloInstruction* next_root =
        (root_instr == copy) ? copy->mutable_operand(0) : root_instr;
    if (!absl::c_linear_search(operand_node->root_positions, next_root)) {
      operand_node->root_positions.push_back(next_root);
    }
  }

  copy_node->prev->next = copy_node->next;
  copy_node->next->prev = copy_node->prev;

  auto it = absl::c_find_if(operand_node->uses, [this, copy](const HloUse* u) {
    return u->instruction == copy && !IsViewUse(u);
  });
  CHECK(it != operand_node->uses.end());
  operand_node->uses.erase(it);

  for (const HloUse* use : copy_node->uses) {
    operand_node->uses.push_back(use);
    if (use->instruction->opcode() == HloOpcode::kCopy && !IsViewUse(use)) {
      if (auto map_it = copy_map_.find(use->instruction);
          map_it != copy_map_.end()) {
        map_it->second.src = operand_node;
      }
    }
  }
  copy_map_.erase(copy);
}

bool CopyRemover::LiveRangeBefore(const ValueNode& a, const ValueNode& b) {
  for (const HloInstruction* root_instr : a.root_positions) {
    if (ordering_->call_graph().InstructionIsNestedIn(
            b.value->defining_instruction(), root_instr->parent())) {
      return false;
    }
  }
  if (a.uses.empty()) {
    return ordering_->IsDefinedBefore(*a.value, *b.value);
  }
  return ordering_->UsesBeforeValueDefinition(
      a.uses, *b.value, dataflow_, alias_info_,
      /*use_is_always_before_def_in_same_instr=*/false);
}

bool CopyRemover::SameBuffer(const HloValue* a, const HloValue* b) const {
  auto it_a = value_to_buffer_.find(a);
  auto it_b = value_to_buffer_.find(b);
  if (it_a == value_to_buffer_.end() || it_b == value_to_buffer_.end()) {
    return false;
  }
  return buffer_union_find_.Find(it_a->second) ==
         buffer_union_find_.Find(it_b->second);
}

void CopyRemover::SpliceAfter(ValueNode* head, ValueNode* insert_after) {
  DCHECK(IsHead(*head));
  value_lists_.erase(head);
  buffer_union_find_.Merge(value_to_buffer_.at(head->value),
                           value_to_buffer_.at(insert_after->value));

  ValueNode* tail = head->prev;
  tail->next = insert_after->next;
  insert_after->next->prev = tail;

  insert_after->next = head;
  head->prev = insert_after;
}

bool CopyRemover::CanShareSameInstructionBuffer(const HloInstruction* copy,
                                                const ValueNode* use_node,
                                                const HloUse& use,
                                                const HloValue& value) const {
  HloInstruction* user = value.defining_instruction();
  HloInstruction* use_instr = use.instruction;
  if (use_instr->IsCustomCall(kPinCustomCallTarget)) {
    return true;
  }
  if (use_instr->IsAsynchronous() &&
      ordering_->call_graph().InstructionIsNestedIn(
          user, use_instr->async_wrapped_computation())) {
    const HloComputation* async_comp = use_instr->async_wrapped_computation();
    HloInstruction* async_param = nullptr;
    ShapeIndex param_index;
    if (use_instr->opcode() == HloOpcode::kAsyncStart) {
      if (use.operand_number < 0 ||
          use.operand_number >= async_comp->num_parameters()) {
        return true;
      }
      async_param = async_comp->parameter_instruction(use.operand_number);
      param_index = use.operand_index;
    } else if (use.operand_number == 0 && use.operand_index.size() > 1 &&
               use.operand_index.front() == 0 && use.operand_index.at(1) >= 0 &&
               use.operand_index.at(1) < async_comp->num_parameters()) {
      async_param = async_comp->parameter_instruction(use.operand_index.at(1));
      param_index = ShapeIndex(absl::MakeSpan(use.operand_index)
                                   .subspan(2, use.operand_index.size() - 2));
    } else {
      return true;
    }
    const bool replacing_with_constant =
        use_node->value->defining_instruction() == copy &&
        absl::c_any_of(dataflow_
                           .GetValueSet(copy->operand(0),
                                        use_node->value->defining_index())
                           .values(),
                       [](const HloValue* v) {
                         return v->defining_instruction()->opcode() ==
                                HloOpcode::kConstant;
                       });
    // Inspect all uses of `(async_param, param_index)` that reach `user`,
    // including values forwarded through bitcast, tuple/get-tuple-element,
    // optimization-barrier, add-dependency, call, or passthrough wrappers.
    for (const HloValue* param_val :
         dataflow_.GetValueSet(async_param, param_index).values()) {
      for (const HloUse& inner_use : param_val->GetUses()) {
        if (inner_use.instruction != user) {
          continue;
        }
        if (replacing_with_constant) {
          return false;
        }
        HloInstruction* inner_operand =
            user->mutable_operand(inner_use.operand_number);
        if (!dataflow_.CanShareOperandBufferWithUser(
                inner_operand, inner_use.operand_index, user,
                value.defining_index(), alias_info_)) {
          return false;
        }
      }
    }
    return true;
  }
  if (use_instr != user) {
    return true;
  }
  if ((use_instr->opcode() == HloOpcode::kAsyncUpdate ||
       use_instr->opcode() == HloOpcode::kAsyncDone) &&
      use.operand_number == 0) {
    return true;
  }
  HloInstruction* operand = use_instr->mutable_operand(use.operand_number);
  const HloInstruction* replacing_copy =
      use_node->value->defining_instruction() == copy ? copy : nullptr;
  return dataflow_.CanShareOperandBufferWithUser(operand, use.operand_index,
                                                 user, value.defining_index(),
                                                 alias_info_, replacing_copy);
}

bool CopyRemover::HasIllegalSameInstructionSharing(
    const HloInstruction* copy, const ValueNode* src,
    const ValueNode* dest) const {
  auto use_violates_def_range =
      [this, copy, dest](
          const ValueNode* use_node, const HloUse& use,
          const ValueNode* def_range,
          const absl::flat_hash_map<const HloInstruction*,
                                    absl::InlinedVector<const HloValue*, 1>>*
              def_map,
          absl::Span<const HloValue* const> async_defs) {
        if (IsViewUse(&use) || use.instruction == copy) {
          return false;
        }
        const HloInstruction* use_instr = use.instruction;
        if (def_map == nullptr) {
          const ValueNode* p = def_range;
          do {
            if (p != dest && !CanShareSameInstructionBuffer(copy, use_node, use,
                                                            *p->value)) {
              return true;
            }
            p = p->next;
          } while (p != def_range);
          return false;
        }
        if (auto it = def_map->find(use_instr); it != def_map->end()) {
          for (const HloValue* val : it->second) {
            if (!CanShareSameInstructionBuffer(copy, use_node, use, *val)) {
              return true;
            }
          }
        }
        if (use_instr->IsAsynchronous()) {
          for (const HloValue* val : async_defs) {
            if (!CanShareSameInstructionBuffer(copy, use_node, use, *val)) {
              return true;
            }
          }
        }
        return false;
      };

  auto check_ranges = [&](const ValueNode* use_range,
                          const ValueNode* def_range, bool only_dest_uses) {
    constexpr int64_t kLinearScanThreshold = 4;
    int64_t def_count = 0;
    ForEachValueInRange(def_range, [&](const ValueNode* n) {
      if (n != dest) {
        ++def_count;
      }
    });
    if (def_count == 0) {
      return false;
    }
    std::optional<absl::flat_hash_map<const HloInstruction*,
                                      absl::InlinedVector<const HloValue*, 1>>>
        def_map;
    absl::InlinedVector<const HloValue*, 2> async_defs;
    if (def_count > kLinearScanThreshold) {
      def_map.emplace();
      def_map->reserve(def_count);
      ForEachValueInRange(def_range, [&](const ValueNode* n) {
        if (n == dest) {
          return;
        }
        const HloValue* val = n->value;
        const HloInstruction* def_instr = val->defining_instruction();
        (*def_map)[def_instr].push_back(val);
        if (def_instr->parent() !=
            def_instr->GetModule()->entry_computation()) {
          async_defs.push_back(val);
        }
      });
    }
    const auto* map_ptr = def_map.has_value() ? &*def_map : nullptr;
    if (only_dest_uses) {
      for (const HloUse* use : dest->uses) {
        if (use_violates_def_range(dest, *use, def_range, map_ptr,
                                   async_defs)) {
          return true;
        }
      }
      return false;
    }
    const ValueNode* p = use_range;
    do {
      for (const HloUse* use : p->uses) {
        if (use_violates_def_range(p, *use, def_range, map_ptr, async_defs)) {
          return true;
        }
      }
      p = p->next;
    } while (p != use_range);
    return false;
  };

  if (SameBuffer(src->value, dest->value)) {
    return check_ranges(dest, src, /*only_dest_uses=*/true);
  }
  return check_ranges(src, dest, /*only_dest_uses=*/false) ||
         check_ranges(dest, src, /*only_dest_uses=*/false) ||
         check_ranges(dest, dest, /*only_dest_uses=*/true);
}

bool CopyRemover::ValuesInterfere(const ValueNode* src, const ValueNode* dest,
                                  bool dest_spliced_into_src,
                                  HloInstruction* elided_copy) {
  if (HasIllegalSameInstructionSharing(elided_copy, src, dest)) {
    return true;
  }
  auto build_regions = [this](const ValueNode* start) {
    LiveRangeRegions regions;
    auto find_or_add_comp =
        [&regions](const HloComputation* comp) -> ComputationRegion& {
      for (auto& [existing, instrs] : regions) {
        if (existing == comp) {
          return instrs;
        }
      }
      regions.emplace_back(comp, ComputationRegion{});
      return regions.back().second;
    };
    ForEachValueInRange(start, [&](const ValueNode* node) {
      HloInstruction* def = node->value->instruction();
      find_or_add_comp(def->parent()).push_back({def, {{}, true}});
      for (const HloUse* use : node->uses) {
        find_or_add_comp(use->instruction->parent())
            .push_back({use->instruction, {{def}, false}});
      }
      for (HloInstruction* root_instr : node->root_positions) {
        InstructionInfo info;
        if (root_instr != def) {
          info.value_definitions.push_back(def);
        }
        info.is_root_position = true;
        find_or_add_comp(root_instr->parent())
            .push_back({root_instr, std::move(info)});
      }
    });
    absl::c_sort(regions, [](const auto& a, const auto& b) {
      return a.first->unique_id() < b.first->unique_id();
    });
    for (auto& [comp, instrs] : regions) {
      absl::c_stable_sort(
          instrs, [](const InstructionEntry& a, const InstructionEntry& b) {
            return a.first->unique_id() < b.first->unique_id();
          });
      size_t out = 0;
      for (size_t i = 0; i < instrs.size(); ++i) {
        if (out > 0 && instrs[out - 1].first == instrs[i].first) {
          instrs[out - 1].second.is_definition |=
              instrs[i].second.is_definition;
          instrs[out - 1].second.is_root_position |=
              instrs[i].second.is_root_position;
          for (HloInstruction* def : instrs[i].second.value_definitions) {
            if (!absl::c_linear_search(instrs[out - 1].second.value_definitions,
                                       def)) {
              instrs[out - 1].second.value_definitions.push_back(def);
            }
          }
        } else {
          if (out != i) {
            instrs[out] = std::move(instrs[i]);
          }
          ++out;
        }
      }
      instrs.resize(out);
    }
    return regions;
  };
  LiveRangeRegions src_regions = build_regions(src);
  LiveRangeRegions dest_regions = build_regions(dest);

  auto interferes = [dest_spliced_into_src](RegionRelation r1,
                                            RegionRelation r2) {
    if (r1.overlap && r2.overlap) {
      return true;
    }
    const bool any_intercept = r1.intercept || r2.intercept;
    return (r1.overlap &&
            (dest_spliced_into_src ? r1.intercept : any_intercept)) ||
           (r2.overlap &&
            (dest_spliced_into_src ? any_intercept : r2.intercept));
  };

  auto same_buffer = [this](const HloValue* a, const HloValue* b) {
    return SameBuffer(a, b);
  };
  RelativeLocationAnalysis analysis(ordering_, alias_info_, &dataflow_,
                                    elided_copy);
  RegionRelation r1 =
      analysis.Analyze(src_regions, dest_regions, src->value, same_buffer,
                       [&](RegionRelation r) { return interferes(r, {}); });
  if (interferes(r1, {})) {
    return true;
  }
  RegionRelation r2 =
      analysis.Analyze(dest_regions, src_regions, dest->value, same_buffer,
                       [&](RegionRelation r) { return interferes(r1, r); });
  if (interferes(r1, r2)) {
    return true;
  }
  analysis.CommitControlDependencies();
  return false;
}

void CopyRemover::ForEachValueInRange(
    const ValueNode* start,
    absl::FunctionRef<void(const ValueNode*)> visitor) const {
  const ValueNode* p = start;
  do {
    visitor(p);
    p = p->next;
  } while (p != start);
}

std::string CopyRemover::ToString() const {
  std::string out = "CopyRemover:\n  Def-use chains in each buffer:\n";
  std::vector<const ValueNode*> heads(value_lists_.begin(), value_lists_.end());
  absl::c_sort(heads, [](const ValueNode* a, const ValueNode* b) {
    return a->value->id() < b->value->id();
  });
  for (const ValueNode* head : heads) {
    absl::StrAppend(&out, "    Buffer defined by ",
                    head->value->ToShortString(), ":\n");
    ForEachValueInRange(head, [&](const ValueNode* node) {
      absl::StrAppend(&out, "      ", node->value->ToShortString(), ", uses: ",
                      absl::StrJoin(node->uses, "; ",
                                    [](std::string* s, const HloUse* use) {
                                      absl::StrAppend(s, use->ToString());
                                    }),
                      "\n");
    });
  }
  absl::StrAppend(&out, "  Potentially removable copies:\n");
  std::vector<std::pair<const HloInstruction*, CopyNodes>> copies(
      copy_map_.begin(), copy_map_.end());
  absl::c_sort(copies, [](const auto& a, const auto& b) {
    return a.first->unique_id() < b.first->unique_id();
  });
  for (const auto& [copy, nodes] : copies) {
    absl::StrAppend(&out, "    ", copy->name(), " : ",
                    nodes.src->value->ToShortString(), " => ",
                    nodes.dest->value->ToShortString(), "\n");
  }
  return out;
}

}  // namespace xla
