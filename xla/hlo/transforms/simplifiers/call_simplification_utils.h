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

// Utilities for collecting eligible HLO call groups in deterministic post-order
// and partitioning callers of a shared callee by caller-specific keys.

#ifndef XLA_HLO_TRANSFORMS_SIMPLIFIERS_CALL_SIMPLIFICATION_UTILS_H_
#define XLA_HLO_TRANSFORMS_SIMPLIFIERS_CALL_SIMPLIFICATION_UTILS_H_

#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/log/check.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/util.h"

namespace xla {

// Groups a called computation with all of its matching `kCall` sites in
// deterministic parent post-order.
struct CalleeCallersGroup {
  HloComputation* callee;
  std::vector<HloInstruction*> callers;
};

// A single caller-key equivalence class produced by `SplitCalleeByCallerKey`.
template <typename Key>
struct SplitCalleeGroup {
  Key key;
  CalleeCallersGroup group;
};

// Collects all callees invoked by `kCall` instructions in `parent` (in
// deterministic `parent->MakeInstructionPostOrder()` order) that are eligible
// for boundary rewriting: every caller of the callee must reside in `parent`,
// satisfy `call_filter` (or match unconditionally if `call_filter` is null),
// and have no sharding, control dependencies, composite semantics, or
// output-to-operand aliasing.
std::vector<CalleeCallersGroup> CollectCallGroupsInPostOrder(
    HloComputation* absl_nullable parent,
    const HloPredicate& call_filter = HloPredicateTrue);

// Partitions `group.callers` into equivalence classes by `key_fn(caller)`.
// Requires `group.callers` to contain every caller of `group.callee`.
// The first equivalence class retains `group.callee` in-place (zero cloning
// when all callers agree); each additional equivalence class receives a
// freshly cloned callee in `group.callee->parent()`.
template <typename KeyFn>
std::vector<SplitCalleeGroup<
    std::decay_t<std::invoke_result_t<KeyFn&, HloInstruction*>>>>
SplitCalleeByCallerKey(const CalleeCallersGroup& group, KeyFn&& key_fn) {
  using Key = std::decay_t<std::invoke_result_t<KeyFn&, HloInstruction*>>;
  CHECK_EQ(group.callers.size(), group.callee->caller_instructions().size())
      << "SplitCalleeByCallerKey requires all callers of "
      << group.callee->name();

  struct CallerBucket {
    Key key;
    std::vector<HloInstruction*> callers;
  };
  std::vector<CallerBucket> buckets;
  for (HloInstruction* caller : group.callers) {
    Key key = key_fn(caller);
    auto it = absl::c_find_if(
        buckets, [&](const CallerBucket& entry) { return entry.key == key; });
    if (it == buckets.end()) {
      buckets.push_back(CallerBucket{std::move(key), {caller}});
    } else {
      it->callers.push_back(caller);
    }
  }

  std::vector<SplitCalleeGroup<Key>> result;
  result.reserve(buckets.size());
  HloModule* module = group.callee->parent();
  for (size_t i = 0; i < buckets.size(); ++i) {
    HloComputation* target_callee = group.callee;
    if (i > 0) {
      target_callee = module->AddEmbeddedComputation(group.callee->Clone());
      for (HloInstruction* caller : buckets[i].callers) {
        caller->set_to_apply(target_callee);
      }
    }
    result.push_back(SplitCalleeGroup<Key>{
        std::move(buckets[i].key),
        CalleeCallersGroup{target_callee, std::move(buckets[i].callers)}});
  }
  return result;
}

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_SIMPLIFIERS_CALL_SIMPLIFICATION_UTILS_H_
