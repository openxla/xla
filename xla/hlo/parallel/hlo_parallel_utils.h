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

#ifndef XLA_HLO_PARALLEL_HLO_PARALLEL_UTILS_H_
#define XLA_HLO_PARALLEL_HLO_PARALLEL_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/shape.h"
#include "xla/util.h"

namespace xla::parallel {

inline constexpr absl::string_view kInlineableAttr = "inlineable";
inline constexpr absl::string_view kXlaLateInlinePolicy = "xla_late";

// Callback invoked to populate target-specific tiling/layout metadata after a
// dense minor-to-major layout is constructed for an element-type-changing
// boundary adaptation. May be null when no target-specific tiling is needed.
using LayoutUpdateFn = std::function<void(Shape*)>;

// A simplifiable outlined computation and all of its matching `kCall`
// instructions in `entry`, ordered by `entry` post-order.
struct CalleeCallersGroup {
  HloComputation* callee;
  std::vector<HloInstruction*> callers;
};

// Returns true if `inst` carries `frontend_attributes={inlineable="xla_late"}`.
bool HasXlaLateInlineableAttr(const HloInstruction* inst);

// Returns true if `inst` is a single-target `kCall` instruction annotated with
// `inlineable="xla_late"`.
bool IsXlaLateCall(const HloInstruction* inst);

// Returns true if `module` contains at least one `IsXlaLateCall` instruction
// (skipping async computations when `skip_async_computations` is true).
bool HasXlaLateCall(const HloModule& module,
                    bool skip_async_computations = true);

// Returns true if `computation` has at least one caller and all of its callers
// satisfy `IsXlaLateCall` (requiring both `computation` and all caller parent
// computations to be on the main execution thread when `main_thread_only` is
// true).
bool IsXlaLateCallee(const HloComputation& computation,
                     bool main_thread_only = false);

// Returns true if `callee` is called exclusively by unsharded,
// control-dependency-free `kCall` instructions in `entry` that satisfy
// `call_filter`.
//
// Modifying `callee` in-place (or splitting it across callers in `entry`) is
// sound when all of its call sites live in `entry` and carry no sharding or
// control dependencies that would be invalidated by boundary signature changes.
bool IsSimplifiableCallee(const HloComputation* callee,
                          const HloComputation* entry,
                          HloPredicate call_filter = IsXlaLateCall);

// Collects all simplifiable callees matching `call_filter` and their callers in
// `entry` post-order (producers appear before consumers).
std::vector<CalleeCallersGroup> GetSimplifiableCalleesInPostOrder(
    HloComputation* entry, HloPredicate call_filter = IsXlaLateCall);

// Groups all `kGetTupleElement` users of `call` by their `tuple_index()`.
absl::flat_hash_map<int64_t, std::vector<HloInstruction*>>
GroupGetTupleElementsByIndex(HloInstruction* call);

// Adapts `shape` to match `target_shape`'s layout when both shapes are arrays
// with identical dimensions and memory space. When element types differ (e.g.,
// BF16 vs. F32) and minor-to-major orders differ, reconstructs a dense layout
// with `target_shape`'s minor-to-major order and invokes `update_layout` (if
// non-null) to compute target tiling.
Shape WithUpdatedLayoutIfSameDims(const LayoutUpdateFn& update_layout,
                                  Shape shape, const Shape& target_shape);

// Inserts a layout-changing `kCopy` on `value` in `computation` if needed to
// match `target_shape`'s layout.
HloInstruction* MatchShapeLayoutIfSameDims(const LayoutUpdateFn& update_layout,
                                           HloInstruction* value,
                                           const Shape& target_shape,
                                           HloComputation* computation);

// Partitions `group.callers` into equivalence classes by `key_fn(call)`.
//
// Unflattened call-graph preservation:
//   - If all callers in `group` produce the same `Key`, `group.callee` is
//     retained in-place without cloning.
//   - If callers diverge into M > 1 distinct keys, the first equivalence class
//     keeps `group.callee` and each remaining equivalence class receives a
//     single newly cloned computation shared by all callers in that class.
template <typename Key, typename KeyFn>
std::vector<std::pair<CalleeCallersGroup, Key>> SplitCalleeByCallerKey(
    const CalleeCallersGroup& group, KeyFn key_fn) {
  std::vector<std::pair<CalleeCallersGroup, Key>> result;
  for (HloInstruction* call : group.callers) {
    Key key = key_fn(call);
    auto it = absl::c_find_if(
        result, [&](const auto& entry) { return entry.second == key; });
    if (it != result.end()) {
      it->first.callers.push_back(call);
    } else {
      result.push_back(
          {CalleeCallersGroup{/*callee=*/nullptr, {call}}, std::move(key)});
    }
  }
  if (result.empty()) {
    return result;
  }
  result[0].first.callee = group.callee;
  HloModule* module = group.callee->parent();
  for (size_t i = 1; i < result.size(); ++i) {
    HloComputation* clone =
        module->AddEmbeddedComputation(group.callee->Clone());
    result[i].first.callee = clone;
    for (HloInstruction* call : result[i].first.callers) {
      call->set_to_apply(clone);
    }
  }
  return result;
}

}  // namespace xla::parallel

#endif  // XLA_HLO_PARALLEL_HLO_PARALLEL_UTILS_H_
