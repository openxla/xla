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

#ifndef XLA_HLO_TRANSFORMS_SIMPLIFIERS_CALL_BOUNDARY_SIMPLIFIER_H_
#define XLA_HLO_TRANSFORMS_SIMPLIFIERS_CALL_BOUNDARY_SIMPLIFIER_H_

#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/util.h"

namespace xla {

// Simplifies outlined `kCall` boundaries matching `call_filter` while
// preserving unflattened shared callees when callers agree (cloning only for
// divergent call sites):
// 1. Deduplicates identical `kCall` operands and runs layout-sensitive
//    `HloCSE` inside modified callees.
// 2. Visits callees in reverse topological order (consumers before producers)
//    to remove dead instructions and dead parameters (along with newly dead
//    caller operands), deduplicate identical root `kTuple` outputs, and
//    compact unused root `kTuple` elements in a single sweep.
class CallBoundarySimplifier : public HloModulePass {
 public:
  static constexpr absl::string_view kName = "call-boundary-simplifier";

  explicit CallBoundarySimplifier(HloPredicate call_filter = HloPredicateTrue)
      : call_filter_(std::move(call_filter)) {}

  absl::string_view name() const override { return kName; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  HloPredicate call_filter_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_SIMPLIFIERS_CALL_BOUNDARY_SIMPLIFIER_H_
