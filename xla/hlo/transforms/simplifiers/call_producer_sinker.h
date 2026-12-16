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

#ifndef XLA_HLO_TRANSFORMS_SIMPLIFIERS_CALL_PRODUCER_SINKER_H_
#define XLA_HLO_TRANSFORMS_SIMPLIFIERS_CALL_PRODUCER_SINKER_H_

#include <functional>
#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/shape.h"
#include "xla/util.h"

namespace xla {

// Sinks boundary-expanding producer expression trees from producer `kCall`
// computations into consumer `kCall` computations matching `call_filter`.
//
// When repeating blocks (e.g., forward and backward Transformer blocks) are
// outlined as `kCall` computations, activation values saved from producer calls
// to consumer calls cross `kCall` boundaries in the entry computation.
// Materializing size-expanding expressions (broadcasts, upcasts,
// trig/elementwise chains, or slices of already-forwarded projections) across
// the boundary increases peak live memory and blocks fusion inside the consumer
// computation.
//
// Operating directly on the unflattened call graph (splitting shared callees
// only when call sites diverge), this pass exposes the compact leaves of
// byte-reducing producer expressions in `entry` and reconstructs the
// expressions inside consumer callees, leaving now-dead consumer parameters and
// unused producer tuple outputs for `CallBoundarySimplifier` to prune.
//
// See `CallProducerSinkerTest.SinksUpcastAcrossCallBoundaryExample` in
// `call_producer_sinker_test.cc` for a minimal end-to-end HLO example showing
// the module before `CallProducerSinker`, after `CallProducerSinker`, and after
// follow-up `CallBoundarySimplifier`.
class CallProducerSinker : public HloModulePass {
 public:
  // Callback invoked to populate target-specific tiling/layout metadata after a
  // dense minor-to-major layout is constructed for an element-type-changing
  // boundary adaptation. May be null when no target-specific tiling is needed.
  using LayoutUpdateFn = std::function<void(Shape*)>;

  static constexpr absl::string_view kName = "call-producer-sinker";

  explicit CallProducerSinker(LayoutUpdateFn update_layout = nullptr,
                              HloPredicate call_filter = HloPredicateTrue)
      : update_layout_(std::move(update_layout)),
        call_filter_(call_filter ? std::move(call_filter) : HloPredicateTrue) {}

  absl::string_view name() const override { return kName; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  LayoutUpdateFn update_layout_;
  HloPredicate call_filter_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_SIMPLIFIERS_CALL_PRODUCER_SINKER_H_
