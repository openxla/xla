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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_SHARDED_WEIGHT_GRADIENT_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_SHARDED_WEIGHT_GRADIENT_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla::gpu {

// Exchanges dot operands to compute an output shard directly. This reassociates
// the local BF16 dot with the inter-partition sum and is explicitly opt-in.
//
// Supported patterns: a BF16 dot with exactly one batch dimension (larger than
// one) and one free dimension per operand, whose only user is a BF16 sum
// reduce-scatter over the full, ordered partition group (a single replica group
// {0, ..., N-1} with global device ids, replica_count == 1). The rewrite is
// applied only when the estimated communication savings pass the profitability
// thresholds.
class ShardedWeightGradient : public HloModulePass {
 public:
  ShardedWeightGradient() = default;
  absl::string_view name() const override { return "sharded-weight-gradient"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_SHARDED_WEIGHT_GRADIENT_H_
