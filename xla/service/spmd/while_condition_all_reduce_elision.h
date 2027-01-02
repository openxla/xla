/* Copyright 2027 The OpenXLA Authors.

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

#ifndef XLA_SERVICE_SPMD_WHILE_CONDITION_ALL_REDUCE_ELISION_H_
#define XLA_SERVICE_SPMD_WHILE_CONDITION_ALL_REDUCE_ELISION_H_

#include <cstdint>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla::spmd {

// Post-SPMD pass that elides redundant predicate all-reduce collective(s) in
// `kWhile` condition computations when shards (or coupled collective clusters)
// can terminate independently with identical semantics.
//
// Soundness theorem (sketch):
// Let a partitioned `while` loop have body B and condition
//   g(s) = OR_{c in C} l_c(s_c)
// (or De Morgan dual `NOT(AND_{c in C} d_c(s_c))` with l_c = NOT(d_c)), where
// C partitions the device set into coupled clusters induced by intra-loop
// collectives and any retained condition all-reduces. Suppose:
//   (H1) Cluster independence & purity: no collective or observable side effect
//        crosses between distinct clusters c != c' in B or l, and all devices
//        within each cluster c evaluate the same cluster predicate l_c(s_c).
//   (H2) Local quiescence on live state V_obs: for every cluster c and state
//        s_c, l_c(s_c) == false implies B_c(s_c)|_{V_obs} == s_c|_{V_obs}.
//
// Then by induction on iteration count t:
//   1. Trajectories before local exit T_c are coupled: s_c^(t) == s~_c^(t).
//   2. Once l_c(s_c^(T_c)) == false, quiescence (H2) is absorbing:
//      s_c^(T_c + k)|_{V_obs} == s~_c^(T_c)|_{V_obs} and l_c remains false.
//   3. Global trip count satisfies T_global = max_{c in C} T_c.
//   4. Whenever T_global < infinity, s~_c^(T_c)|_{V_obs} ==
//   s_c^(T_global)|_{V_obs}
//      pointwise for every cluster c (which also preserves all output sharding
//      and replication invariants automatically).
class WhileConditionAllReduceElision : public HloModulePass {
 public:
  // `unpadded_reduce_inputs` optionally maps a partitioned scalar predicate
  // `kReduce` to its pre-`PadWithValue` input when uneven sharding padded it.
  WhileConditionAllReduceElision(
      int64_t num_partitions, int64_t num_replicas,
      const absl::flat_hash_map<const HloInstruction*, const HloInstruction*>*
          unpadded_reduce_inputs = nullptr)
      : num_partitions_(num_partitions),
        num_replicas_(num_replicas),
        unpadded_reduce_inputs_(unpadded_reduce_inputs) {}

  absl::string_view name() const override {
    return "while-condition-all-reduce-elision";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  int64_t num_partitions_;
  int64_t num_replicas_;
  const absl::flat_hash_map<const HloInstruction*, const HloInstruction*>*
      unpadded_reduce_inputs_;
};

}  // namespace xla::spmd

#endif  // XLA_SERVICE_SPMD_WHILE_CONDITION_ALL_REDUCE_ELISION_H_
