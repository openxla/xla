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

#ifndef XLA_HLO_TRANSFORMS_CALL_OUTLINER_H_
#define XLA_HLO_TRANSFORMS_CALL_OUTLINER_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

class HloInstruction;

// This pass uses information from the call-marker pass to outline previously
// inlined computations.
class CallOutliner : public HloModulePass {
 public:
  absl::string_view name() const override { return "call-outliner"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  static constexpr absl::string_view kDefaultOutlinedComputationName =
      "outlined_computation";

  // Represents a block of instructions bounded by call markers (`_before` and
  // `_after` custom-call instructions) that is a candidate for being outlined
  // into a new computation.
  struct OutlineBlock {
    HloInstruction* before;
    HloInstruction* after;
    std::vector<HloInstruction*> body;
    absl::flat_hash_set<HloInstruction*> body_set;
  };

  // Creates parameters for the new computation corresponding to the operands
  // of the `_before` marker.
  void InitializeParameters(const OutlineBlock& block,
                            HloComputation::Builder& builder,
                            std::vector<HloInstruction*>& new_parameters,
                            std::vector<HloInstruction*>& old_operands);

  // Resolves an original computation operand to its counterpart in the new
  // computation: returns an existing mapping, a lazily reconstructed `_before`
  // tuple, a cloned pure external constant/iota unary chain, or a new `extra_N`
  // capture.
  HloInstruction* GetOrCreateMappedOperand(
      HloInstruction* operand, const OutlineBlock& block,
      HloComputation::Builder& builder,
      std::vector<HloInstruction*>& new_parameters,
      std::vector<HloInstruction*>& old_operands);

  // Pushes a `_before` marker onto the stack and records its index.
  void HandleBeforeMarker(HloInstruction* instruction);

  // Collects instructions in `[before, after]` in topological order and
  // validates boundary/escape/control invariants before mutating the block.
  absl::StatusOr<OutlineBlock> CollectBlockBody(HloInstruction* before,
                                                HloInstruction* after);

  // Constructs the new computation from `block`, handling parameter mapping and
  // external captures.
  absl::StatusOr<HloComputation*> BuildOutlinedComputation(
      HloModule* module, const OutlineBlock& block,
      std::vector<HloInstruction*>& old_operands);

  // Outlines `[innermost_before, innermost_after]` and replaces it with a call.
  absl::Status OutlineAndReplaceBlock(HloModule* module,
                                      HloComputation* computation,
                                      HloInstruction* innermost_before,
                                      HloInstruction* innermost_after);

  // Resolves abandoned blocks and triggers outlining when an `_after` marker is
  // seen.
  absl::StatusOr<bool> HandleAfterMarker(HloModule* module,
                                         HloComputation* computation,
                                         HloInstruction* instruction);

  // Main loop for processing a computation in post-order to find and outline
  // blocks.
  absl::StatusOr<bool> OutlineComputation(
      HloModule* module, HloComputation* computation,
      const absl::flat_hash_set<absl::string_view>& execution_threads);

  // Maps instructions from the original computation to their cloned
  // counterparts in the newly built outlined computation.
  absl::flat_hash_map<HloInstruction*, HloInstruction*>
      original_to_outlined_map_;

  // Stack of active `_before` markers during marker traversal of a computation.
  // Pushed when a `_before` marker is seen, and popped when a matching `_after`
  // marker is seen (or checked for unbalanced/overlapping markers).
  std::vector<HloInstruction*> stack_;

  // Topological post-order rank of instructions in the active computation.
  absl::flat_hash_map<const HloInstruction*, int64_t> instruction_rank_;

  // Maps computation names (from frontend attributes of markers) to their
  // indices in `stack_`. This enables fast lookup of the matching `_before`
  // marker when an `_after` marker is encountered. A vector of indices is
  // used to handle multiple markers with the same name correctly.
  absl::flat_hash_map<std::string, std::vector<int>> name_to_stack_indices_;
};
}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_CALL_OUTLINER_H_
