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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_TOPK_REWRITER_TRITON_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_TOPK_REWRITER_TRITON_H_

#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.h"

namespace xla {
namespace gpu {

// Checks the static operand and (values, S32 indices) result shapes shared by
// the splitter and the Triton rewriter. Only the last dimension may shrink.
bool HasValidStaticTopKShapes(const HloInstruction& instr);

// Returns true for a static F32 or BF16 "TopK" call with a descending
// total-order comparator, supported shape, ROCm target, and Triton TopK
// enabled. Require a feasible one-row tile before skipping the ordinary
// fallback. The splitter can supply the proposed input shape of a chunk or
// merge before creating any instructions.
bool IsTritonTopKCandidate(const HloInstruction& instr,
                           const se::DeviceDescription& device_info,
                           const Shape* planned_input = nullptr);

// Rewrites each "TopK" custom call that `IsTritonTopKCandidate` accepts into a
// custom fusion of a TopK op, code-generated with the Triton fusion emitter.
// Each fusion gets the block-level config with the cost model's best tiling.
// A candidate that cannot be tiled is an error: no pass after this one
// prepares a sort for code generation. It does not check the comparator: the
// caller must first run TopkDecomposer on calls rejected by the candidate
// check, before layout normalization changes comparator expressions.
class TopKRewriterTriton : public HloModulePass {
 public:
  TopKRewriterTriton(const se::DeviceDescription& device_info,
                     HloCostAnalysis::ShapeSizeFunction shape_size,
                     mlir::MLIRContext* mlir_context)
      : device_info_(device_info),
        shape_size_(std::move(shape_size)),
        mlir_context_(mlir_context) {}

  absl::string_view name() const override { return "topk-rewriter-triton"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  const se::DeviceDescription& device_info_;
  HloCostAnalysis::ShapeSizeFunction shape_size_;
  mlir::MLIRContext* mlir_context_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_TOPK_REWRITER_TRITON_H_
