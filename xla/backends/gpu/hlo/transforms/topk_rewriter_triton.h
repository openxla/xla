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

#include "xla/hlo/ir/hlo_instruction.h"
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

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_TOPK_REWRITER_TRITON_H_
