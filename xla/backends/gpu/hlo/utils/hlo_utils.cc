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

#include "xla/backends/gpu/hlo/utils/hlo_utils.h"

#include "absl/algorithm/container.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/codegen/ir_emission_utils.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/layout_util.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla::gpu {

bool IsCustomCallToTopK(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kCustomCall &&
         hlo.custom_call_target() == kTopKCustomCallTarget;
}

bool EmitsNoThunks(const HloInstruction& hlo) {
  switch (hlo.opcode()) {
    // The module is already scheduled, so instructions that only order other
    // instructions are no-ops.
    case HloOpcode::kAddDependency:
    case HloOpcode::kAfterAll:
    // Their semantics are encoded by buffer assignment.
    case HloOpcode::kBitcast:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kParameter:
    case HloOpcode::kTuple:
    // Constants are emitted as globals that are initialized when the
    // executable is loaded.
    case HloOpcode::kConstant:
      return true;
    case HloOpcode::kCustomCall:
      return hlo.custom_call_target() == kNopCustomCallTarget ||
             hlo.custom_call_target() == kPinCustomCallTarget ||
             hlo.custom_call_target() == kUnpinCustomCallTarget ||
             hlo.custom_call_target() == kCreateBufferCustomCallTarget;
    default:
      return false;
  }
}

bool IsMemcpyFusion(absl::Span<const HloInstructionAdaptor> roots) {
  return absl::c_all_of(roots, [](const HloInstructionAdaptor& root_adaptor) {
    const HloInstruction& root = root_adaptor.instruction();
    return root.opcode() == HloOpcode::kCopy &&
           root.operand(0)->opcode() == HloOpcode::kParameter &&
           LayoutUtil::Equal(root.operand(0)->shape().layout(),
                             root.shape().layout());
  });
}

bool LaunchesWorkOnStream(const HloInstruction& hlo) {
  // Sorts that EmitBitonicSort emits no kernel for: empty keys, or a sort
  // dimension of size 1 (then only a copy, if the buffers differ). Other
  // operations without elements are replaced with constants by
  // ZeroSizedHloElimination, which skips sorts with values: they are tuples.
  if (const auto* sort = DynCast<HloSortInstruction>(&hlo)) {
    const Shape& keys = sort->operand(0)->shape();
    return !ShapeUtil::IsZeroElementArray(keys) &&
           keys.dimensions(sort->sort_dimension()) > 1;
  }
  // Memcpy fusions do nothing if the source and destination buffers are the
  // same, which is not known here.
  if (hlo.opcode() == HloOpcode::kFusion) {
    return !IsMemcpyFusion(HloFusionAdaptor::ForInstruction(&hlo)->GetRoots());
  }
  return hlo.opcode() == HloOpcode::kCopy || IsCublasGemm(hlo) ||
         IsCustomCallToDnnConvolution(hlo);
}

}  // namespace xla::gpu
