/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/service/cpu_gpu_shape_verifier.h"

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_format.h"
#include "tsl/platform/errors.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/computation_layout.h"
#include "xla/service/hlo_verifier.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla {

absl::Status CpuGpuShapeVerifier::Preprocess(HloInstruction* hlo) {
  ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachSubshapeWithStatus(
      hlo->shape(), [&](const Shape& shape, const ShapeIndex&) {
        if (shape.has_layout()) {
          if (!shape.layout().bit_planes().empty()) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "The XLA CPU/GPU backend does not support bit-plane layouts: "
                "%s",
                hlo->ToString()));
          }
          if (!primitive_util::IsSubByteNonPredType(shape.element_type()) &&
              shape.layout().element_size_in_bits() != 0) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "The XLA CPU/GPU backend does not support custom element sizes "
                "on non-sub-byte types: %s",
                hlo->ToString()));
          }
        }
        return absl::OkStatus();
      }));

  return ShapeVerifier::Preprocess(hlo);
}

absl::Status CpuGpuShapeVerifier::VerifyEntryComputationLayout(
    const HloModule& module) {
  auto check_no_bit_planes = [&](const Shape& shape) -> absl::Status {
    return ShapeUtil::ForEachSubshapeWithStatus(
        shape, [&](const Shape& subshape, const ShapeIndex&) {
          if (subshape.has_layout() &&
              !subshape.layout().bit_planes().empty()) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "The XLA CPU/GPU backend does not support bit-plane layouts in "
                "entry_computation_layout: %s",
                subshape.ToString(/*print_layout=*/true)));
          }
          return absl::OkStatus();
        });
  };
  const ComputationLayout& layout = module.entry_computation_layout();
  for (int i = 0; i < layout.parameter_count(); ++i) {
    ABSL_RETURN_IF_ERROR(check_no_bit_planes(layout.parameter_shape(i)));
  }
  ABSL_RETURN_IF_ERROR(check_no_bit_planes(layout.result_shape()));
  return ShapeVerifier::VerifyEntryComputationLayout(module);
}

}  // namespace xla
