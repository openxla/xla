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

#include "xla/tpu_ctl/ir/xla_tpu_ctl_attrs.h"

#include <cstdint>

#include "llvm/ADT/STLFunctionalExtras.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"

namespace xla::tpu_ctl {

mlir::LogicalResult LayoutAttr::verify(
    llvm::function_ref<mlir::InFlightDiagnostic()> emit_error,
    mlir::DenseI64ArrayAttr minor_to_major, mlir::ArrayAttr tiles) {
  if (!minor_to_major) {
    return emit_error() << "minor_to_major must not be null";
  }
  if (!mlir::isPermutationVector(minor_to_major.asArrayRef())) {
    return emit_error() << "minor_to_major must be a permutation of 0..rank-1";
  }
  if (tiles) {
    for (mlir::Attribute attr : tiles) {
      auto tile = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(attr);
      if (!tile) {
        return emit_error()
               << "each entry in tiles must be a DenseI64ArrayAttr";
      }
      if (tile.empty()) {
        return emit_error() << "tile dimensions must not be empty";
      }
      for (int64_t dim : tile.asArrayRef()) {
        if (dim <= 0) {
          return emit_error()
                 << "tile dimensions must be positive, got " << dim;
        }
      }
    }
  }
  return mlir::success();
}

}  // namespace xla::tpu_ctl
