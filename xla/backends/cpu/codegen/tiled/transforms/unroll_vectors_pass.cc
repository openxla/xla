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

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/VectorInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/backends/cpu/codegen/tiled/transforms/passes.h"  // IWYU pragma: keep

namespace xla::cpu {

#define GEN_PASS_DEF_UNROLLVECTORSPASS
#include "xla/backends/cpu/codegen/tiled/transforms/passes.h.inc"

namespace {

llvm::SmallVector<int64_t> GetTransposeTargetShape(
    mlir::vector::TransposeOp transpose_op, llvm::ArrayRef<int64_t> shape) {
  llvm::ArrayRef<int64_t> perm = transpose_op.getPermutation();
  int64_t rank = shape.size();
  llvm::SmallVector<int64_t> target_shape(rank, 1);
  for (int64_t i = 0; i < rank; ++i) {
    if (i == rank - 1 || perm[i] == rank - 1) {
      target_shape[i] = std::min<int64_t>(shape[i], 16);
    }
  }
  return target_shape;
}

// Returns the target 1D unroll shape for a vector operation by keeping the
// innermost dimension and reducing all leading dimensions to 1.
static std::optional<llvm::SmallVector<int64_t>> GetNativeShape(
    mlir::Operation* op) {
  auto unrollable = mlir::dyn_cast<mlir::VectorUnrollOpInterface>(op);
  if (!unrollable) {
    return std::nullopt;
  }
  auto shape = unrollable.getIterationShapeToUnroll();
  if (!shape || shape->size() <= 1) {
    return std::nullopt;
  }
  if (auto transpose_op = mlir::dyn_cast<mlir::vector::TransposeOp>(op)) {
    llvm::SmallVector<int64_t> target_shape =
        GetTransposeTargetShape(transpose_op, *shape);
    if (target_shape == *shape) {
      return std::nullopt;
    }
    return target_shape;
  }
  if (llvm::all_of(llvm::ArrayRef(*shape).drop_back(),
                   [](int64_t d) { return d == 1; })) {
    return std::nullopt;
  }
  llvm::SmallVector<int64_t> target_shape(shape->size() - 1, 1);
  target_shape.push_back(shape->back());
  return target_shape;
}

class UnrollVectorsPass
    : public impl::UnrollVectorsPassBase<UnrollVectorsPass> {
 public:
  using UnrollVectorsPassBase::UnrollVectorsPassBase;

  void runOnOperation() override {
    mlir::MLIRContext* context = &getContext();
    mlir::RewritePatternSet patterns(context);
    auto unroll_options =
        mlir::vector::UnrollVectorOptions().setNativeShapeFn(GetNativeShape);
    mlir::vector::populateVectorUnrollPatterns(patterns, unroll_options);
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace
}  // namespace xla::cpu
