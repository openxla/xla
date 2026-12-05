/* Copyright 2023 The StableHLO Authors.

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

#include "stablehlo_ext/transforms/sdy_refine_shapes.h"

#include <cstdint>
#include <optional>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Support/LLVM.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/transforms/StablehloRefineShapes.h"

namespace mlir {
namespace stablehlo_ext {

namespace {

// Returns true if `op` consumes an integer shape/dim-var operand during shape
// refinement (dynamic shape ops, non-inlined calls, or SDY/MPMD region ops).
bool isShapeConsumer(Operation* op) {
  return isa<stablehlo::DynamicBroadcastInDimOp, stablehlo::DynamicReshapeOp,
             stablehlo::DynamicIotaOp, stablehlo::DynamicPadOp,
             stablehlo::RealDynamicSliceOp, stablehlo::DynamicGatherOp,
             stablehlo::DynamicConvOp, func::CallOp, sdy::ManualComputationOp,
             sdy::NamedComputationOp>(op) ||
         op->getDialect()->getNamespace() == "mpmd";
}

// Returns true if `type` is a static rank <= 1 signless integer tensor.
bool isIntegerShapeType(Type type) {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  return tensorType && tensorType.hasStaticShape() &&
         tensorType.getRank() <= 1 &&
         tensorType.getElementType().isSignlessInteger();
}

// Extracts a `stablehlo.constant` defining `value`, looking through fully
// replicated `sdy.sharding_constraint` ops.
stablehlo::ConstantOp getShapeConstantOp(Value value) {
  if (auto shardingConstraint =
          value.getDefiningOp<sdy::ShardingConstraintOp>()) {
    if (sdy::isFullyReplicatedWithoutUnreducedAxes(
            shardingConstraint.getSharding())) {
      value = shardingConstraint.getInput();
    }
  }
  auto constOp = value.getDefiningOp<stablehlo::ConstantOp>();
  if (!constOp || !isIntegerShapeType(constOp.getType())) return nullptr;
  return constOp;
}

// Refines block argument types in place via `stablehlo::refineValues` and
// re-enqueues inner users whose operand types changed so the enclosing greedy
// rewrite driver converges in a single pass without nested
// `applyPatternsGreedily` invocations.
bool refineRegionBlockArguments(PatternRewriter& rewriter, Operation* regionOp,
                                ArrayRef<BlockArgument> blockArguments,
                                TypeRange targetTypes) {
  SmallVector<Type> oldTypes = llvm::to_vector(TypeRange(blockArguments));
  rewriter.startOpModification(regionOp);
  if (failed(stablehlo::refineValues(rewriter, regionOp, blockArguments,
                                     targetTypes))) {
    rewriter.cancelOpModification(regionOp);
    return false;
  }
  rewriter.finalizeOpModification(regionOp);

  llvm::SmallSetVector<Operation*, 8> usersToNotify;
  for (auto [arg, oldType] : llvm::zip(blockArguments, oldTypes)) {
    if (arg.getType() == oldType) continue;
    for (Operation* user : arg.getUsers()) {
      usersToNotify.insert(user);
    }
  }
  for (Operation* user : usersToNotify) {
    rewriter.modifyOpInPlace(user, [] {});
  }
  return true;
}

// Computes local block argument types for `manualComputation` from its global
// operand types, preserving non-tensor types (such as `!stablehlo.token`).
// Returns failure if any global tensor dimension is not divisible by its manual
// sharding (so `getLocalTensorType` returns null).
FailureOr<SmallVector<Type>> getLocalBlockArgTypes(
    sdy::ManualComputationOp manualComputation, sdy::MeshAttr mesh) {
  ArrayRef<sdy::AxisRefAttr> manualAxes = manualComputation.getManualAxes();
  SmallVector<Type> localBlockArgTypes;
  localBlockArgTypes.reserve(manualComputation.getNumOperands());
  for (auto [globalType, inSharding] :
       llvm::zip_equal(manualComputation->getOperandTypes(),
                       manualComputation.getInShardings().getShardings())) {
    if (auto rankedType = dyn_cast<RankedTensorType>(globalType)) {
      Type localType = sdy::eraseFreeAxes(inSharding, manualAxes)
                           .getLocalTensorType(rankedType, mesh);
      if (!localType) return failure();
      localBlockArgTypes.push_back(localType);
    } else {
      localBlockArgTypes.push_back(globalType);
    }
  }
  return localBlockArgTypes;
}

// Computes global result types for `manualComputation` from its `sdy.return`
// terminator operand types, preserving non-tensor types.
SmallVector<Type> getGlobalResultTypes(
    sdy::ManualComputationOp manualComputation, sdy::MeshAttr mesh) {
  ArrayRef<sdy::AxisRefAttr> manualAxes = manualComputation.getManualAxes();
  SmallVector<Type> globalResultTypes;
  globalResultTypes.reserve(manualComputation.getNumResults());
  for (auto [localType, sharding] :
       llvm::zip_equal(sdy::getBodyTerminatorOpOperandTypes(manualComputation),
                       manualComputation.getOutShardings().getShardings())) {
    if (auto rankedType = dyn_cast<RankedTensorType>(localType)) {
      globalResultTypes.push_back(sdy::eraseFreeAxes(sharding, manualAxes)
                                      .getGlobalTensorType(rankedType, mesh));
    } else {
      globalResultTypes.push_back(localType);
    }
  }
  return globalResultTypes;
}

// Propagates replicated integer shape `stablehlo.constant` operands into
// `IsolatedFromAbove` region bodies (such as `sdy.manual_computation` and
// `sdy.named_computation`) so shape computations inside the body can fold and
// refine dynamic ops:
// - rank-0 scalar integer constants (dim vars) are propagated unconditionally;
// - rank-1 integer constants are propagated only when every inner user is a
//   shape consumer (never cloning non-shape 1D data/index tables).
// Leaves the operand and block argument in place to preserve verifier
// invariants (e.g. `in_shardings` arity).
bool propagateShapeConstantsIntoRegion(
    PatternRewriter& rewriter, Region& body, ValueRange operands,
    llvm::function_ref<bool(int64_t, RankedTensorType)> isReplicated) {
  bool changed = false;
  Block& entryBlock = body.front();
  PatternRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(&entryBlock);
  for (auto [idx, operand, blockArg] :
       llvm::enumerate(operands, entryBlock.getArguments())) {
    if (blockArg.use_empty()) continue;
    auto constOp = getShapeConstantOp(operand);
    if (!constOp) continue;
    auto constType = constOp.getType();
    if (blockArg.getType() != constType || !isReplicated(idx, constType)) {
      continue;
    }
    if (constType.getRank() > 0 &&
        !llvm::all_of(blockArg.getUsers(), isShapeConsumer)) {
      continue;
    }
    auto clonedConst = stablehlo::ConstantOp::create(rewriter, constOp.getLoc(),
                                                     constOp.getValue());
    rewriter.replaceAllUsesWith(blockArg, clonedConst.getResult());
    changed = true;
  }
  return changed;
}

struct RefineManualComputationOpPattern
    : public OpRewritePattern<sdy::ManualComputationOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(sdy::ManualComputationOp op,
                                PatternRewriter& rewriter) const override {
    sdy::MeshAttr mesh =
        sdy::getCommonMesh(op.getInShardings().getShardings(),
                           op.getOutShardings().getShardings(), op);
    FailureOr<SmallVector<Type>> localBlockArgTypes =
        getLocalBlockArgTypes(op, mesh);
    if (failed(localBlockArgTypes)) {
      return rewriter.notifyMatchFailure(op, "non-divisible local tensor type");
    }

    bool changed = refineRegionBlockArguments(
        rewriter, op, op.getBody().getArguments(), *localBlockArgTypes);

    ArrayRef<sdy::AxisRefAttr> manualAxes = op.getManualAxes();
    auto inShardings = op.getInShardings().getShardings();
    changed |= propagateShapeConstantsIntoRegion(
        rewriter, op.getBody(), op.getOperands(),
        [&](int64_t idx, RankedTensorType) {
          return inShardings[idx].getUnreducedAxes().empty() &&
                 sdy::isFullyReplicatedWithoutUnreducedAxes(
                     sdy::eraseFreeAxes(inShardings[idx], manualAxes));
        });

    SmallVector<Type> globalResultTypes = getGlobalResultTypes(op, mesh);
    if (succeeded(
            stablehlo::refineReturnTypes(rewriter, op, globalResultTypes))) {
      changed = true;
    }
    return success(changed);
  }
};

struct RefineNamedComputationOpPattern
    : public OpRewritePattern<sdy::NamedComputationOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(sdy::NamedComputationOp op,
                                PatternRewriter& rewriter) const override {
    bool changed = refineRegionBlockArguments(
        rewriter, op, op.getBody().getArguments(), op.getOperandTypes());

    std::optional<sdy::TensorShardingPerValueAttr> inShardings =
        op.getInShardings();
    changed |= propagateShapeConstantsIntoRegion(
        rewriter, op.getBody(), op.getOperands(),
        [&](int64_t idx, RankedTensorType) {
          if (!inShardings.has_value()) return true;
          return sdy::isFullyReplicatedWithoutUnreducedAxes(
              inShardings->getShardings()[idx]);
        });

    SmallVector<Type> resultTypes(
        op.getBody().front().getTerminator()->getOperandTypes());
    if (succeeded(stablehlo::refineReturnTypes(rewriter, op, resultTypes))) {
      changed = true;
    }
    return success(changed);
  }
};

// Propagates refined operand types of `sdy.return` back to the enclosing
// `sdy.manual_computation` or `sdy.named_computation` results.
struct UpdateSdyRegionTypePattern : public OpRewritePattern<sdy::ReturnOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(sdy::ReturnOp op,
                                PatternRewriter& rewriter) const override {
    Operation* parentOp = op->getParentOp();
    if (auto manualComp = dyn_cast<sdy::ManualComputationOp>(parentOp)) {
      sdy::MeshAttr mesh = sdy::getCommonMesh(
          manualComp.getInShardings().getShardings(),
          manualComp.getOutShardings().getShardings(), manualComp);
      return stablehlo::refineReturnTypes(
          rewriter, manualComp, getGlobalResultTypes(manualComp, mesh));
    }
    if (auto namedComp = dyn_cast<sdy::NamedComputationOp>(parentOp)) {
      return stablehlo::refineReturnTypes(
          rewriter, namedComp, llvm::to_vector(op.getOperandTypes()));
    }
    return failure();
  }
};

// Folds `sdy.sharding_constraint` on fully replicated integer shape constants
// only when every user is a shape consumer, so `hlo::matchInts` can match shape
// operands directly without stripping sharding/mesh constraints from any
// non-shape computation (including rank-0 scalars in multi-mesh modules).
struct FoldShapeShardingConstraintPattern
    : public OpRewritePattern<sdy::ShardingConstraintOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(sdy::ShardingConstraintOp op,
                                PatternRewriter& rewriter) const override {
    auto constOp = op.getInput().getDefiningOp<stablehlo::ConstantOp>();
    if (!constOp || !isIntegerShapeType(op.getType())) return failure();
    if (!sdy::isFullyReplicatedWithoutUnreducedAxes(op.getSharding())) {
      return failure();
    }
    if (op->use_empty() || !llvm::all_of(op->getUsers(), isShapeConsumer)) {
      return failure();
    }
    rewriter.replaceOp(op, constOp.getResult());
    return success();
  }
};

struct RefineInferTypeOpInterfacePattern
    : public OpInterfaceRewritePattern<InferTypeOpInterface> {
  explicit RefineInferTypeOpInterfacePattern(MLIRContext* context)
      : OpInterfaceRewritePattern(context, /*benefit=*/0) {}
  LogicalResult matchAndRewrite(InferTypeOpInterface op,
                                PatternRewriter& rewriter) const override {
    // Unlike in TensorFlow's type inference pass, here we work only with
    // allowlisted ops to focus our support on well-defined semantics of
    // StableHLO programs.
    if (!isa<sdy::SdyDialect>(op->getDialect()))
      return rewriter.notifyMatchFailure(op, "unsupported dialect");

    // For the ops that implement InferTypeOpInterface, we reinfer their return
    // types and see what happens.
    // Operands of these ops might have been refined elsewhere (e.g. someone
    // might have updated argument types of a function) or earlier during this
    // pass, and this might enable refinement opportunities downstream.
    SmallVector<Type> inferredReturnTypes;
    if (failed(op.inferReturnTypes(getContext(), /*location=*/{},
                                   op->getOperands(), op->getAttrDictionary(),
                                   op->getPropertiesStorage(), op->getRegions(),
                                   inferredReturnTypes)))
      return rewriter.notifyMatchFailure(op, "inferReturnTypes failed");
    return stablehlo::refineReturnTypes(rewriter, op, inferredReturnTypes);
  }
};

}  // namespace

/// Patterns for refining shapes of Shardy ops.
void populateSdyShapeRefinementPatterns(MLIRContext* context,
                                        RewritePatternSet* patterns) {
  patterns
      ->add<RefineManualComputationOpPattern, RefineNamedComputationOpPattern,
            UpdateSdyRegionTypePattern, FoldShapeShardingConstraintPattern,
            RefineInferTypeOpInterfacePattern>(context);
}

}  // namespace stablehlo_ext
}  // namespace mlir
