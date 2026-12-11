/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/service/spmd/shardy/sdy_round_trip/import_shardy_attrs.h"

#include <cassert>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Transforms/DialectConversion.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/named_sharding.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/translate/hlo_to_mhlo/hlo_utils.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/shardy/utils.h"
#include "xla/side_effect_util.h"

namespace xla {
namespace sdy {

namespace {

using ::mlir::Attribute;
using ::mlir::DictionaryAttr;
using ::mlir::IRRewriter;
using ::mlir::LogicalResult;
using ::mlir::ModuleOp;
using ::mlir::NamedAttribute;
using ::mlir::Operation;
using ::mlir::StringAttr;
using ::mlir::StringRef;
using ::mlir::SymbolTable;
using ::mlir::func::CallOp;
using ::mlir::func::FuncOp;

using ::mlir::sdy::getSharding;
using ::mlir::sdy::kShardingAttr;
using ::mlir::sdy::kShardingRuleAttr;
using ::mlir::sdy::ManualAxesAttr;
using ::mlir::sdy::MeshAttr;
using ::mlir::sdy::OpShardingRuleAttr;
using ::mlir::sdy::PropagationBarrierOp;
using ::mlir::sdy::PropagationDirection;
using ::mlir::sdy::TensorShardingAttr;
using ::mlir::sdy::TensorShardingPerValueAttr;
using ::mlir::stablehlo::CustomCallOp;

namespace stablehlo = ::mlir::stablehlo;

std::optional<HloSharding> parseShardingFromString(Operation* op,
                                                   StringAttr sharding,
                                                   bool& hadError) {
  auto hloSharding = xla::ParseSharding(toStringView(sharding.getValue()));
  if (!hloSharding.ok()) {
    op->emitError("failed to parse sharding '")
        << sharding.getValue() << "': " << hloSharding.status().message();
    hadError = true;
    return std::nullopt;
  }
  return *std::move(hloSharding);
}

CustomCallOp dynCastX64CombineCustomCall(Operation* op) {
  auto customCallOp = mlir::dyn_cast<CustomCallOp>(op);
  if (!customCallOp || customCallOp.getCallTargetName() != "X64Combine") {
    return nullptr;
  }
  return customCallOp;
}

CustomCallOp getX64CombineUser(Operation* op) {
  for (Operation* user : op->getUsers()) {
    if (auto combineOp = dynCastX64CombineCustomCall(user)) {
      return combineOp;
    }
  }
  return nullptr;
}

// Finds the downstream `X64Combine` for a split 32-bit half, memoizing the
// matching `GetTupleElementOp`s that unwrap each `(op, slot)` pair across
// nested or repeated tuples.
using SlotGteMemo = llvm::DenseMap<std::pair<Operation*, int64_t>,
                                   llvm::SmallVector<Operation*>>;

llvm::SmallVector<Operation*> getUnwrappedSlotGtes(Operation* op, int64_t slot,
                                                   SlotGteMemo& memo) {
  if (auto [it, inserted] = memo.try_emplace({op, slot}); !inserted) {
    return it->second;
  }
  llvm::SmallVector<Operation*> out;
  llvm::SmallDenseSet<Operation*> seen;
  for (mlir::OpOperand& use : op->getUses()) {
    if (auto outer = mlir::dyn_cast<stablehlo::TupleOp>(use.getOwner())) {
      for (Operation* g1 :
           getUnwrappedSlotGtes(outer, use.getOperandNumber(), memo)) {
        for (Operation* g2 : getUnwrappedSlotGtes(g1, slot, memo)) {
          if (seen.insert(g2).second) out.push_back(g2);
        }
      }
    } else if (auto gte =
                   mlir::dyn_cast<stablehlo::GetTupleElementOp>(use.getOwner());
               gte && gte.getIndex() == slot && seen.insert(gte).second) {
      out.push_back(gte);
    }
  }
  memo[{op, slot}] = out;
  return out;
}

CustomCallOp getX64CombineOnOp(Operation* op, SlotGteMemo& memo,
                               llvm::SmallDenseSet<Operation*>& visited) {
  if (!visited.insert(op).second) return nullptr;
  if (auto combineOp = getX64CombineUser(op)) return combineOp;
  for (mlir::OpOperand& use : op->getUses()) {
    if (auto tupleOp = mlir::dyn_cast<stablehlo::TupleOp>(use.getOwner())) {
      for (Operation* gte :
           getUnwrappedSlotGtes(tupleOp, use.getOperandNumber(), memo)) {
        if (auto c = getX64CombineOnOp(gte, memo, visited)) return c;
      }
    }
  }
  return nullptr;
}

CustomCallOp getX64CombineOnFuncResultSharding(CustomCallOp funcResultSharding,
                                               SlotGteMemo& memo) {
  llvm::SmallDenseSet<Operation*> visited;
  return getX64CombineOnOp(funcResultSharding, memo, visited);
}

// TODO(kostiantynl): b/448858211 when API is fixed, use
// sharding.openShardingDims() instead.
TensorShardingAttr openShardingDims(TensorShardingAttr sharding) {
  llvm::SmallVector<mlir::sdy::DimensionShardingAttr> dimShardings(
      sharding.getDimShardings().begin(), sharding.getDimShardings().end());
  for (auto& dimSharding : dimShardings) {
    dimSharding = mlir::sdy::DimensionShardingAttr::get(
        sharding.getContext(), dimSharding.getAxes(), /*isClosed=*/false,
        /*priority=*/dimSharding.getPriority());
  }
  return TensorShardingAttr::get(sharding.getContext(), sharding.getMeshOrRef(),
                                 dimShardings, sharding.getReplicatedAxes(),
                                 sharding.getUnreducedAxes(),
                                 sharding.getReductionOp());
}

bool handleFuncResultSharding(
    CustomCallOp funcResultSharding, FuncOp funcOp,
    llvm::SmallVector<DictionaryAttr>& funcResultAttrs, DictionaryAttr dictAttr,
    IRRewriter& rewriter, SlotGteMemo& slotMemo, bool& hadError) {
  // This is a temporary CustomCallOp that holds the sharding from a
  // func result. When importing we want to move that sharding to the
  // func result and delete the CustomCallOp.
  auto shardingPerValueAttr = parseStringAttr<TensorShardingPerValueAttr>(
      dictAttr, xla::ToStringRef(HloSharding::kShardingFrontendAttrName));
  if (!shardingPerValueAttr || shardingPerValueAttr.size() != 1 ||
      funcResultSharding.getNumOperands() != 1 ||
      funcResultSharding.getNumResults() != 1 ||
      funcResultSharding.getOperand(0).getType() !=
          funcResultSharding.getResult(0).getType()) {
    funcResultSharding.emitOpError(
        "expected unary FuncResultSharding with a single sharding");
    hadError = true;
    return false;
  }

  auto resultUses = funcResultSharding->getUses();
  bool anyChanged = false, usedDefOpUses = false;
  if (CustomCallOp combineOp =
          getX64CombineOnFuncResultSharding(funcResultSharding, slotMemo)) {
    resultUses = combineOp->getUses();
    if (!combineOp->hasAttr(kShardingAttr)) {
      combineOp->setAttr(kShardingAttr, shardingPerValueAttr);
    }
  } else if (auto* defOp = funcResultSharding.getOperand(0).getDefiningOp();
             defOp && funcResultSharding->use_empty()) {
    usedDefOpUses = true;
    // If `funcResultSharding` has no uses, it is likely because it has a
    // dimension of size 0 (i.e. 0 num-elements), in which case its uses will be
    // replaced with a constant of the same shape, which will replace the
    // operand of the `funcResultSharding`.
    resultUses = defOp->getUses();
  }
  TensorShardingAttr sharding = shardingPerValueAttr.getSharding(0);
  bool hasNonFuncReturnUses = false;
  for (mlir::OpOperand& use : llvm::make_early_inc_range(resultUses)) {
    if (mlir::isa<mlir::func::ReturnOp>(use.getOwner()) &&
        use.getOwner()->getParentOp() == funcOp &&
        use.getOperandNumber() < funcResultAttrs.size()) {
      int64_t resNum = use.getOperandNumber();
      if (usedDefOpUses && hasKey(funcResultAttrs[resNum], kShardingAttr)) {
        continue;
      }
      mlir::NamedAttrList attrs(funcResultAttrs[resNum]);
      attrs.set(kShardingAttr, sharding);
      funcResultAttrs[resNum] = attrs.getDictionary(funcOp.getContext());
      anyChanged = true;
    } else if (!usedDefOpUses && use.getOwner() != funcResultSharding &&
               !dynCastX64CombineCustomCall(use.getOwner())) {
      hasNonFuncReturnUses = true;
    }
  }
  if (hasNonFuncReturnUses) {
    if (!mlir::isa<mlir::RankedTensorType>(
            funcResultSharding.getOperand(0).getType())) {
      funcResultSharding.emitOpError("expected ranked tensor operand");
      hadError = true;
      return anyChanged;
    }
    // If there are users that are not the func return op, which might happen
    // due to inlined func ops that originally had result shardings, we replace
    // the `xla.sdy.FuncResultSharding` with a `ShardingConstraintOp` to
    // preserve the original func result sharding, but open all sharding
    // dimensions.
    rewriter.setInsertionPoint(funcResultSharding);
    rewriter.replaceOpWithNewOp<mlir::sdy::ShardingConstraintOp>(
        funcResultSharding, funcResultSharding.getOperand(0),
        openShardingDims(sharding));
  } else {
    rewriter.replaceOp(funcResultSharding, funcResultSharding.getOperands());
  }
  return anyChanged;
}

ManualAxesAttr extractManualAxesFromNamedSharding(
    Operation* op, const xla::NamedSharding& namedSharding, bool& hadError) {
  mlir::MLIRContext* context = op->getContext();
  llvm::SmallVector<mlir::sdy::AxisRefAttr> manualAxes;
  manualAxes.reserve(namedSharding.manual_axes().size());
  const xla::Mesh& mesh = namedSharding.mesh();
  for (const auto& axisRef : namedSharding.manual_axes()) {
    // Silently dropping an axis here would yield a manual computation with
    // fewer manual axes than it actually has, which miscompiles rather than
    // fails, so treat an out-of-range index as a bug.
    if (axisRef.mesh_axis_index() < 0 ||
        axisRef.mesh_axis_index() >=
            static_cast<int64_t>(mesh.axis_names().size())) {
      op->emitError("manual axis index out of range");
      hadError = true;
      return nullptr;
    }
    manualAxes.push_back(toSdyAxisRefAttr(axisRef, mesh, context));
  }
  if (!manualAxes.empty()) {
    return ManualAxesAttr::get(context, manualAxes);
  }
  return nullptr;
}

ManualAxesAttr extractManualAxes(Operation* op,
                                 const xla::HloSharding& hloSharding,
                                 bool& hadError) {
  if (hloSharding.IsTuple()) {
    // Manual axes are only attached to ranked tensors, so a leading token
    // element can legitimately have none. Take the first element that does.
    for (const xla::HloSharding& element : hloSharding.tuple_elements()) {
      ManualAxesAttr manualAxes = extractManualAxes(op, element, hadError);
      if (hadError || manualAxes) return manualAxes;
    }
    return nullptr;
  }
  if (hloSharding.UseNamedShardingLeaf()) {
    return extractManualAxesFromNamedSharding(op, hloSharding.named_sharding(),
                                              hadError);
  }
  return nullptr;
}

// The sharding information is in the `kXlaShardingAttr` attribute.
LogicalResult convertShardyAttrsWithHloShardingV3(
    FuncOp funcOp, llvm::function_ref<void(Operation*)> onOp) {
  bool hadError = false;
  auto convertAttrToSdySharding = [&](llvm::ArrayRef<mlir::Type> types,
                                      bool dropSingleDeviceSharding) {
    return [&, types, dropSingleDeviceSharding](mlir::NamedAttrList& attrs,
                                                int64_t index) {
      if (auto oldSharding = mlir::dyn_cast_or_null<StringAttr>(
              attrs.erase(kXlaShardingAttr))) {
        auto hlo = parseShardingFromString(funcOp, oldSharding, hadError);
        if (hlo && (!dropSingleDeviceSharding || !hlo->IsSingleDevice())) {
          if (auto sdySharding = convertToSdyShardingAttr(
                  *hlo, mlir::sdy::getTensorRank(types[index]),
                  funcOp.getContext())) {
            attrs.set(kShardingAttr, sdySharding);
          }
        }
        return true;
      }
      return false;
    };
  };
  // Replace `kXlaShardingAttr` with `kShardingAttr` on all args, then set all
  // arg attrs at once. Per-arg `setArgAttr` would be O(N^2).
  mlir::sdy::modifyAllArgAttrs(
      funcOp, convertAttrToSdySharding(funcOp.getArgumentTypes(),
                                       /*dropSingleDeviceSharding=*/false));

  // Same for results, but single-device shardings are dropped.
  mlir::sdy::modifyAllResultAttrs(
      funcOp, convertAttrToSdySharding(funcOp.getResultTypes(),
                                       /*dropSingleDeviceSharding=*/true));

  if (funcOp.isExternal()) return mlir::success(!hadError);

  // Extract the round-tripped shardy attributes from the operations.
  funcOp.getBody().walk([&](Operation* op) {
    onOp(op);
    // Import sharding rules.
    if (DictionaryAttr dictAttr = getFrontendAttrs(op)) {
      if (auto shardingRuleAttr = parseStringAttr<OpShardingRuleAttr>(
              dictAttr, kShardingRuleRoundTripAttr)) {
        op->setAttr(kShardingRuleAttr, shardingRuleAttr);
        removeFrontendAttribute(op, kShardingRuleRoundTripAttr);
      }
    }

    auto shardingAttr = op->getAttrOfType<StringAttr>(kXlaShardingAttr);
    if (!shardingAttr) {
      return;
    }

    // `SendOp`, `RecvOp`, and `AfterAllOp` can have a sharding when doing TPU
    // callbacks through JAX. We also handle known custom-calls.
    //
    // Folloiwng the routine without HloShardingV3, we discard the
    // `kXlaShardingAttr` for any other op. We may revisit this decision in the
    // future.
    if (mlir::isa<stablehlo::SendOp, stablehlo::RecvOp, stablehlo::AfterAllOp>(
            op)) {
      auto hlo = parseShardingFromString(op, shardingAttr, hadError);
      if (!hlo) return;
      if (auto sdySharding = convertToSdySharding(*hlo, op->getResultTypes(),
                                                  op->getContext())) {
        op->setAttr(kShardingAttr, sdySharding);
      }
    } else if (auto customCallOp = mlir::dyn_cast<CustomCallOp>(op)) {
      StringRef targetName = customCallOp.getCallTargetName();
      if (targetName == kShardingCustomCallTargetName ||
          targetName == "X64Combine" ||
          targetName == kGlobalToLocalShapeCallTargetName ||
          targetName == kLocalToGlobalShapeCallTargetName ||
          targetName == kComputeOnStartTargetName ||
          targetName == kComputeOnDoneTargetName ||
          isPythonCallbackCustomCall(customCallOp)) {
        auto hlo = parseShardingFromString(op, shardingAttr, hadError);
        if (!hlo) return;
        if (auto sdySharding =
                convertToSdySharding(*hlo, customCallOp->getResultTypes(),
                                     customCallOp->getContext())) {
          customCallOp->setAttr(kShardingAttr, sdySharding);
        }
        // Only `xla.sdy.GlobalToLocalShape` (when there are operands) and the
        // manual computation CallOp (when there are no operands) may carry
        // manual axes.
        if (targetName == kGlobalToLocalShapeCallTargetName) {
          if (auto manualAxesAttr =
                  extractManualAxes(customCallOp, *hlo, hadError)) {
            customCallOp->setAttr(kManualAxes, manualAxesAttr);
          }
        }
      }
    } else if (auto callOp = mlir::dyn_cast<mlir::func::CallOp>(op);
               callOp && isManualComputation(callOp)) {
      // The body call op carries the local out shardings and the manual axes.
      // It is the only carrier of the manual axes when the manual computation
      // has no operands, since there is no `xla.sdy.GlobalToLocalShape` then.
      auto hlo = parseShardingFromString(op, shardingAttr, hadError);
      if (!hlo) return;
      if (auto sdySharding = convertToSdySharding(
              *hlo, callOp->getResultTypes(), callOp->getContext())) {
        callOp->setAttr(kShardingAttr, sdySharding);
      }
      if (auto manualAxesAttr = extractManualAxes(callOp, *hlo, hadError)) {
        callOp->setAttr(kManualAxes, manualAxesAttr);
      }
    }

    op->removeAttr(kXlaShardingAttr);
  });
  return mlir::success(!hadError);
}

// The sharding information is in the `kShardingFrontendAttrName` frontend
// attribute.
LogicalResult convertShardyAttrsWithoutHloShardingV3(
    FuncOp funcOp, IRRewriter& rewriter,
    llvm::function_ref<void(Operation*)> onOp) {
  bool hadError = false;
  // Copy over the argument shardings, but not the result shardings yet.
  // We need to wait until after we've converted all the Operations before
  // copying the result shardings.
  StringRef attributeName =
      xla::ToStringRef(HloSharding::kShardingFrontendAttrName);
  mlir::sdy::modifyAllArgAttrs(
      funcOp, [&](mlir::NamedAttrList& attrs, int64_t argNum) {
        bool changed = false;
        if (DictionaryAttr dictAttr = getFuncArgFrontendAttrs(funcOp, argNum)) {
          if (auto sharding = parseStringAttr<TensorShardingAttr>(
                  dictAttr, attributeName)) {
            attrs.set(kShardingAttr, sharding);
            mlir::NamedAttrList frontendAttrs(dictAttr);
            frontendAttrs.erase(attributeName);
            if (!frontendAttrs.empty()) {
              attrs.set(kFrontendAttributesAttr,
                        frontendAttrs.getDictionary(funcOp.getContext()));
            } else {
              attrs.erase(kFrontendAttributesAttr);
            }
            changed = true;
          }
        }
        if (attrs.erase(kXlaShardingAttr)) {
          changed = true;
        }
        return changed;
      });

  // Due to `SdyRoundTripExportShardingsPass` keeping `kXlaShardingAttr`, remove
  // them purely for cleanliness of the module.
  mlir::sdy::modifyAllResultAttrs(
      funcOp, [&](mlir::NamedAttrList& attrs, int64_t /*resNum*/) {
        return static_cast<bool>(attrs.erase(kXlaShardingAttr));
      });

  if (funcOp.isExternal()) return mlir::success();

  llvm::SmallVector<std::pair<CustomCallOp, DictionaryAttr>>
      funcResultShardingOps;

  // Extract the round-tripped shardy attributes from the operations.
  funcOp.getBody().walk([&](Operation* op) {
    onOp(op);
    // Preserve `kXlaShardingAttr` on infeed & outfeed ops, as frontend
    // attributes are not always added for them, and we don't propagate
    // shardings for these ops.
    if (!mlir::isa<stablehlo::InfeedOp, stablehlo::OutfeedOp>(op)) {
      op->removeAttr(kXlaShardingAttr);
    }
    DictionaryAttr dictAttr = getFrontendAttrs(op);
    if (!dictAttr) {
      return;
    }

    // Import sharding rules.
    if (auto shardingRuleAttr = parseStringAttr<OpShardingRuleAttr>(
            dictAttr, kShardingRuleRoundTripAttr)) {
      op->setAttr(kShardingRuleAttr, shardingRuleAttr);
      removeFrontendAttribute(op, kShardingRuleRoundTripAttr);
    }

    // `SendOp`, `RecvOp`, and `AfterAllOp` can have a sharding when doing TPU
    // callbacks through JAX. We also handle known custom-calls.
    //
    // For any other op with a `HloSharding::kShardingFrontendAttrName`, we
    // discard it. XLA sometimes creates new instructions, copying over the
    // operand's frontend attrs, which may mean the shapes are wrong when the
    // new instruction is a reshape for example. This does mean we can't fully
    // round-trip b/w HLO and MLIR after SDY propagation.
    if (mlir::isa<stablehlo::SendOp, stablehlo::RecvOp, stablehlo::AfterAllOp>(
            op)) {
      if (auto sharding = parseStringAttr<TensorShardingPerValueAttr>(
              dictAttr,
              xla::ToStringRef(HloSharding::kShardingFrontendAttrName))) {
        op->setAttr(kShardingAttr, sharding);
      }
    } else if (auto customCallOp = mlir::dyn_cast<CustomCallOp>(op)) {
      StringRef targetName = customCallOp.getCallTargetName();
      if (targetName == kFuncResultShardingTargetName) {
        funcResultShardingOps.push_back({customCallOp, dictAttr});
        return;
      }
      if (targetName == kShardingCustomCallTargetName ||
          targetName == kComputeOnStartTargetName ||
          targetName == kComputeOnDoneTargetName ||
          isPythonCallbackCustomCall(customCallOp)) {
        // Attach the sharding attribute only if `xla.sdy.sharding` is present,
        // since `compute-on-start` custom calls may carry other frontend
        // attributes.
        if (auto sharding = parseStringAttr<TensorShardingPerValueAttr>(
                dictAttr,
                xla::ToStringRef(HloSharding::kShardingFrontendAttrName))) {
          customCallOp->setAttr(kShardingAttr, sharding);
        }
      }
    }

    removeFrontendAttribute(
        op, xla::ToStringRef(HloSharding::kShardingFrontendAttrName));
  });

  // TODO(b/510714593): Create a shardy utility to modify func result attributes
  // as below but in a more general way and re-use it.
  llvm::SmallVector<DictionaryAttr> funcResultAttrs;
  funcOp.getAllResultAttrs(funcResultAttrs);
  bool anyChanged = false;
  SlotGteMemo slotMemo;
  for (auto& [customCallOp, dictAttr] : funcResultShardingOps) {
    anyChanged |=
        handleFuncResultSharding(customCallOp, funcOp, funcResultAttrs,
                                 dictAttr, rewriter, slotMemo, hadError);
  }
  if (anyChanged) {
    funcOp.setAllResultAttrs(funcResultAttrs);
  }
  return mlir::success(!hadError);
}

// Builds the shardy attributes coming from Shardy previously. This means
// the module was exported from Shardy and we are now round-tripping back.
// This should happen after the meshes were created from the `ModuleOp` attrs
// (see `SdyRoundTripImportShardyAttrsPass`).
LogicalResult convertShardyAttrs(FuncOp funcOp, IRRewriter& rewriter,
                                 bool enableHloShardingV3,
                                 llvm::function_ref<void(Operation*)> onOp) {
  return enableHloShardingV3
             ? convertShardyAttrsWithHloShardingV3(funcOp, onOp)
             : convertShardyAttrsWithoutHloShardingV3(funcOp, rewriter, onOp);
}

using ShardingSetter =
    absl::AnyInvocable<void(FuncOp, int64_t, TensorShardingAttr)>;
LogicalResult handleFuncTupleInOutShardings(ModuleOp moduleOp, FuncOp funcOp,
                                            StringRef attrName,
                                            ShardingSetter shardingSetter,
                                            int64_t expectedNumShardings) {
  std::optional<TensorShardingPerValueAttr> shardings =
      tryGetFrontendAttr<TensorShardingPerValueAttr>(moduleOp, attrName);
  if (!shardings.has_value()) {
    return mlir::success();
  }
  if (!*shardings) {
    return moduleOp.emitError("expected TensorShardingPerValueAttr for ")
           << attrName;
  }

  if (shardings->size() != expectedNumShardings) {
    moduleOp.emitError() << "Number of actual shardings (" << shardings->size()
                         << ") does not match number of expected shardings ("
                         << expectedNumShardings << " for " << attrName
                         << ") for function.";
    return mlir::failure();
  }

  for (auto [argNum, argSharding] :
       llvm::enumerate(shardings->getShardings())) {
    shardingSetter(funcOp, argNum, argSharding);
  }

  removeFrontendAttribute(moduleOp, attrName);

  return mlir::success();
}

// Returns the callee name if `op` is a `compute-on-start` custom call with a
// single `called_computations` entry.
std::optional<StringRef> getComputeOnStartCalleeName(Operation* op) {
  auto customCallOp = mlir::dyn_cast<CustomCallOp>(op);
  if (!customCallOp ||
      customCallOp.getCallTargetName() != kComputeOnStartTargetName) {
    return std::nullopt;
  }
  mlir::ArrayAttr calledComputations = customCallOp.getCalledComputations();
  if (!calledComputations || calledComputations.size() != 1) {
    return std::nullopt;
  }
  if (auto callee =
          mlir::dyn_cast<mlir::FlatSymbolRefAttr>(calledComputations[0])) {
    return callee.getValue();
  }
  return std::nullopt;
}

// Returns true if the call or compute-on-start operation is annotated with
// _xla_compute_type="sparseoffload", either directly as an attribute or
// nested inside its frontend attributes.
bool hasSparseOffloadAttribute(Operation* op) {
  mlir::StringAttr computeTypeAttr =
      op->getAttrOfType<mlir::StringAttr>(xla::kXlaComputeTypeAttr);
  if (!computeTypeAttr) {
    if (DictionaryAttr frontendAttrs = getFrontendAttrs(op)) {
      computeTypeAttr =
          frontendAttrs.getAs<mlir::StringAttr>(xla::kXlaComputeTypeAttr);
    }
  }
  return computeTypeAttr &&
         computeTypeAttr.getValue() == xla::kXlaComputeTypeSparseOffload;
}

// Returns true if the transition from callerSharding to calleeSharding
// contains a replicated-to-partitioned (slicing) transition in any dimension.
// When this is true, we will not insert a propagation barrier for the parameter
// to allow backward propagation of the callee's sharding constraint. This
// avoids forcing a slicing transition inside the callee, which would crash the
// compiler due to unsupported partition-id() instructions on SparseCore.
bool isSlicing(TensorShardingAttr callerSharding,
               TensorShardingAttr calleeSharding) {
  CHECK(calleeSharding);
  if (!callerSharding) {
    // Caller has no sharding (treated as replicated). If the callee has any
    // sharded axes, it is a slicing transition. We allow this layout to
    // propagate backward to the caller so that they end up with matching
    // layouts, avoiding a slicing transition inside the callee.
    return llvm::any_of(calleeSharding.getDimShardings(),
                        [](auto dim) { return !dim.emptyAxes(); });
  }

  auto callerDims = callerSharding.getDimShardings();
  auto calleeDims = calleeSharding.getDimShardings();
  if (callerDims.size() != calleeDims.size()) {
    return false;
  }

  for (int i = 0; i < callerDims.size(); ++i) {
    if (callerDims[i].emptyAxes() && !calleeDims[i].emptyAxes()) {
      return true;
    }
  }
  return false;
}

// Checks if any call site of funcOp passes a value that would cause a slicing
// transition (replicated-to-partitioned) inside the callee.
bool isSlicingAtCallSites(llvm::ArrayRef<Operation*> callSites, unsigned argIdx,
                          TensorShardingAttr calleeSharding) {
  return llvm::any_of(callSites, [&](Operation* user) {
    return argIdx < user->getNumOperands() &&
           isSlicing(getSharding(user->getOperand(argIdx)), calleeSharding);
  });
}

// Inserts propagation barriers with direction FORWARD on parameters of the
// function that have an internal sharding constraint.
//
// Inserting the barrier is bypassed (not done) if it would force a slicing
// (replicated-to-partitioned) transition inside the callee, which is
// unsupported on SparseCore and crashes the compiler.
//
// When we bypass the barrier, the callee's layout constraint propagates
// backward to the caller argument. If the caller argument has no sharding,
// it inherits the layout constraint directly, ensuring they match and
// avoiding slicing inside the callee.
void insertPropagationBarriers(FuncOp funcOp,
                               llvm::ArrayRef<Operation*> callSites,
                               IRRewriter& rewriter) {
  if (funcOp.isExternal()) {
    return;
  }

  mlir::Block& entryBlock = funcOp.getBody().front();
  rewriter.setInsertionPointToStart(&entryBlock);

  for (const mlir::BlockArgument& arg : entryBlock.getArguments()) {
    if (!mlir::isa<mlir::RankedTensorType>(arg.getType())) continue;
    auto findArgShardingUser =
        llvm::find_if(arg.getUses(), [](const mlir::OpOperand& use) {
          auto customCallOp = mlir::dyn_cast<CustomCallOp>(use.getOwner());
          return customCallOp &&
                 customCallOp.getCallTargetName() ==
                     kShardingCustomCallTargetName &&
                 customCallOp.getNumResults() > 0;
        });

    if (findArgShardingUser != arg.getUses().end()) {
      llvm::ArrayRef<TensorShardingAttr> shardings =
          mlir::sdy::getShardings(findArgShardingUser->getOwner());
      TensorShardingAttr calleeSharding =
          shardings.empty() ? TensorShardingAttr() : shardings.front();
      if (!calleeSharding ||
          (calleeSharding.getUnreducedAxes().empty() &&
           !isSlicingAtCallSites(callSites, arg.getArgNumber(),
                                 calleeSharding))) {
        // Insert the barrier on the argument itself (before the constraint, if
        // any). We only do this when there's no unreduced sharding, to avoid
        // altering JAX's decision for unreduced boundary shardings.
        auto barrierOp = PropagationBarrierOp::create(
            rewriter, funcOp.getLoc(), arg, PropagationDirection::FORWARD);
        rewriter.replaceAllUsesExcept(arg, barrierOp.getResult(), barrierOp);
      }
    }
  }
}

class SdyRoundTripImportShardyAttrsPass
    : public mlir::PassWrapper<SdyRoundTripImportShardyAttrsPass,
                               mlir::OperationPass<ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      SdyRoundTripImportShardyAttrsPass)

  SdyRoundTripImportShardyAttrsPass(bool enableHloShardingV3)
      : enableHloShardingV3(enableHloShardingV3) {}

  void runOnOperation() final {
    ModuleOp moduleOp = getOperation();

    IRRewriter rewriter(moduleOp);
    SymbolTable symbolTable(moduleOp);

    // We can use the saved string attributes to restore the original mesh and
    // value shardings with the original mesh axis names and priorities on the
    // sharding. If there is no `kMeshesRoundTripAttr, there were no meshes in
    // the original Shardy model.

    if (!enableHloShardingV3) {
      // Insert the meshes before any functions.
      rewriter.setInsertionPointToStart(moduleOp.getBody());
      std::optional<DictionaryAttr> meshesAttr =
          tryGetFrontendAttr<DictionaryAttr>(moduleOp, kMeshesRoundTripAttr);
      if (meshesAttr.has_value() && !*meshesAttr) {
        moduleOp.emitError("expected DictionaryAttr for ")
            << kMeshesRoundTripAttr;
        return signalPassFailure();
      }
      mlir::ArrayRef<NamedAttribute> sdyMeshes =
          meshesAttr.has_value() ? meshesAttr->getValue()
                                 : mlir::ArrayRef<NamedAttribute>();

      for (NamedAttribute mesh : sdyMeshes) {
        auto meshAttr = mlir::dyn_cast<MeshAttr>(mesh.getValue());
        if (!meshAttr) {
          moduleOp.emitError("expected MeshAttr for mesh ") << mesh.getName();
          return signalPassFailure();
        }
        symbolTable.insert(mlir::sdy::MeshOp::create(
            rewriter, moduleOp.getLoc(), mesh.getName(), meshAttr));
      }
      removeFrontendAttribute(moduleOp, kMeshesRoundTripAttr);
    }

    // TODO (b/485486745): Remove kInTupleShardings and kOutTupleShardings
    // frontend attributes added directly at tf2xla level
    if (FuncOp mainFunc = symbolTable.lookup<FuncOp>("main")) {
      auto argShardingSetter = [](FuncOp funcOp, int64_t argNum,
                                  TensorShardingAttr argSharding) {
        funcOp.setArgAttr(argNum, kShardingAttr, argSharding);
      };
      if (mlir::failed(handleFuncTupleInOutShardings(
              moduleOp, mainFunc, kInTupleShardings, argShardingSetter,
              mainFunc.getNumArguments()))) {
        return signalPassFailure();
      }

      auto resultShardingSetter = [](FuncOp funcOp, int64_t resultNum,
                                     TensorShardingAttr resultSharding) {
        setFuncResultSharding(funcOp, resultNum, resultSharding);
      };
      if (mlir::failed(handleFuncTupleInOutShardings(
              moduleOp, mainFunc, kOutTupleShardings, resultShardingSetter,
              mainFunc.getNumResults()))) {
        return signalPassFailure();
      }
    }

    llvm::DenseMap<StringRef, llvm::SmallVector<Operation*>> callSites;
    llvm::SmallVector<FuncOp> offloadedCallees;
    llvm::DenseSet<FuncOp> modifiedCallees;
    auto recordCall = [&](Operation* op) {
      std::optional<StringRef> calleeName;
      if (auto callOp = mlir::dyn_cast<CallOp>(op)) {
        calleeName = callOp.getCallee();
      } else if (mlir::isa<CustomCallOp>(op)) {
        calleeName = getComputeOnStartCalleeName(op);
      }
      if (!calleeName) return;
      callSites[*calleeName].push_back(op);
      if (hasSparseOffloadAttribute(op)) {
        if (FuncOp callee = symbolTable.lookup<FuncOp>(*calleeName);
            callee && modifiedCallees.insert(callee).second) {
          offloadedCallees.push_back(callee);
        }
      }
    };
    for (auto funcOp : moduleOp.getOps<FuncOp>()) {
      if (mlir::failed(convertShardyAttrs(funcOp, rewriter, enableHloShardingV3,
                                          recordCall))) {
        return signalPassFailure();
      }
    }
    for (FuncOp callee : offloadedCallees) {
      auto it = callSites.find(callee.getSymName());
      insertPropagationBarriers(callee,
                                it != callSites.end()
                                    ? llvm::ArrayRef<Operation*>(it->second)
                                    : llvm::ArrayRef<Operation*>(),
                                rewriter);
    }
  }

  StringRef getArgument() const override {
    return "xla-sdy-round-trip-import-shardy-attrs";
  }

  StringRef getDescription() const override {
    return "Converts the shardy attributes from strings in MHLO frontend "
           "attributes to SDY meshes, shardings and sharding rules.";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const final {
    registry.insert<mlir::sdy::SdyDialect>();
  }

 private:
  bool enableHloShardingV3;
};

}  // namespace

std::unique_ptr<mlir::Pass> createSdyRoundTripImportShardyAttrsPass(
    bool enableHloShardingV3) {
  return std::make_unique<SdyRoundTripImportShardyAttrsPass>(
      enableHloShardingV3);
}

void registerSdyRoundTripImportShardyAttrsPass() {
  mlir::registerPass([]() {
    return createSdyRoundTripImportShardyAttrsPass(
        /*enableHloShardingV3=*/false);
  });
}

}  // namespace sdy
}  // namespace xla
