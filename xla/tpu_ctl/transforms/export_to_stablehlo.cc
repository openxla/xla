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

#include "xla/tpu_ctl/transforms/export_to_stablehlo.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>

#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/TypeID.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/RegionUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/side_effect_util.h"
#include "xla/tpu_ctl/ir/xla_tpu_ctl_attrs.h"
#include "xla/tpu_ctl/ir/xla_tpu_ctl_dialect.h"
#include "xla/tpu_ctl/ir/xla_tpu_ctl_ops.h"

namespace xla::tpu_ctl {
namespace {

constexpr llvm::StringLiteral kFrontendAttributesAttr =
    "mhlo.frontend_attributes";
constexpr llvm::StringLiteral kXlaColoringHintAttr = "xla_coloring_hint";
constexpr llvm::StringLiteral kDisableWhileLoopCopiesAttr =
    "xla_disable_while_loop_copies";
constexpr llvm::StringLiteral kAsyncPipeliningLevelsAttr =
    "xla_while_loop_async_pipelining_levels";
constexpr llvm::StringLiteral kPipelineLoopCarriedDusAttr =
    "xla_pipeline_loop_carried_dus";
constexpr llvm::StringLiteral kImmediateRevisitingAttr =
    "xla_while_loop_async_immediate_revisiting";
constexpr llvm::StringLiteral kPostFusionPipelinedLoopAttr =
    "xla_post_fusion_pipelined_loop";
constexpr llvm::StringLiteral kDisableLoopInstrHoistingAttr =
    "_xla_disable_loop_instr_hoisting";
constexpr llvm::StringLiteral kDisjointReadWriteRegionsAttr =
    "xla_disjoint_read_write_regions";
constexpr llvm::StringLiteral kColorInputToHbmAttr = "ColorInputToHBM";

constexpr llvm::StringLiteral kLayoutConstraintTarget = "LayoutConstraint";
constexpr llvm::StringLiteral kShardingTarget = "Sharding";
constexpr llvm::StringLiteral kColorTargetPrefix = "xla_color_";

constexpr int64_t kMaxEnclosingPipelineDepth = 2;
constexpr int64_t kDefaultBufferingLevel = 2;

absl::string_view ToAbslStringView(llvm::StringRef ref) {
  return absl::string_view(ref.data(), ref.size());
}

mlir::DictionaryAttr GetFrontendAttrs(mlir::Operation* op) {
  return op->getAttrOfType<mlir::DictionaryAttr>(kFrontendAttributesAttr);
}

std::optional<llvm::StringRef> GetFrontendAttr(mlir::Operation* op,
                                               llvm::StringRef key) {
  mlir::DictionaryAttr dict = GetFrontendAttrs(op);
  if (!dict) {
    return std::nullopt;
  }
  auto attr = mlir::dyn_cast_or_null<mlir::StringAttr>(dict.get(key));
  if (!attr) {
    return std::nullopt;
  }
  return attr.getValue();
}

void SetFrontendAttr(mlir::Operation* op, llvm::StringRef key,
                     llvm::StringRef value) {
  mlir::MLIRContext* ctx = op->getContext();
  mlir::NamedAttrList attrs(GetFrontendAttrs(op));
  attrs.set(key, mlir::StringAttr::get(ctx, value));
  op->setAttr(kFrontendAttributesAttr, attrs.getDictionary(ctx));
}

void SetFrontendAttrIfMissing(mlir::Operation* op, llvm::StringRef key,
                              llvm::StringRef value) {
  mlir::DictionaryAttr dict = GetFrontendAttrs(op);
  if (dict && dict.contains(key)) {
    return;
  }
  SetFrontendAttr(op, key, value);
}

void RemoveFrontendAttr(mlir::Operation* op, llvm::StringRef key) {
  mlir::DictionaryAttr dict = GetFrontendAttrs(op);
  if (!dict || !dict.contains(key)) {
    return;
  }
  mlir::NamedAttrList attrs(dict);
  attrs.erase(key);
  if (attrs.empty()) {
    op->removeAttr(kFrontendAttributesAttr);
  } else {
    op->setAttr(kFrontendAttributesAttr, attrs.getDictionary(op->getContext()));
  }
}

void CopyFrontendAttrs(mlir::Operation* src, mlir::Operation* dst) {
  mlir::DictionaryAttr src_dict = GetFrontendAttrs(src);
  if (!src_dict || src_dict.empty()) {
    return;
  }
  mlir::NamedAttrList dst_attrs(GetFrontendAttrs(dst));
  for (mlir::NamedAttribute entry : src_dict) {
    dst_attrs.set(entry.getName(), entry.getValue());
  }
  dst->setAttr(kFrontendAttributesAttr,
               dst_attrs.getDictionary(dst->getContext()));
}

bool HasAnyXlaTpuCtlOp(mlir::ModuleOp module) {
  if (!module.getContext()->getLoadedDialect<XlaTpuCtlDialect>()) {
    return false;
  }
  bool found = false;
  module.walk([&](mlir::Operation* op) {
    if (mlir::isa_and_nonnull<XlaTpuCtlDialect>(op->getDialect())) {
      found = true;
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return found;
}

bool IsMarkerCustomCall(mlir::stablehlo::CustomCallOp op) {
  llvm::StringRef target = op.getCallTargetName();
  return target == kLayoutConstraintTarget || target == kShardingTarget ||
         target.starts_with(kColorTargetPrefix);
}

bool IsFusibleOp(mlir::Operation* op) {
  if (op->hasTrait<mlir::OpTrait::IsTerminator>()) {
    return false;
  }
  if (mlir::isa<mlir::stablehlo::ConstantOp,
                mlir::stablehlo::OptimizationBarrierOp,
                mlir::stablehlo::WhileOp, mlir::stablehlo::IfOp,
                mlir::stablehlo::CaseOp, mlir::func::CallOp,
                mlir::func::CallIndirectOp, ColorOp, LayoutOp, WindowConfigOp,
                FusionOp, PipelineOp>(op)) {
    return false;
  }
  if (auto custom_call = mlir::dyn_cast<mlir::stablehlo::CustomCallOp>(op)) {
    return !IsMarkerCustomCall(custom_call);
  }
  if (mlir::Dialect* dialect = op->getDialect();
      dialect && dialect->getNamespace() == "sdy") {
    return false;
  }
  return true;
}

mlir::Value MakeI32ScalarConstant(mlir::OpBuilder& builder, mlir::Location loc,
                                  mlir::RankedTensorType scalar_type,
                                  int32_t value) {
  return mlir::stablehlo::ConstantOp::create(
      builder, loc, mlir::DenseIntElementsAttr::get(scalar_type, value));
}

std::optional<int64_t> GetStaticI32Scalar(mlir::Value value) {
  auto const_op = value.getDefiningOp<mlir::stablehlo::ConstantOp>();
  if (!const_op) {
    return std::nullopt;
  }
  auto dense = mlir::dyn_cast<mlir::DenseIntElementsAttr>(const_op.getValue());
  if (!dense || dense.size() != 1) {
    return std::nullopt;
  }
  return (*dense.value_begin<llvm::APInt>()).getSExtValue();
}

std::optional<int64_t> ComputeStaticTripCount(mlir::ValueRange grid) {
  int64_t product = 1;
  bool overflow = false;
  for (mlir::Value bound : grid) {
    std::optional<int64_t> extent = GetStaticI32Scalar(bound);
    if (!extent.has_value()) {
      return std::nullopt;
    }
    if (*extent <= 0) {
      product = 0;
    } else if (product > 0) {
      if (product > std::numeric_limits<int32_t>::max() / *extent) {
        overflow = true;
      } else {
        product *= *extent;
      }
    }
  }
  if (overflow && product != 0) {
    return std::nullopt;
  }
  return product;
}

int64_t GetEnclosingPipelineDepth(PipelineOp op) {
  int64_t depth = 0;
  for (mlir::Operation* parent = op->getParentOp(); parent != nullptr;
       parent = parent->getParentOp()) {
    if (mlir::isa<PipelineOp>(parent)) {
      ++depth;
    }
  }
  return depth;
}

bool HasNestedLoop(mlir::Region& body) {
  bool found = false;
  body.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation* inner) {
    if (mlir::isa<mlir::stablehlo::CustomCallOp>(inner)) {
      return mlir::WalkResult::skip();
    }
    if (mlir::isa<PipelineOp, mlir::stablehlo::WhileOp>(inner)) {
      found = true;
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return found;
}

bool HasDynamicUpdateSlice(mlir::Region& body) {
  bool found = false;
  body.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation* inner) {
    if (mlir::isa<mlir::stablehlo::CustomCallOp>(inner)) {
      return mlir::WalkResult::skip();
    }
    if (mlir::isa<BlockUpdateOp, mlir::stablehlo::DynamicUpdateSliceOp>(
            inner)) {
      found = true;
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return found;
}

void PropagateScopedVmemToBlock(mlir::Block& block, llvm::StringRef limit_str) {
  for (mlir::Operation& op : block) {
    if (auto fusion_op = mlir::dyn_cast<FusionOp>(op)) {
      // Carry the enclosing pipeline budget onto the fusion op so its outlined
      // func.call inherits it without overwriting an explicit fusion budget.
      if (!fusion_op.getScopedVmemLimitKib().has_value()) {
        SetFrontendAttrIfMissing(fusion_op, xla::kScopedVmemLimitKibAttr,
                                 limit_str);
      }
      continue;
    }
    if (auto while_op = mlir::dyn_cast<mlir::stablehlo::WhileOp>(op)) {
      PropagateScopedVmemToBlock(while_op.getBody().front(), limit_str);
      continue;
    }
    if (auto if_op = mlir::dyn_cast<mlir::stablehlo::IfOp>(op)) {
      PropagateScopedVmemToBlock(if_op.getTrueBranch().front(), limit_str);
      PropagateScopedVmemToBlock(if_op.getFalseBranch().front(), limit_str);
      continue;
    }
    if (auto case_op = mlir::dyn_cast<mlir::stablehlo::CaseOp>(op)) {
      for (mlir::Region& branch : case_op.getBranches()) {
        PropagateScopedVmemToBlock(branch.front(), limit_str);
      }
      continue;
    }
    if (mlir::isa<mlir::func::CallOp>(op) || IsFusibleOp(&op)) {
      SetFrontendAttrIfMissing(&op, xla::kScopedVmemLimitKibAttr, limit_str);
    }
  }
}

void LowerBlockSliceOp(BlockSliceOp op) {
  mlir::OpBuilder builder(op);
  auto dynamic_slice = mlir::stablehlo::DynamicSliceOp::create(
      builder, op.getLoc(), op.getType(), op.getSrc(), op.getStartIndices(),
      op.getSliceSizesAttr());
  CopyFrontendAttrs(op, dynamic_slice);
  if (!op.getRevisitsTile()) {
    SetFrontendAttr(dynamic_slice, kImmediateRevisitingAttr, "false");
  }
  op.replaceAllUsesWith(dynamic_slice.getResult());
  op.erase();
}

void LowerBlockUpdateOp(BlockUpdateOp op, bool is_unpipelined_dus) {
  mlir::OpBuilder builder(op);
  auto dynamic_update_slice = mlir::stablehlo::DynamicUpdateSliceOp::create(
      builder, op.getLoc(), op.getType(), op.getDst(), op.getUpdate(),
      op.getStartIndices());
  CopyFrontendAttrs(op, dynamic_update_slice);
  if (op.getDisjoint()) {
    SetFrontendAttr(dynamic_update_slice, kDisjointReadWriteRegionsAttr,
                    "true");
  }
  if (is_unpipelined_dus) {
    SetFrontendAttr(dynamic_update_slice, kColorInputToHbmAttr, "false");
  }
  op.replaceAllUsesWith(dynamic_update_slice.getResult());
  op.erase();
}

void LowerPipelineOp(PipelineOp op) {
  mlir::OpBuilder builder(op);
  mlir::Location loc = op.getLoc();
  auto i32_scalar_type = mlir::RankedTensorType::get({}, builder.getI32Type());

  const int64_t enclosing_pipeline_depth = GetEnclosingPipelineDepth(op);
  const bool has_nested_loop = HasNestedLoop(op.getBody());
  const bool has_dus = HasDynamicUpdateSlice(op.getBody());
  const std::optional<int64_t> static_trip_count =
      ComputeStaticTripCount(op.getGrid());

  const std::optional<int64_t> buffering_level = op.getBufferingLevel();
  const bool async_pipeliner = op.getAsyncPipeliner();
  const bool use_default_levels =
      !buffering_level.has_value() ||
      (*buffering_level == 1 &&
       (op.getPipelineLoopCarriedDus() || op.getPostFusionPipelined()) &&
       has_dus);
  const int64_t effective_level =
      !async_pipeliner
          ? 0
          : (use_default_levels ? kDefaultBufferingLevel : *buffering_level);
  const int64_t min_trips = std::max<int64_t>(1, 2 * effective_level);
  const bool can_pipeline_static =
      (!static_trip_count.has_value() || *static_trip_count >= min_trips) &&
      (!has_nested_loop || op.getAllowNested());
  const bool is_pipelined =
      op.getPipelined() && can_pipeline_static &&
      enclosing_pipeline_depth < kMaxEnclosingPipelineDepth;
  const bool is_unpipelined_dus = !is_pipelined;

  // Layout of while operands: [flat_step, ...inits, (optional trip_count)].
  mlir::Value zero = MakeI32ScalarConstant(builder, loc, i32_scalar_type, 0);
  llvm::SmallVector<mlir::Value> while_operands;
  while_operands.reserve(1 + op.getInits().size() +
                         (static_trip_count.has_value() ? 0 : 1));
  while_operands.push_back(zero);
  while_operands.append(op.getInits().begin(), op.getInits().end());

  if (!static_trip_count.has_value()) {
    mlir::Value trip_count = op.getGrid()[0];
    for (size_t i = 1; i < op.getGrid().size(); ++i) {
      trip_count = mlir::stablehlo::MulOp::create(builder, loc, trip_count,
                                                  op.getGrid()[i]);
    }
    while_operands.push_back(trip_count);
  }

  llvm::SmallVector<mlir::Type> state_types;
  state_types.reserve(while_operands.size());
  for (mlir::Value operand : while_operands) {
    state_types.push_back(operand.getType());
  }
  auto while_op = mlir::stablehlo::WhileOp::create(builder, loc, state_types,
                                                   while_operands);
  CopyFrontendAttrs(op, while_op);

  if (is_pipelined) {
    SetFrontendAttr(while_op, kDisableWhileLoopCopiesAttr, "true");
    if (!async_pipeliner) {
      SetFrontendAttr(while_op, kAsyncPipeliningLevelsAttr, "0");
    } else if (!use_default_levels) {
      SetFrontendAttr(while_op, kAsyncPipeliningLevelsAttr,
                      absl::StrCat(*buffering_level));
    }
    if (op.getPipelineLoopCarriedDus()) {
      SetFrontendAttr(while_op, kPipelineLoopCarriedDusAttr, "true");
    }
    if (std::optional<bool> revisiting = op.getImmediateRevisiting();
        revisiting.has_value()) {
      SetFrontendAttr(while_op, kImmediateRevisitingAttr,
                      *revisiting ? "true" : "false");
    }
    if (op.getPostFusionPipelined()) {
      SetFrontendAttr(while_op, kPostFusionPipelinedLoopAttr, "true");
    }
  }
  if (op.getDisableLoopInstrHoisting()) {
    SetFrontendAttr(while_op, kDisableLoopInstrHoistingAttr, "true");
  }

  llvm::SmallVector<mlir::Location> state_locs(state_types.size(), loc);
  mlir::Block* cond_block =
      builder.createBlock(&while_op.getCond(), {}, state_types, state_locs);
  builder.setInsertionPointToEnd(cond_block);
  mlir::Value cond_flat = cond_block->getArgument(0);
  mlir::Value cond_limit =
      static_trip_count.has_value()
          ? MakeI32ScalarConstant(builder, loc, i32_scalar_type,
                                  static_cast<int32_t>(*static_trip_count))
          : static_cast<mlir::Value>(cond_block->getArguments().back());
  mlir::Value cond_cmp = mlir::stablehlo::CompareOp::create(
      builder, loc, cond_flat, cond_limit,
      mlir::stablehlo::ComparisonDirection::LT);
  mlir::stablehlo::ReturnOp::create(builder, loc, mlir::ValueRange{cond_cmp});

  // Lower direct DMA boundary ops while still inside PipelineOp, then attach
  // scoped_vmem_limit_kib to user body ops before adding synthetic loop math.
  mlir::Block& src_body = op.getBody().front();
  for (mlir::Operation& inner : llvm::make_early_inc_range(src_body)) {
    if (auto slice_op = mlir::dyn_cast<BlockSliceOp>(inner)) {
      LowerBlockSliceOp(slice_op);
    } else if (auto update_op = mlir::dyn_cast<BlockUpdateOp>(inner)) {
      LowerBlockUpdateOp(update_op, is_unpipelined_dus);
    }
  }
  if (std::optional<int64_t> limit = op.getScopedVmemLimitKib();
      limit.has_value()) {
    PropagateScopedVmemToBlock(src_body, absl::StrCat(*limit));
  }

  mlir::Block* body_block =
      builder.createBlock(&while_op.getBody(), {}, state_types, state_locs);
  builder.setInsertionPointToEnd(body_block);
  mlir::Value body_flat = body_block->getArgument(0);

  const unsigned num_grid = op.getNumGridDims();
  llvm::SmallVector<mlir::Value> coords(num_grid);
  if (num_grid == 1) {
    coords[0] = body_flat;
  } else {
    mlir::Value rem = body_flat;
    for (unsigned d = num_grid - 1; d >= 1; --d) {
      mlir::Value dim_bound = op.getGrid()[d];
      if (std::optional<int64_t> static_dim = GetStaticI32Scalar(dim_bound);
          static_dim.has_value()) {
        dim_bound = MakeI32ScalarConstant(builder, loc, i32_scalar_type,
                                          static_cast<int32_t>(*static_dim));
      }
      coords[d] = mlir::stablehlo::RemOp::create(builder, loc, rem, dim_bound);
      rem = mlir::stablehlo::DivOp::create(builder, loc, rem, dim_bound);
    }
    coords[0] = rem;
  }

  for (unsigned d = 0; d < num_grid; ++d) {
    op.getCoordArgs()[d].replaceAllUsesWith(coords[d]);
  }
  const size_t num_inits = op.getInits().size();
  for (size_t i = 0; i < num_inits; ++i) {
    op.getCarryArgs()[i].replaceAllUsesWith(body_block->getArgument(1 + i));
  }

  auto yield_op = mlir::cast<YieldOp>(src_body.getTerminator());
  body_block->getOperations().splice(body_block->end(),
                                     src_body.getOperations(), src_body.begin(),
                                     mlir::Block::iterator(yield_op));

  builder.setInsertionPointToEnd(body_block);
  mlir::Value one = MakeI32ScalarConstant(builder, loc, i32_scalar_type, 1);
  mlir::Value next_flat =
      mlir::stablehlo::AddOp::create(builder, loc, body_flat, one);
  llvm::SmallVector<mlir::Value> next_state;
  next_state.reserve(state_types.size());
  next_state.push_back(next_flat);
  next_state.append(yield_op.getValues().begin(), yield_op.getValues().end());
  if (!static_trip_count.has_value()) {
    next_state.push_back(body_block->getArguments().back());
  }
  mlir::stablehlo::ReturnOp::create(builder, yield_op.getLoc(), next_state);

  for (size_t i = 0; i < num_inits; ++i) {
    op.getResult(i).replaceAllUsesWith(while_op.getResult(1 + i));
  }
  op.erase();
}

struct FusionDirective {
  bool is_must_fuse;
  std::string group_tag;
};

struct ExportState {
  explicit ExportState(mlir::ModuleOp module_op, int64_t initial_group_id)
      : symbol_table(module_op), next_group_id(initial_group_id) {}

  mlir::SymbolTable symbol_table;
  int64_t next_group_id;
  int64_t next_func_id = 0;
};

int64_t InitialNextGroupId(mlir::ModuleOp module) {
  int64_t next_id = 1;
  auto record = [&](llvm::StringRef tag) {
    int64_t parsed = 0;
    if (absl::SimpleAtoi(ToAbslStringView(tag), &parsed) && parsed >= next_id &&
        parsed < std::numeric_limits<int64_t>::max()) {
      next_id = parsed + 1;
    }
  };
  module.walk([&](mlir::Operation* op) {
    if (auto fusion_op = mlir::dyn_cast<FusionOp>(op)) {
      if (std::optional<llvm::StringRef> group = fusion_op.getFusionGroup();
          group.has_value()) {
        record(*group);
      }
    }
    if (auto tag = GetFrontendAttr(op, xla::kMustFuseAttr); tag.has_value()) {
      record(*tag);
    }
    if (auto tag = GetFrontendAttr(op, xla::kMaximalFuseAttr);
        tag.has_value()) {
      record(*tag);
    }
  });
  return next_id;
}

// Combines nested directives so the outermost MUST_FUSE wins; otherwise the
// outermost MAXIMAL_FUSE wins.
FusionDirective CombineDirectives(const FusionDirective& outer,
                                  const FusionDirective& inner) {
  if (outer.is_must_fuse) {
    return outer;
  }
  if (inner.is_must_fuse) {
    return inner;
  }
  return outer;
}

void ApplyFusionDirective(mlir::Operation* op, const FusionDirective& outer) {
  std::optional<FusionDirective> existing;
  if (auto tag = GetFrontendAttr(op, xla::kMustFuseAttr); tag.has_value()) {
    existing = FusionDirective{/*is_must_fuse=*/true, tag->str()};
  } else if (auto tag = GetFrontendAttr(op, xla::kMaximalFuseAttr);
             tag.has_value()) {
    existing = FusionDirective{/*is_must_fuse=*/false, tag->str()};
  }
  FusionDirective effective =
      existing.has_value() ? CombineDirectives(outer, *existing) : outer;
  RemoveFrontendAttr(op, xla::kMustFuseAttr);
  RemoveFrontendAttr(op, xla::kMaximalFuseAttr);
  SetFrontendAttr(
      op, effective.is_must_fuse ? xla::kMustFuseAttr : xla::kMaximalFuseAttr,
      effective.group_tag);
}

void LowerFusionsInRegion(mlir::Region& region,
                          const std::optional<FusionDirective>& directive,
                          ExportState& state);

void LowerFusionOp(FusionOp op,
                   const std::optional<FusionDirective>& outer_directive,
                   ExportState& state) {
  const bool own_is_must_fuse = !op.getAllowSplit();
  FusionDirective effective{/*is_must_fuse=*/own_is_must_fuse, ""};
  if (outer_directive.has_value() &&
      (outer_directive->is_must_fuse || !own_is_must_fuse)) {
    effective = *outer_directive;
  } else if (std::optional<llvm::StringRef> group = op.getFusionGroup();
             group.has_value()) {
    effective.group_tag = group->str();
  } else {
    effective.group_tag = absl::StrCat(state.next_group_id++);
  }

  mlir::OpBuilder builder(op);
  mlir::Location loc = op.getLoc();
  mlir::MLIRContext* ctx = op.getContext();

  llvm::SmallVector<mlir::Value> call_operands;
  call_operands.reserve(op.getInputs().size());
  std::optional<mlir::ArrayAttr> in_spaces = op.getInMemorySpaces();
  for (auto [index, val] : llvm::enumerate(op.getInputs())) {
    mlir::Value operand = val;
    if (in_spaces.has_value()) {
      if (auto space_attr =
              mlir::dyn_cast<MemorySpaceAttr>((*in_spaces)[index])) {
        auto color_op = val.getDefiningOp<ColorOp>();
        if (!color_op || color_op.getMemorySpace() != space_attr.getValue()) {
          operand =
              ColorOp::create(builder, loc, val.getType(), val, space_attr,
                              ColorSiteAttr::get(ctx, ColorSite::kConsumer));
        }
      }
    }
    call_operands.push_back(operand);
  }

  llvm::SetVector<mlir::Value> captured_values;
  mlir::getUsedValuesDefinedAbove(op.getBody(), captured_values);
  for (mlir::Value captured : captured_values) {
    call_operands.push_back(captured);
  }

  llvm::SmallVector<mlir::Type> input_types;
  input_types.reserve(call_operands.size());
  for (mlir::Value operand : call_operands) {
    input_types.push_back(operand.getType());
  }
  auto func_type =
      mlir::FunctionType::get(ctx, input_types, op.getResultTypes());

  std::string func_name;
  do {
    func_name = absl::StrCat("xla_tpu_ctl_fusion_", state.next_func_id++);
  } while (state.symbol_table.lookup(func_name) != nullptr);

  mlir::OpBuilder detached_builder(ctx);
  auto callee =
      mlir::func::FuncOp::create(detached_builder, loc, func_name, func_type);
  callee.setPrivate();
  callee.getBody().takeBody(op.getBody());

  mlir::Block& callee_block = callee.getBody().front();
  for (mlir::Value captured : captured_values) {
    mlir::BlockArgument arg =
        callee_block.addArgument(captured.getType(), captured.getLoc());
    captured.replaceUsesWithIf(arg, [&](mlir::OpOperand& use) {
      return callee.getBody().isAncestor(use.getOwner()->getParentRegion());
    });
  }

  auto yield_op = mlir::cast<YieldOp>(callee_block.getTerminator());
  mlir::OpBuilder term_builder(yield_op);
  mlir::func::ReturnOp::create(term_builder, yield_op.getLoc(),
                               yield_op.getValues());
  yield_op.erase();

  state.symbol_table.insert(callee);

  auto call_op = mlir::func::CallOp::create(builder, loc, callee.getSymName(),
                                            op.getResultTypes(), call_operands);
  CopyFrontendAttrs(op, call_op);
  if (std::optional<int64_t> limit = op.getScopedVmemLimitKib();
      limit.has_value()) {
    SetFrontendAttr(call_op, xla::kScopedVmemLimitKibAttr,
                    absl::StrCat(*limit));
  }
  if (std::optional<int64_t> level = op.getBufferingLevel();
      level.has_value()) {
    SetFrontendAttr(call_op, xla::kBufferingLevelAttr, absl::StrCat(*level));
  }
  if (std::optional<int64_t> fuse_limit = op.getFuseLimit();
      fuse_limit.has_value()) {
    SetFrontendAttr(call_op, xla::kFuseLimitAttr, absl::StrCat(*fuse_limit));
  }
  if (std::optional<int64_t> integer = op.getInteger(); integer.has_value()) {
    SetFrontendAttr(call_op, xla::kIntegerAttr, absl::StrCat(*integer));
  }
  if (op.getNativeBf16()) {
    SetFrontendAttr(call_op, xla::kXlaTpuNativeBf16Attr, "true");
  }
  // Keep MUST_FUSE and MAXIMAL_FUSE off outlined func.call ops so XLA's
  // UserGuidedFusionIdAssigner does not assign conflicting call level IDs.
  RemoveFrontendAttr(call_op, xla::kMustFuseAttr);
  RemoveFrontendAttr(call_op, xla::kMaximalFuseAttr);

  op.replaceAllUsesWith(call_op.getResults());
  op.erase();

  LowerFusionsInRegion(callee.getBody(), effective, state);
}

void LowerFusionsInRegion(mlir::Region& region,
                          const std::optional<FusionDirective>& directive,
                          ExportState& state) {
  for (mlir::Block& block : region) {
    for (mlir::Operation& op : llvm::make_early_inc_range(block)) {
      if (auto fusion_op = mlir::dyn_cast<FusionOp>(op)) {
        LowerFusionOp(fusion_op, directive, state);
      } else if (mlir::isa<mlir::stablehlo::WhileOp, mlir::stablehlo::IfOp,
                           mlir::stablehlo::CaseOp>(op)) {
        // Control flow regions lower to distinct HLO computations, so do not
        // propagate a fusion directive across them while lowering nested ops.
        for (mlir::Region& nested : op.getRegions()) {
          LowerFusionsInRegion(nested, /*directive=*/std::nullopt, state);
        }
      } else if (directive.has_value() && IsFusibleOp(&op)) {
        ApplyFusionDirective(&op, *directive);
      }
    }
  }
}

void LowerColorOp(ColorOp op) {
  mlir::OpBuilder builder(op);
  llvm::StringRef site_str =
      op.getSite() == ColorSite::kProducer ? "prev_output_" : "next_input_";
  std::string target = absl::StrCat(
      ToAbslStringView(kColorTargetPrefix), ToAbslStringView(site_str),
      ToAbslStringView(stringifyMemorySpace(op.getMemorySpace())));

  auto custom_call = mlir::stablehlo::CustomCallOp::create(
      builder, op.getLoc(), op.getType(), mlir::ValueRange{op.getInput()});
  custom_call.setCallTargetName(target);
  custom_call.setHasSideEffect(false);
  custom_call.setBackendConfigAttr(builder.getStringAttr(""));
  custom_call.setApiVersion(
      mlir::stablehlo::CustomCallApiVersion::API_VERSION_STATUS_RETURNING);
  CopyFrontendAttrs(op, custom_call);
  SetFrontendAttr(custom_call, kXlaColoringHintAttr, "true");

  op.replaceAllUsesWith(custom_call.getResult(0));
  op.erase();
}

void LowerLayoutOp(LayoutOp op) {
  mlir::OpBuilder builder(op);
  auto input_type = mlir::cast<mlir::RankedTensorType>(op.getInput().getType());
  const int64_t rank = input_type.getRank();

  llvm::SmallVector<int64_t> identity_layout(rank);
  for (int64_t i = 0; i < rank; ++i) {
    identity_layout[i] = i;
  }
  mlir::ArrayAttr operand_layouts =
      builder.getArrayAttr({builder.getIndexTensorAttr(identity_layout)});

  LayoutAttr layout = op.getLayout();
  mlir::ArrayAttr result_layouts = builder.getArrayAttr(
      {builder.getIndexTensorAttr(layout.getMinorToMajor().asArrayRef())});

  auto custom_call = mlir::stablehlo::CustomCallOp::create(
      builder, op.getLoc(), op.getType(), mlir::ValueRange{op.getInput()});
  custom_call.setCallTargetName(kLayoutConstraintTarget);
  custom_call.setHasSideEffect(false);
  custom_call.setBackendConfigAttr(builder.getStringAttr(""));
  custom_call.setApiVersion(
      mlir::stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL);
  custom_call.setOperandLayoutsAttr(operand_layouts);
  custom_call.setResultLayoutsAttr(result_layouts);

  if (mlir::ArrayAttr tiles = layout.getTiles()) {
    llvm::SmallVector<mlir::Attribute> tile_attrs;
    tile_attrs.reserve(tiles.size());
    for (mlir::Attribute attr : tiles) {
      auto tile = mlir::cast<mlir::DenseI64ArrayAttr>(attr);
      tile_attrs.push_back(builder.getIndexTensorAttr(tile.asArrayRef()));
    }
    custom_call.setResultTilingsAttr(
        builder.getArrayAttr({builder.getArrayAttr(tile_attrs)}));
  }
  CopyFrontendAttrs(op, custom_call);

  op.replaceAllUsesWith(custom_call.getResult(0));
  op.erase();
}

mlir::LogicalResult LowerWindowConfigOp(WindowConfigOp op) {
  mlir::Operation* defining_op = op.getInput().getDefiningOp();
  if (defining_op == nullptr) {
    return op.emitOpError(
        "input must be defined by an operation, not a block argument");
  }
  CopyFrontendAttrs(op, defining_op);
  SetFrontendAttr(defining_op, xla::kOutputWindowBoundsAttr,
                  absl::StrJoin(op.getOutputWindowBounds(), ","));
  SetFrontendAttr(defining_op, xla::kKernelWindowBoundsAttr,
                  absl::StrJoin(op.getKernelWindowBounds(), ","));
  op.replaceAllUsesWith(op.getInput());
  op.erase();
  return mlir::success();
}

class ExportToStablehloPass
    : public mlir::PassWrapper<ExportToStablehloPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExportToStablehloPass)

  llvm::StringRef getArgument() const override {
    return "xla-tpu-ctl-export-to-stablehlo";
  }

  llvm::StringRef getDescription() const override {
    return "Exports xla_tpu_ctl operations to StableHLO and func operations.";
  }

  void getDependentDialects(mlir::DialectRegistry& registry) const final {
    registry
        .insert<mlir::func::FuncDialect, mlir::stablehlo::StablehloDialect>();
  }

  void runOnOperation() final {
    mlir::ModuleOp module = getOperation();
    if (!HasAnyXlaTpuCtlOp(module)) {
      markAllAnalysesPreserved();
      return;
    }

    // XLA verifies MUST_FUSE group IDs across the whole module, while
    // FusionOp::verify stays within the nearest IsolatedFromAbove ancestor.
    llvm::StringMap<FusionOp> seen_must_fuse_groups;
    bool has_duplicate_group = false;
    module.walk<mlir::WalkOrder::PreOrder>([&](FusionOp op) {
      if (op.getAllowSplit()) {
        return mlir::WalkResult::advance();
      }
      std::optional<llvm::StringRef> group = op.getFusionGroup();
      if (!group.has_value()) {
        return mlir::WalkResult::advance();
      }
      auto [it, inserted] = seen_must_fuse_groups.try_emplace(*group, op);
      if (!inserted) {
        mlir::InFlightDiagnostic diag =
            op.emitOpError()
            << "duplicate fusion_group '" << *group
            << "' on non splittable (allow_split = false) fusion; each "
               "MUST_FUSE fusion_group must be unique within the module";
        diag.attachNote(it->second.getLoc())
            << "previous fusion with the same fusion_group";
        has_duplicate_group = true;
      }
      return mlir::WalkResult::advance();
    });
    if (has_duplicate_group) {
      signalPassFailure();
      return;
    }

    // 1. Lower pipelines (and their direct block_slice and block_update ops) in
    // post order so inner loops inspect enclosing pipeline depth before outer
    // pipelines lower and nested fusions inherit scoped_vmem_limit_kib.
    llvm::SmallVector<PipelineOp> pipelines;
    module.walk<mlir::WalkOrder::PostOrder>(
        [&](PipelineOp op) { pipelines.push_back(op); });
    for (PipelineOp op : pipelines) {
      LowerPipelineOp(op);
    }

    // 2. Lower window_config ops by attaching bounds to their defining ops
    // before fusion outlining replaces captured values with block arguments.
    llvm::SmallVector<WindowConfigOp> window_configs;
    module.walk([&](WindowConfigOp op) { window_configs.push_back(op); });
    for (WindowConfigOp op : window_configs) {
      if (mlir::failed(LowerWindowConfigOp(op))) {
        signalPassFailure();
        return;
      }
    }

    // 3. Outline fusions top down so nested directives combine cleanly and
    // in_memory_spaces inserts xla_tpu_ctl.color ops lowered in step 4.
    ExportState state(module, InitialNextGroupId(module));
    llvm::SmallVector<mlir::func::FuncOp> funcs;
    for (mlir::func::FuncOp func : module.getOps<mlir::func::FuncOp>()) {
      funcs.push_back(func);
    }
    for (mlir::func::FuncOp func : funcs) {
      if (!func.isDeclaration()) {
        LowerFusionsInRegion(func.getBody(), /*directive=*/std::nullopt, state);
      }
    }

    // 4. Lower point color ops, including those inserted for in_memory_spaces.
    llvm::SmallVector<ColorOp> colors;
    module.walk([&](ColorOp op) { colors.push_back(op); });
    for (ColorOp op : colors) {
      LowerColorOp(op);
    }

    // 5. Lower layout constraint ops.
    llvm::SmallVector<LayoutOp> layouts;
    module.walk([&](LayoutOp op) { layouts.push_back(op); });
    for (LayoutOp op : layouts) {
      LowerLayoutOp(op);
    }

    bool has_remaining = false;
    module.walk([&](mlir::Operation* op) {
      if (mlir::isa_and_nonnull<XlaTpuCtlDialect>(op->getDialect())) {
        op->emitOpError("was not lowered during export to StableHLO");
        has_remaining = true;
        return mlir::WalkResult::interrupt();
      }
      return mlir::WalkResult::advance();
    });
    if (has_remaining) {
      signalPassFailure();
    }
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createExportToStablehloPass() {
  return std::make_unique<ExportToStablehloPass>();
}

void registerExportToStablehloPass() {
  mlir::registerPass(createExportToStablehloPass);
}

void addXlaTpuCtlExportPipeline(mlir::OpPassManager& pm) {
  pm.addPass(createExportToStablehloPass());
}

}  // namespace xla::tpu_ctl
