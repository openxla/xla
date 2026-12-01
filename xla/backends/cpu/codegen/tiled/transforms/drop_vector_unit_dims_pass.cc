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

#include <cstdint>
#include <optional>
#include <utility>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Interfaces/MaskableOpInterface.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/backends/cpu/codegen/tiled/transforms/passes.h"  // IWYU pragma: keep
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/hlo/analysis/interval.h"

namespace xla::cpu {

#define GEN_PASS_DEF_DROPVECTORUNITDIMSPASS
#include "xla/backends/cpu/codegen/tiled/transforms/passes.h.inc"

namespace {

namespace ma = ::mlir::arith;
namespace mm = ::mlir::memref;
namespace ms = ::mlir::scf;
namespace mv = ::mlir::vector;

llvm::SmallVector<int64_t> GetNonUnitDims(llvm::ArrayRef<int64_t> shape) {
  llvm::SmallVector<int64_t> kept;
  kept.reserve(shape.size());
  for (int64_t d = 0, rank = shape.size(); d < rank; ++d) {
    if (shape[d] != 1) {
      kept.push_back(d);
    }
  }
  if (kept.empty() && !shape.empty()) {
    kept.push_back(shape.size() - 1);
  }
  return kept;
}

std::optional<mlir::VectorType> SqueezeUnitDims(mlir::VectorType type) {
  if (type.getRank() < 2 || type.isScalable()) {
    return std::nullopt;
  }
  llvm::SmallVector<int64_t> kept = GetNonUnitDims(type.getShape());
  if (static_cast<int64_t>(kept.size()) == type.getRank()) {
    return std::nullopt;
  }
  llvm::SmallVector<int64_t> new_shape;
  new_shape.reserve(kept.size());
  for (int64_t d : kept) {
    new_shape.push_back(type.getDimSize(d));
  }
  return mlir::VectorType::get(new_shape, type.getElementType());
}

std::optional<Interval> GetValueRange(mlir::Value value) {
  if (std::optional<int64_t> cst = mlir::getConstantIntValue(value)) {
    return Interval{*cst, *cst};
  }
  std::optional<Interval> range = GetRange(value);
  if (range.has_value() && range->IsFeasible()) {
    return range;
  }
  return std::nullopt;
}

struct ReducedTransfer {
  mlir::Value view;
  llvm::SmallVector<mlir::Value> indices;
  mlir::VectorType vector_type;
  mlir::AffineMap permutation_map;
  mlir::ArrayAttr in_bounds;
  mlir::Value mask;
};

// Reduces all in-bounds unit dimensions of a memref vector transfer (including
// interior and trailing ones) by folding dropped indices into the offset of a
// `memref.reinterpret_cast`. Unlike `memref.subview`, `memref.reinterpret_cast`
// supports arbitrary static-stride layouts such as `#xtile.layout<...>`.
template <typename TransferOp>
std::optional<ReducedTransfer> BuildReducedTransfer(
    TransferOp op, mlir::PatternRewriter& rewriter) {
  if (mlir::cast<mv::MaskableOpInterface>(op.getOperation()).isMasked() ||
      op.getTransferRank() == 0) {
    return std::nullopt;
  }
  auto memref_type = mlir::dyn_cast<mlir::MemRefType>(op.getBase().getType());
  mlir::VectorType vec_type = op.getVectorType();
  if (!memref_type || vec_type.getRank() < 2 || vec_type.isScalable() ||
      memref_type.getElementType() != vec_type.getElementType()) {
    return std::nullopt;
  }

  int64_t vec_rank = vec_type.getRank();
  llvm::SmallVector<int64_t> kept_vec_dims;
  kept_vec_dims.reserve(vec_rank);
  for (int64_t v = 0; v < vec_rank; ++v) {
    if (vec_type.getDimSize(v) != 1 || !op.isDimInBounds(v)) {
      kept_vec_dims.push_back(v);
    }
  }
  if (kept_vec_dims.empty()) {
    kept_vec_dims.push_back(vec_rank - 1);
  }
  if (static_cast<int64_t>(kept_vec_dims.size()) == vec_rank) {
    return std::nullopt;
  }

  mlir::AffineMap old_map = op.getPermutationMap();
  if (old_map.getNumSymbols() != 0) {
    return std::nullopt;
  }

  // Defer pure leading-unit-dim drops whose remaining map is already a minor
  // identity to `CastAwayTransfer*LeadingOneDim` so the base memref type and
  // indices stay untouched for downstream passes.
  int64_t new_vec_rank = kept_vec_dims.size();
  if (kept_vec_dims.front() == vec_rank - new_vec_rank) {
    mlir::AffineMap tail_map = mlir::AffineMap::get(
        old_map.getNumDims(), 0, old_map.getResults().take_back(new_vec_rank),
        rewriter.getContext());
    if (tail_map.isMinorIdentityWithBroadcasting()) {
      return std::nullopt;
    }
  }

  int64_t src_offset = 0;
  llvm::SmallVector<int64_t> src_strides;
  if (mlir::failed(memref_type.getStridesAndOffset(src_strides, src_offset)) ||
      mlir::ShapedType::isDynamic(src_offset) ||
      llvm::any_of(src_strides, mlir::ShapedType::isDynamic)) {
    return std::nullopt;
  }

  int64_t prev_dim = -1;
  bool strictly_increasing = true;
  int64_t non_broadcast_count = 0;
  for (mlir::AffineExpr expr : old_map.getResults()) {
    if (auto dim_expr = mlir::dyn_cast<mlir::AffineDimExpr>(expr)) {
      int64_t pos = dim_expr.getPosition();
      if (pos <= prev_dim) {
        strictly_increasing = false;
      }
      prev_dim = pos;
      ++non_broadcast_count;
      continue;
    }
    auto cst_expr = mlir::dyn_cast<mlir::AffineConstantExpr>(expr);
    if (!cst_expr || cst_expr.getValue() != 0) {
      return std::nullopt;
    }
  }
  if (op.getMask() && (!strictly_increasing ||
                       op.getMaskType().getRank() != non_broadcast_count)) {
    return std::nullopt;
  }

  int64_t memref_rank = memref_type.getRank();
  llvm::SmallVector<bool> is_kept_memref_dim(memref_rank, false);
  for (int64_t v : kept_vec_dims) {
    if (auto dim_expr =
            mlir::dyn_cast<mlir::AffineDimExpr>(old_map.getResult(v))) {
      is_kept_memref_dim[dim_expr.getPosition()] = true;
    }
  }

  mlir::Location loc = op.getLoc();
  mlir::Value base = op.getBase();
  mlir::OperandRange old_indices = op.getIndices();
  llvm::ArrayRef<int64_t> src_shape = memref_type.getShape();

  int64_t static_offset = src_offset;
  mlir::Value dynamic_offset = nullptr;
  auto add_dynamic = [&](mlir::Value term) {
    dynamic_offset = dynamic_offset != nullptr
                         ? mlir::Value(ma::AddIOp::create(rewriter, loc,
                                                          dynamic_offset, term))
                         : term;
  };
  for (int64_t d = 0; d < memref_rank; ++d) {
    if (is_kept_memref_dim[d] || src_strides[d] == 0 || src_shape[d] == 1) {
      continue;
    }
    mlir::Value idx = old_indices[d];
    if (std::optional<int64_t> cst = mlir::getConstantIntValue(idx)) {
      static_offset += *cst * src_strides[d];
      continue;
    }
    mlir::Value term = idx;
    if (src_strides[d] != 1) {
      mlir::Value stride_val =
          ma::ConstantIndexOp::create(rewriter, loc, src_strides[d]);
      term = ma::MulIOp::create(rewriter, loc, term, stride_val);
    }
    add_dynamic(term);
  }

  mlir::OpFoldResult offset_ofr;
  if (dynamic_offset != nullptr) {
    if (static_offset != 0) {
      mlir::Value cst =
          ma::ConstantIndexOp::create(rewriter, loc, static_offset);
      dynamic_offset = ma::AddIOp::create(rewriter, loc, dynamic_offset, cst);
    }
    offset_ofr = dynamic_offset;
  } else {
    offset_ofr = rewriter.getIndexAttr(static_offset);
  }

  llvm::SmallVector<int64_t> memref_dim_remap(memref_rank, -1);
  llvm::SmallVector<mlir::OpFoldResult> size_ofrs;
  llvm::SmallVector<mlir::OpFoldResult> stride_ofrs;
  llvm::SmallVector<mlir::Value> new_indices;
  for (int64_t d = 0; d < memref_rank; ++d) {
    if (!is_kept_memref_dim[d]) {
      continue;
    }
    memref_dim_remap[d] = new_indices.size();
    if (mlir::ShapedType::isDynamic(src_shape[d])) {
      size_ofrs.push_back(
          mlir::Value(mm::DimOp::create(rewriter, loc, base, d)));
    } else {
      size_ofrs.push_back(rewriter.getIndexAttr(src_shape[d]));
    }
    stride_ofrs.push_back(rewriter.getIndexAttr(src_strides[d]));
    new_indices.push_back(old_indices[d]);
  }

  mlir::Value view = mm::ReinterpretCastOp::create(
      rewriter, loc, base, offset_ofr, size_ofrs, stride_ofrs);

  llvm::SmallVector<int64_t> new_shape;
  llvm::SmallVector<bool> new_in_bounds;
  llvm::SmallVector<mlir::AffineExpr> new_map_results;
  new_shape.reserve(new_vec_rank);
  new_in_bounds.reserve(new_vec_rank);
  new_map_results.reserve(new_vec_rank);
  for (int64_t v : kept_vec_dims) {
    new_shape.push_back(vec_type.getDimSize(v));
    new_in_bounds.push_back(op.isDimInBounds(v));
    mlir::AffineExpr expr = old_map.getResult(v);
    if (auto dim_expr = mlir::dyn_cast<mlir::AffineDimExpr>(expr)) {
      new_map_results.push_back(
          rewriter.getAffineDimExpr(memref_dim_remap[dim_expr.getPosition()]));
    } else {
      new_map_results.push_back(rewriter.getAffineConstantExpr(0));
    }
  }

  auto new_vec_type =
      mlir::VectorType::get(new_shape, vec_type.getElementType());
  auto new_map = mlir::AffineMap::get(new_indices.size(), 0, new_map_results,
                                      rewriter.getContext());

  mlir::Value new_mask = nullptr;
  if (op.getMask()) {
    mlir::VectorType new_mask_type =
        mv::inferTransferOpMaskType(new_vec_type, new_map);
    new_mask = rewriter.createOrFold<mv::ShapeCastOp>(loc, new_mask_type,
                                                      op.getMask());
  }

  return ReducedTransfer{view,
                         std::move(new_indices),
                         new_vec_type,
                         new_map,
                         rewriter.getBoolArrayAttr(new_in_bounds),
                         new_mask};
}

struct DropTransferReadUnitDims
    : public mlir::OpRewritePattern<mv::TransferReadOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mv::TransferReadOp op, mlir::PatternRewriter& rewriter) const override {
    std::optional<ReducedTransfer> reduced = BuildReducedTransfer(op, rewriter);
    if (!reduced.has_value()) {
      return mlir::failure();
    }
    mlir::Value new_read = mv::TransferReadOp::create(
        rewriter, op.getLoc(), reduced->vector_type, reduced->view,
        reduced->indices, mlir::AffineMapAttr::get(reduced->permutation_map),
        op.getPadding(), reduced->mask, reduced->in_bounds);
    rewriter.replaceOpWithNewOp<mv::ShapeCastOp>(op, op.getVectorType(),
                                                 new_read);
    return mlir::success();
  }
};

struct DropTransferWriteUnitDims
    : public mlir::OpRewritePattern<mv::TransferWriteOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mv::TransferWriteOp op, mlir::PatternRewriter& rewriter) const override {
    std::optional<ReducedTransfer> reduced = BuildReducedTransfer(op, rewriter);
    if (!reduced.has_value()) {
      return mlir::failure();
    }
    mlir::Value new_vec = rewriter.createOrFold<mv::ShapeCastOp>(
        op.getLoc(), reduced->vector_type, op.getVector());
    rewriter.replaceOpWithNewOp<mv::TransferWriteOp>(
        op, new_vec, reduced->view, reduced->indices,
        mlir::AffineMapAttr::get(reduced->permutation_map), reduced->mask,
        reduced->in_bounds);
    return mlir::success();
  }
};

struct DropCreateMaskUnitDims
    : public mlir::OpRewritePattern<mv::CreateMaskOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mv::CreateMaskOp op, mlir::PatternRewriter& rewriter) const override {
    mlir::VectorType vec_type = op.getVectorType();
    if (vec_type.getRank() < 2 || vec_type.isScalable()) {
      return mlir::failure();
    }
    llvm::ArrayRef<int64_t> shape = vec_type.getShape();
    llvm::SmallVector<int64_t> kept = GetNonUnitDims(shape);
    if (static_cast<int64_t>(kept.size()) == vec_type.getRank()) {
      return mlir::failure();
    }

    llvm::SmallVector<bool> is_kept(vec_type.getRank(), false);
    for (int64_t d : kept) {
      is_kept[d] = true;
    }

    mlir::Location loc = op.getLoc();
    mlir::Value zero = nullptr;
    mlir::Value dropped_active = nullptr;
    for (int64_t d = 0, rank = vec_type.getRank(); d < rank; ++d) {
      if (is_kept[d]) {
        continue;
      }
      mlir::Value operand = op.getOperand(d);
      if (std::optional<Interval> range = GetValueRange(operand)) {
        if (range->lower >= 1) {
          continue;
        }
        if (range->upper <= 0) {
          rewriter.replaceOpWithNewOp<ma::ConstantOp>(
              op, vec_type, rewriter.getZeroAttr(vec_type));
          return mlir::success();
        }
      }
      if (zero == nullptr) {
        zero = ma::ConstantIndexOp::create(rewriter, loc, 0);
      }
      mlir::Value gt_zero = ma::CmpIOp::create(
          rewriter, loc, ma::CmpIPredicate::sgt, operand, zero);
      dropped_active = dropped_active != nullptr
                           ? mlir::Value(ma::AndIOp::create(
                                 rewriter, loc, dropped_active, gt_zero))
                           : gt_zero;
    }

    llvm::SmallVector<int64_t> new_shape;
    llvm::SmallVector<mlir::Value> new_operands;
    new_shape.reserve(kept.size());
    new_operands.reserve(kept.size());
    for (int64_t d : kept) {
      new_shape.push_back(shape[d]);
      new_operands.push_back(op.getOperand(d));
    }
    if (dropped_active != nullptr) {
      new_operands[0] = ma::SelectOp::create(rewriter, loc, dropped_active,
                                             new_operands[0], zero);
    }

    auto new_type = mlir::VectorType::get(new_shape, rewriter.getI1Type());
    mlir::Value new_mask =
        mv::CreateMaskOp::create(rewriter, loc, new_type, new_operands);
    rewriter.replaceOpWithNewOp<mv::ShapeCastOp>(op, vec_type, new_mask);
    return mlir::success();
  }
};

struct DropConstantMaskUnitDims
    : public mlir::OpRewritePattern<mv::ConstantMaskOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mv::ConstantMaskOp op, mlir::PatternRewriter& rewriter) const override {
    mlir::VectorType vec_type = op.getVectorType();
    if (vec_type.getRank() < 2 || vec_type.isScalable()) {
      return mlir::failure();
    }
    llvm::ArrayRef<int64_t> shape = vec_type.getShape();
    llvm::SmallVector<int64_t> kept = GetNonUnitDims(shape);
    if (static_cast<int64_t>(kept.size()) == vec_type.getRank()) {
      return mlir::failure();
    }

    llvm::ArrayRef<int64_t> mask_sizes = op.getMaskDimSizes();
    llvm::SmallVector<bool> is_kept(vec_type.getRank(), false);
    for (int64_t d : kept) {
      is_kept[d] = true;
    }
    for (int64_t d = 0, rank = vec_type.getRank(); d < rank; ++d) {
      if (!is_kept[d] && mask_sizes[d] <= 0) {
        rewriter.replaceOpWithNewOp<ma::ConstantOp>(
            op, vec_type, rewriter.getZeroAttr(vec_type));
        return mlir::success();
      }
    }

    llvm::SmallVector<int64_t> new_shape;
    llvm::SmallVector<int64_t> new_mask_sizes;
    new_shape.reserve(kept.size());
    new_mask_sizes.reserve(kept.size());
    for (int64_t d : kept) {
      new_shape.push_back(shape[d]);
      new_mask_sizes.push_back(mask_sizes[d]);
    }
    auto new_type = mlir::VectorType::get(new_shape, rewriter.getI1Type());
    mlir::Value new_mask = mv::ConstantMaskOp::create(rewriter, op.getLoc(),
                                                      new_type, new_mask_sizes);
    rewriter.replaceOpWithNewOp<mv::ShapeCastOp>(op, vec_type, new_mask);
    return mlir::success();
  }
};

struct DropBroadcastUnitDims : public mlir::OpRewritePattern<mv::BroadcastOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mv::BroadcastOp op, mlir::PatternRewriter& rewriter) const override {
    mlir::VectorType dst_type = op.getResultVectorType();
    if (dst_type.getRank() < 2 || dst_type.isScalable()) {
      return mlir::failure();
    }
    llvm::ArrayRef<int64_t> dst_shape = dst_type.getShape();
    llvm::SmallVector<int64_t> kept = GetNonUnitDims(dst_shape);
    if (static_cast<int64_t>(kept.size()) == dst_type.getRank()) {
      return mlir::failure();
    }

    mlir::Location loc = op.getLoc();
    llvm::SmallVector<int64_t> new_dst_shape;
    new_dst_shape.reserve(kept.size());
    for (int64_t d : kept) {
      new_dst_shape.push_back(dst_shape[d]);
    }
    auto new_dst_type =
        mlir::VectorType::get(new_dst_shape, dst_type.getElementType());

    mlir::Value src = op.getSource();
    if (auto src_type = mlir::dyn_cast<mlir::VectorType>(src.getType())) {
      if (src_type.isScalable()) {
        return mlir::failure();
      }
      if (src_type.getRank() > 0) {
        int64_t lead = dst_type.getRank() - src_type.getRank();
        llvm::SmallVector<int64_t> new_src_shape;
        for (int64_t d : kept) {
          if (d >= lead) {
            new_src_shape.push_back(src_type.getDimSize(d - lead));
          }
        }
        if (new_src_shape.empty()) {
          new_src_shape.push_back(1);
        }
        auto new_src_type =
            mlir::VectorType::get(new_src_shape, src_type.getElementType());
        if (new_src_type != src_type) {
          src = rewriter.createOrFold<mv::ShapeCastOp>(loc, new_src_type, src);
        }
      }
    }

    mlir::Value reduced = src.getType() == new_dst_type
                              ? src
                              : mlir::Value(mv::BroadcastOp::create(
                                    rewriter, loc, new_dst_type, src));
    rewriter.replaceOpWithNewOp<mv::ShapeCastOp>(op, dst_type, reduced);
    return mlir::success();
  }
};

struct DropScfIfUnitDims : public mlir::OpRewritePattern<ms::IfOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      ms::IfOp op, mlir::PatternRewriter& rewriter) const override {
    if (op.getNumResults() == 0 || op.elseBlock() == nullptr) {
      return mlir::failure();
    }

    llvm::SmallVector<mlir::Type> new_types;
    new_types.reserve(op.getNumResults());
    bool changed = false;
    for (mlir::Type result_type : op.getResultTypes()) {
      if (auto vec_type = mlir::dyn_cast<mlir::VectorType>(result_type)) {
        if (std::optional<mlir::VectorType> squeezed =
                SqueezeUnitDims(vec_type)) {
          new_types.push_back(*squeezed);
          changed = true;
          continue;
        }
      }
      new_types.push_back(result_type);
    }
    if (!changed) {
      return mlir::failure();
    }

    mlir::Location loc = op.getLoc();
    auto new_if = ms::IfOp::create(rewriter, loc, new_types, op.getCondition(),
                                   /*withElseRegion=*/true);
    rewriter.mergeBlocks(op.thenBlock(), new_if.thenBlock());
    rewriter.mergeBlocks(op.elseBlock(), new_if.elseBlock());

    auto rewrite_yield = [&](mlir::Block* block) {
      auto yield_op = mlir::cast<ms::YieldOp>(block->getTerminator());
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(yield_op);
      llvm::SmallVector<mlir::Value> operands;
      operands.reserve(yield_op.getNumOperands());
      for (auto [operand, target_type] :
           llvm::zip(yield_op.getOperands(), new_types)) {
        if (operand.getType() != target_type) {
          operand = rewriter.createOrFold<mv::ShapeCastOp>(
              yield_op.getLoc(), mlir::cast<mlir::VectorType>(target_type),
              operand);
        }
        operands.push_back(operand);
      }
      rewriter.replaceOpWithNewOp<ms::YieldOp>(yield_op, operands);
    };
    rewrite_yield(new_if.thenBlock());
    rewrite_yield(new_if.elseBlock());

    rewriter.setInsertionPointAfter(new_if);
    llvm::SmallVector<mlir::Value> replacements;
    replacements.reserve(op.getNumResults());
    for (auto [new_res, old_type] :
         llvm::zip(new_if.getResults(), op.getResultTypes())) {
      if (new_res.getType() != old_type) {
        replacements.push_back(mv::ShapeCastOp::create(
            rewriter, loc, mlir::cast<mlir::VectorType>(old_type), new_res));
      } else {
        replacements.push_back(new_res);
      }
    }
    rewriter.replaceOp(op, replacements);
    return mlir::success();
  }
};

struct DropExtractStridedSliceUnitDims
    : public mlir::OpRewritePattern<mv::ExtractStridedSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mv::ExtractStridedSliceOp op,
      mlir::PatternRewriter& rewriter) const override {
    mlir::VectorType src_type = op.getSourceVectorType();
    mlir::VectorType res_type = op.getType();
    if (src_type.getRank() < 2 || src_type.isScalable() ||
        res_type.isScalable()) {
      return mlir::failure();
    }
    llvm::SmallVector<int64_t> kept = GetNonUnitDims(src_type.getShape());
    if (static_cast<int64_t>(kept.size()) == src_type.getRank()) {
      return mlir::failure();
    }

    auto get_i64 = [](mlir::Attribute attr) {
      return mlir::cast<mlir::IntegerAttr>(attr).getInt();
    };
    auto old_offsets = op.getOffsets().getValue();
    auto old_sizes = op.getSizes().getValue();
    auto old_strides = op.getStrides().getValue();
    int64_t slice_rank = old_offsets.size();

    llvm::SmallVector<int64_t> new_src_shape;
    llvm::SmallVector<int64_t> new_offsets;
    llvm::SmallVector<int64_t> new_sizes;
    llvm::SmallVector<int64_t> new_strides;
    for (int64_t d : kept) {
      new_src_shape.push_back(src_type.getDimSize(d));
      if (d < slice_rank) {
        new_offsets.push_back(get_i64(old_offsets[d]));
        new_sizes.push_back(get_i64(old_sizes[d]));
        new_strides.push_back(get_i64(old_strides[d]));
      } else {
        new_offsets.push_back(0);
        new_sizes.push_back(src_type.getDimSize(d));
        new_strides.push_back(1);
      }
    }

    mlir::Location loc = op.getLoc();
    auto new_src_type =
        mlir::VectorType::get(new_src_shape, src_type.getElementType());
    mlir::Value new_src = rewriter.createOrFold<mv::ShapeCastOp>(
        loc, new_src_type, op.getSource());
    mlir::Value sliced = mv::ExtractStridedSliceOp::create(
        rewriter, loc, new_src, new_offsets, new_sizes, new_strides);
    rewriter.replaceOpWithNewOp<mv::ShapeCastOp>(op, res_type, sliced);
    return mlir::success();
  }
};

struct DropInsertStridedSliceUnitDims
    : public mlir::OpRewritePattern<mv::InsertStridedSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mv::InsertStridedSliceOp op,
      mlir::PatternRewriter& rewriter) const override {
    mlir::VectorType src_type = op.getSourceVectorType();
    mlir::VectorType dst_type = op.getDestVectorType();
    if (dst_type.getRank() < 2 || src_type.getRank() != dst_type.getRank() ||
        src_type.isScalable() || dst_type.isScalable()) {
      return mlir::failure();
    }
    llvm::SmallVector<int64_t> kept = GetNonUnitDims(dst_type.getShape());
    if (static_cast<int64_t>(kept.size()) == dst_type.getRank()) {
      return mlir::failure();
    }

    auto get_i64 = [](mlir::Attribute attr) {
      return mlir::cast<mlir::IntegerAttr>(attr).getInt();
    };
    auto old_offsets = op.getOffsets().getValue();
    auto old_strides = op.getStrides().getValue();

    llvm::SmallVector<int64_t> new_src_shape;
    llvm::SmallVector<int64_t> new_dst_shape;
    llvm::SmallVector<int64_t> new_offsets;
    llvm::SmallVector<int64_t> new_strides;
    for (int64_t d : kept) {
      new_src_shape.push_back(src_type.getDimSize(d));
      new_dst_shape.push_back(dst_type.getDimSize(d));
      new_offsets.push_back(get_i64(old_offsets[d]));
      new_strides.push_back(get_i64(old_strides[d]));
    }

    mlir::Location loc = op.getLoc();
    auto new_src_type =
        mlir::VectorType::get(new_src_shape, src_type.getElementType());
    auto new_dst_type =
        mlir::VectorType::get(new_dst_shape, dst_type.getElementType());
    mlir::Value new_src = rewriter.createOrFold<mv::ShapeCastOp>(
        loc, new_src_type, op.getValueToStore());
    mlir::Value new_dst =
        rewriter.createOrFold<mv::ShapeCastOp>(loc, new_dst_type, op.getDest());
    mlir::Value inserted = mv::InsertStridedSliceOp::create(
        rewriter, loc, new_src, new_dst, new_offsets, new_strides);
    rewriter.replaceOpWithNewOp<mv::ShapeCastOp>(op, dst_type, inserted);
    return mlir::success();
  }
};

class DropVectorUnitDimsPass
    : public impl::DropVectorUnitDimsPassBase<DropVectorUnitDimsPass> {
 public:
  using DropVectorUnitDimsPassBase::DropVectorUnitDimsPassBase;

  void runOnOperation() override {
    mlir::MLIRContext* context = &getContext();
    mlir::RewritePatternSet patterns(context);
    mlir::vector::populateCastAwayVectorLeadingOneDimPatterns(patterns);
    mlir::vector::populateDropUnitDimWithShapeCastPatterns(patterns);
    patterns
        .add<DropTransferReadUnitDims, DropTransferWriteUnitDims,
             DropCreateMaskUnitDims, DropConstantMaskUnitDims,
             DropBroadcastUnitDims, DropScfIfUnitDims,
             DropExtractStridedSliceUnitDims, DropInsertStridedSliceUnitDims>(
            context);
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace
}  // namespace xla::cpu
