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
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Interfaces/MaskableOpInterface.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Utils/VectorUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/backends/cpu/codegen/tiled/transforms/lowering_utils.h"
#include "xla/backends/cpu/codegen/tiled/transforms/passes.h"  // IWYU pragma: keep
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/hlo/analysis/interval.h"

namespace xla::cpu {

#define GEN_PASS_DEF_LOWERMULTIDIMVECTORTRANSFERSPASS
#include "xla/backends/cpu/codegen/tiled/transforms/passes.h.inc"

namespace {

namespace ma = ::mlir::arith;
namespace mm = ::mlir::memref;
namespace ms = ::mlir::scf;
namespace mv = ::mlir::vector;

bool IsByteAddressableElementType(mlir::Type elem_type) {
  if (elem_type.isIndex()) {
    return true;
  }
  return elem_type.isIntOrFloat() && elem_type.getIntOrFloatBitWidth() >= 8;
}

std::optional<Interval> GetStaticRange(mlir::Value value) {
  if (std::optional<int64_t> cst = mlir::getConstantIntValue(value)) {
    return Interval{*cst, *cst};
  }
  std::optional<Interval> range = GetRange(value);
  if (range.has_value() && range->IsFeasible()) {
    return range;
  }
  return std::nullopt;
}

bool IsKnownNonNegative(mlir::Value value) {
  std::optional<Interval> range = GetStaticRange(value);
  return range.has_value() && range->lower >= 0;
}

bool IsKnownAtLeast(mlir::OpFoldResult ofr, int64_t bound) {
  if (std::optional<int64_t> cst = mlir::getConstantIntValue(ofr)) {
    return *cst >= bound;
  }
  if (auto val = mlir::dyn_cast<mlir::Value>(ofr)) {
    std::optional<Interval> range = GetStaticRange(val);
    return range.has_value() && range->lower >= bound;
  }
  return false;
}

mlir::Value MaterializeIndex(mlir::OpBuilder& b, mlir::Location loc,
                             mlir::OpFoldResult ofr) {
  if (auto val = mlir::dyn_cast<mlir::Value>(ofr)) {
    return val;
  }
  int64_t cst = mlir::cast<mlir::IntegerAttr>(mlir::cast<mlir::Attribute>(ofr))
                    .getValue()
                    .getSExtValue();
  return ma::ConstantIndexOp::create(b, loc, cst);
}

// Extracts per-dimension mask bounds for separable box masks (`create_mask` and
// `constant_mask`). Returns nullopt for general non-separable mask values.
std::optional<llvm::SmallVector<mlir::OpFoldResult>> ExtractBoxMaskBounds(
    mlir::OpBuilder& b, mlir::Value mask) {
  llvm::SmallVector<mlir::OpFoldResult> bounds;
  if (!mask) {
    return bounds;
  }
  if (auto create_mask = mask.getDefiningOp<mv::CreateMaskOp>()) {
    bounds.reserve(create_mask.getNumOperands());
    for (mlir::Value operand : create_mask.getOperands()) {
      bounds.push_back(operand);
    }
    return bounds;
  }
  if (auto constant_mask = mask.getDefiningOp<mv::ConstantMaskOp>()) {
    llvm::ArrayRef<int64_t> sizes = constant_mask.getMaskDimSizes();
    bounds.reserve(sizes.size());
    for (int64_t size : sizes) {
      bounds.push_back(b.getIndexAttr(size));
    }
    return bounds;
  }
  return std::nullopt;
}

struct TransferPlan {
  mlir::MemRefType memref_type;
  mlir::VectorType vec_type;
  // For each vector dim `v`, the mapped memref dim or -1 if broadcast.
  llvm::SmallVector<int64_t> vec_to_memref_dim;
  // For each vector dim `v`, optional mask bound (null if unmasked/broadcast).
  llvm::SmallVector<mlir::OpFoldResult> vec_mask_bounds;
  int64_t outer_slices = 1;
  int64_t inner_size = 1;
};

template <typename TransferOp>
std::optional<TransferPlan> MatchLargeBoxTransfer(
    TransferOp op, mlir::OpBuilder& b, int64_t max_outer_slices,
    int64_t max_low_rank_outer_slices) {
  if (mlir::cast<mv::MaskableOpInterface>(op.getOperation()).isMasked()) {
    return std::nullopt;
  }
  auto memref_type = mlir::dyn_cast<mlir::MemRefType>(op.getShapedType());
  mlir::VectorType vec_type = op.getVectorType();
  if (!memref_type ||
      !ShouldRollMultiDimTransfer(vec_type, max_outer_slices,
                                  max_low_rank_outer_slices) ||
      memref_type.getElementType() != vec_type.getElementType() ||
      !IsByteAddressableElementType(vec_type.getElementType()) ||
      !op->template getParentWithTrait<
          mlir::OpTrait::AutomaticAllocationScope>()) {
    return std::nullopt;
  }

  mlir::AffineMap perm_map = op.getPermutationMap();
  if (perm_map.getNumSymbols() != 0) {
    return std::nullopt;
  }

  std::optional<llvm::SmallVector<mlir::OpFoldResult>> mask_bounds =
      ExtractBoxMaskBounds(b, op.getMask());
  if (!mask_bounds.has_value()) {
    return std::nullopt;
  }

  TransferPlan plan;
  plan.memref_type = memref_type;
  plan.vec_type = vec_type;
  plan.vec_to_memref_dim.reserve(vec_type.getRank());
  plan.vec_mask_bounds.resize(vec_type.getRank());

  int64_t prev_dim = -1;
  int64_t mask_idx = 0;
  for (int64_t v = 0, rank = vec_type.getRank(); v < rank; ++v) {
    mlir::AffineExpr expr = perm_map.getResult(v);
    if (auto dim_expr = mlir::dyn_cast<mlir::AffineDimExpr>(expr)) {
      int64_t pos = dim_expr.getPosition();
      // Require strictly increasing memref dims so separable mask operands
      // align directly with non-broadcast vector dimensions and no two vector
      // dimensions index the same memref axis.
      if (pos <= prev_dim) {
        return std::nullopt;
      }
      prev_dim = pos;
      plan.vec_to_memref_dim.push_back(pos);
      if (op.getMask()) {
        if (mask_idx >= static_cast<int64_t>(mask_bounds->size())) {
          return std::nullopt;
        }
        plan.vec_mask_bounds[v] = (*mask_bounds)[mask_idx++];
      }
      continue;
    }
    auto cst_expr = mlir::dyn_cast<mlir::AffineConstantExpr>(expr);
    if (!cst_expr || cst_expr.getValue() != 0) {
      return std::nullopt;
    }
    plan.vec_to_memref_dim.push_back(-1);
  }
  if (op.getMask() && mask_idx != static_cast<int64_t>(mask_bounds->size())) {
    return std::nullopt;
  }

  plan.inner_size = vec_type.getDimSize(vec_type.getRank() - 1);
  plan.outer_slices = vec_type.getNumElements() / plan.inner_size;
  return plan;
}

struct DimLoopRange {
  mlir::Value lb;
  mlir::Value ub;
  bool lb_is_zero = true;
  bool ub_is_full = true;
};

// Computes overflow-safe tight bounds `[lb, ub)` subset `[0, dim_size]` of
// valid lane indices along vector dimension `v` (`0 <= base + iv < mem_dim`
// when `!in_bounds`, and `iv < mask_bound` when masked).
template <typename TransferOp>
DimLoopRange ComputeDimLoopRange(mlir::OpBuilder& b, mlir::Location loc,
                                 TransferOp op, const TransferPlan& plan,
                                 int64_t v, mlir::Value zero) {
  int64_t dim_size = plan.vec_type.getDimSize(v);
  mlir::Value size_val = ma::ConstantIndexOp::create(b, loc, dim_size);
  DimLoopRange range{zero, size_val, /*lb_is_zero=*/true, /*ub_is_full=*/true};

  int64_t mem_dim_idx = plan.vec_to_memref_dim[v];
  if (mem_dim_idx < 0) {
    return range;
  }

  if (!op.isDimInBounds(v)) {
    mlir::Value base_idx = op.getIndices()[mem_dim_idx];
    mlir::Value mem_dim =
        mv::createOrFoldDimOp(b, loc, op.getBase(), mem_dim_idx);
    if (IsKnownNonNegative(base_idx)) {
      mlir::Value rem = ma::SubIOp::create(b, loc, mem_dim, base_idx);
      range.ub = ma::MinSIOp::create(b, loc, range.ub, rem);
    } else {
      mlir::Value neg_size = ma::ConstantIndexOp::create(b, loc, -dim_size);
      mlir::Value neg_clamped = ma::MinSIOp::create(
          b, loc, ma::MaxSIOp::create(b, loc, base_idx, neg_size), zero);
      range.lb = ma::SubIOp::create(b, loc, zero, neg_clamped);
      range.lb_is_zero = false;

      mlir::Value min_base = ma::SubIOp::create(b, loc, mem_dim, size_val);
      mlir::Value pos_clamped = ma::MaxSIOp::create(b, loc, base_idx, min_base);
      mlir::Value rem = ma::SubIOp::create(b, loc, mem_dim, pos_clamped);
      range.ub = ma::MinSIOp::create(b, loc, range.ub, rem);
    }
    range.ub_is_full = false;
  }

  mlir::OpFoldResult mask_bound = plan.vec_mask_bounds[v];
  if (mask_bound && !IsKnownAtLeast(mask_bound, dim_size)) {
    mlir::Value mask_val = MaterializeIndex(b, loc, mask_bound);
    range.ub = ma::MinSIOp::create(b, loc, range.ub, mask_val);
    range.ub_is_full = false;
  }

  if (!range.ub_is_full) {
    range.ub = ma::MaxSIOp::create(b, loc, range.lb, range.ub);
  }
  return range;
}

llvm::SmallVector<mlir::Value> BuildOuterUpdatedIndices(
    mlir::OpBuilder& b, mlir::Location loc, mlir::OperandRange base_indices,
    const TransferPlan& plan, mlir::ValueRange ivs) {
  llvm::SmallVector<mlir::Value> indices(base_indices.begin(),
                                         base_indices.end());
  for (int64_t v = 0, e = ivs.size(); v < e; ++v) {
    int64_t mem_dim = plan.vec_to_memref_dim[v];
    if (mem_dim >= 0) {
      indices[mem_dim] = ma::AddIOp::create(b, loc, indices[mem_dim], ivs[v]);
    }
  }
  return indices;
}

struct LowerLargeTransferRead
    : public mlir::OpRewritePattern<mv::TransferReadOp> {
  LowerLargeTransferRead(mlir::MLIRContext* context, int64_t max_outer_slices,
                         int64_t max_low_rank_outer_slices)
      : OpRewritePattern(context),
        max_outer_slices_(max_outer_slices),
        max_low_rank_outer_slices_(max_low_rank_outer_slices) {}

  mlir::LogicalResult matchAndRewrite(
      mv::TransferReadOp op, mlir::PatternRewriter& rewriter) const override {
    std::optional<TransferPlan> plan = MatchLargeBoxTransfer(
        op, rewriter, max_outer_slices_, max_low_rank_outer_slices_);
    if (!plan.has_value()) {
      return mlir::failure();
    }

    mlir::Location loc = op.getLoc();
    int64_t rank = plan->vec_type.getRank();
    mlir::Type elem_type = plan->vec_type.getElementType();
    auto inner_vec_type = mlir::VectorType::get({plan->inner_size}, elem_type);

    mlir::Value zero = ma::ConstantIndexOp::create(rewriter, loc, 0);
    mlir::Value one = ma::ConstantIndexOp::create(rewriter, loc, 1);

    // Allocate a vector scratch buffer (hoisted later by HoistAllocaPass) and
    // fill all rows with `padding` so out-of-bounds lanes hold the pad value.
    auto buf_type = mlir::MemRefType::get({}, plan->vec_type);
    mlir::Value buf = mm::AllocaOp::create(rewriter, loc, buf_type);
    auto rows_type = mlir::MemRefType::get(
        plan->vec_type.getShape().drop_back(), inner_vec_type);
    mlir::Value rows = mv::TypeCastOp::create(rewriter, loc, rows_type, buf);

    mlir::Value pad_row =
        mv::BroadcastOp::create(rewriter, loc, inner_vec_type, op.getPadding());
    mlir::Value flat_rows = rows;
    if (rows_type.getRank() > 1) {
      flat_rows = mm::ReinterpretCastOp::create(
          rewriter, loc, rows, rewriter.getIndexAttr(0),
          llvm::ArrayRef<mlir::OpFoldResult>{
              rewriter.getIndexAttr(plan->outer_slices)},
          llvm::ArrayRef<mlir::OpFoldResult>{rewriter.getIndexAttr(1)});
    }
    mlir::Value num_rows =
        ma::ConstantIndexOp::create(rewriter, loc, plan->outer_slices);
    ms::ForOp::create(rewriter, loc, zero, num_rows, one, mlir::ValueRange{},
                      [&](mlir::OpBuilder& fb, mlir::Location floc,
                          mlir::Value iv, mlir::ValueRange) {
                        mm::StoreOp::create(fb, floc, pad_row, flat_rows,
                                            mlir::ValueRange{iv});
                        ms::YieldOp::create(fb, floc);
                      });

    llvm::SmallVector<mlir::Value> lbs;
    llvm::SmallVector<mlir::Value> ubs;
    llvm::SmallVector<mlir::Value> steps(rank - 1, one);
    lbs.reserve(rank - 1);
    ubs.reserve(rank - 1);
    for (int64_t v = 0; v < rank - 1; ++v) {
      DimLoopRange dim_range =
          ComputeDimLoopRange(rewriter, loc, op, *plan, v, zero);
      lbs.push_back(dim_range.lb);
      ubs.push_back(dim_range.ub);
    }

    int64_t inner_mem_dim = plan->vec_to_memref_dim[rank - 1];
    DimLoopRange inner_range =
        ComputeDimLoopRange(rewriter, loc, op, *plan, rank - 1, zero);
    bool use_1d_simd = inner_mem_dim == plan->memref_type.getRank() - 1 &&
                       plan->memref_type.isLastDimUnitStride() &&
                       inner_range.lb_is_zero;

    mlir::Value inner_mask = nullptr;
    mlir::AffineMapAttr inner_map_attr;
    mlir::ArrayAttr inner_in_bounds_attr;
    if (use_1d_simd) {
      inner_map_attr = mlir::AffineMapAttr::get(mlir::AffineMap::get(
          plan->memref_type.getRank(), 0,
          rewriter.getAffineDimExpr(inner_mem_dim), rewriter.getContext()));
      inner_in_bounds_attr = rewriter.getBoolArrayAttr({true});
      if (!inner_range.ub_is_full) {
        auto mask_type =
            mlir::VectorType::get({plan->inner_size}, rewriter.getI1Type());
        inner_mask =
            mv::CreateMaskOp::create(rewriter, loc, mask_type, inner_range.ub);
      }
    }

    ms::buildLoopNest(
        rewriter, loc, lbs, ubs, steps,
        [&](mlir::OpBuilder& b, mlir::Location lloc, mlir::ValueRange ivs) {
          llvm::SmallVector<mlir::Value> indices =
              BuildOuterUpdatedIndices(b, lloc, op.getIndices(), *plan, ivs);
          mlir::Value row;
          if (inner_mem_dim < 0) {
            mlir::Value scalar =
                mm::LoadOp::create(b, lloc, op.getBase(), indices);
            row = mv::BroadcastOp::create(b, lloc, inner_vec_type, scalar);
          } else if (use_1d_simd) {
            row = mv::TransferReadOp::create(
                b, lloc, inner_vec_type, op.getBase(), indices, inner_map_attr,
                op.getPadding(), inner_mask, inner_in_bounds_attr);
          } else {
            mlir::Value base_inner = indices[inner_mem_dim];
            row = ms::ForOp::create(
                      b, lloc, inner_range.lb, inner_range.ub, one,
                      mlir::ValueRange{pad_row},
                      [&](mlir::OpBuilder& ib, mlir::Location iloc,
                          mlir::Value inner_iv, mlir::ValueRange iter_args) {
                        llvm::SmallVector<mlir::Value> elem_indices = indices;
                        elem_indices[inner_mem_dim] =
                            ma::AddIOp::create(ib, iloc, base_inner, inner_iv);
                        mlir::Value elem = mm::LoadOp::create(
                            ib, iloc, op.getBase(), elem_indices);
                        mlir::Value updated =
                            mv::InsertOp::create(ib, iloc, elem, iter_args[0],
                                                 mlir::OpFoldResult(inner_iv));
                        ms::YieldOp::create(ib, iloc, updated);
                      })
                      .getResult(0);
          }
          mm::StoreOp::create(b, lloc, row, rows, ivs);
        });

    rewriter.replaceOpWithNewOp<mm::LoadOp>(op, buf, mlir::ValueRange{});
    return mlir::success();
  }

 private:
  int64_t max_outer_slices_;
  int64_t max_low_rank_outer_slices_;
};

struct LowerLargeTransferWrite
    : public mlir::OpRewritePattern<mv::TransferWriteOp> {
  LowerLargeTransferWrite(mlir::MLIRContext* context, int64_t max_outer_slices,
                          int64_t max_low_rank_outer_slices)
      : OpRewritePattern(context),
        max_outer_slices_(max_outer_slices),
        max_low_rank_outer_slices_(max_low_rank_outer_slices) {}

  mlir::LogicalResult matchAndRewrite(
      mv::TransferWriteOp op, mlir::PatternRewriter& rewriter) const override {
    std::optional<TransferPlan> plan = MatchLargeBoxTransfer(
        op, rewriter, max_outer_slices_, max_low_rank_outer_slices_);
    if (!plan.has_value()) {
      return mlir::failure();
    }

    mlir::Location loc = op.getLoc();
    int64_t rank = plan->vec_type.getRank();
    int64_t inner_mem_dim = plan->vec_to_memref_dim[rank - 1];
    if (inner_mem_dim < 0) {
      return mlir::failure();
    }
    mlir::Type elem_type = plan->vec_type.getElementType();
    auto inner_vec_type = mlir::VectorType::get({plan->inner_size}, elem_type);

    mlir::Value zero = ma::ConstantIndexOp::create(rewriter, loc, 0);
    mlir::Value one = ma::ConstantIndexOp::create(rewriter, loc, 1);

    auto buf_type = mlir::MemRefType::get({}, plan->vec_type);
    mlir::Value buf = mm::AllocaOp::create(rewriter, loc, buf_type);
    mm::StoreOp::create(rewriter, loc, op.getVector(), buf, mlir::ValueRange{});
    auto rows_type = mlir::MemRefType::get(
        plan->vec_type.getShape().drop_back(), inner_vec_type);
    mlir::Value rows = mv::TypeCastOp::create(rewriter, loc, rows_type, buf);

    llvm::SmallVector<mlir::Value> lbs;
    llvm::SmallVector<mlir::Value> ubs;
    llvm::SmallVector<mlir::Value> steps(rank - 1, one);
    lbs.reserve(rank - 1);
    ubs.reserve(rank - 1);
    for (int64_t v = 0; v < rank - 1; ++v) {
      DimLoopRange dim_range =
          ComputeDimLoopRange(rewriter, loc, op, *plan, v, zero);
      lbs.push_back(dim_range.lb);
      ubs.push_back(dim_range.ub);
    }

    DimLoopRange inner_range =
        ComputeDimLoopRange(rewriter, loc, op, *plan, rank - 1, zero);
    bool use_1d_simd = inner_mem_dim == plan->memref_type.getRank() - 1 &&
                       plan->memref_type.isLastDimUnitStride() &&
                       inner_range.lb_is_zero;

    mlir::Value inner_mask = nullptr;
    mlir::AffineMapAttr inner_map_attr;
    mlir::ArrayAttr inner_in_bounds_attr;
    if (use_1d_simd) {
      inner_map_attr = mlir::AffineMapAttr::get(mlir::AffineMap::get(
          plan->memref_type.getRank(), 0,
          rewriter.getAffineDimExpr(inner_mem_dim), rewriter.getContext()));
      inner_in_bounds_attr = rewriter.getBoolArrayAttr({true});
      if (!inner_range.ub_is_full) {
        auto mask_type =
            mlir::VectorType::get({plan->inner_size}, rewriter.getI1Type());
        inner_mask =
            mv::CreateMaskOp::create(rewriter, loc, mask_type, inner_range.ub);
      }
    }

    ms::buildLoopNest(
        rewriter, loc, lbs, ubs, steps,
        [&](mlir::OpBuilder& b, mlir::Location lloc, mlir::ValueRange ivs) {
          llvm::SmallVector<mlir::Value> indices =
              BuildOuterUpdatedIndices(b, lloc, op.getIndices(), *plan, ivs);
          mlir::Value row = mm::LoadOp::create(b, lloc, rows, ivs);
          if (use_1d_simd) {
            mv::TransferWriteOp::create(b, lloc, row, op.getBase(), indices,
                                        inner_map_attr, inner_mask,
                                        inner_in_bounds_attr);
          } else {
            mlir::Value base_inner = indices[inner_mem_dim];
            ms::ForOp::create(
                b, lloc, inner_range.lb, inner_range.ub, one,
                mlir::ValueRange{},
                [&](mlir::OpBuilder& ib, mlir::Location iloc,
                    mlir::Value inner_iv, mlir::ValueRange) {
                  mlir::Value elem = mv::ExtractOp::create(
                      ib, iloc, row, mlir::OpFoldResult(inner_iv));
                  llvm::SmallVector<mlir::Value> elem_indices = indices;
                  elem_indices[inner_mem_dim] =
                      ma::AddIOp::create(ib, iloc, base_inner, inner_iv);
                  mm::StoreOp::create(ib, iloc, elem, op.getBase(),
                                      elem_indices);
                  ms::YieldOp::create(ib, iloc);
                });
          }
        });

    rewriter.eraseOp(op);
    return mlir::success();
  }

 private:
  int64_t max_outer_slices_;
  int64_t max_low_rank_outer_slices_;
};

bool HasRemainingLargeTransfer(mlir::Operation* root, int64_t max_outer_slices,
                               int64_t max_low_rank_outer_slices) {
  mlir::WalkResult result = root->walk([&](mlir::Operation* op) {
    if (auto read_op = mlir::dyn_cast<mv::TransferReadOp>(op)) {
      if (mlir::isa<mlir::MemRefType>(read_op.getShapedType()) &&
          ShouldRollMultiDimTransfer(read_op.getVectorType(), max_outer_slices,
                                     max_low_rank_outer_slices)) {
        return mlir::WalkResult::interrupt();
      }
    } else if (auto write_op = mlir::dyn_cast<mv::TransferWriteOp>(op)) {
      if (mlir::isa<mlir::MemRefType>(write_op.getShapedType()) &&
          ShouldRollMultiDimTransfer(write_op.getVectorType(), max_outer_slices,
                                     max_low_rank_outer_slices)) {
        return mlir::WalkResult::interrupt();
      }
    }
    return mlir::WalkResult::advance();
  });
  return result.wasInterrupted();
}

class LowerMultiDimVectorTransfersPass
    : public impl::LowerMultiDimVectorTransfersPassBase<
          LowerMultiDimVectorTransfersPass> {
 public:
  using LowerMultiDimVectorTransfersPassBase::
      LowerMultiDimVectorTransfersPassBase;

  void runOnOperation() override {
    mlir::MLIRContext* context = &getContext();
    mlir::Operation* root = getOperation();

    mlir::RewritePatternSet patterns(context);
    patterns.add<LowerLargeTransferRead, LowerLargeTransferWrite>(
        context, max_unrolled_outer_slices_,
        max_low_rank_unrolled_outer_slices_);
    if (mlir::failed(mlir::applyPatternsGreedily(root, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // Fall back to rolled VectorToSCF lowering if any large transfer remains
    // (for example, with a non-separable mask or permuted map) so downstream
    // unrolled VectorToSCF never expands it into O(num_elements) branches.
    if (HasRemainingLargeTransfer(root, max_unrolled_outer_slices_,
                                  max_low_rank_unrolled_outer_slices_)) {
      mlir::RewritePatternSet perm_patterns(context);
      mv::populateVectorTransferPermutationMapLoweringPatterns(perm_patterns);
      if (mlir::failed(
              mlir::applyPatternsGreedily(root, std::move(perm_patterns)))) {
        signalPassFailure();
        return;
      }
      mlir::RewritePatternSet scf_patterns(context);
      mlir::populateVectorToSCFConversionPatterns(
          scf_patterns,
          mlir::VectorTransferToSCFOptions().enableFullUnroll(false));
      if (mlir::failed(
              mlir::applyPatternsGreedily(root, std::move(scf_patterns)))) {
        signalPassFailure();
        return;
      }
    }
  }
};

}  // namespace
}  // namespace xla::cpu
