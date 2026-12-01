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

#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/backends/cpu/codegen/tiled/transforms/lowering_utils.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/xtile/ir/transforms/passes.h"
#include "xla/codegen/xtile/ir/xtile_dialect.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/util.h"

namespace xla::cpu {

#define GEN_PASS_DEF_VECTORIZEXTILEPASS
#include "xla/backends/cpu/codegen/tiled/transforms/passes.h.inc"

namespace {

namespace ma = ::mlir::arith;
namespace mm = ::mlir::math;
namespace ms = ::mlir::scf;
namespace mv = ::mlir::vector;
namespace shlo = ::mlir::stablehlo;

using ::mlir::Value;
using ::mlir::ValueRange;

std::vector<xla::IndexingMap::Variable> GetVars(ValueRange values) {
  std::vector<xla::IndexingMap::Variable> vars;
  vars.reserve(values.size());
  for (Value offset : values) {
    vars.push_back(xla::IndexingMap::Variable{GetRange(offset).value_or(
        Interval{std::numeric_limits<int64_t>::min(),
                 std::numeric_limits<int64_t>::max()})});
  }
  return vars;
}

struct DimBounds {
  // True if all tile accesses along this dimension are statically in bounds.
  bool in_bounds = false;
  // True if the starting offset along this dimension is statically >= 0.
  bool non_negative = false;
  // True if a full unmasked tile along this dimension is statically possible.
  bool can_be_full_tile = true;
};

llvm::SmallVector<DimBounds> AnalyzeTileBounds(
    ValueRange offsets, llvm::ArrayRef<int64_t> memref_shape,
    llvm::ArrayRef<int64_t> full_tile_shape, llvm::ArrayRef<int64_t> strides) {
  int64_t rank = full_tile_shape.size();
  llvm::SmallVector<DimBounds> bounds(rank);
  for (int64_t d = 0; d < rank; ++d) {
    std::optional<Interval> range = GetRange(offsets[d]);
    bool has_range = range.has_value() && range->IsFeasible();
    bounds[d].non_negative = has_range && range->lower >= 0;
    if (d >= memref_shape.size() ||
        mlir::ShapedType::isDynamic(memref_shape[d])) {
      continue;
    }
    int64_t mem_dim = memref_shape[d];
    int64_t steps = full_tile_shape[d] - 1;
    if (mem_dim <= 0 ||
        (steps > 0 && strides[d] > 0 && steps > (mem_dim - 1) / strides[d])) {
      bounds[d].can_be_full_tile = false;
      continue;
    }
    if (has_range) {
      int64_t max_full_offset = mem_dim - 1 - steps * strides[d];
      bounds[d].in_bounds =
          range->lower >= 0 && range->upper <= max_full_offset;
      bounds[d].can_be_full_tile =
          range->upper >= 0 && range->lower <= max_full_offset;
    }
  }
  return bounds;
}

bool HasNonUnitActiveStride(llvm::ArrayRef<int64_t> full_tile_shape,
                            llvm::ArrayRef<int64_t> strides) {
  for (auto [tile_dim, stride] : llvm::zip(full_tile_shape, strides)) {
    if (tile_dim > 1 && stride != 1) {
      return true;
    }
  }
  return false;
}

bool HasStaticallyOutOfBoundsUnitDim(llvm::ArrayRef<int64_t> full_tile_shape,
                                     llvm::ArrayRef<DimBounds> bounds) {
  for (auto [tile_dim, dim_bounds] : llvm::zip(full_tile_shape, bounds)) {
    if (tile_dim == 1 && !dim_bounds.can_be_full_tile) {
      return true;
    }
  }
  return false;
}

Value AndCond(mlir::OpBuilder& builder, mlir::Location loc, Value lhs,
              Value rhs) {
  return lhs != nullptr ? Value(ma::AndIOp::create(builder, loc, lhs, rhs))
                        : rhs;
}

Value GetDimSizeValue(mlir::OpBuilder& builder, mlir::Location loc,
                      Value memref, llvm::ArrayRef<int64_t> memref_shape,
                      int64_t dim) {
  if (!mlir::ShapedType::isDynamic(memref_shape[dim])) {
    return ma::ConstantIndexOp::create(builder, loc, memref_shape[dim]);
  }
  return mlir::memref::DimOp::create(builder, loc, memref, dim);
}

// Emits a conjunction checking `0 <= offsets[d] < memref_shape[d]` for every
// unit-tile dimension not already proven in bounds. Returns nullptr when all
// unit-tile dimensions are statically in bounds.
Value GetUnitDimsInBoundsCondition(mlir::OpBuilder& builder, mlir::Location loc,
                                   ValueRange offsets, Value memref,
                                   llvm::ArrayRef<int64_t> full_tile_shape,
                                   llvm::ArrayRef<DimBounds> bounds) {
  auto memref_shape = mlir::cast<mlir::MemRefType>(memref.getType()).getShape();
  Value cond = nullptr;
  Value zero = nullptr;
  auto get_zero = [&]() {
    if (zero == nullptr) {
      zero = ma::ConstantIndexOp::create(builder, loc, 0);
    }
    return zero;
  };
  for (int64_t d = 0, rank = full_tile_shape.size(); d < rank; ++d) {
    if (full_tile_shape[d] != 1 || bounds[d].in_bounds) {
      continue;
    }
    if (!bounds[d].non_negative) {
      Value ge_zero = ma::CmpIOp::create(builder, loc, ma::CmpIPredicate::sge,
                                         offsets[d], get_zero());
      cond = AndCond(builder, loc, cond, ge_zero);
    }
    Value dim_size = GetDimSizeValue(builder, loc, memref, memref_shape, d);
    Value lt_dim = ma::CmpIOp::create(builder, loc, ma::CmpIPredicate::slt,
                                      offsets[d], dim_size);
    cond = AndCond(builder, loc, cond, lt_dim);
  }
  return cond;
}

// Emits a conjunction checking that a full unmasked tile fits in `memref`,
// skipping dimensions already proven statically in bounds.
Value GetIsInBoundsCondition(mlir::OpBuilder& builder, mlir::Location loc,
                             ValueRange offsets, Value memref,
                             llvm::ArrayRef<int64_t> full_tile_shape,
                             llvm::ArrayRef<DimBounds> bounds) {
  auto memref_shape = mlir::cast<mlir::MemRefType>(memref.getType()).getShape();
  mlir::MLIRContext* ctx = builder.getContext();

  llvm::SmallVector<Value> checked_offsets;
  llvm::SmallVector<SymbolicExpr> results;
  for (int64_t d = 0, rank = full_tile_shape.size(); d < rank; ++d) {
    if (bounds[d].in_bounds || mlir::ShapedType::isDynamic(memref_shape[d])) {
      continue;
    }
    int64_t input_idx = checked_offsets.size();
    checked_offsets.push_back(offsets[d]);
    results.push_back(-xla::CreateDimExpr(input_idx, ctx) +
                      (memref_shape[d] - full_tile_shape[d]));
  }

  Value is_in_bounds = nullptr;
  Value zero = ma::ConstantIndexOp::create(builder, loc, 0);
  if (!checked_offsets.empty()) {
    xla::SymbolicMap symbolic_map =
        xla::SymbolicMap::Get(ctx, checked_offsets.size(), 0, results);
    xla::IndexingMap indexing_map(symbolic_map,
                                  /*dimensions=*/GetVars(checked_offsets),
                                  /*range_vars=*/{}, /*rt_vars=*/{});
    auto apply_indexing = xla::ApplyIndexingOp::create(
        builder, loc, checked_offsets, indexing_map);
    for (Value val : apply_indexing.getResults()) {
      Value cmp =
          ma::CmpIOp::create(builder, loc, ma::CmpIPredicate::sge, val, zero);
      is_in_bounds = AndCond(builder, loc, is_in_bounds, cmp);
    }
  }

  for (int64_t d = 0, rank = full_tile_shape.size(); d < rank; ++d) {
    if (bounds[d].in_bounds) {
      continue;
    }
    if (!bounds[d].non_negative) {
      Value ge_zero = ma::CmpIOp::create(builder, loc, ma::CmpIPredicate::sge,
                                         offsets[d], zero);
      is_in_bounds = AndCond(builder, loc, is_in_bounds, ge_zero);
    }
    if (mlir::ShapedType::isDynamic(memref_shape[d])) {
      Value dim_size = mlir::memref::DimOp::create(builder, loc, memref, d);
      Value tile_size =
          ma::ConstantIndexOp::create(builder, loc, full_tile_shape[d]);
      Value rem = ma::SubIOp::create(builder, loc, dim_size, tile_size);
      Value fits = ma::CmpIOp::create(builder, loc, ma::CmpIPredicate::sle,
                                      offsets[d], rem);
      is_in_bounds = AndCond(builder, loc, is_in_bounds, fits);
    }
  }
  return is_in_bounds;
}

// Emits a mask for a partial tile whose unchecked unit dimensions have already
// been guarded by `GetUnitDimsInBoundsCondition`.
Value GetMask(mlir::OpBuilder& builder, mlir::Location loc, ValueRange offsets,
              Value memref, llvm::ArrayRef<int64_t> full_tile_shape,
              llvm::ArrayRef<DimBounds> bounds) {
  auto memref_shape = mlir::cast<mlir::MemRefType>(memref.getType()).getShape();
  int64_t rank = full_tile_shape.size();

  llvm::SmallVector<Value> mask_dims;
  mask_dims.reserve(rank);
  Value zero = nullptr;
  for (int64_t d = 0; d < rank; ++d) {
    int64_t tile_dim = full_tile_shape[d];
    Value tile_size = ma::ConstantIndexOp::create(builder, loc, tile_dim);
    if (bounds[d].in_bounds || tile_dim == 1) {
      mask_dims.push_back(tile_size);
      continue;
    }
    if (zero == nullptr) {
      zero = ma::ConstantIndexOp::create(builder, loc, 0);
    }
    Value dim_size = GetDimSizeValue(builder, loc, memref, memref_shape, d);
    Value effective_offset = offsets[d];
    if (!bounds[d].non_negative) {
      // Clamp negative offsets so `dim_size - effective_offset` cannot overflow
      // while preserving upper-bound masking (negative lanes are rejected by
      // `in_bounds = false`).
      Value min_offset = ma::SubIOp::create(builder, loc, dim_size, tile_size);
      effective_offset =
          ma::MaxSIOp::create(builder, loc, effective_offset, min_offset);
    }
    Value rem = ma::SubIOp::create(builder, loc, dim_size, effective_offset);
    Value min_val = ma::MinSIOp::create(builder, loc, tile_size, rem);
    Value max_val = ma::MaxSIOp::create(builder, loc, zero, min_val);
    mask_dims.push_back(max_val);
  }
  auto mask_type = mlir::VectorType::get(full_tile_shape, builder.getI1Type());
  return mv::CreateMaskOp::create(builder, loc, mask_type, mask_dims);
}

mlir::ArrayAttr GetInBoundsAttr(mlir::OpBuilder& builder, int64_t rank,
                                bool in_bounds) {
  return builder.getBoolArrayAttr(llvm::SmallVector<bool>(rank, in_bounds));
}

mlir::ArrayAttr GetPartialInBoundsAttr(mlir::OpBuilder& builder,
                                       llvm::ArrayRef<int64_t> full_tile_shape,
                                       llvm::ArrayRef<DimBounds> bounds) {
  llvm::SmallVector<bool> flags;
  flags.reserve(full_tile_shape.size());
  for (auto [tile_dim, dim_bounds] : llvm::zip(full_tile_shape, bounds)) {
    flags.push_back(dim_bounds.in_bounds || tile_dim == 1);
  }
  return builder.getBoolArrayAttr(flags);
}

Value ShapeCastIfNeeded(mlir::OpBuilder& builder, mlir::Location loc,
                        Value vector, mlir::VectorType target_type) {
  if (vector.getType() == target_type) {
    return vector;
  }
  return mv::ShapeCastOp::create(builder, loc, target_type, vector);
}

struct EmitElementsResult {
  ms::LoopNest loop_nest;
  llvm::SmallVector<Value> ubs;
};

// Emits a tight loop nest over non-unit dimensions (`active_dims`), leaving
// unit-tile dimensions fixed at their base `offsets` (assumed already checked).
template <typename BodyFn>
EmitElementsResult EmitElements(mlir::OpBuilder& builder, mlir::Location loc,
                                llvm::ArrayRef<int64_t> active_dims,
                                llvm::ArrayRef<int64_t> full_tile_shape,
                                ValueRange offsets,
                                llvm::ArrayRef<int64_t> strides,
                                llvm::ArrayRef<int64_t> memref_shape,
                                ValueRange iter_args, BodyFn&& body_fn) {
  int64_t active_rank = active_dims.size();
  mlir::MLIRContext* ctx = builder.getContext();

  llvm::SmallVector<Value> active_offsets;
  active_offsets.reserve(active_rank);
  for (int64_t d : active_dims) {
    active_offsets.push_back(offsets[d]);
  }

  // Compute lbs and ubs via apply_indexing over active dimensions only.
  // lb_j = max(0, ceil_div(-offset_d, stride_d))
  // ub_j = min(shape_d, max(0, ceil_div(memref_shape_d - offset_d, stride_d)))
  llvm::SmallVector<SymbolicExpr> bound_exprs;
  bound_exprs.reserve(2 * active_rank);
  for (auto [j, d] : llvm::enumerate(active_dims)) {
    SymbolicExpr offset_expr = xla::CreateDimExpr(j, ctx);
    SymbolicExpr lb = (-offset_expr).ceilDiv(strides[d]).max(0);
    SymbolicExpr ub = xla::CreateSymbolicConstant(full_tile_shape[d], ctx);
    if (d < memref_shape.size() &&
        !mlir::ShapedType::isDynamic(memref_shape[d])) {
      SymbolicExpr rem = -offset_expr + memref_shape[d];
      ub = rem.ceilDiv(strides[d]).max(0).min(full_tile_shape[d]);
    }
    bound_exprs.push_back(lb);
    bound_exprs.push_back(ub);
  }

  xla::SymbolicMap bounds_map =
      xla::SymbolicMap::Get(ctx, active_rank, 0, bound_exprs);
  xla::IndexingMap bounds_indexing_map(bounds_map,
                                       /*dimensions=*/GetVars(active_offsets),
                                       /*range_vars=*/{}, /*rt_vars=*/{});
  auto bounds_indexing_op = xla::ApplyIndexingOp::create(
      builder, loc, active_offsets, bounds_indexing_map);

  llvm::SmallVector<Value> lbs;
  llvm::SmallVector<Value> ubs;
  llvm::SmallVector<Value> steps;
  lbs.reserve(active_rank);
  ubs.reserve(active_rank);
  steps.reserve(active_rank);

  Value one = ma::ConstantIndexOp::create(builder, loc, 1);
  for (int64_t j = 0; j < active_rank; ++j) {
    lbs.push_back(bounds_indexing_op.getResult(2 * j));
    ubs.push_back(bounds_indexing_op.getResult(2 * j + 1));
    steps.push_back(one);
  }

  // Active memref coordinates: (active_offsets, ivs) -> offset + iv * stride.
  llvm::SmallVector<SymbolicExpr> coord_exprs;
  coord_exprs.reserve(active_rank);
  for (auto [j, d] : llvm::enumerate(active_dims)) {
    SymbolicExpr offset_expr = xla::CreateDimExpr(j, ctx);
    SymbolicExpr iv_expr = xla::CreateDimExpr(active_rank + j, ctx);
    coord_exprs.push_back(offset_expr + iv_expr * strides[d]);
  }
  xla::SymbolicMap coords_map =
      xla::SymbolicMap::Get(ctx, 2 * active_rank, 0, coord_exprs);

  ms::LoopNest loop_nest = ms::buildLoopNest(
      builder, loc, lbs, ubs, steps, iter_args,
      [&](mlir::OpBuilder& b, mlir::Location loc, ValueRange ivs,
          ValueRange loop_iter_args) -> ms::ValueVector {
        llvm::SmallVector<Value> all_operands;
        all_operands.reserve(2 * active_rank);
        all_operands.append(active_offsets.begin(), active_offsets.end());
        all_operands.append(ivs.begin(), ivs.end());
        xla::IndexingMap coords_indexing_map(
            coords_map,
            /*dimensions=*/GetVars(all_operands),
            /*range_vars=*/{}, /*rt_vars=*/{});
        auto coords_op = xla::ApplyIndexingOp::create(b, loc, all_operands,
                                                      coords_indexing_map);
        llvm::SmallVector<Value> memref_coords(offsets.begin(), offsets.end());
        for (auto [j, d] : llvm::enumerate(active_dims)) {
          memref_coords[d] = coords_op.getResult(j);
        }
        return body_fn(b, loc, ivs, memref_coords, loop_iter_args);
      });
  return {loop_nest, ubs};
}

struct ConvertExtractTile
    : public mlir::OpConversionPattern<xtile::ExtractTileOp> {
  using mlir::OpConversionPattern<xtile::ExtractTileOp>::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::ExtractTileOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Location loc = op.getLoc();
    mlir::VectorType result_vector_type = mlir::cast<mlir::VectorType>(
        this->getTypeConverter()->convertType(op.getType()));
    mlir::Type element_type = result_vector_type.getElementType();

    ValueRange offsets = adaptor.getOffsets();
    Value source_memref = adaptor.getSource();
    auto source_memref_type =
        mlir::cast<mlir::MemRefType>(source_memref.getType());
    llvm::ArrayRef<int64_t> full_tile_shape = op.getFullTileShape();
    llvm::ArrayRef<int64_t> strides = op.getStrides();
    llvm::SmallVector<DimBounds> bounds = AnalyzeTileBounds(
        offsets, source_memref_type.getShape(), full_tile_shape, strides);

    if (HasStaticallyOutOfBoundsUnitDim(full_tile_shape, bounds)) {
      rewriter.replaceOpWithNewOp<ma::ConstantOp>(
          op, result_vector_type, rewriter.getZeroAttr(result_vector_type));
      return mlir::success();
    }

    Value pad = ma::ConstantOp::create(rewriter, loc, element_type,
                                       rewriter.getZeroAttr(element_type));

    if (HasNonUnitActiveStride(full_tile_shape, strides)) {
      llvm::SmallVector<int64_t> active_dims;
      llvm::SmallVector<int64_t> active_shape;
      bool all_active_non_negative = true;
      for (int64_t d = 0, rank = full_tile_shape.size(); d < rank; ++d) {
        if (full_tile_shape[d] > 1) {
          active_dims.push_back(d);
          active_shape.push_back(full_tile_shape[d]);
          all_active_non_negative &= bounds[d].non_negative;
        }
      }
      auto active_vector_type =
          mlir::VectorType::get(active_shape, element_type);

      auto emit_strided_read = [&](mlir::OpBuilder& b,
                                   mlir::Location loc) -> Value {
        auto buffer_type = mlir::MemRefType::get(active_shape, element_type);
        Value buffer = mlir::memref::AllocaOp::create(b, loc, buffer_type);
        Value zero = ma::ConstantIndexOp::create(b, loc, 0);
        if (!all_active_non_negative) {
          int64_t num_elements = active_vector_type.getNumElements();
          Value flat_buffer = buffer;
          if (active_shape.size() > 1) {
            flat_buffer = mlir::memref::ReinterpretCastOp::create(
                b, loc, buffer, b.getIndexAttr(0),
                llvm::ArrayRef<mlir::OpFoldResult>{
                    b.getIndexAttr(num_elements)},
                llvm::ArrayRef<mlir::OpFoldResult>{b.getIndexAttr(1)});
          }
          Value one = ma::ConstantIndexOp::create(b, loc, 1);
          Value total = ma::ConstantIndexOp::create(b, loc, num_elements);
          ms::ForOp::create(b, loc, zero, total, one, ValueRange{},
                            [&](mlir::OpBuilder& fb, mlir::Location floc,
                                Value iv, ValueRange) {
                              mlir::memref::StoreOp::create(
                                  fb, floc, pad, flat_buffer, ValueRange{iv});
                              ms::YieldOp::create(fb, floc);
                            });
        }

        EmitElementsResult emit_result = EmitElements(
            b, loc, active_dims, full_tile_shape, offsets, strides,
            source_memref_type.getShape(), ValueRange{},
            [&](mlir::OpBuilder& lb, mlir::Location lloc, ValueRange ivs,
                ValueRange memref_coords, ValueRange) -> ms::ValueVector {
              Value elem = mlir::memref::LoadOp::create(lb, lloc, source_memref,
                                                        memref_coords);
              mlir::memref::StoreOp::create(lb, lloc, elem, buffer, ivs);
              return {};
            });

        llvm::SmallVector<Value> zero_indices(active_vector_type.getRank(),
                                              zero);
        auto permutation_map_attr = mlir::AffineMapAttr::get(
            mv::getTransferMinorIdentityMap(buffer_type, active_vector_type));
        mlir::ArrayAttr in_bounds_attr =
            GetInBoundsAttr(b, active_vector_type.getRank(), true);
        Value mask = nullptr;
        if (all_active_non_negative) {
          auto mask_type = mlir::VectorType::get(active_shape, b.getI1Type());
          mask = mv::CreateMaskOp::create(b, loc, mask_type, emit_result.ubs);
        }
        return mv::TransferReadOp::create(b, loc, active_vector_type, buffer,
                                          zero_indices, permutation_map_attr,
                                          pad, mask, in_bounds_attr);
      };

      Value unit_cond = GetUnitDimsInBoundsCondition(
          rewriter, loc, offsets, source_memref, full_tile_shape, bounds);
      Value active_vec;
      if (unit_cond == nullptr) {
        active_vec = emit_strided_read(rewriter, loc);
      } else {
        active_vec =
            ms::IfOp::create(
                rewriter, loc, unit_cond,
                [&](mlir::OpBuilder& b, mlir::Location loc) {
                  ms::YieldOp::create(b, loc, emit_strided_read(b, loc));
                },
                [&](mlir::OpBuilder& b, mlir::Location loc) {
                  Value zero_vec =
                      ma::ConstantOp::create(b, loc, active_vector_type,
                                             b.getZeroAttr(active_vector_type));
                  ms::YieldOp::create(b, loc, zero_vec);
                })
                .getResult(0);
      }
      rewriter.replaceOp(
          op, ShapeCastIfNeeded(rewriter, loc, active_vec, result_vector_type));
      return mlir::success();
    }

    bool all_unit_dims =
        llvm::all_of(full_tile_shape, [](int64_t dim) { return dim == 1; });
    if (result_vector_type.getRank() == 0 || all_unit_dims) {
      mlir::VectorType read_type =
          result_vector_type.getRank() == 0
              ? result_vector_type
              : mlir::VectorType::get(full_tile_shape, element_type);
      auto permutation_map_attr = mlir::AffineMapAttr::get(
          mv::getTransferMinorIdentityMap(source_memref_type, read_type));
      auto emit_unit_read = [&](mlir::OpBuilder& b,
                                mlir::Location loc) -> Value {
        mlir::ArrayAttr in_bounds_attr =
            GetInBoundsAttr(b, read_type.getRank(), true);
        return mv::TransferReadOp::create(b, loc, read_type, source_memref,
                                          offsets, permutation_map_attr, pad,
                                          /*mask=*/Value(), in_bounds_attr);
      };
      Value unit_cond = GetUnitDimsInBoundsCondition(
          rewriter, loc, offsets, source_memref, full_tile_shape, bounds);
      Value read_vec;
      if (unit_cond == nullptr) {
        read_vec = emit_unit_read(rewriter, loc);
      } else {
        read_vec = ms::IfOp::create(
                       rewriter, loc, unit_cond,
                       [&](mlir::OpBuilder& b, mlir::Location loc) {
                         ms::YieldOp::create(b, loc, emit_unit_read(b, loc));
                       },
                       [&](mlir::OpBuilder& b, mlir::Location loc) {
                         Value zero_vec = ma::ConstantOp::create(
                             b, loc, read_type, b.getZeroAttr(read_type));
                         ms::YieldOp::create(b, loc, zero_vec);
                       })
                       .getResult(0);
      }
      rewriter.replaceOp(
          op, ShapeCastIfNeeded(rewriter, loc, read_vec, result_vector_type));
      return mlir::success();
    }

    auto full_vector_type =
        mlir::VectorType::get(full_tile_shape, element_type);
    auto permutation_map_attr = mlir::AffineMapAttr::get(
        mv::getTransferMinorIdentityMap(source_memref_type, full_vector_type));

    auto emit_full_read = [&](mlir::OpBuilder& b, mlir::Location loc) -> Value {
      mlir::ArrayAttr in_bounds_attr =
          GetInBoundsAttr(b, full_vector_type.getRank(), true);
      return mv::TransferReadOp::create(b, loc, full_vector_type, source_memref,
                                        offsets, permutation_map_attr, pad,
                                        /*mask=*/Value(), in_bounds_attr);
    };

    auto emit_partial_read = [&](mlir::OpBuilder& b,
                                 mlir::Location loc) -> Value {
      auto emit_masked = [&](mlir::OpBuilder& mb,
                             mlir::Location mloc) -> Value {
        Value mask =
            GetMask(mb, mloc, offsets, source_memref, full_tile_shape, bounds);
        mlir::ArrayAttr partial_in_bounds =
            GetPartialInBoundsAttr(mb, full_tile_shape, bounds);
        return mv::TransferReadOp::create(
            mb, mloc, full_vector_type, source_memref, offsets,
            permutation_map_attr, pad, mask, partial_in_bounds);
      };
      Value unit_cond = GetUnitDimsInBoundsCondition(
          b, loc, offsets, source_memref, full_tile_shape, bounds);
      if (unit_cond == nullptr) {
        return emit_masked(b, loc);
      }
      return ms::IfOp::create(
                 b, loc, unit_cond,
                 [&](mlir::OpBuilder& tb, mlir::Location tloc) {
                   ms::YieldOp::create(tb, tloc, emit_masked(tb, tloc));
                 },
                 [&](mlir::OpBuilder& eb, mlir::Location eloc) {
                   Value zero_vec =
                       ma::ConstantOp::create(eb, eloc, full_vector_type,
                                              eb.getZeroAttr(full_vector_type));
                   ms::YieldOp::create(eb, eloc, zero_vec);
                 })
          .getResult(0);
    };

    bool all_in_bounds =
        llvm::all_of(bounds, [](const DimBounds& b) { return b.in_bounds; });
    bool full_tile_possible = llvm::all_of(
        bounds, [](const DimBounds& b) { return b.can_be_full_tile; });

    Value result_vec;
    if (all_in_bounds) {
      result_vec = emit_full_read(rewriter, loc);
    } else if (!full_tile_possible) {
      result_vec = emit_partial_read(rewriter, loc);
    } else {
      Value is_in_bounds = GetIsInBoundsCondition(
          rewriter, loc, offsets, source_memref, full_tile_shape, bounds);
      result_vec = ms::IfOp::create(
                       rewriter, loc, is_in_bounds,
                       [&](mlir::OpBuilder& b, mlir::Location loc) {
                         ms::YieldOp::create(b, loc, emit_full_read(b, loc));
                       },
                       [&](mlir::OpBuilder& b, mlir::Location loc) {
                         ms::YieldOp::create(b, loc, emit_partial_read(b, loc));
                       })
                       .getResult(0);
    }

    rewriter.replaceOp(
        op, ShapeCastIfNeeded(rewriter, loc, result_vec, result_vector_type));
    return mlir::success();
  }
};

struct ConvertInsertTile
    : public mlir::OpConversionPattern<xtile::InsertTileOp> {
  using mlir::OpConversionPattern<xtile::InsertTileOp>::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::InsertTileOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Location loc = op.getLoc();
    Value source_vector = adaptor.getSource();
    mlir::VectorType source_vector_type =
        mlir::cast<mlir::VectorType>(source_vector.getType());
    mlir::Type element_type = source_vector_type.getElementType();

    ValueRange offsets = adaptor.getOffsets();
    Value dest_memref = adaptor.getDestination();
    auto dest_memref_type = mlir::cast<mlir::MemRefType>(dest_memref.getType());
    llvm::ArrayRef<int64_t> full_tile_shape = op.getFullTileShape();
    llvm::ArrayRef<int64_t> strides = op.getStrides();
    llvm::SmallVector<DimBounds> bounds = AnalyzeTileBounds(
        offsets, dest_memref_type.getShape(), full_tile_shape, strides);

    if (HasStaticallyOutOfBoundsUnitDim(full_tile_shape, bounds)) {
      rewriter.eraseOp(op);
      return mlir::success();
    }

    if (HasNonUnitActiveStride(full_tile_shape, strides)) {
      llvm::SmallVector<int64_t> active_dims;
      llvm::SmallVector<int64_t> active_shape;
      for (int64_t d = 0, rank = full_tile_shape.size(); d < rank; ++d) {
        if (full_tile_shape[d] > 1) {
          active_dims.push_back(d);
          active_shape.push_back(full_tile_shape[d]);
        }
      }
      auto active_vector_type =
          mlir::VectorType::get(active_shape, element_type);
      Value active_vector =
          ShapeCastIfNeeded(rewriter, loc, source_vector, active_vector_type);

      auto emit_strided_write = [&](mlir::OpBuilder& b, mlir::Location loc) {
        EmitElements(
            b, loc, active_dims, full_tile_shape, offsets, strides,
            dest_memref_type.getShape(), ValueRange{},
            [&](mlir::OpBuilder& lb, mlir::Location lloc, ValueRange ivs,
                ValueRange memref_coords, ValueRange) -> ms::ValueVector {
              llvm::SmallVector<mlir::OpFoldResult> position(ivs.begin(),
                                                             ivs.end());
              Value elem =
                  mv::ExtractOp::create(lb, lloc, active_vector, position);
              mlir::memref::StoreOp::create(lb, lloc, elem, dest_memref,
                                            memref_coords);
              return {};
            });
      };

      Value unit_cond = GetUnitDimsInBoundsCondition(
          rewriter, loc, offsets, dest_memref, full_tile_shape, bounds);
      if (unit_cond == nullptr) {
        emit_strided_write(rewriter, loc);
      } else {
        ms::IfOp::create(rewriter, loc, unit_cond,
                         [&](mlir::OpBuilder& b, mlir::Location loc) {
                           emit_strided_write(b, loc);
                           ms::YieldOp::create(b, loc);
                         });
      }
      rewriter.eraseOp(op);
      return mlir::success();
    }

    bool all_unit_dims =
        llvm::all_of(full_tile_shape, [](int64_t dim) { return dim == 1; });
    if (source_vector_type.getRank() == 0 || all_unit_dims) {
      mlir::VectorType write_type =
          source_vector_type.getRank() == 0
              ? source_vector_type
              : mlir::VectorType::get(full_tile_shape, element_type);
      Value write_vector =
          ShapeCastIfNeeded(rewriter, loc, source_vector, write_type);
      auto permutation_map_attr = mlir::AffineMapAttr::get(
          mv::getTransferMinorIdentityMap(dest_memref_type, write_type));
      auto emit_unit_write = [&](mlir::OpBuilder& b, mlir::Location loc) {
        mlir::ArrayAttr in_bounds_attr =
            GetInBoundsAttr(b, write_type.getRank(), true);
        mv::TransferWriteOp::create(b, loc, write_vector, dest_memref, offsets,
                                    permutation_map_attr, /*mask=*/Value(),
                                    in_bounds_attr);
      };
      Value unit_cond = GetUnitDimsInBoundsCondition(
          rewriter, loc, offsets, dest_memref, full_tile_shape, bounds);
      if (unit_cond == nullptr) {
        emit_unit_write(rewriter, loc);
      } else {
        ms::IfOp::create(rewriter, loc, unit_cond,
                         [&](mlir::OpBuilder& b, mlir::Location loc) {
                           emit_unit_write(b, loc);
                           ms::YieldOp::create(b, loc);
                         });
      }
      rewriter.eraseOp(op);
      return mlir::success();
    }

    auto full_vector_type =
        mlir::VectorType::get(full_tile_shape, element_type);
    Value full_source =
        ShapeCastIfNeeded(rewriter, loc, source_vector, full_vector_type);
    auto permutation_map_attr = mlir::AffineMapAttr::get(
        mv::getTransferMinorIdentityMap(dest_memref_type, full_vector_type));

    auto emit_full_write = [&](mlir::OpBuilder& b, mlir::Location loc) {
      mlir::ArrayAttr in_bounds_attr =
          GetInBoundsAttr(b, full_vector_type.getRank(), true);
      mv::TransferWriteOp::create(b, loc, full_source, dest_memref, offsets,
                                  permutation_map_attr, /*mask=*/Value(),
                                  in_bounds_attr);
    };

    auto emit_partial_write = [&](mlir::OpBuilder& b, mlir::Location loc) {
      auto emit_masked = [&](mlir::OpBuilder& mb, mlir::Location mloc) {
        Value mask =
            GetMask(mb, mloc, offsets, dest_memref, full_tile_shape, bounds);
        mlir::ArrayAttr partial_in_bounds =
            GetPartialInBoundsAttr(mb, full_tile_shape, bounds);
        mv::TransferWriteOp::create(mb, mloc, full_source, dest_memref, offsets,
                                    permutation_map_attr, mask,
                                    partial_in_bounds);
      };
      Value unit_cond = GetUnitDimsInBoundsCondition(
          b, loc, offsets, dest_memref, full_tile_shape, bounds);
      if (unit_cond == nullptr) {
        emit_masked(b, loc);
        return;
      }
      ms::IfOp::create(b, loc, unit_cond,
                       [&](mlir::OpBuilder& tb, mlir::Location tloc) {
                         emit_masked(tb, tloc);
                         ms::YieldOp::create(tb, tloc);
                       });
    };

    bool all_in_bounds =
        llvm::all_of(bounds, [](const DimBounds& b) { return b.in_bounds; });
    bool full_tile_possible = llvm::all_of(
        bounds, [](const DimBounds& b) { return b.can_be_full_tile; });

    if (all_in_bounds) {
      emit_full_write(rewriter, loc);
    } else if (!full_tile_possible) {
      emit_partial_write(rewriter, loc);
    } else {
      Value is_in_bounds = GetIsInBoundsCondition(
          rewriter, loc, offsets, dest_memref, full_tile_shape, bounds);
      ms::IfOp::create(
          rewriter, loc, is_in_bounds,
          [&](mlir::OpBuilder& b, mlir::Location loc) {
            emit_full_write(b, loc);
            ms::YieldOp::create(b, loc);
          },
          [&](mlir::OpBuilder& b, mlir::Location loc) {
            emit_partial_write(b, loc);
            ms::YieldOp::create(b, loc);
          });
    }

    rewriter.eraseOp(op);
    return mlir::success();
  }
};

struct VectorizeMaskOp : public mlir::OpConversionPattern<xtile::MaskOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      xtile::MaskOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Type new_type = getTypeConverter()->convertType(op.getType());
    if (!new_type) {
      return mlir::failure();
    }
    auto vector_type = mlir::cast<mlir::VectorType>(new_type);
    if (vector_type.getRank() == 0) {
      rewriter.replaceOp(op, adaptor.getSource());
      return mlir::success();
    }

    mlir::Location loc = op.getLoc();
    llvm::SmallVector<Value> mask_dims;
    mask_dims.reserve(vector_type.getRank());
    for (int64_t bound : op.getBounds()) {
      mask_dims.push_back(ma::ConstantIndexOp::create(rewriter, loc, bound));
    }

    auto mask_type =
        mlir::VectorType::get(vector_type.getShape(), rewriter.getI1Type());
    Value mask = mv::CreateMaskOp::create(rewriter, loc, mask_type, mask_dims);

    Value passthrough =
        mv::BroadcastOp::create(rewriter, loc, vector_type, adaptor.getValue());

    rewriter.replaceOpWithNewOp<ma::SelectOp>(op, mask, adaptor.getSource(),
                                              passthrough);
    return mlir::success();
  }
};

struct VectorizeBroadcastInDimOp
    : public mlir::OpConversionPattern<shlo::BroadcastInDimOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      shlo::BroadcastInDimOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Type new_type = this->getTypeConverter()->convertType(op.getType());
    if (!new_type) {
      return mlir::failure();
    }
    auto result_vector_type = mlir::cast<mlir::VectorType>(new_type);
    // When broadcasting a tensor.from_elements(scalar), we can directly
    // broadcast the source scalar.
    if (auto from_elements =
            op.getOperand().getDefiningOp<mlir::tensor::FromElementsOp>()) {
      if (from_elements.getElements().size() == 1) {
        rewriter.replaceOpWithNewOp<mv::BroadcastOp>(
            op, result_vector_type, from_elements.getElements().front());
        return mlir::success();
      }
    }
    Value source_vector = adaptor.getOperand();
    auto source_vector_type =
        mlir::cast<mlir::VectorType>(source_vector.getType());

    llvm::ArrayRef<int64_t> source_shape = source_vector_type.getShape();
    llvm::ArrayRef<int64_t> broadcast_dims = op.getBroadcastDimensions();

    llvm::SmallVector<int64_t> intermediate_shape(result_vector_type.getRank(),
                                                  1);
    for (auto [input_dim, result_dim] : llvm::enumerate(broadcast_dims)) {
      intermediate_shape[result_dim] = source_shape[input_dim];
    }

    auto intermediate_vector_type = mlir::VectorType::get(
        intermediate_shape, result_vector_type.getElementType());

    mlir::Value intermediate_vector = mlir::vector::ShapeCastOp::create(
        rewriter, op->getLoc(), intermediate_vector_type, source_vector);

    rewriter.replaceOpWithNewOp<mv::BroadcastOp>(op, result_vector_type,
                                                 intermediate_vector);
    return mlir::success();
  }
};

struct VectorizeDotGeneralOp
    : public mlir::OpConversionPattern<shlo::DotGeneralOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      shlo::DotGeneralOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    if (mlir::isa<mlir::ComplexType>(op.getType().getElementType())) {
      return rewriter.notifyMatchFailure(
          op, "complex types are not supported by vector operations");
    }

    auto lhs_vector =
        mlir::dyn_cast<mlir::TypedValue<mlir::VectorType>>(adaptor.getLhs());
    auto rhs_vector =
        mlir::dyn_cast<mlir::TypedValue<mlir::VectorType>>(adaptor.getRhs());
    if (!lhs_vector || !rhs_vector) {
      return mlir::failure();
    }

    int64_t lhs_rank = lhs_vector.getType().getRank();
    int64_t rhs_rank = rhs_vector.getType().getRank();

    mlir::VectorType result_vector_type = mlir::cast<mlir::VectorType>(
        this->getTypeConverter()->convertType(op.getType()));

    mlir::Operation* add_op = nullptr;
    mlir::Operation* replace_op = op;
    Value acc_vector;
    if (mlir::succeeded(GetFusedAddUnit(op, rewriter, add_op, acc_vector))) {
      replace_op = add_op;
      if (acc_vector.getType() != result_vector_type) {
        acc_vector = this->getTypeConverter()->materializeTargetConversion(
            rewriter, op.getLoc(), result_vector_type, acc_vector);
      }
    } else {
      acc_vector =
          ma::ConstantOp::create(rewriter, op.getLoc(), result_vector_type,
                                 rewriter.getZeroAttr(result_vector_type));
    }

    mlir::stablehlo::DotDimensionNumbersAttr dimension_numbers =
        op.getDotDimensionNumbers();

    llvm::ArrayRef<int64_t> lhs_batch =
        dimension_numbers.getLhsBatchingDimensions();
    llvm::ArrayRef<int64_t> lhs_contracting =
        dimension_numbers.getLhsContractingDimensions();

    llvm::ArrayRef<int64_t> rhs_batch =
        dimension_numbers.getRhsBatchingDimensions();
    llvm::ArrayRef<int64_t> rhs_contracting =
        dimension_numbers.getRhsContractingDimensions();

    int64_t lhs_free_dims =
        lhs_rank - lhs_batch.size() - lhs_contracting.size();
    int64_t rhs_free_dims =
        rhs_rank - rhs_batch.size() - rhs_contracting.size();
    int64_t iterator_count = lhs_batch.size() + lhs_contracting.size() +
                             lhs_free_dims + rhs_free_dims;

    mlir::Attribute lhs_indexing_map = GetOperandIndexingMap(
        rewriter, iterator_count, lhs_rank, lhs_batch, lhs_contracting, 0);
    mlir::Attribute rhs_indexing_map =
        GetOperandIndexingMap(rewriter, iterator_count, rhs_rank, rhs_batch,
                              rhs_contracting, lhs_free_dims);
    mlir::Attribute output_indexing_map = GetOutputIndexingMap(
        rewriter, iterator_count, lhs_batch.size(), lhs_contracting.size());

    mlir::ArrayAttr indexing_maps = rewriter.getArrayAttr(
        {lhs_indexing_map, rhs_indexing_map, output_indexing_map});
    mlir::ArrayAttr iterator_types = GetIteratorTypes(
        rewriter, iterator_count, lhs_batch.size(), lhs_contracting.size());

    rewriter.setInsertionPoint(replace_op);
    mlir::Value result = mlir::vector::ContractionOp::create(
        rewriter, op->getLoc(), lhs_vector, rhs_vector, acc_vector,
        indexing_maps, iterator_types);

    rewriter.replaceOp(replace_op, result);
    if (replace_op != op) {
      rewriter.eraseOp(op);
    }

    return mlir::success();
  }
};

absl::StatusOr<mv::CombiningKind> GetCombiningKind(
    mlir::Block& reduction_body) {
  mlir::Operation* terminator = reduction_body.getTerminator();
  if (!terminator || terminator->getNumOperands() == 0) {
    return absl::InternalError("No reduction combiner");
  }
  mlir::Operation* op = terminator->getOperand(0).getDefiningOp();
  if (!op) {
    return absl::InternalError("No reduction combiner");
  }
  for (mlir::Value operand : op->getOperands()) {
    if (operand.getDefiningOp()) {
      return absl::InternalError("Non trivial reduction combiner");
    }
  }
  if (auto kind = mlir::linalg::getCombinerOpKind(op)) {
    return *kind;
  }
  return absl::InternalError("Unsupported reduction combiner");
}

struct VectorizeReduceOp : public mlir::OpConversionPattern<shlo::ReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      shlo::ReduceOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    if (op.getNumResults() != 1) {
      return rewriter.notifyMatchFailure(
          op, "reduce op with multiple results is not supported");
    }
    auto input_vector = adaptor.getInputs().front();
    auto input_vector_type =
        mlir::cast<mlir::VectorType>(input_vector.getType());
    auto kind = GetCombiningKind(op.getBody().front());
    if (!kind.ok()) {
      return rewriter.notifyMatchFailure(op, kind.status().message());
    }

    mlir::Location loc = op.getLoc();
    mlir::Value init_value =
        mv::ExtractOp::create(rewriter, loc, adaptor.getInitValues().front());
    mlir::Type dest_type =
        this->getTypeConverter()->convertType(op.getResultTypes().front());
    auto dest_vector_type = mlir::dyn_cast<mlir::VectorType>(dest_type);
    if (!dest_type) {
      return rewriter.notifyMatchFailure(op, "failed to convert result type");
    }

    llvm::SmallVector<bool> reduction_mask(input_vector_type.getRank(), false);
    for (int64_t dim : op.getDimensions()) {
      reduction_mask[dim] = true;
    }

    bool reduce_all_dims =
        op.getDimensions().size() == input_vector_type.getRank();
    mlir::Value acc = reduce_all_dims
                          ? init_value
                          : mv::BroadcastOp::create(
                                rewriter, loc, dest_vector_type, init_value);
    mlir::Value reduction = mv::MultiDimReductionOp::create(
        rewriter, loc, input_vector, acc, reduction_mask, *kind);

    mlir::Value result = reduction;
    if (result.getType() != dest_type) {
      result = mv::BroadcastOp::create(rewriter, loc, dest_type, result);
    }
    rewriter.replaceOp(op, result);
    return mlir::success();
  }
};

struct VectorizeFromElementsOp
    : public mlir::OpConversionPattern<mlir::tensor::FromElementsOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::tensor::FromElementsOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Type new_type = getTypeConverter()->convertType(op.getType());
    if (!new_type) {
      return mlir::failure();
    }
    rewriter.replaceOpWithNewOp<mv::FromElementsOp>(op, new_type,
                                                    adaptor.getElements());
    return mlir::success();
  }
};

struct VectorizeExtractOp
    : public mlir::OpConversionPattern<mlir::tensor::ExtractOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::tensor::ExtractOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Type new_type = getTypeConverter()->convertType(op.getType());
    if (!new_type) {
      return mlir::failure();
    }
    llvm::SmallVector<int64_t> static_indices;
    for (mlir::Value idx : adaptor.getIndices()) {
      auto const_idx = idx.getDefiningOp<ma::ConstantIndexOp>();
      if (!const_idx) {
        return rewriter.notifyMatchFailure(op, "non-constant extract index");
      }
      static_indices.push_back(const_idx.value());
    }
    rewriter.replaceOpWithNewOp<mv::ExtractOp>(op, adaptor.getTensor(),
                                               static_indices);
    return mlir::success();
  }
};

struct VectorizeTransposeOp
    : public mlir::OpConversionPattern<shlo::TransposeOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      shlo::TransposeOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Type new_type = this->getTypeConverter()->convertType(op.getType());
    if (!new_type) {
      return mlir::failure();
    }
    rewriter.replaceOpWithNewOp<mv::TransposeOp>(
        op, new_type, adaptor.getOperand(), op.getPermutation());
    return mlir::success();
  }
};

struct VectorizeSliceOp : public mlir::OpConversionPattern<shlo::SliceOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      shlo::SliceOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Type new_type = this->getTypeConverter()->convertType(op.getType());
    if (!new_type) {
      return mlir::failure();
    }
    auto res_vec_ty = mlir::cast<mlir::VectorType>(new_type);
    llvm::ArrayRef<int64_t> shape = res_vec_ty.getShape();
    int64_t rank = res_vec_ty.getRank();

    if (llvm::all_of(op.getStrides(), llvm::equal_to<int64_t>(1))) {
      llvm::SmallVector<int64_t> offsets(op.getStartIndices().begin(),
                                         op.getStartIndices().end());
      llvm::SmallVector<int64_t> strides(rank, 1);
      llvm::SmallVector<int64_t> sizes(shape.begin(), shape.end());
      rewriter.replaceOpWithNewOp<mv::ExtractStridedSliceOp>(
          op, adaptor.getOperand(), offsets, sizes, strides);
      return mlir::success();
    }

    mlir::Value res = ma::ConstantOp::create(rewriter, op.getLoc(), res_vec_ty,
                                             rewriter.getZeroAttr(res_vec_ty));
    llvm::SmallVector<int64_t> start_indices(op.getStartIndices().begin(),
                                             op.getStartIndices().end());
    llvm::SmallVector<int64_t> strides(op.getStrides().begin(),
                                       op.getStrides().end());

    llvm::SmallVector<int64_t> curr_dst(rank, 0);
    llvm::SmallVector<int64_t> curr_src(rank, 0);

    auto emit_elements = [&](auto& self, int64_t dim) -> void {
      if (dim == rank) {
        mlir::Value elem = mv::ExtractOp::create(
            rewriter, op.getLoc(), adaptor.getOperand(), curr_src);
        res = mv::InsertOp::create(rewriter, op.getLoc(), elem, res, curr_dst);
        return;
      }
      for (int64_t i = 0; i < shape[dim]; ++i) {
        curr_dst[dim] = i;
        curr_src[dim] = start_indices[dim] + i * strides[dim];
        self(self, dim + 1);
      }
    };
    emit_elements(emit_elements, 0);

    rewriter.replaceOp(op, res);
    return mlir::success();
  }
};

struct VectorizeConcatenateOp
    : public mlir::OpConversionPattern<shlo::ConcatenateOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      shlo::ConcatenateOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Type new_type = this->getTypeConverter()->convertType(op.getType());
    if (!new_type) {
      return mlir::failure();
    }
    auto res_vec_ty = mlir::cast<mlir::VectorType>(new_type);
    mlir::Value res = ma::ConstantOp::create(rewriter, op.getLoc(), res_vec_ty,
                                             rewriter.getZeroAttr(res_vec_ty));
    int64_t current_offset = 0;
    uint64_t dim = op.getDimension();
    for (mlir::Value input : adaptor.getInputs()) {
      auto in_vec_ty = mlir::cast<mlir::VectorType>(input.getType());
      llvm::SmallVector<int64_t> offsets(res_vec_ty.getRank(), 0);
      offsets[dim] = current_offset;
      llvm::SmallVector<int64_t> strides(in_vec_ty.getRank(), 1);
      res = mv::InsertStridedSliceOp::create(rewriter, op.getLoc(), input, res,
                                             rewriter.getI64ArrayAttr(offsets),
                                             rewriter.getI64ArrayAttr(strides));
      current_offset += in_vec_ty.getDimSize(dim);
    }
    rewriter.replaceOp(op, res);
    return mlir::success();
  }
};

struct VectorizeReshapeOp : public mlir::OpConversionPattern<shlo::ReshapeOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      shlo::ReshapeOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Type new_type = this->getTypeConverter()->convertType(op.getType());
    if (!new_type) {
      return mlir::failure();
    }
    rewriter.replaceOpWithNewOp<mv::ShapeCastOp>(op, new_type,
                                                 adaptor.getOperand());
    return mlir::success();
  }
};

template <typename ConstantOpType>
struct VectorizeConstantOp : public mlir::OpConversionPattern<ConstantOpType> {
  using mlir::OpConversionPattern<ConstantOpType>::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      ConstantOpType op, typename ConstantOpType::Adaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    auto tensor_type = mlir::dyn_cast<mlir::RankedTensorType>(op.getType());
    if (!tensor_type) {
      return mlir::failure();
    }
    mlir::VectorType vector_type = mlir::cast<mlir::VectorType>(
        this->getTypeConverter()->convertType(tensor_type));
    auto old_attr = mlir::dyn_cast<mlir::DenseElementsAttr>(op.getValue());
    if (!old_attr) {
      return mlir::failure();
    }
    auto new_attr = old_attr.reshape(vector_type);
    rewriter.replaceOpWithNewOp<ma::ConstantOp>(op, vector_type, new_attr);
    return mlir::success();
  }
};

struct VectorizeIotaOp : public mlir::OpConversionPattern<shlo::IotaOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      shlo::IotaOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    if (mlir::isa<mlir::ComplexType>(op.getType().getElementType())) {
      return rewriter.notifyMatchFailure(
          op, "complex types are not supported by vector operations");
    }
    int64_t iota_dim = op.getIotaDimension();
    mlir::Type new_type = this->getTypeConverter()->convertType(op.getType());
    if (!new_type) {
      return mlir::failure();
    }
    auto result_vector_type = mlir::cast<mlir::VectorType>(new_type);
    int64_t iota_size = result_vector_type.getShape()[iota_dim];
    auto i32_1d_vector_type =
        mlir::VectorType::get({iota_size}, rewriter.getI32Type());

    llvm::SmallVector<mlir::Attribute> iota_values(iota_size);
    for (int idx = 0; idx != iota_size; ++idx) {
      iota_values[idx] = rewriter.getI32IntegerAttr(idx);
    }

    mlir::Value iota_const = ma::ConstantOp::create(
        rewriter, op->getLoc(),
        mlir::DenseElementsAttr::get(i32_1d_vector_type, iota_values));

    auto i32_result_vector_type = mlir::VectorType::get(
        result_vector_type.getShape(), rewriter.getI32Type());

    if (result_vector_type.getRank() > 1) {
      llvm::SmallVector<int64_t> intermediate_shape(
          result_vector_type.getRank(), 1);
      intermediate_shape[iota_dim] = iota_size;
      auto intermediate_vector_type =
          mlir::VectorType::get(intermediate_shape, rewriter.getI32Type());

      mlir::Value intermediate_vector = mlir::vector::ShapeCastOp::create(
          rewriter, op->getLoc(), intermediate_vector_type, iota_const);

      iota_const = mlir::vector::BroadcastOp::create(
          rewriter, op->getLoc(), i32_result_vector_type, intermediate_vector);
    }

    mlir::ImplicitLocOpBuilder builder(op->getLoc(), rewriter);
    auto converted_or =
        xtile::LowerConvert(builder, op->getLoc(), iota_const,
                            i32_result_vector_type, result_vector_type);
    if (!converted_or.ok()) {
      return rewriter.notifyMatchFailure(
          op, absl::StrCat("Type conversion not supported: ",
                           converted_or.status().message()));
    }

    rewriter.replaceOp(op, converted_or.value());
    return mlir::success();
  }
};

struct VectorizeBitcastOp
    : public mlir::OpConversionPattern<mlir::tensor::BitcastOp> {
  using OpConversionPattern::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::tensor::BitcastOp op, OpAdaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Type new_type = this->getTypeConverter()->convertType(op.getType());
    if (!new_type) {
      return mlir::failure();
    }
    rewriter.replaceOpWithNewOp<ma::BitcastOp>(op, new_type,
                                               adaptor.getSource());
    return mlir::success();
  }
};

template <typename OpTy>
struct VectorizeElementwiseOp : public mlir::OpConversionPattern<OpTy> {
  using mlir::OpConversionPattern<OpTy>::OpConversionPattern;

  mlir::LogicalResult matchAndRewrite(
      OpTy op, typename OpTy::Adaptor adaptor,
      mlir::ConversionPatternRewriter& rewriter) const override {
    mlir::Type new_type = this->getTypeConverter()->convertType(op.getType());
    if (!new_type) {
      return mlir::failure();
    }
    rewriter.replaceOpWithNewOp<OpTy>(op, new_type, adaptor.getOperands(),
                                      op->getAttrs());
    return mlir::success();
  }
};

template <typename... Ops>
void populateVectorizePatterns(mlir::TypeConverter& converter,
                               mlir::RewritePatternSet& patterns) {
  patterns.add<VectorizeElementwiseOp<Ops>...>(converter,
                                               patterns.getContext());
}

class VectorizeXTilePass
    : public impl::VectorizeXTilePassBase<VectorizeXTilePass> {
 public:
  using VectorizeXTilePassBase::VectorizeXTilePassBase;

  void runOnOperation() override {
    mlir::TypeConverter type_converter;
    auto unrealized_conversion_cast =
        [](mlir::OpBuilder& builder, mlir::Type result_type, ValueRange inputs,
           mlir::Location loc) -> Value {
      return mlir::UnrealizedConversionCastOp::create(builder, loc, result_type,
                                                      inputs)
          .getResult(0);
    };
    type_converter.addTargetMaterialization(unrealized_conversion_cast);
    type_converter.addSourceMaterialization(unrealized_conversion_cast);
    type_converter.addConversion(
        [](mlir::Type type) -> std::optional<mlir::Type> {
          if (auto tensor_type = mlir::dyn_cast<mlir::RankedTensorType>(type)) {
            return mlir::VectorType::get(tensor_type.getShape(),
                                         tensor_type.getElementType());
          }
          return type;
        });

    mlir::MLIRContext* context = &getContext();
    mlir::ConversionTarget target(*context);
    target.addLegalDialect<
        ma::ArithDialect, mlir::memref::MemRefDialect, mm::MathDialect,
        ms::SCFDialect, mlir::tensor::TensorDialect, mv::VectorDialect,
        shlo::StablehloDialect, xla::XlaDialect, xtile::XTileDialect>();
    target.addIllegalOp<
        shlo::BroadcastInDimOp, shlo::ConcatenateOp, shlo::ConstantOp,
        shlo::DotGeneralOp, shlo::IotaOp, shlo::ReduceOp, shlo::ReshapeOp,
        shlo::SliceOp, shlo::TransposeOp, mlir::tensor::BitcastOp,
        mlir::tensor::ExtractOp, mlir::tensor::FromElementsOp,
        xtile::ExtractTileOp, xtile::InsertTileOp, xtile::MaskOp>();
    target.addLegalOp<mlir::UnrealizedConversionCastOp>();
    target.addDynamicallyLegalDialect<ma::ArithDialect, mm::MathDialect>(
        [&](mlir::Operation* op) { return type_converter.isLegal(op); });

    mlir::RewritePatternSet patterns(context);
    // clang-format off
    patterns.add<
      ConvertExtractTile,
      ConvertInsertTile,
      VectorizeBitcastOp,
      VectorizeConcatenateOp,
      VectorizeDotGeneralOp,
      VectorizeExtractOp,
      VectorizeIotaOp,
      VectorizeMaskOp,
      VectorizeReshapeOp,
      VectorizeSliceOp,
      VectorizeBroadcastInDimOp,
      VectorizeConstantOp<ma::ConstantOp>,
      VectorizeConstantOp<shlo::ConstantOp>,
      VectorizeFromElementsOp,
      VectorizeReduceOp,
      VectorizeTransposeOp
    >(type_converter, context);
    populateVectorizePatterns<
      ma::AddFOp, ma::AddIOp,
      ma::AndIOp,
      ma::BitcastOp,
      ma::CmpFOp, ma::CmpIOp,
      ma::DivFOp, ma::DivSIOp, ma::DivUIOp,
      ma::ExtFOp, ma::ExtSIOp, ma::ExtUIOp,
      ma::FPToSIOp, ma::FPToUIOp,
      ma::IndexCastOp, ma::IndexCastUIOp,
      ma::MaxSIOp, ma::MaxUIOp, ma::MaximumFOp,
      ma::MinSIOp, ma::MinUIOp, ma::MinimumFOp,
      ma::MulFOp, ma::MulIOp,
      ma::NegFOp,
      ma::OrIOp,
      ma::RemFOp, ma::RemSIOp, ma::RemUIOp,
      ma::SIToFPOp,
      ma::SelectOp,
      ma::ShLIOp, ma::ShRSIOp, ma::ShRUIOp,
      ma::SubFOp, ma::SubIOp,
      ma::TruncFOp, ma::TruncIOp,
      ma::UIToFPOp,
      ma::XOrIOp,
      mm::AbsFOp, mm::AbsIOp,
      mm::AcosOp, mm::AcoshOp,
      mm::AsinOp, mm::AsinhOp,
      mm::Atan2Op, mm::AtanhOp,
      mm::CbrtOp,
      mm::CeilOp,
      mm::CopySignOp,
      mm::CosOp, mm::CoshOp,
      mm::ErfOp,
      mm::Exp2Op,
      mm::ExpM1Op,
      mm::ExpOp,
      mm::FloorOp,
      mm::FmaOp,
      mm::IPowIOp,
      mm::IsFiniteOp,
      mm::Log1pOp, mm::Log2Op, mm::LogOp,
      mm::PowFOp,
      mm::RoundEvenOp,
      mm::RsqrtOp,
      mm::SinOp, mm::SinhOp,
      mm::SqrtOp,
      mm::TanOp, mm::TanhOp
    >(type_converter, patterns);
    // clang-format on

    mlir::scf::populateSCFStructuralTypeConversionsAndLegality(
        type_converter, patterns, target);
    if (mlir::failed(mlir::applyPartialConversion(getOperation(), target,
                                                  std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace
}  // namespace xla::cpu
