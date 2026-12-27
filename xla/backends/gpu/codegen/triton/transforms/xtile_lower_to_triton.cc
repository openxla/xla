/* Copyright 2025 The OpenXLA Authors.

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

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ArithAttributes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/backends/gpu/codegen/triton/transforms/lowering_utils.h"
#include "xla/backends/gpu/codegen/triton/triton_topk_config.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::xla {

namespace ttir = ::mlir::triton;

#define GEN_PASS_DEF_XTILELOWERTOTRITONPASS
#include "xla/backends/gpu/codegen/triton/transforms/passes.h.inc"

namespace {

absl::StatusOr<ttir::ScaleDotElemType> GetScaleDotElemType(Type type) {
  MLIRContext* context = type.getContext();
  if (type == mlir::Float8E4M3FNType::get(context)) {
    return ttir::ScaleDotElemType::E4M3;
  }
  if (type == mlir::Float8E5M2Type::get(context)) {
    return ttir::ScaleDotElemType::E5M2;
  }
  if (type == mlir::Float4E2M1FNType::get(context)) {
    return ttir::ScaleDotElemType::E2M1;
  }
  if (type == mlir::BFloat16Type::get(context)) {
    return ttir::ScaleDotElemType::BF16;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unsupported type: ", ::xla::llvm_ir::DumpToString(type)));
}

bool IsDotScaledCanonical(::xla::xtile::DotScaledOp op) {
  mlir::Attribute dims_attr = op.getDotDimensionNumbersAttr();
  if (!dims_attr ||
      !IsDotDimensionNumbersCanonical(
          mlir::cast<mlir::stablehlo::DotDimensionNumbersAttr>(dims_attr))) {
    return false;
  }

  auto is_rank_2 = [](Value v) {
    return !v || mlir::cast<ShapedType>(v.getType()).getRank() == 2;
  };

  return is_rank_2(op.getLhs()) && is_rank_2(op.getRhs()) &&
         is_rank_2(op.getLhsScale()) && is_rank_2(op.getRhsScale());
}

// Removes unit dimensions from a dot result to produce the rank-2 canonical
// form required by Triton. For example, tensor<1x128x256xf32> becomes
// tensor<128x256xf32>.
RankedTensorType CollapseUnitDims(RankedTensorType type) {
  llvm::SmallVector<int64_t> shape;
  for (int64_t dim : type.getShape()) {
    if (dim != 1) {
      shape.push_back(dim);
    }
  }
  return RankedTensorType::get(shape, type.getElementType());
}

LogicalResult CanonicalDotScaled(::xla::xtile::DotScaledOp op,
                                 mlir::PatternRewriter& rewriter,
                                 ::xla::xtile::DotScaledOp& canonical_dot) {
  const Location op_loc = op->getLoc();
  if (IsDotScaledCanonical(op)) {
    return rewriter.notifyMatchFailure(op_loc,
                                       "Dot op is already canonicalized.");
  }

  mlir::Attribute dims_attr_raw = op.getDotDimensionNumbersAttr();
  if (!dims_attr_raw) {
    return rewriter.notifyMatchFailure(
        op_loc, "Non-canonical Dot op must have dimension numbers.");
  }
  mlir::stablehlo::DotDimensionNumbersAttr dims_attr =
      mlir::cast<mlir::stablehlo::DotDimensionNumbersAttr>(dims_attr_raw);

  mlir::ImplicitLocOpBuilder builder(op_loc, rewriter);

  Value lhs = op.getLhs();
  if (mlir::failed(CanonicalizeOperand(
          builder, lhs, dims_attr.getLhsContractingDimensions()[0],
          DotOperandSide::kLhs))) {
    return rewriter.notifyMatchFailure(op_loc, "Failed to canonicalize LHS.");
  }

  Value rhs = op.getRhs();
  if (mlir::failed(CanonicalizeOperand(
          builder, rhs, dims_attr.getRhsContractingDimensions()[0],
          DotOperandSide::kRhs))) {
    return rewriter.notifyMatchFailure(op_loc, "Failed to canonicalize RHS.");
  }

  Value lhs_scale = op.getLhsScale();
  if (lhs_scale &&
      mlir::failed(CanonicalizeOperand(
          builder, lhs_scale, dims_attr.getLhsContractingDimensions()[0],
          DotOperandSide::kLhs, op.getLhs()))) {
    return rewriter.notifyMatchFailure(op_loc,
                                       "Failed to canonicalize LHS scale.");
  }

  Value rhs_scale = op.getRhsScale();
  if (rhs_scale &&
      mlir::failed(CanonicalizeOperand(
          builder, rhs_scale, dims_attr.getRhsContractingDimensions()[0],
          DotOperandSide::kRhs, op.getRhs()))) {
    return rewriter.notifyMatchFailure(op_loc,
                                       "Failed to canonicalize RHS scale.");
  }

  RankedTensorType result_type = mlir::cast<RankedTensorType>(op.getType());
  RankedTensorType new_result_type = CollapseUnitDims(result_type);
  if (new_result_type.getRank() != 2) {
    return rewriter.notifyMatchFailure(op_loc,
                                       "Failed to canonicalize result.");
  }

  auto canonical_dims = mlir::stablehlo::DotDimensionNumbersAttr::get(
      rewriter.getContext(), {}, {}, {1}, {0});

  canonical_dot = ::xla::xtile::DotScaledOp::create(
      builder, new_result_type, lhs, rhs, lhs_scale, rhs_scale,
      op.getFastMath(), op.getLhsKPack(), op.getRhsKPack(),
      op.getLhsElemTypeAttr().getValue(), op.getRhsElemTypeAttr().getValue(),
      canonical_dims);
  return mlir::success();
}

class CanonicalizeDotScaled
    : public mlir::OpRewritePattern<::xla::xtile::DotScaledOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      ::xla::xtile::DotScaledOp op,
      mlir::PatternRewriter& rewriter) const override {
    ::xla::xtile::DotScaledOp new_dot;
    if (mlir::failed(CanonicalDotScaled(op, rewriter, new_dot))) {
      return mlir::failure();
    }

    mlir::Operation* add_op;
    Value acc;
    if (mlir::failed(GetFusedAddUnit(op, rewriter, add_op, acc))) {
      return mlir::failure();
    }

    return CanonicalizeFusedAddUnit(add_op, new_dot, acc, rewriter);
  }
};

class LowerDotScaled
    : public mlir::OpRewritePattern<::xla::xtile::DotScaledOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

 private:
  mlir::LogicalResult matchAndRewrite(
      ::xla::xtile::DotScaledOp op,
      mlir::PatternRewriter& rewriter) const override {
    const Location op_loc = op->getLoc();
    if (!IsDotScaledCanonical(op)) {
      return rewriter.notifyMatchFailure(op_loc,
                                         "Dot op must be canonicalized.");
    }

    mlir::Operation* add_op;
    Value accumulator;
    if (mlir::failed(GetFusedAddUnit(op, rewriter, add_op, accumulator))) {
      return mlir::failure();
    }

    absl::StatusOr<ttir::ScaleDotElemType> lhs_dot_elem_type =
        GetScaleDotElemType(op.getLhsElemTypeAttr().getValue());
    if (!lhs_dot_elem_type.ok()) {
      return rewriter.notifyMatchFailure(
          op_loc, absl::StrCat("Failed to get dot element type for LHS: ",
                               lhs_dot_elem_type.status().message()));
    }

    absl::StatusOr<ttir::ScaleDotElemType> rhs_dot_elem_type =
        GetScaleDotElemType(op.getRhsElemTypeAttr().getValue());
    if (!rhs_dot_elem_type.ok()) {
      return rewriter.notifyMatchFailure(
          op_loc, absl::StrCat("Failed to get dot element type for RHS: ",
                               rhs_dot_elem_type.status().message()));
    }

    rewriter.setInsertionPoint(add_op);
    Value rhs_scale = op.getRhsScale();
    if (rhs_scale) {
      // tt.dot_scaled takes rhs_scale as [N, K_scale], not in rhs order.
      rhs_scale = ttir::TransOp::create(rewriter, op.getLoc(), rhs_scale,
                                        ArrayRef<int32_t>{1, 0});
    }
    ttir::DotScaledOp triton_dot_scaled_op = ttir::DotScaledOp::create(
        rewriter, op.getLoc(), accumulator.getType(), op.getLhs(), op.getRhs(),
        accumulator, op.getLhsScale(), rhs_scale, *lhs_dot_elem_type,
        *rhs_dot_elem_type, op.getFastMath(), op.getLhsKPack(),
        op.getRhsKPack());

    rewriter.replaceOp(add_op, triton_dot_scaled_op);
    return mlir::success();
  }
};

// Returns a tensor of the same shape as `type` with the index along `axis`.
Value CreateIota(mlir::RankedTensorType type, int32_t axis, mlir::Location loc,
                 mlir::PatternRewriter& rewriter) {
  mlir::Type i32_type = rewriter.getI32Type();
  int64_t axis_size = type.getDimSize(axis);
  Value iota = ttir::MakeRangeOp::create(
      rewriter, loc, mlir::RankedTensorType::get({axis_size}, i32_type),
      /*start=*/0, /*end=*/axis_size);
  // Inserting the unit dimensions in increasing order leaves the range in
  // dimension `axis`.
  for (int32_t dim = 0; dim < type.getRank(); ++dim) {
    if (dim != axis) {
      iota = ttir::ExpandDimsOp::create(rewriter, loc, iota, dim);
    }
  }
  return ttir::BroadcastOp::create(rewriter, loc, type.clone(i32_type), iota);
}

class LowerScan : public mlir::OpRewritePattern<::xla::xtile::ScanOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

 private:
  static SmallVector<Value> CloneBlock(
      mlir::PatternRewriter& rewriter, mlir::Location loc, mlir::Block& block,
      ValueRange mapped_args,
      std::optional<ArrayRef<int64_t>> result_shape = std::nullopt) {
    mlir::IRMapping mapping;
    mapping.map(block.getArguments(), mapped_args);

    for (mlir::Operation& op : block.without_terminator()) {
      if (isa<tensor::ExtractOp, tensor::FromElementsOp>(&op)) {
        mapping.map(op.getResult(0), mapping.lookupOrDefault(op.getOperand(0)));
        continue;
      }

      if (op.hasTrait<mlir::OpTrait::ConstantLike>()) {
        mlir::Value cloned_const = rewriter.clone(op, mapping)->getResult(0);
        if (result_shape) {
          Type element_type =
              mlir::getElementTypeOrSelf(cloned_const.getType());
          auto tensor_type =
              mlir::RankedTensorType::get(*result_shape, element_type);
          cloned_const = mlir::stablehlo::BroadcastInDimOp::create(
              rewriter, loc, tensor_type, cloned_const,
              rewriter.getDenseI64ArrayAttr({}));
        }
        mapping.map(op.getResult(0), cloned_const);
        continue;
      }

      auto operands = llvm::map_to_vector(op.getOperands(), [&](Value operand) {
        return mapping.lookupOrDefault(operand);
      });
      auto types =
          llvm::map_to_vector(op.getResultTypes(), [&](Type type) -> Type {
            if (result_shape) {
              return mlir::RankedTensorType::get(
                  *result_shape, mlir::getElementTypeOrSelf(type));
            }
            return mlir::getElementTypeOrSelf(type);
          });

      mlir::OperationState state(loc, op.getName());
      state.addOperands(operands);
      state.addTypes(types);
      state.addAttributes(op.getAttrs());
      mlir::Operation* new_op = rewriter.create(state);

      mapping.map(op.getResults(), new_op->getResults());
    }

    return llvm::map_to_vector(
        block.getTerminator()->getOperands(),
        [&](Value output) { return mapping.lookupOrDefault(output); });
  }

  static ttir::ScanOp CreateTritonScan(::xla::xtile::ScanOp op,
                                       mlir::PatternRewriter& rewriter) {
    auto triton_scan_op = ttir::ScanOp::create(
        rewriter, op.getLoc(), op.getOutputs().getTypes(), op.getInputs(),
        op.getDimension(), op.getIsReverse());

    mlir::Block& old_block = op.getBody().front();

    auto arg_types = llvm::map_to_vector(
        old_block.getArgumentTypes(),
        [](Type type) { return mlir::getElementTypeOrSelf(type); });

    llvm::SmallVector<mlir::Location> arg_locs(arg_types.size(), op.getLoc());
    mlir::Block* new_block = rewriter.createBlock(
        &triton_scan_op.getCombineOp(), triton_scan_op.getCombineOp().begin(),
        arg_types, arg_locs);

    SmallVector<Value> scalar_outputs =
        CloneBlock(rewriter, op.getLoc(), old_block, new_block->getArguments());
    scalar_outputs.truncate(op.getInputs().size());
    ttir::ScanReturnOp::create(rewriter, op.getLoc(), scalar_outputs);

    return triton_scan_op;
  }

  static SmallVector<Value> FoldInitValues(::xla::xtile::ScanOp op,
                                           ttir::ScanOp triton_scan_op,
                                           mlir::PatternRewriter& rewriter) {
    SmallVector<Value> init_and_results;
    init_and_results.reserve(triton_scan_op.getNumResults() * 2);

    // The init only has a unit dimension along the scan dimension and is
    // combined with every element of the scan result.
    for (auto [result, init_val] :
         llvm::zip_equal(triton_scan_op.getResults(), op.getInits())) {
      init_and_results.push_back(ttir::BroadcastOp::create(
          rewriter, op.getLoc(), result.getType(), init_val));
    }

    llvm::append_range(init_and_results, triton_scan_op.getResults());

    auto result_shape = mlir::cast<mlir::RankedTensorType>(
                            triton_scan_op->getResult(0).getType())
                            .getShape();

    SmallVector<Value> tensor_outputs =
        CloneBlock(rewriter, op.getLoc(), op.getBody().front(),
                   init_and_results, result_shape);
    tensor_outputs.truncate(op.getInputs().size());
    return tensor_outputs;
  }

  // Returns the last element that the scan produces along `axis`, which is the
  // element at index 0 for reverse scans and at the last index otherwise,
  // keeping `axis` as a unit dimension.
  //
  // `tt.scan` does not return the final carry, and extracting it with a
  // `tt.gather` would write the entire tile to shared memory (see
  // GatherLoweringHelper::getScratchSizeInBytes()). Instead, mask all other
  // elements to zero and combine them with an `or` reduction over the bitcast
  // integer values. Zero is the neutral element of `or`, so the reduction
  // returns the single unmasked element, and because `or` is idempotent it does
  // so no matter in which order and how often a layout combines the elements.
  // PyTorch inductor uses the same approach (see triton_helpers.select_one).
  static Value ExtractCarry(Value value, int32_t axis, bool is_reverse,
                            mlir::Location loc,
                            mlir::PatternRewriter& rewriter) {
    auto type = mlir::cast<mlir::RankedTensorType>(value.getType());
    mlir::Type element_type = type.getElementType();
    mlir::Type int_type =
        rewriter.getIntegerType(element_type.getIntOrFloatBitWidth());

    int32_t index =
        is_reverse ? 0 : static_cast<int32_t>(type.getDimSize(axis) - 1);
    Value iota = CreateIota(type, axis, loc, rewriter);
    Value indices = mlir::arith::ConstantOp::create(
        rewriter, loc,
        mlir::DenseElementsAttr::get(
            mlir::cast<mlir::ShapedType>(iota.getType()), index));
    Value mask = mlir::arith::CmpIOp::create(
        rewriter, loc, mlir::arith::CmpIPredicate::eq, iota, indices);

    mlir::RankedTensorType int_tensor_type = type.clone(int_type);
    if (int_type != element_type) {
      value = ttir::BitcastOp::create(rewriter, loc, int_tensor_type, value);
    }
    Value zero = mlir::arith::ConstantOp::create(
        rewriter, loc, rewriter.getZeroAttr(int_tensor_type));
    Value masked =
        mlir::arith::SelectOp::create(rewriter, loc, mask, value, zero);

    // `tt.reduce` drops the reduced dimension and returns a scalar for rank-1
    // inputs.
    SmallVector<int64_t> reduced_shape(type.getShape());
    reduced_shape.erase(reduced_shape.begin() + axis);
    mlir::Type reduced_type =
        reduced_shape.empty()
            ? int_type
            : mlir::RankedTensorType::get(reduced_shape, int_type);
    auto reduce_op =
        ttir::ReduceOp::create(rewriter, loc, reduced_type, masked, axis,
                               ttir::InThreadReductionAttr{});
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      mlir::Block* block = rewriter.createBlock(
          &reduce_op.getCombineOp(), reduce_op.getCombineOp().begin(),
          {int_type, int_type}, {loc, loc});
      Value combined = mlir::arith::OrIOp::create(
          rewriter, loc, block->getArgument(0), block->getArgument(1));
      ttir::ReduceReturnOp::create(rewriter, loc, combined);
    }

    // Restore the scan dimension as a unit dimension.
    SmallVector<int64_t> carry_shape(type.getShape());
    carry_shape[axis] = 1;
    Value carry = reduce_op.getResult().front();
    if (reduced_shape.empty()) {
      carry = ttir::SplatOp::create(
          rewriter, loc, mlir::RankedTensorType::get(carry_shape, int_type),
          carry);
    } else {
      carry = ttir::ExpandDimsOp::create(rewriter, loc, carry, axis);
    }
    if (int_type != element_type) {
      carry = ttir::BitcastOp::create(
          rewriter, loc, mlir::RankedTensorType::get(carry_shape, element_type),
          carry);
    }
    return carry;
  }

  static SmallVector<Value> ExtractCarries(::xla::xtile::ScanOp op,
                                           ArrayRef<Value> outputs,
                                           mlir::PatternRewriter& rewriter) {
    return llvm::map_to_vector(outputs, [&](Value output) {
      return ExtractCarry(output, op.getDimension(), op.getIsReverse(),
                          op.getLoc(), rewriter);
    });
  }

  mlir::LogicalResult matchAndRewrite(
      ::xla::xtile::ScanOp op, mlir::PatternRewriter& rewriter) const override {
    // `xtile.scan` verifies that the inits and carries keep the scan dimension
    // as a unit dimension, which the lowering below relies on.
    ttir::ScanOp triton_scan_op = CreateTritonScan(op, rewriter);

    rewriter.setInsertionPointAfter(triton_scan_op);

    SmallVector<Value> results = FoldInitValues(op, triton_scan_op, rewriter);
    SmallVector<Value> carries = ExtractCarries(op, results, rewriter);
    results.append(carries.begin(), carries.end());

    rewriter.replaceOp(op, results);
    return mlir::success();
  }
};

// Lowers `xtile.topk` to a selection over integer keys: `k` rounds of a row
// maximum, or a bitonic top-k. The key of an element is `hi << 32 | lo`, with
// `hi` the F32 bits mapped so that unsigned order is the total order of the
// values, and `lo = 0xFFFFFFFF - col` so that among equal values the lower
// column wins. BF16 values are widened to F32 bits, which is exact and keeps
// the order; the lower half of their `hi` is then all zeros or all ones, so
// for rows of at most 2^15 elements the 32-bit key `hi & 0xFFFF0000 | lo` with
// `lo = 0xFFFF - col` orders them the same with half the key width.
class LowerTopK : public mlir::OpRewritePattern<::xla::xtile::TopKOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      ::xla::xtile::TopKOp op, mlir::PatternRewriter& rewriter) const override {
    mlir::Location loc = op.getLoc();
    auto input_type =
        mlir::cast<mlir::RankedTensorType>(op.getInput().getType());
    auto values_type =
        mlir::cast<mlir::RankedTensorType>(op.getValues().getType());
    const int32_t axis = input_type.getRank() - 1;
    mlir::Type i32_type = rewriter.getI32Type();
    mlir::Type i64_type = rewriter.getI64Type();
    // With columns below 2^15, `lo` and thus every key is nonzero, which
    // RoundsTopK relies on.
    const bool keys32 = values_type.getElementType().isBF16() &&
                        input_type.getShape().back() <= (int64_t{1} << 15);
    mlir::Type key_type = keys32 ? i32_type : i64_type;
    mlir::RankedTensorType keys_type = input_type.clone(key_type);
    mlir::RankedTensorType top_type = values_type.clone(key_type);

    // Pack.
    Value bits = F32Bits(op.getInput(), loc, rewriter);
    auto bits_type = mlir::cast<mlir::RankedTensorType>(bits.getType());
    Value sign = mlir::arith::ShRSIOp::create(
        rewriter, loc, bits, Const(bits_type, 31, loc, rewriter));
    Value hi = mlir::arith::XOrIOp::create(
        rewriter, loc, bits,
        mlir::arith::OrIOp::create(
            rewriter, loc, sign, Const(bits_type, 0x80000000, loc, rewriter)));
    const uint64_t lo_mask = keys32 ? 0xFFFF : 0xFFFFFFFF;
    Value lo = mlir::arith::SubIOp::create(
        rewriter, loc, Const(bits_type, lo_mask, loc, rewriter),
        CreateIota(input_type, axis, loc, rewriter));
    Value keys;
    if (keys32) {
      keys = mlir::arith::OrIOp::create(
          rewriter, loc,
          mlir::arith::AndIOp::create(
              rewriter, loc, hi, Const(bits_type, 0xFFFF0000, loc, rewriter)),
          lo);
    } else {
      keys = mlir::arith::OrIOp::create(
          rewriter, loc,
          mlir::arith::ShLIOp::create(
              rewriter, loc,
              mlir::arith::ExtUIOp::create(rewriter, loc, keys_type, hi),
              Const(keys_type, 32, loc, rewriter)),
          mlir::arith::ExtUIOp::create(rewriter, loc, keys_type, lo));
    }

    Value top =
        UseBitonicSelection(keys_type, top_type)
            ? BitonicTopK(keys, top_type, loc, rewriter)
            : RoundsTopK(keys, top_type, axis, op.getK(), loc, rewriter);

    // Unpack.
    mlir::RankedTensorType top_i32_type = top_type.clone(i32_type);
    Value top_lo, top_hi;
    if (keys32) {
      top_lo = mlir::arith::AndIOp::create(
          rewriter, loc, top, Const(top_i32_type, 0xFFFF, loc, rewriter));
      top_hi = mlir::arith::AndIOp::create(
          rewriter, loc, top, Const(top_i32_type, 0xFFFF0000, loc, rewriter));
    } else {
      top_lo = mlir::arith::TruncIOp::create(rewriter, loc, top_i32_type, top);
      top_hi = mlir::arith::TruncIOp::create(
          rewriter, loc, top_i32_type,
          mlir::arith::ShRUIOp::create(rewriter, loc, top,
                                       Const(top_type, 32, loc, rewriter)));
    }
    Value indices = mlir::arith::SubIOp::create(
        rewriter, loc, Const(top_i32_type, lo_mask, loc, rewriter), top_lo);
    // bits = hi ^ (((hi >>u 31) - 1) | 0x80000000)
    Value top_bits = mlir::arith::XOrIOp::create(
        rewriter, loc, top_hi,
        mlir::arith::OrIOp::create(
            rewriter, loc,
            mlir::arith::SubIOp::create(
                rewriter, loc,
                mlir::arith::ShRUIOp::create(
                    rewriter, loc, top_hi,
                    Const(top_i32_type, 31, loc, rewriter)),
                Const(top_i32_type, 1, loc, rewriter)),
            Const(top_i32_type, 0x80000000, loc, rewriter)));
    Value values;
    if (values_type.getElementType().isF32()) {
      values = ttir::BitcastOp::create(rewriter, loc, values_type, top_bits);
    } else {
      mlir::RankedTensorType top_i16_type =
          top_type.clone(rewriter.getI16Type());
      values = ttir::BitcastOp::create(
          rewriter, loc, values_type,
          mlir::arith::TruncIOp::create(
              rewriter, loc, top_i16_type,
              mlir::arith::ShRUIOp::create(
                  rewriter, loc, top_bits,
                  Const(top_i32_type, 16, loc, rewriter))));
    }
    rewriter.replaceOp(op, {values, indices});
    return mlir::success();
  }

 private:
  // The rounds grow linearly with `k`, the bitonic steps with log2(n) *
  // log2(k). On MI350 the bitonic selection is faster from a `k` tile of 16 on;
  // below that the two are within about 15% either way. BitonicTopK needs the
  // `k` tile to be no wider than the row.
  static bool UseBitonicSelection(mlir::RankedTensorType keys_type,
                                  mlir::RankedTensorType top_type) {
    const int64_t block_n = keys_type.getShape().back();
    const int64_t block_k = top_type.getShape().back();
    return block_k >= ::xla::gpu::TritonTopKConfig::kMinBitonicTileK &&
           block_k <= block_n;
  }

  // Round j moves the largest remaining key of each row to column j and
  // replaces it by 0, which is below every key. Keys within a row are
  // distinct, so each round removes exactly one element per row.
  static Value RoundsTopK(Value keys, mlir::RankedTensorType top_type,
                          int32_t axis, int64_t k, mlir::Location loc,
                          mlir::PatternRewriter& rewriter) {
    auto keys_type = mlir::cast<mlir::RankedTensorType>(keys.getType());
    Value top_columns = CreateIota(top_type, axis, loc, rewriter);
    auto loop = mlir::scf::ForOp::create(
        rewriter, loc, mlir::arith::ConstantIntOp::create(rewriter, loc, 0, 32),
        mlir::arith::ConstantIntOp::create(rewriter, loc, k, 32),
        mlir::arith::ConstantIntOp::create(rewriter, loc, 1, 32),
        mlir::ValueRange{keys, Const(top_type, 0, loc, rewriter)});
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(loop.getBody());
    Value round = loop.getInductionVar();
    Value cur_keys = loop.getRegionIterArgs()[0];
    Value cur_top = loop.getRegionIterArgs()[1];
    Value row_max = RowMax(cur_keys, axis, loc, rewriter);
    Value is_max = mlir::arith::CmpIOp::create(
        rewriter, loc, mlir::arith::CmpIPredicate::eq, cur_keys,
        ttir::BroadcastOp::create(rewriter, loc, keys_type, row_max));
    Value next_keys = mlir::arith::SelectOp::create(
        rewriter, loc, is_max, Const(keys_type, 0, loc, rewriter), cur_keys);
    Value is_round_column = mlir::arith::CmpIOp::create(
        rewriter, loc, mlir::arith::CmpIPredicate::eq, top_columns,
        ttir::SplatOp::create(rewriter, loc, top_columns.getType(), round));
    Value next_top = mlir::arith::SelectOp::create(
        rewriter, loc, is_round_column,
        ttir::BroadcastOp::create(rewriter, loc, top_type, row_max), cur_top);
    mlir::scf::YieldOp::create(rewriter, loc,
                               mlir::ValueRange{next_keys, next_top});
    return loop.getResult(1);
  }

  // The bitonic top-k of Triton's tl.topk
  // (https://www.doc.ic.ac.uk/~hlgr/pdfs/MassivelyParallelTopK.pdf), with the
  // same result as RoundsTopK. The tile is viewed as a hypercube [2, ..., 2]
  // whose innermost dimensions are the positions within a row. Groups of
  // `block_k` keys are sorted, alternately descending and ascending; then each
  // step keeps the larger key of each pair of groups and sorts the groups
  // again, until one group is left. All tile sizes are powers of two.
  static Value BitonicTopK(Value keys, mlir::RankedTensorType top_type,
                           mlir::Location loc,
                           mlir::PatternRewriter& rewriter) {
    auto keys_type = mlir::cast<mlir::RankedTensorType>(keys.getType());
    const int64_t log_n = Log2(keys_type.getShape().back());
    const int64_t log_k = Log2(top_type.getShape().back());
    if (log_k == 0) {
      return RowMax(keys, keys_type.getRank() - 1, loc, rewriter);
    }
    Value cube = ttir::ReshapeOp::create(
        rewriter, loc,
        SmallVector<int64_t>(Log2(keys_type.getNumElements()), 2), keys);
    for (int64_t stage = 1; stage <= log_k; ++stage) {
      cube = BitonicMerge(cube, stage, /*descending=*/stage == log_n, loc,
                          rewriter);
    }
    for (int64_t i = log_k + 1; i <= log_n; ++i) {
      cube = ReduceAlong<mlir::arith::MaxUIOp>(cube, Rank(cube) - 1 - log_k,
                                               loc, rewriter);
      cube =
          BitonicMerge(cube, log_k, /*descending=*/i == log_n, loc, rewriter);
    }
    return ttir::ReshapeOp::create(rewriter, loc, top_type.getShape(), cube);
  }

  // Sorts the groups of 2^stage keys along the innermost `stage` dimensions of
  // the hypercube `cube`: all descending, or alternately descending and
  // ascending by the next dimension. Each group must be bitonic.
  static Value BitonicMerge(Value cube, int64_t stage, bool descending,
                            mlir::Location loc,
                            mlir::PatternRewriter& rewriter) {
    auto type = mlir::cast<mlir::RankedTensorType>(cube.getType());
    Value flip = descending
                     ? Const(type.clone(rewriter.getI1Type()), 1, loc, rewriter)
                     : Indicator(type, stage, loc, rewriter);
    for (int64_t i = stage - 1; i >= 0; --i) {
      cube = CompareAndSwap(cube, flip, i, loc, rewriter);
    }
    return cube;
  }

  // Orders each pair of keys along the `i`-th innermost dimension of `cube`:
  // the larger key goes to the right where `flip` is false, to the left where
  // it is true.
  static Value CompareAndSwap(Value cube, Value flip, int64_t i,
                              mlir::Location loc,
                              mlir::PatternRewriter& rewriter) {
    auto type = mlir::cast<mlir::RankedTensorType>(cube.getType());
    const int64_t axis = type.getRank() - 1 - i;
    // a ^ (a ^ b) = b: the xor of each pair gives every key its partner.
    Value pair_xor =
        ReduceAlong<mlir::arith::XOrIOp>(cube, axis, loc, rewriter);
    pair_xor =
        type.getRank() == 1
            ? ttir::SplatOp::create(rewriter, loc, type, pair_xor).getResult()
            : ttir::BroadcastOp::create(
                  rewriter, loc, type,
                  ttir::ExpandDimsOp::create(rewriter, loc, pair_xor, axis))
                  .getResult();
    Value partner = mlir::arith::XOrIOp::create(rewriter, loc, cube, pair_xor);
    Value is_larger = mlir::arith::CmpIOp::create(
        rewriter, loc, mlir::arith::CmpIPredicate::ugt, cube, partner);
    Value take_partner = mlir::arith::XOrIOp::create(
        rewriter, loc, is_larger,
        mlir::arith::XOrIOp::create(rewriter, loc, flip,
                                    Indicator(type, i, loc, rewriter)));
    return mlir::arith::SelectOp::create(rewriter, loc, take_partner, partner,
                                         cube);
  }

  // An i1 tensor of the shape of the hypercube `type` that is true at the
  // right position of the `j`-th innermost dimension.
  static Value Indicator(mlir::RankedTensorType type, int64_t j,
                         mlir::Location loc, mlir::PatternRewriter& rewriter) {
    mlir::Type i32_type = rewriter.getI32Type();
    Value is_right = mlir::arith::CmpIOp::create(
        rewriter, loc, mlir::arith::CmpIPredicate::eq,
        ttir::MakeRangeOp::create(rewriter, loc,
                                  mlir::RankedTensorType::get({2}, i32_type),
                                  /*start=*/0, /*end=*/2),
        Const(mlir::RankedTensorType::get({2}, i32_type), 1, loc, rewriter));
    SmallVector<int64_t> pair_shape(type.getRank(), 1);
    pair_shape[type.getRank() - 1 - j] = 2;
    return ttir::BroadcastOp::create(
        rewriter, loc, type.clone(rewriter.getI1Type()),
        ttir::ReshapeOp::create(rewriter, loc, pair_shape, is_right));
  }

  // Reduces `x` along `axis` with `CombineOp`, removing the dimension; a rank
  // 1 `x` gives a scalar.
  template <typename CombineOp>
  static Value ReduceAlong(Value x, int64_t axis, mlir::Location loc,
                           mlir::PatternRewriter& rewriter) {
    auto type = mlir::cast<mlir::RankedTensorType>(x.getType());
    mlir::Type element_type = type.getElementType();
    SmallVector<int64_t> shape(type.getShape());
    shape.erase(shape.begin() + axis);
    mlir::Type result_type =
        shape.empty() ? element_type
                      : mlir::RankedTensorType::get(shape, element_type);
    auto reduce_op = ttir::ReduceOp::create(rewriter, loc, result_type, x, axis,
                                            ttir::InThreadReductionAttr{});
    mlir::OpBuilder::InsertionGuard guard(rewriter);
    mlir::Block* block = rewriter.createBlock(
        &reduce_op.getCombineOp(), reduce_op.getCombineOp().begin(),
        {element_type, element_type}, {loc, loc});
    ttir::ReduceReturnOp::create(
        rewriter, loc,
        mlir::ValueRange{CombineOp::create(rewriter, loc, block->getArgument(0),
                                           block->getArgument(1))});
    return reduce_op.getResult().front();
  }

  static int64_t Rank(Value x) {
    return mlir::cast<mlir::RankedTensorType>(x.getType()).getRank();
  }

  // log2 of a power of two.
  static int64_t Log2(int64_t x) {
    return llvm::Log2_64(static_cast<uint64_t>(x));
  }

  // A tensor of `type` filled with `value`, taken modulo 2^width.
  static Value Const(mlir::RankedTensorType type, uint64_t value,
                     mlir::Location loc, mlir::PatternRewriter& rewriter) {
    mlir::Attribute element = rewriter.getIntegerAttr(
        type.getElementType(),
        llvm::APInt(type.getElementTypeBitWidth(), value, /*isSigned=*/false,
                    /*implicitTrunc=*/true));
    return mlir::arith::ConstantOp::create(
        rewriter, loc, mlir::DenseElementsAttr::get(type, element));
  }

  // The F32 bit pattern of each element of `x` (F32 or BF16), as i32.
  static Value F32Bits(Value x, mlir::Location loc,
                       mlir::PatternRewriter& rewriter) {
    auto type = mlir::cast<mlir::RankedTensorType>(x.getType());
    mlir::RankedTensorType i32_type = type.clone(rewriter.getI32Type());
    if (type.getElementType().isF32()) {
      return ttir::BitcastOp::create(rewriter, loc, i32_type, x);
    }
    Value bf16_bits = ttir::BitcastOp::create(
        rewriter, loc, type.clone(rewriter.getI16Type()), x);
    return mlir::arith::ShLIOp::create(
        rewriter, loc,
        mlir::arith::ExtUIOp::create(rewriter, loc, i32_type, bf16_bits),
        Const(i32_type, 16, loc, rewriter));
  }

  // The unsigned maximum of `keys` along `axis`, kept as a unit dimension.
  static Value RowMax(Value keys, int32_t axis, mlir::Location loc,
                      mlir::PatternRewriter& rewriter) {
    auto type = mlir::cast<mlir::RankedTensorType>(keys.getType());
    mlir::Type element_type = type.getElementType();
    SmallVector<int64_t> reduced_shape(type.getShape());
    reduced_shape.erase(reduced_shape.begin() + axis);
    mlir::Type reduced_type =
        reduced_shape.empty()
            ? element_type
            : mlir::RankedTensorType::get(reduced_shape, element_type);
    auto reduce_op = ttir::ReduceOp::create(
        rewriter, loc, reduced_type, keys, axis, ttir::InThreadReductionAttr{});
    {
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      mlir::Block* block = rewriter.createBlock(
          &reduce_op.getCombineOp(), reduce_op.getCombineOp().begin(),
          {element_type, element_type}, {loc, loc});
      Value max = mlir::arith::MaxUIOp::create(
          rewriter, loc, block->getArgument(0), block->getArgument(1));
      ttir::ReduceReturnOp::create(rewriter, loc, max);
    }
    SmallVector<int64_t> max_shape(type.getShape());
    max_shape[axis] = 1;
    Value max = reduce_op.getResult().front();
    if (reduced_shape.empty()) {
      return ttir::SplatOp::create(
          rewriter, loc, mlir::RankedTensorType::get(max_shape, element_type),
          max);
    }
    return ttir::ExpandDimsOp::create(rewriter, loc, max, axis);
  }
};

// Triton ranges and the bitonic reshape require power-of-two physical tiles.
// Check the tile shapes, not the logical k, which can be smaller than its tile.
mlir::WalkResult CheckTopKTileShapes(::xla::xtile::TopKOp op) {
  auto valid = [](mlir::Value value) {
    auto type = mlir::cast<mlir::RankedTensorType>(value.getType());
    return llvm::all_of(type.getShape(), [](int64_t dim) {
      return dim > 0 && llvm::isPowerOf2_64(dim);
    });
  };
  // The XTile verifier checks that values and indices have the same shape.
  if (!valid(op.getInput()) || !valid(op.getValues())) {
    op.emitOpError(
        "requires static, positive power-of-two tile dimensions "
        "for Triton lowering");
    return mlir::WalkResult::interrupt();
  }
  return mlir::WalkResult::advance();
}

class XTileLowerToTritonPass
    : public impl::XTileLowerToTritonPassBase<XTileLowerToTritonPass> {
 public:
  void runOnOperation() override {
    if (getOperation().walk(&CheckTopKTileShapes).wasInterrupted()) {
      return signalPassFailure();
    }
    mlir::MLIRContext* mlir_context = &getContext();
    mlir::RewritePatternSet patterns(mlir_context);
    patterns.add<CanonicalizeDotScaled, LowerDotScaled, LowerReshape, LowerScan,
                 LowerTopK, LowerTranspose>(mlir_context);
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      return signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace mlir::triton::xla
