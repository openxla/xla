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

#include <cassert>
#include <cstdint>
#include <memory>  // IWYU pragma: keep
#include <utility>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ArithAttributes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"  // IWYU pragma: keep
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/codegen/intrinsic/cpp/cpp_gen_intrinsics.h"

namespace xla::cpu {

#define GEN_PASS_DECL_EXPANDFLOATOPSPASS
#define GEN_PASS_DEF_EXPANDFLOATOPSPASS
#include "xla/backends/cpu/codegen/emitters/transforms/passes.h.inc"

namespace {

namespace ma = ::mlir::arith;

// Get a constant value, if the type is a vector, splat the value to the vector
// type.
mlir::Value GetConst(mlir::ImplicitLocOpBuilder& b, mlir::Type type,
                     mlir::TypedAttr value) {
  if (auto vector_type = mlir::dyn_cast<mlir::VectorType>(type)) {
    value =
        mlir::SplatElementsAttr::get(mlir::cast<mlir::ShapedType>(type), value);
  }
  return mlir::arith::ConstantOp::create(b, type, value);
}

mlir::Value EmitBF16ToF32(mlir::Type dst_ty, mlir::Value in,
                          mlir::ImplicitLocOpBuilder& b) {
  auto get_type = [&](mlir::Type element_type) -> mlir::Type {
    if (auto vector_type = mlir::dyn_cast<mlir::VectorType>(in.getType())) {
      return vector_type.clone(element_type);
    }
    return element_type;
  };

  mlir::Type i16_type = get_type(b.getI16Type());
  mlir::Type i32_type = get_type(b.getI32Type());

  mlir::Value i16 = ma::BitcastOp::create(b, i16_type, in);
  mlir::Value i32 = ma::ExtUIOp::create(b, i32_type, i16);

  mlir::TypedAttr shift_value = b.getI32IntegerAttr(16);
  mlir::Value shift_const = GetConst(b, i32_type, shift_value);

  mlir::Value i32_shl = mlir::arith::ShLIOp::create(b, i32, shift_const);
  return ma::BitcastOp::create(b, dst_ty, i32_shl);
}

// A float intermediate can round a neighboring double to an exact BF16
// midpoint, or flush a value in the BF16 subnormal range. Pack the result
// directly, keeping explicit double -> float conversions intact.
struct RewriteF64ToBF16 : public mlir::OpRewritePattern<ma::TruncFOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      ma::TruncFOp op, mlir::PatternRewriter& rewriter) const override {
    mlir::Value src = op.getOperand();
    if (!mlir::getElementTypeOrSelf(src.getType()).isF64() ||
        !mlir::getElementTypeOrSelf(op.getType()).isBF16() ||
        (op.getRoundingmode() &&
         *op.getRoundingmode() != ma::RoundingMode::to_nearest_even)) {
      return mlir::failure();
    }
    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    auto shaped = [&](mlir::Type element) -> mlir::Type {
      if (auto vec = mlir::dyn_cast<mlir::VectorType>(src.getType())) {
        return vec.clone(element);
      }
      return element;
    };
    auto c = [&](int64_t v) {
      return GetConst(b, shaped(b.getI64Type()), b.getI64IntegerAttr(v));
    };
    using mlir::Value;
    Value bits = ma::BitcastOp::create(b, shaped(b.getI64Type()), src);
    Value sign =
        ma::AndIOp::create(b, ma::ShRUIOp::create(b, bits, c(48)), c(0x8000));
    Value mag = ma::AndIOp::create(b, bits, c(0x7fffffffffffffff));
    // Rebias a normal exponent, dropping 52 - 7 fraction bits. Adding half
    // a unit minus one plus the retained low bit rounds ties to even.
    Value normal = ma::SubIOp::create(b, mag, c(int64_t{896} << 52));
    Value lsb =
        ma::AndIOp::create(b, ma::ShRUIOp::create(b, normal, c(45)), c(1));
    Value bias = ma::AddIOp::create(b, lsb, c((int64_t{1} << 44) - 1));
    Value rounded =
        ma::ShRUIOp::create(b, ma::AddIOp::create(b, normal, bias), c(45));

    // The binary64 spacing at 2^-81 is 2^-133, one BF16 subnormal unit.
    // The low bits of this sum give the rounded magnitude, including a
    // carry to the smallest normal. All relevant inputs are normal doubles.
    Value small = ma::CmpIOp::create(b, ma::CmpIPredicate::ult, mag,
                                     c(int64_t{897} << 52));
    Value offset = GetConst(b, src.getType(), b.getF64FloatAttr(0x1p-81));
    Value magnitude = ma::BitcastOp::create(b, src.getType(), mag);
    Value sum = ma::AddFOp::create(b, magnitude, offset);
    Value units = ma::BitcastOp::create(b, shaped(b.getI64Type()), sum);
    rounded = ma::SelectOp::create(b, small, units, rounded);

    // Preserve signed infinities and the CPU signed canonical quiet NaN.
    Value nan = ma::CmpIOp::create(b, ma::CmpIPredicate::ugt, mag,
                                   c(0x7ff0000000000000));
    Value special = ma::SelectOp::create(b, nan, c(0x7fc0), c(0x7f80));
    Value large = ma::CmpIOp::create(b, ma::CmpIPredicate::ugt, mag,
                                     c((int64_t{1151} << 52) - 1));
    Value result = ma::SelectOp::create(b, large, special, rounded);
    Value word = ma::TruncIOp::create(b, shaped(b.getI16Type()),
                                      ma::OrIOp::create(b, sign, result));
    rewriter.replaceOpWithNewOp<ma::BitcastOp>(op, op.getType(), word);
    return mlir::success();
  }
};

mlir::Value EmitWideIntegerToBF16(mlir::ImplicitLocOpBuilder& b,
                                  mlir::Value input, bool is_signed,
                                  mlir::Type dst_ty) {
  using mlir::Value;
  auto shaped = [&](mlir::Type element) -> mlir::Type {
    if (auto vec = mlir::dyn_cast<mlir::VectorType>(dst_ty))
      return vec.clone(element);
    return element;
  };
  auto i32 = shaped(b.getI32Type());
  auto f32 = shaped(b.getF32Type());
  auto c = [&](int n) { return GetConst(b, i32, b.getI32IntegerAttr(n)); };
  auto ty = input.getType();
  int width = mlir::getElementTypeOrSelf(ty).getIntOrFloatBitWidth();
  auto widen = [&](Value x) -> Value {
    if (width == 32) return x;
    return ma::ExtUIOp::create(b, ty, x);
  };
  // This projection is monotone and fixes every BF16 midpoint. In the
  // unsigned upper half, the signed distance to 2^width is exact in
  // f32 at each midpoint, so adding the offset restores it exactly.
  Value fp = ma::SIToFPOp::create(b, f32, input);
  if (!is_signed) {
    Value negative =
        ma::CmpIOp::create(b, ma::CmpIPredicate::slt, input, widen(c(0)));
    Value offset =
        GetConst(b, f32, b.getF32FloatAttr(width == 32 ? 0x1p32f : 0x1p64f));
    fp = ma::SelectOp::create(b, negative, ma::AddFOp::create(b, fp, offset),
                              fp);
  }
  Value raw = ma::BitcastOp::create(b, i32, fp);
  // Only a projected midpoint can lose the original side. Elsewhere
  // adding either 0x7fff or 0x8000 produces the same high word.
  Value biased = ma::AddIOp::create(b, raw, c(0x7fff));
  auto repair = [&]() -> Value {
    // The midpoint is an odd multiple of 2^k with k = exponent - 8.
    // Projection error is below 2^k, so bit k distinguishes the
    // two sides. Subtract one to round an exact tie down for even
    // lower neighbors. Mask the shift on all other lanes.
    Value exponent = ma::ShRUIOp::create(b, raw, c(23));
    Value k = ma::AndIOp::create(b, ma::SubIOp::create(b, exponent, c(127 + 8)),
                                 c(width - 1));
    Value high = ma::ShRUIOp::create(b, raw, c(16));
    Value even = ma::AndIOp::create(b, ma::XOrIOp::create(b, high, c(1)), c(1));
    Value mag = input;
    if (is_signed) mag = mlir::math::AbsIOp::create(b, input);
    Value adjusted = ma::SubIOp::create(b, mag, widen(even));
    Value shifted = ma::ShRUIOp::create(b, adjusted, widen(k));
    if (width == 64) shifted = ma::TruncIOp::create(b, i32, shifted);
    return ma::AddIOp::create(b, biased, ma::AndIOp::create(b, shifted, c(1)));
  };
  Value result;
  if (auto vec = mlir::dyn_cast<mlir::VectorType>(dst_ty);
      vec && vec.getRank() == 1) {
    // Compare both halves at once. The high half cannot be 0x8000:
    // no integer projects to negative zero or a subnormal.
    auto halves = mlir::VectorType::get({2 * vec.getDimSize(0)}, b.getI16Type(),
                                        vec.getScalableDims());
    Value words = mlir::vector::BitCastOp::create(b, halves, raw);
    Value tie =
        ma::CmpIOp::create(b, ma::CmpIPredicate::eq, words,
                           GetConst(b, halves, b.getI16IntegerAttr(-32768)));
    Value any = mlir::vector::ReductionOp::create(
        b, mlir::vector::CombiningKind::OR, tie);
    auto branch = mlir::scf::IfOp::create(b, mlir::TypeRange{i32}, any, true);
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&branch.getThenRegion().front());
    mlir::scf::YieldOp::create(b, repair());
    b.setInsertionPointToStart(&branch.getElseRegion().front());
    mlir::scf::YieldOp::create(b, biased);
    result = branch.getResult(0);
  } else {
    result = repair();
  }
  Value word = ma::ShRUIOp::create(b, result, c(16));
  return ma::BitcastOp::create(
      b, dst_ty, ma::TruncIOp::create(b, shaped(b.getI16Type()), word));
}

template <typename Op, bool IsSigned>
struct RewriteWideIntegerToBF16 : public mlir::OpRewritePattern<Op> {
  using mlir::OpRewritePattern<Op>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      Op op, mlir::PatternRewriter& rewriter) const override {
    auto src = op.getOperand();
    auto type = mlir::getElementTypeOrSelf(src.getType());
    if (!mlir::getElementTypeOrSelf(op.getType()).isBF16() ||
        (!type.isInteger(32) && !type.isInteger(64))) {
      return mlir::failure();
    }
    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    rewriter.replaceOp(op,
                       EmitWideIntegerToBF16(b, src, IsSigned, op.getType()));
    return mlir::success();
  }
};

struct RewriteExtFPattern : public mlir::OpRewritePattern<ma::ExtFOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      ma::ExtFOp op, mlir::PatternRewriter& rewriter) const override {
    auto src = op.getOperand();
    auto dst_ty = op.getType();

    mlir::ImplicitLocOpBuilder builder(op.getLoc(), rewriter);

    if (mlir::isa<mlir::BFloat16Type>(
            mlir::getElementTypeOrSelf(src.getType())) &&
        mlir::isa<mlir::Float32Type>(mlir::getElementTypeOrSelf(dst_ty))) {
      rewriter.replaceOp(op, EmitBF16ToF32(dst_ty, src, builder));
      return mlir::success();
    }

    return rewriter.notifyMatchFailure(op, "Not bf16 -> f32");
  }
};

// Fallback lowering for expm1(x) on platforms (such as Windows) where CppGen
// bitcode intrinsics are unavailable:
// |x| > 0.5: exp(x) - 1
// |x| <= 0.5: tanh(x / 2) * (exp(x) + 1)
class RewriteExpm1Pattern : public mlir::OpRewritePattern<mlir::math::ExpM1Op> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::math::ExpM1Op op, mlir::PatternRewriter& rewriter) const override {
    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);

    mlir::Type type = op.getType();
    mlir::Type element_type = mlir::getElementTypeOrSelf(type);
    mlir::Value one = GetConst(b, type, b.getFloatAttr(element_type, 1.0));
    mlir::Value half = GetConst(b, type, b.getFloatAttr(element_type, 0.5));
    mlir::Value zero = GetConst(b, type, b.getFloatAttr(element_type, 0.0));
    mlir::Value x = op.getOperand();

    mlir::arith::FastMathFlagsAttr fastmath = op.getFastmathAttr();

    mlir::Value exp_x = mlir::math::ExpOp::create(b, x, fastmath);

    mlir::Value exp_x_minus_1 =
        mlir::arith::SubFOp::create(b, exp_x, one, fastmath);

    mlir::Value half_x = mlir::arith::MulFOp::create(b, x, half, fastmath);
    mlir::Value tanh_half_x = mlir::math::TanhOp::create(b, half_x, fastmath);
    mlir::Value exp_x_plus_1 =
        mlir::arith::AddFOp::create(b, exp_x, one, fastmath);
    mlir::Value small_result =
        mlir::arith::MulFOp::create(b, tanh_half_x, exp_x_plus_1, fastmath);

    mlir::Value abs_x = mlir::math::AbsFOp::create(b, x, fastmath);
    mlir::Value x_is_large = mlir::arith::CmpFOp::create(
        b, mlir::arith::CmpFPredicate::OGT, abs_x, half);
    mlir::Value normal_result = mlir::arith::SelectOp::create(
        b, x_is_large, exp_x_minus_1, small_result);

    // half_x can underflow resulting in zero.
    // TODO(willfroom): Do we actually need this check? tanh(0) == 0.
    mlir::Value half_x_is_zero = mlir::arith::CmpFOp::create(
        b, mlir::arith::CmpFPredicate::OEQ, half_x, zero);
    mlir::Value result =
        mlir::arith::SelectOp::create(b, half_x_is_zero, x, normal_result);

    rewriter.replaceOp(op, result);
    return mlir::success();
  }
};

class ExpandFloatOpsPass
    : public impl::ExpandFloatOpsPassBase<ExpandFloatOpsPass> {
 public:
  using ExpandFloatOpsPassBase::ExpandFloatOpsPassBase;

  void getDependentDialects(mlir::DialectRegistry& registry) const override {
    ExpandFloatOpsPassBase::getDependentDialects(registry);
    registry.insert<mlir::scf::SCFDialect, mlir::vector::VectorDialect>();
  }

  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&getContext());
    patterns.add<RewriteExtFPattern, RewriteF64ToBF16>(&getContext());
    patterns.add<RewriteWideIntegerToBF16<ma::SIToFPOp, true>,
                 RewriteWideIntegerToBF16<ma::UIToFPOp, false>>(&getContext());
    if (!xla::codegen::AreYnnpackUnaryIntrinsicsAvailable()) {
      patterns.add<RewriteExpm1Pattern>(&getContext());
    }

    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace
}  // namespace xla::cpu
