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
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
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
  auto int_ty = mlir::cast<mlir::IntegerType>(
      mlir::getElementTypeOrSelf(input.getType()));
  int width = int_ty.getWidth();
  auto c = [&](int64_t n) {
    return GetConst(b, input.getType(), b.getIntegerAttr(int_ty, n));
  };
  auto zero = c(0);
  auto one = c(1);
  auto shaped = [&](mlir::Type element) -> mlir::Type {
    if (auto ty = mlir::dyn_cast<mlir::ShapedType>(dst_ty))
      return ty.clone(element);
    return element;
  };
  auto pack = [&](mlir::Value word) -> mlir::Value {
    return ma::BitcastOp::create(
        b, dst_ty, ma::TruncIOp::create(b, shaped(b.getI16Type()), word));
  };
  // Use an exactly representable intermediate. Above 2^p, where p is the
  // intermediate precision, every BF16 midpoint is a multiple of 2^(p-8).
  // This is at least twice the grid spacing G = 2^(width-p). Leave grid
  // points alone and move other integers to the odd multiple of G inside
  // the same 2G interval. This cannot create or cross a midpoint.
  const int precision = width == 32 ? 24 : 53;
  const int64_t grid = int64_t{1} << (width - precision);
  auto mag = input;
  mlir::Value negative;
  if (is_signed) {
    // Modular negation gives the unsigned magnitude even for INT_MIN.
    negative = ma::CmpIOp::create(b, ma::CmpIPredicate::slt, input, zero);
    mag = ma::SelectOp::create(b, negative, ma::SubIOp::create(b, zero, input),
                               input);
  }
  auto low = ma::AndIOp::create(b, input, c(grid - 1));
  auto discarded = ma::CmpIOp::create(b, ma::CmpIPredicate::ne, low, zero);
  auto large = ma::CmpIOp::create(b, ma::CmpIPredicate::uge, mag,
                                  c(int64_t{1} << precision));
  auto odd =
      ma::OrIOp::create(b, ma::AndIOp::create(b, input, c(-grid)), c(grid));
  auto exact = ma::SelectOp::create(b, ma::AndIOp::create(b, discarded, large),
                                    odd, input);
  auto fp_ty = width == 32 ? shaped(b.getF32Type()) : shaped(b.getF64Type());
  mlir::Value fp;
  if (is_signed) {
    fp = ma::SIToFPOp::create(b, fp_ty, exact);
  } else {
    fp = ma::UIToFPOp::create(b, fp_ty, exact);
  }
  auto bits = ma::BitcastOp::create(b, input.getType(), fp);
  const int shift = precision - 8;
  auto lsb = ma::AndIOp::create(b, ma::ShRUIOp::create(b, bits, c(shift)), one);
  auto bias = ma::AddIOp::create(b, lsb, c((int64_t{1} << (shift - 1)) - 1));
  mlir::Value rounded =
      ma::ShRUIOp::create(b, ma::AddIOp::create(b, bits, bias), c(shift));
  if (width == 64) {
    // Truncation drops the binary64 sign bit. Restore it while rebiasing
    // nonzero exponents from 1023 to 127. Zero needs no adjustment.
    mlir::Value adjust = c(-(896 << 7));
    if (is_signed) {
      adjust =
          ma::SelectOp::create(b, negative, c(0x8000 - (896 << 7)), adjust);
    }
    auto nonzero = ma::CmpIOp::create(b, ma::CmpIPredicate::ne, input, zero);
    rounded = ma::AddIOp::create(
        b, rounded, ma::SelectOp::create(b, nonzero, adjust, zero));
  }
  return pack(rounded);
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
