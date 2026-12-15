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
#include <memory>
#include <utility>

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::xla {

namespace mt = ::mlir::triton;

#define GEN_PASS_DEF_ROUNDF32TOTF32FORTF32DOTREWRITEPASS
#include "xla/backends/gpu/codegen/triton/transforms/passes.h.inc"

namespace {

// TF32 has 1 sign bit, 8 exponent bits (same exponent range as IEEE f32), and
// 10 explicit mantissa bits (11 significand bits including the implicit bit).
constexpr unsigned kTf32SignificandBits = 11;
// Signed integers in [-2^(W-1), 2^(W-1)-1] fit in 11 significand bits for
// W <= 12; unsigned integers in [0, 2^W-1] fit for W <= 11.
constexpr unsigned kMaxTf32ExactSignedIntBits = kTf32SignificandBits + 1;
constexpr unsigned kMaxTf32ExactUnsignedIntBits = kTf32SignificandBits;
// Lower 13 mantissa bits of an f32 value are zero when representable in TF32.
constexpr uint32_t kTf32TruncatedMantissaMask = (uint32_t{1} << 13) - 1;
constexpr int kMaxTraceDepth = 16;

Type GetElementType(Type type) {
  if (auto shaped = mlir::dyn_cast<mlir::ShapedType>(type)) {
    return shaped.getElementType();
  }
  return type;
}

bool IsFloatTypeTf32Exact(Type type) {
  auto float_type = mlir::dyn_cast<mlir::FloatType>(GetElementType(type));
  if (!float_type) {
    return false;
  }
  const llvm::fltSemantics& sem = float_type.getFloatSemantics();
  const llvm::fltSemantics& f32_sem = llvm::APFloat::IEEEsingle();
  return llvm::APFloat::semanticsPrecision(sem) <= kTf32SignificandBits &&
         llvm::APFloat::semanticsMaxExponent(sem) <=
             llvm::APFloat::semanticsMaxExponent(f32_sem) &&
         llvm::APFloat::semanticsMinExponent(sem) >=
             llvm::APFloat::semanticsMinExponent(f32_sem);
}

bool IsF32ValueTf32Exact(const llvm::APFloat& value) {
  uint32_t bits = static_cast<uint32_t>(value.bitcastToAPInt().getZExtValue());
  return (bits & kTf32TruncatedMantissaMask) == 0;
}

// Returns true if every element of `value` (of f32 element type) is already
// representable in TF32 without rounding loss (i.e., lower 13 mantissa bits are
// zero), making `cvt.rna.tf32.f32` a no-op.
bool IsTf32Exact(Value value, int depth = 0) {
  if (depth >= kMaxTraceDepth) {
    return false;
  }
  Operation* def = value.getDefiningOp();
  if (def == nullptr) {
    return false;
  }
  if (auto ext = mlir::dyn_cast<mlir::arith::ExtFOp>(def)) {
    return IsFloatTypeTf32Exact(ext.getIn().getType());
  }
  if (auto fp_to_fp = mlir::dyn_cast<mt::FpToFpOp>(def)) {
    return IsFloatTypeTf32Exact(fp_to_fp.getSrc().getType());
  }
  if (auto sitofp = mlir::dyn_cast<mlir::arith::SIToFPOp>(def)) {
    auto int_type = mlir::dyn_cast<mlir::IntegerType>(
        GetElementType(sitofp.getIn().getType()));
    return int_type && int_type.getWidth() <= kMaxTf32ExactSignedIntBits;
  }
  if (auto uitofp = mlir::dyn_cast<mlir::arith::UIToFPOp>(def)) {
    auto int_type = mlir::dyn_cast<mlir::IntegerType>(
        GetElementType(uitofp.getIn().getType()));
    return int_type && int_type.getWidth() <= kMaxTf32ExactUnsignedIntBits;
  }
  if (auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(def)) {
    if (auto float_attr =
            mlir::dyn_cast<mlir::FloatAttr>(constant.getValue())) {
      return float_attr.getType().isF32() &&
             IsF32ValueTf32Exact(float_attr.getValue());
    }
    if (auto dense =
            mlir::dyn_cast<mlir::DenseElementsAttr>(constant.getValue())) {
      return dense.isSplat() && dense.getElementType().isF32() &&
             IsF32ValueTf32Exact(dense.getSplatValue<llvm::APFloat>());
    }
    return false;
  }
  if (auto select = mlir::dyn_cast<mlir::arith::SelectOp>(def)) {
    return IsTf32Exact(select.getTrueValue(), depth + 1) &&
           IsTf32Exact(select.getFalseValue(), depth + 1);
  }
  if (mlir::isa<mt::TransOp, mt::ReshapeOp, mt::BroadcastOp, mt::ExpandDimsOp,
                mt::SplatOp, mlir::arith::NegFOp, mlir::math::AbsFOp>(def)) {
    return IsTf32Exact(def->getOperand(0), depth + 1);
  }
  return false;
}

class Tf32DotPattern : public OpRewritePattern<mt::DotOp> {
 public:
  explicit Tf32DotPattern(MLIRContext* context)
      : OpRewritePattern<mt::DotOp>(context) {}

  using OpRewritePattern<mt::DotOp>::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mt::DotOp op, PatternRewriter& rewriter) const override {
    constexpr auto kTf32ArgsRounded = "tf32_arguments_rounded";
    if (op.getInputPrecision() != mt::InputPrecision::TF32) {
      return failure();
    }
    if (!op.getA().getType().getElementType().isF32()) {
      return failure();
    }
    if (!op.getB().getType().getElementType().isF32()) {
      return failure();
    }
    if (op->hasAttr(kTf32ArgsRounded)) {
      return failure();
    }

    bool round_lhs = !IsTf32Exact(op.getA());
    bool round_rhs = !IsTf32Exact(op.getB());
    if (!round_lhs && !round_rhs) {
      return failure();
    }

    auto round_to_tf32 = [&](Value value) -> Value {
      return ElementwiseInlineAsmOp::create(
                 rewriter, op.getLoc(), value.getType(),
                 "cvt.rna.tf32.f32 $0, $1;", "=r,r",
                 /*isPure=*/true, /*pack=*/1, llvm::ArrayRef<Value>{value})
          ->getResult(0);
    };

    Value lhs = round_lhs ? round_to_tf32(op.getA()) : op.getA();
    Value rhs = round_rhs ? round_to_tf32(op.getB()) : op.getB();
    auto dot = rewriter.replaceOpWithNewOp<mt::DotOp>(
        op, op.getC().getType(), lhs, rhs, op.getC(), mt::InputPrecision::TF32,
        /*maxNumImpreciseAcc=*/0);
    dot->setAttr(kTf32ArgsRounded, rewriter.getUnitAttr());
    return success();
  }
};

struct RoundF32ToTF32ForTf32DotRewritePass
    : public impl::RoundF32ToTF32ForTf32DotRewritePassBase<
          RoundF32ToTF32ForTf32DotRewritePass> {
  void runOnOperation() override {
    auto module = getOperation();
    RewritePatternSet patterns(&getContext(),
                               std::make_unique<Tf32DotPattern>(&getContext()));
    if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace mlir::triton::xla
