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
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/numeric/bits.h"
#include "google/protobuf/text_format.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "tsl/platform/protobuf.h"
#include "xla/backends/gpu/codegen/emitters/ir/xla_gpu_ops.h"
#include "xla/codegen/device_spec.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/transforms/atomic_rmw_utils.h"
#include "xla/codegen/emitters/transforms/lower_tensors_common.h"
#include "xla/codegen/emitters/transforms/passes.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"

namespace xla {
namespace emitters {

#define GEN_PASS_DEF_VECTORIZELOADSANDSTORESPASS
#include "xla/codegen/emitters/transforms/passes.h.inc"

namespace {

using mlir::Value;

namespace arith = ::mlir::arith;
namespace scf = mlir::scf;
namespace se = stream_executor;

uint64_t SafeAbs(int64_t v) {
  return v < 0 ? -static_cast<uint64_t>(v) : static_cast<uint64_t>(v);
}
int64_t PosConst(SymbolicExpr e) {
  return e.GetType() == SymbolicExprType::kConstant && e.GetValue() > 0
             ? e.GetValue()
             : 0;
}
int64_t PosRhs(SymbolicExpr e, SymbolicExprType ty) {
  return e.GetType() == ty ? PosConst(e.GetRHS()) : 0;
}
bool IsDivMod(SymbolicExprType ty) {
  return ty == SymbolicExprType::kMod || ty == SymbolicExprType::kFloorDiv ||
         ty == SymbolicExprType::kCeilDiv;
}
void FlattenAdd(SymbolicExpr e, llvm::SmallVectorImpl<SymbolicExpr>& out) {
  if (e.GetType() != SymbolicExprType::kAdd) {
    out.push_back(e);
    return;
  }
  FlattenAdd(e.GetLHS(), out);
  FlattenAdd(e.GetRHS(), out);
}
bool CanScale(SymbolicExpr e, int64_t s) {
  int64_t p = 0;
  SymbolicExprType ty = e.GetType();
  if (ty == SymbolicExprType::kConstant) {
    return e.GetValue() > std::numeric_limits<int64_t>::min() &&
           !llvm::MulOverflow(s, e.GetValue(), p);
  }
  if (ty == SymbolicExprType::kMul &&
      e.GetRHS().GetType() == SymbolicExprType::kConstant) {
    return e.GetRHS().GetValue() > std::numeric_limits<int64_t>::min() &&
           !llvm::MulOverflow(s, e.GetRHS().GetValue(), p) &&
           CanScale(e.GetLHS(), p);
  }
  const int64_t cs = ty == SymbolicExprType::kAdd ? s : 1;
  return !e.IsBinaryOp() ||
         ((!IsDivMod(ty) ||
           e.GetRHS().GetType() != SymbolicExprType::kConstant ||
           e.GetRHS().GetValue() != 0) &&
          CanScale(e.GetLHS(), cs) && CanScale(e.GetRHS(), cs));
}
uint64_t GetAlignmentOfRemainder(SymbolicExpr expr, SymbolicExpr dim_or_sym);

std::optional<int64_t> GetStride(SymbolicExpr expr, SymbolicExpr dim_or_sym,
                                 int64_t v) {
  if (expr.IsBinaryOp()) {
    auto lhs_stride = GetStride(expr.GetLHS(), dim_or_sym, v);
    auto rhs_stride = GetStride(expr.GetRHS(), dim_or_sym, v);
    SymbolicExprType ty = expr.GetType();
    int64_t s = 0, d = PosConst(expr.GetRHS());
    if (ty == SymbolicExprType::kAdd) {
      return lhs_stride && rhs_stride &&
                     !llvm::AddOverflow(*lhs_stride, *rhs_stride, s)
                 ? std::optional<int64_t>(s)
                 : std::nullopt;
    }
    if (IsDivMod(ty) &&
        expr.GetRHS().IsFunctionOfVariable(dim_or_sym.GetValue())) {
      return std::nullopt;
    }
    if (lhs_stride == 0 && rhs_stride == 0) {
      return 0;
    }
    return (ty == SymbolicExprType::kMod ||
            ty == SymbolicExprType::kFloorDiv) &&
                   d > 0 && d % v == 0 && lhs_stride == 1 &&
                   GetAlignmentOfRemainder(expr.GetLHS(), dim_or_sym) % v == 0
               ? std::optional<int64_t>(ty == SymbolicExprType::kMod ? 1 : 0)
               : std::nullopt;
  }
  return expr == dim_or_sym ? 1 : 0;
}

uint64_t GetAlignmentOfRemainder(SymbolicExpr expr, SymbolicExpr dim_or_sym) {
  if (expr == dim_or_sym) {
    return 0;
  }
  if (expr.GetType() == SymbolicExprType::kAdd) {
    llvm::SmallVector<SymbolicExpr, 8> ts;
    FlattenAdd(expr, ts);
    uint64_t a = 0;
    int64_t c = 0, n = 0;
    for (SymbolicExpr t : ts) {
      if (t.GetType() != SymbolicExprType::kConstant) {
        a = std::gcd(a, GetAlignmentOfRemainder(t, dim_or_sym));
      } else if (!llvm::AddOverflow(c, t.GetValue(), n)) {
        c = n;
      } else {
        a = std::gcd(
            a, std::gcd(SafeAbs(std::exchange(c, 0)), SafeAbs(t.GetValue())));
      }
    }
    return c ? std::gcd(a, SafeAbs(c)) : a;
  }
  if (expr.IsBinaryOp()) {
    auto lhs_align = GetAlignmentOfRemainder(expr.GetLHS(), dim_or_sym);
    auto rhs_align = GetAlignmentOfRemainder(expr.GetRHS(), dim_or_sym);
    SymbolicExprType ty = expr.GetType();
    if (ty == SymbolicExprType::kMul) {
      int tz = absl::countr_zero(lhs_align) + absl::countr_zero(rhs_align);
      return !lhs_align || !rhs_align
                 ? 0
                 : (lhs_align <=
                            std::numeric_limits<uint64_t>::max() / rhs_align
                        ? lhs_align * rhs_align
                        : uint64_t{1} << std::min(63, tz));
    }
    return ty == SymbolicExprType::kMin || ty == SymbolicExprType::kMax ||
                   PosRhs(expr, SymbolicExprType::kMod)
               ? std::gcd(lhs_align, rhs_align)
               : 1;
  }
  return expr.GetType() == SymbolicExprType::kConstant
             ? SafeAbs(expr.GetValue())
             : 1;
}
bool MatchesQuot(SymbolicExpr q, SymbolicExpr x, int64_t c1, SymbolicExpr iv,
                 int64_t v) {
  int64_t d = PosRhs(q, SymbolicExprType::kFloorDiv);
  if (!d || c1 % d) {
    return false;
  }
  SymbolicExpr n = q.GetLHS(), c0 = CreateSymbolicConstant(0, x.GetContext());
  if (d == c1) {
    return n == x || (CanScale(n, 1) && CanScale(x, 1) &&
                      n.Canonicalize() == x.Canonicalize());
  }
  SymbolicExpr n0 = n.Replace(iv, c0);
  return v > 1 && c1 / d >= v && CanScale(x, 1) && CanScale(n0, c1 / d) &&
         GetStride(n, iv, v) == 0 && GetStride(x, iv, v) == 1 &&
         (n0 * (c1 / d)).Canonicalize() == x.Replace(iv, c0).Canonicalize();
}
SymbolicExpr FoldMixedRadix(SymbolicExpr e, SymbolicExpr iv, int64_t v) {
  if (!e.IsBinaryOp()) {
    return e;
  }
  if (e.GetType() != SymbolicExprType::kAdd) {
    SymbolicExpr l = FoldMixedRadix(e.GetLHS(), iv, v),
                 r = FoldMixedRadix(e.GetRHS(), iv, v);
    return l == e.GetLHS() && r == e.GetRHS()
               ? e
               : CreateSymbolicBinaryOp(e.GetType(), l, r, e.GetContext());
  }
  llvm::SmallVector<SymbolicExpr, 8> ts;
  FlattenAdd(e, ts);
  bool dirty = false, step = true;
  for (SymbolicExpr& t : ts) {
    SymbolicExpr f = FoldMixedRadix(t, iv, v);
    dirty |= f != t;
    t = f;
  }
  while (step) {
    step = false;
    for (size_t i = 0; i < ts.size() && !step; ++i) {
      int64_t c1 = PosRhs(ts[i], SymbolicExprType::kMod);
      for (size_t j = 0; c1 && j < ts.size() && !step; ++j) {
        if (i == j || PosRhs(ts[j], SymbolicExprType::kMul) != c1) {
          continue;
        }
        SymbolicExpr x = ts[i].GetLHS(), q = ts[j].GetLHS();
        int64_t p = 0, c2 = PosRhs(q, SymbolicExprType::kMod);
        bool r1 = MatchesQuot(q, x, c1, iv, v);
        if (!r1 && (!c2 || llvm::MulOverflow(c1, c2, p) ||
                    !MatchesQuot(q.GetLHS(), x, c1, iv, v))) {
          continue;
        }
        ts[i] = r1 ? x : x % p;
        ts.erase(ts.begin() + j);
        step = dirty = true;
      }
    }
  }
  for (size_t i = 1; dirty && i < ts.size(); ++i) {
    ts[0] = ts[0] + ts[i];
  }
  return dirty ? ts[0] : e;
}

// Attempts to extract the vector type for the given loop. This means:
// - checks that the lower bound is 0
// - checks that the step is 1
// - checks that the upper bound is a power of 2 between 2 and 32.
// Returns a vector type with the given upper bound and the tensor's element
// type.
// All tensors are 1D after flatten-tensors pass.
mlir::VectorType GetVectorType(mlir::RankedTensorType tensor_type,
                               scf::ForOp loop) {
  if (tensor_type.getEncoding()) {
    return nullptr;
  }
  if (tensor_type.getRank() != 1) {
    return nullptr;
  }
  if (!mlir::VectorType::isValidElementType(tensor_type.getElementType())) {
    return nullptr;
  }
  if (mlir::getConstantIntValue(loop.getStep()) != 1 ||
      mlir::getConstantIntValue(loop.getLowerBound()) != 0) {
    return nullptr;
  }
  std::optional<int64_t> vector_size =
      mlir::getConstantIntValue(loop.getUpperBound());
  if (vector_size < 2 || vector_size > 32 ||
      !absl::has_single_bit(static_cast<unsigned int>(*vector_size))) {
    return nullptr;  // Unsupported vector size.
  }
  int vector_bit_width = tensor_type.getElementTypeBitWidth() * *vector_size;
  if (vector_bit_width < 8 || vector_bit_width > 256) {
    return nullptr;  // Vector size is not byte-aligned or is too large.
  }
  if (tensor_type.getShape().back() < *vector_size ||
      tensor_type.getShape().back() % *vector_size) {
    return nullptr;  // Misaligned start indices.
  }
  return mlir::VectorType::get({*vector_size}, tensor_type.getElementType());
}

// Support 2xf32 and 4xf32 vectors as described in
// https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-atom
// Support for more vector types and architectures can be added here if needed.
mlir::VectorType GetVectorTypeForAtomicRMW(mlir::RankedTensorType tensor_type,
                                           scf::ForOp loop) {
  if (tensor_type.getEncoding()) {
    return nullptr;
  }
  if (tensor_type.getRank() != 1) {
    return nullptr;
  }

  if (tensor_type.getElementType() != mlir::Float32Type::get(loop.getContext()))
    return nullptr;

  if (mlir::getConstantIntValue(loop.getStep()) != 1 ||
      mlir::getConstantIntValue(loop.getLowerBound()) != 0) {
    return nullptr;
  }

  std::optional<int> vector_size =
      mlir::getConstantIntValue(loop.getUpperBound());
  if (vector_size != 2 && vector_size != 4) {
    return nullptr;
  }

  // Misaligned start indices.
  if (tensor_type.getShape().back() < *vector_size ||
      tensor_type.getShape().back() % *vector_size) {
    return nullptr;
  }
  return mlir::VectorType::get({*vector_size}, tensor_type.getElementType());
}

std::optional<Value> GetVectorBaseIndices(Value index, scf::ForOp loop,
                                          mlir::VectorType vector_type,
                                          mlir::ImplicitLocOpBuilder& b) {
  Value induction_var = loop.getInductionVar();
  if (index == induction_var) {
    return arith::ConstantIndexOp::create(b, 0);
  }
  auto apply_indexing =
      mlir::dyn_cast_or_null<ApplyIndexingOp>(index.getDefiningOp());
  if (!apply_indexing) {
    return std::nullopt;
  }
  mlir::MLIRContext* ctx = b.getContext();
  int64_t v = vector_type.getNumElements();
  SymbolicExpr iv = CreateDimExpr(0, ctx);
  llvm::SmallVector<Value, 8> leaves;
  std::vector<IndexingMap::Variable> vars;
  llvm::DenseMap<Value, unsigned> ids;
  llvm::DenseMap<Value, std::pair<SymbolicExpr, bool>> memo;
  bool inloop = false, ok = true;
  auto out = [&](Value x) {
    return x.getParentRegion()->isProperAncestor(&loop.getBodyRegion());
  };
  using Comp = std::optional<std::pair<SymbolicExpr, bool>>;
  std::function<Comp(Value, int)> comp = [&](Value val, int d) -> Comp {
    if (auto it = memo.find(val); it != memo.end()) {
      return it->second;
    }
    auto res = mlir::cast<mlir::OpResult>(val);
    IndexingMap m =
        mlir::cast<ApplyIndexingOp>(res.getOwner()).getIndexingMap();
    ok &= !m.GetRTVarsCount() && !m.IsUndefined() && !m.IsKnownEmpty();
    int64_t nd = m.GetDimensionCount();
    llvm::SmallVector<SymbolicExpr, 8> subs;
    bool has_iv = false;
    for (auto [i, a] : llvm::enumerate(res.getOwner()->getOperands())) {
      auto p = a.getDefiningOp<ApplyIndexingOp>();
      if (a == induction_var) {
        subs.push_back(iv);
        has_iv = true;
      } else if (p && d < 8 &&
                 (!out(a) || !p.getIndexingMap().GetRTVarsCount())) {
        auto sub = comp(a, d + 1);
        if (!sub) {
          return std::nullopt;
        }
        subs.push_back(sub->first);
        has_iv |= sub->second;
        inloop |= !out(a);
      } else if (out(a)) {
        int64_t k = static_cast<int64_t>(i);
        const auto& bnd =
            k < nd ? m.GetDimensionBound(k) : m.GetSymbolBound(k - nd);
        auto [it, ins] = ids.try_emplace(a, leaves.size());
        if (ins) {
          leaves.push_back(a);
          vars.emplace_back(bnd);
        }
        vars[it->second].bounds = vars[it->second].bounds.Intersect(bnd);
        ok &= vars[it->second].bounds.IsFeasible();
        subs.push_back(CreateDimExpr(it->second + 1, ctx));
      } else {
        return std::nullopt;
      }
    }
    SymbolicExpr r = m.GetSymbolicMap().GetResult(res.getResultNumber());
    return !out(val) && !has_iv
               ? Comp{}
               : Comp(memo[val] = {r.ReplaceVariables(subs), has_iv});
  };
  auto c = comp(index, 0);
  SymbolicExpr f = c && c->second ? FoldMixedRadix(c->first, iv, v) : iv;
  if (!c || !c->second || GetStride(f, iv, v) != 1 ||
      GetAlignmentOfRemainder(f, iv) % v) {
    return std::nullopt;
  }
  if (f == c->first && !inloop && apply_indexing->getNumResults() == 1) {
    auto ops = llvm::to_vector(apply_indexing.getOperands());
    absl::c_replace(ops, induction_var,
                    Value{arith::ConstantIndexOp::create(b, 0)});
    return ApplyIndexingOp::create(b, ops, apply_indexing.getIndexingMap())
        ->getResult(0);
  }
  llvm::SmallVector<SymbolicExpr, 8> bsubs{CreateSymbolicConstant(0, ctx)};
  for (size_t i = 0; i < leaves.size(); ++i) {
    bsubs.push_back(CreateDimExpr(i, ctx));
  }
  SymbolicExpr base = f.ReplaceVariables(bsubs);
  if (!ok || !CanScale(base, 1)) {
    return std::nullopt;
  }
  IndexingMap bmap(SymbolicMap::Get(ctx, leaves.size(), 0, {base}),
                   std::move(vars), {}, {});
  bmap.Simplify();
  return ApplyIndexingOp::create(b, leaves, bmap)->getResult(0);
}

bool IsSubByteIntOrFloatType(mlir::Type type) {
  return type.isIntOrFloat() && type.getIntOrFloatBitWidth() < 8;
}

bool IsConflictFree(mlir::tensor::ExtractOp op) {
  return op.getTensor().getParentRegion()->isProperAncestor(
      op->getParentRegion());
}

struct VectorizeLoad : mlir::OpRewritePattern<mlir::tensor::ExtractOp> {
 public:
  VectorizeLoad(mlir::MLIRContext* context, const DeviceSpec& device_spec)
      : OpRewritePattern<mlir::tensor::ExtractOp>(context),
        device_spec_(device_spec) {}

  mlir::LogicalResult matchAndRewrite(
      mlir::tensor::ExtractOp op,
      mlir::PatternRewriter& rewriter) const override {
    auto loop = mlir::dyn_cast_or_null<scf::ForOp>(op->getParentOp());
    if (!loop) {
      return rewriter.notifyMatchFailure(op, "no loop found");
    }
    if (!IsConflictFree(op)) {
      return rewriter.notifyMatchFailure(op,
                                         "source may be written in the loop");
    }

    auto vector_type = GetVectorType(op.getTensor().getType(), loop);
    if (!vector_type) {
      return rewriter.notifyMatchFailure(op, "not a vectorizable loop");
    }
    // Prevent vectorization when a (possibly transitive) user of the extract op
    // truncates to a sub-byte type. The LLVM's InstCombine pass folds trunc op.
    // For example,
    // trunc (extractelement <4 x i8> %X, i64 0) to i2 ->
    // extractelement <16 x i2> (bitcast <4 x i8> %X to <16 x i2>), i64 0. The
    // sub-byte vector types are not supported in the LLVM SPIR-V backend.
    llvm::DenseSet<mlir::Operation*> visited;
    std::function<bool(mlir::Operation*)> has_sub_byte_trunc_user =
        [&](mlir::Operation* op) {
          if (!visited.insert(op).second) {
            return false;
          }
          return absl::c_any_of(op->getUsers(), [&](mlir::Operation* user) {
            auto trunc = mlir::dyn_cast<mlir::arith::TruncIOp>(user);
            if (trunc && IsSubByteIntOrFloatType(trunc.getResult().getType()))
              return true;
            return llvm::all_of(
                       user->getResultTypes(),
                       [](mlir::Type t) { return t.isIntOrFloat(); }) &&
                   has_sub_byte_trunc_user(user);
          });
        };
    auto element_type = vector_type.getElementType();
    if (device_spec_.IsIntelGpu() && (IsSubByteIntOrFloatType(element_type) ||
                                      has_sub_byte_trunc_user(op))) {
      return rewriter.notifyMatchFailure(
          op, "sub-byte types are not supported for vector loads on Intel GPU");
    }

    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    b.setInsertionPoint(loop);
    auto vector_index =
        GetVectorBaseIndices(op.getIndices().front(), loop, vector_type, b);
    if (!vector_index) {
      return rewriter.notifyMatchFailure(
          op, "the instruction does not access contiguous elements");
    }
    auto loaded_vector = mlir::vector::TransferReadOp::create(
        b, vector_type, op.getTensor(), *vector_index, /*padding=*/std::nullopt,
        llvm::ArrayRef<bool>{true});
    rewriter.replaceOpWithNewOp<mlir::vector::ExtractOp>(
        op, loaded_vector, loop.getInductionVar());
    return mlir::success();
  }

 private:
  const DeviceSpec& device_spec_;
};

// Verifies that the insertions happening in the loop can all safely be batched
// in the end.
bool IsConflictFree(mlir::Operation* op, Value destination) {
  // The insertion's only use must be the yield.
  if (!op->hasOneUse() || !mlir::isa<scf::YieldOp>(*op->user_begin())) {
    return false;
  }
  // The destination must be one of the loop's block arguments, and the
  // destination must be the argument's only use.
  auto bbarg = mlir::dyn_cast<mlir::BlockArgument>(destination);
  return bbarg && bbarg.hasOneUse() &&
         bbarg.getOwner()->getParentOp() == op->getParentOp();
}

bool IsSharedMemoryTensor(Value tensor) {
  Value root = TraceDestinationBuffer(tensor);
  return root && root.getDefiningOp<gpu::AllocateSharedOp>() != nullptr;
}

class VectorizeAtomicRMW : public mlir::OpRewritePattern<AtomicRMWOp> {
 public:
  VectorizeAtomicRMW(mlir::MLIRContext* context, const DeviceSpec& device_spec)
      : OpRewritePattern<AtomicRMWOp>(context), device_spec_(device_spec) {}
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      AtomicRMWOp op, mlir::PatternRewriter& rewriter) const override {
    if (!device_spec_.IsNvidiaGpu() ||
        !device_spec_.gpu().cuda_compute_capability().IsAtLeastHopper()) {
      return rewriter.notifyMatchFailure(
          op,
          "atomic vectorization currently only supported on Hopper or later");
    }
    if (op.getCurrentValue().getType() != op.getType().getElementType() ||
        op.getIndices().size() != 1) {
      return rewriter.notifyMatchFailure(op, "expected scalar 1D atomic_rmw");
    }
    if (IsSharedMemoryTensor(op.getInput())) {
      return rewriter.notifyMatchFailure(
          op, "vectorized atomic_rmw is only supported on global memory");
    }
    auto loop = mlir::dyn_cast_or_null<scf::ForOp>(op->getParentOp());
    if (!loop) {
      return rewriter.notifyMatchFailure(op, "no loop found");
    }

    if (!IsConflictFree(op, op.getOperand(0))) {
      return rewriter.notifyMatchFailure(op, "write may be read back by loop");
    }

    auto vector_type = GetVectorTypeForAtomicRMW(op.getType(), loop);
    if (!vector_type) {
      return rewriter.notifyMatchFailure(op, "loop is not vectorizable");
    }

    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    b.setInsertionPoint(loop);
    auto atomic_modifier_parameters = emitters::GetAtomicModifierParameters(op);
    if (!atomic_modifier_parameters.has_value() ||
        (atomic_modifier_parameters->kind != emitters::AtomicRMWKind::kFAdd &&
         atomic_modifier_parameters->kind != emitters::AtomicRMWKind::kFSub)) {
      return rewriter.notifyMatchFailure(
          op,
          "atomic modifier is not vectorizable. "
          "Currently only supporting fadd and fsub.");
    }

    auto vector_index =
        GetVectorBaseIndices(op.getIndices().front(), loop, vector_type, b);
    if (!vector_index) {
      return rewriter.notifyMatchFailure(
          op, "the instruction does not access contiguous elements");
    }

    auto init =
        arith::ConstantOp::create(b, b.getZeroAttr(vector_type)).getResult();

    auto yield_fn = [&](mlir::OpBuilder& yield_b, mlir::Location yield_loc,
                        llvm::ArrayRef<mlir::BlockArgument> bbarg) {
      auto induction_var =
          mlir::cast<scf::ForOp>(bbarg.front().getOwner()->getParentOp())
              .getInductionVar();
      Value modifier = emitters::MaterializeAtomicModifier(
          yield_b, yield_loc, atomic_modifier_parameters->modifier);
      if (atomic_modifier_parameters->kind == emitters::AtomicRMWKind::kFSub) {
        modifier = arith::NegFOp::create(yield_b, yield_loc, modifier);
      }
      auto insert_op = mlir::vector::InsertOp::create(
          yield_b, yield_loc, modifier, bbarg.front(), induction_var);
      return llvm::SmallVector<Value>{insert_op.getResult()};
    };
    int result_index = op->use_begin()->getOperandNumber();
    auto new_for = *loop.replaceWithAdditionalYields(
        rewriter, init,
        /*replaceInitOperandUsesInLoop=*/false, yield_fn);

    b.setInsertionPointAfter(new_for);
    rewriter.replaceOp(op, op->getOpOperand(0).get());

    auto filled_vector = new_for->getResults().back();
    auto new_atomic_rmw = AtomicRMWOp::create(
        b, new_for.getInits()[result_index], *vector_index, vector_type);
    mlir::ImplicitLocOpBuilder body_builder(new_atomic_rmw.getLoc(),
                                            new_atomic_rmw.getBodyBuilder());
    auto addf_op =
        arith::AddFOp::create(body_builder, body_builder.getLoc(), vector_type,
                              new_atomic_rmw.getCurrentValue(), filled_vector);
    xla::YieldOp::create(body_builder, addf_op.getResult());
    new_for->getResult(result_index)
        .replaceAllUsesWith(new_atomic_rmw.getResult());

    return mlir::success();
  }

  const DeviceSpec& device_spec_;
};

struct VectorizeStore : mlir::OpRewritePattern<mlir::tensor::InsertOp> {
 public:
  VectorizeStore(mlir::MLIRContext* context, const DeviceSpec& device_spec)
      : OpRewritePattern<mlir::tensor::InsertOp>(context),
        device_spec_(device_spec) {}

  mlir::LogicalResult matchAndRewrite(
      mlir::tensor::InsertOp op,
      mlir::PatternRewriter& rewriter) const override {
    auto loop = mlir::dyn_cast_or_null<scf::ForOp>(op->getParentOp());
    if (!loop) {
      return rewriter.notifyMatchFailure(op, "no loop found");
    }
    if (!IsConflictFree(op, op.getDest())) {
      return rewriter.notifyMatchFailure(op, "write may be read back by loop");
    }
    auto vector_type = GetVectorType(op.getDest().getType(), loop);
    if (!vector_type) {
      return rewriter.notifyMatchFailure(op, "loop is not vectorizable");
    }

    // Disable vectorization for the data types that result in sub-byte vector
    // loads and stores in the optimized LLVM IR on Intel GPUs. These
    // types are packed (e.g., 2 int4s per byte) and are currently not
    // supported in the LLVM SPIR-V backend as vector store operations.
    auto element_type = vector_type.getElementType();
    if (device_spec_.IsIntelGpu() && IsSubByteIntOrFloatType(element_type)) {
      return rewriter.notifyMatchFailure(
          op,
          "sub-byte types are not supported for vector stores on Intel GPU");
    }

    mlir::ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    b.setInsertionPoint(loop);
    auto vector_index =
        GetVectorBaseIndices(op.getIndices().front(), loop, vector_type, b);
    if (!vector_index) {
      return rewriter.notifyMatchFailure(
          op, "the instruction does not access contiguous elements");
    }

    auto init =
        arith::ConstantOp::create(b, b.getZeroAttr(vector_type)).getResult();

    auto yield_fn = [&](mlir::OpBuilder& yield_b, mlir::Location yield_loc,
                        llvm::ArrayRef<mlir::BlockArgument> bbarg) {
      auto induction_var =
          mlir::cast<scf::ForOp>(bbarg.front().getOwner()->getParentOp())
              .getInductionVar();
      auto insert_op = mlir::vector::InsertOp::create(
          yield_b, yield_loc, op.getScalar(), bbarg.front(), induction_var);
      return llvm::SmallVector<Value>{insert_op.getResult()};
    };
    int result_index = op->use_begin()->getOperandNumber();
    auto new_for = *loop.replaceWithAdditionalYields(
        rewriter, init,
        /*replaceInitOperandUsesInLoop=*/false, yield_fn);

    b.setInsertionPointAfter(new_for);
    rewriter.replaceOp(op, op.getDest());

    auto filled_vector = new_for->getResults().back();
    auto written = mlir::vector::TransferWriteOp::create(
        b, filled_vector, new_for.getInits()[result_index], *vector_index,
        llvm::ArrayRef<bool>{true});
    new_for->getResult(result_index).replaceAllUsesWith(written.getResult());

    return mlir::success();
  }

 private:
  const DeviceSpec& device_spec_;
};

struct FoldVectorInsertExtractPairs
    : mlir::OpRewritePattern<mlir::vector::InsertOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      mlir::vector::InsertOp insert,
      mlir::PatternRewriter& rewriter) const override {
    // Check that the vector is 1D and the index is dynamic.
    auto vector_type = insert.getDest().getType();
    if (vector_type.getRank() != 1 || !insert.hasDynamicPosition()) {
      return rewriter.notifyMatchFailure(insert, "the vector should be 1D");
    }
    Value index = insert.getDynamicPosition().front();

    // Check that the value that we insert is produced by a vector.extract.
    auto extract = mlir::dyn_cast_or_null<mlir::vector::ExtractOp>(
        insert.getValueToStore().getDefiningOp());
    if (!extract || !extract.hasDynamicPosition() || !extract->hasOneUse()) {
      return rewriter.notifyMatchFailure(insert,
                                         "no single-use vector.extract found");
    }
    if (extract.getSourceVectorType() != vector_type) {
      return rewriter.notifyMatchFailure(
          insert, "source and destination vector types don't match");
    }

    // Check that the insert is in the loop and is used only by the yield.
    auto loop = mlir::dyn_cast_or_null<scf::ForOp>(insert->getParentOp());
    if (!loop) {
      return rewriter.notifyMatchFailure(insert, "no scf.for loop found");
    }
    if (!IsConflictFree(insert, insert.getDest())) {
      return rewriter.notifyMatchFailure(insert,
                                         "write may be read back by loop");
    }

    // Avoid folding the vector.transfer_read from the vector-sized tensors.
    // Otherwise, the following function:
    //
    // func.func @example(%arg0: tensor<2xi4>, %arg1: tensor<2xi4>)
    //     -> tensor<2xi4> {
    //   %0 = scf.for %arg2 = %c0 to %c2 step %c1
    //       iter_args(%arg3 = %arg1) -> (tensor<2xi4>) {
    //     %extracted = tensor.extract %arg0[%arg2] : tensor<2xi4>
    //     %inserted = tensor.insert %extracted into %arg3[%arg2] : tensor<2xi4>
    //     scf.yield %inserted : tensor<2xi4>
    //   }
    //   return %0 : tensor<2xi4>
    // }
    //
    // will be folded into:
    //
    // func.func @example(%arg0: tensor<2xi4>,
    //     %arg1: tensor<2xi4>) -> tensor<2xi4> {
    //   return %arg0 : tensor<2xi4>
    // }
    // and the data won't be copied.
    auto bbarg = mlir::cast<mlir::BlockArgument>(insert.getDest());
    int64_t result_index = bbarg.getArgNumber() - 1;
    if (auto transfer_read =
            extract.getSource().getDefiningOp<mlir::vector::TransferReadOp>()) {
      if (transfer_read.getBase().getType().getNumElements() ==
          vector_type.getNumElements()) {
        return rewriter.notifyMatchFailure(
            insert,
            "do not fold the vector.transfer_read from the vector-sized "
            "tensors.");
      }
    }

    // Check that the extract and insert use the same IV.
    if (extract.getDynamicPosition().front() != index ||
        index != loop.getInductionVar()) {
      return rewriter.notifyMatchFailure(
          insert,
          "both insert and extract should use the IV of the parent loop");
    }
    // Check the loop spans the whole vector.
    if (mlir::getConstantIntValue(loop.getUpperBound()) !=
            vector_type.getDimSize(0) ||
        mlir::getConstantIntValue(loop.getStep()) != 1 ||
        mlir::getConstantIntValue(loop.getLowerBound()) != 0) {
      return rewriter.notifyMatchFailure(
          insert, "loop bounds don't match the vector type");
    }

    // Replace the loop result with the corresponding init.
    auto yield_op = loop.getBody()->getTerminator();
    rewriter.modifyOpInPlace(yield_op, [&]() {
      yield_op->setOperand(result_index, insert.getDest());
    });
    rewriter.replaceAllUsesWith(loop->getResult(result_index),
                                extract.getSource());
    return mlir::success();
  }
};

class VectorizeLoadsAndStoresPass
    : public impl::VectorizeLoadsAndStoresPassBase<
          VectorizeLoadsAndStoresPass> {
 public:
  VectorizeLoadsAndStoresPass() = default;

  explicit VectorizeLoadsAndStoresPass(
      const VectorizeLoadsAndStoresPassOptions& options)
      : VectorizeLoadsAndStoresPassBase(options) {}

  explicit VectorizeLoadsAndStoresPass(
      const se::DeviceDescription& device_description)
      : device_spec_(device_description) {}

  void runOnOperation() override {
    if (target_type_ == "gpu" && !gpu_device_info_.empty()) {
      se::GpuDeviceInfoProto device_info;
      CHECK(tsl::protobuf::TextFormat::ParseFromString(gpu_device_info_,
                                                       &device_info));
      absl::StatusOr<se::DeviceDescription> device_description =
          se::DeviceDescription::FromProto(device_info);
      CHECK_OK(device_description.status());
      *device_spec_.mutable_type() = *device_description;
    } else if (target_type_ == "cpu") {
      CHECK(gpu_device_info_.empty());
      *device_spec_.mutable_type() = CpuDeviceSpec{};
    }
    mlir::MLIRContext* mlir_context = &getContext();
    mlir::RewritePatternSet patterns(mlir_context);
    patterns.add<VectorizeLoad, VectorizeStore>(mlir_context, device_spec_);
    patterns.add<FoldVectorInsertExtractPairs>(mlir_context);
    patterns.add<VectorizeAtomicRMW>(mlir_context, device_spec_);
    AtomicRMWOp::getCanonicalizationPatterns(patterns, mlir_context);
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }

  DeviceSpec device_spec_;
};

}  // namespace

std::unique_ptr<mlir::Pass> createVectorizeLoadsAndStoresPass(
    const se::DeviceDescription& device_description) {
  return std::make_unique<VectorizeLoadsAndStoresPass>(device_description);
}

}  // namespace emitters
}  // namespace xla
