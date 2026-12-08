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

#include "xla/hlo/analysis/symbolic_map_converter.h"

#include <cstdint>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"

namespace xla {

namespace {

mlir::AffineExpr SymbolicExprToAffineExprImpl(
    SymbolicExpr symbolic_expr, int num_dims,
    llvm::DenseMap<SymbolicExpr, mlir::AffineExpr>& cache) {
  if (!symbolic_expr) {
    return mlir::AffineExpr();
  }
  if (auto it = cache.find(symbolic_expr); it != cache.end()) {
    return it->second;
  }
  mlir::MLIRContext* context = symbolic_expr.GetContext();
  mlir::AffineExpr result;
  switch (symbolic_expr.GetType()) {
    case SymbolicExprType::kConstant:
      result = mlir::getAffineConstantExpr(symbolic_expr.GetValue(), context);
      break;
    case SymbolicExprType::kVariable: {
      int64_t id = symbolic_expr.GetValue();
      result = id < num_dims
                   ? mlir::getAffineDimExpr(id, context)
                   : mlir::getAffineSymbolExpr(id - num_dims, context);
      break;
    }
    case SymbolicExprType::kAdd:
    case SymbolicExprType::kMul:
    case SymbolicExprType::kFloorDiv:
    case SymbolicExprType::kCeilDiv:
    case SymbolicExprType::kMod: {
      mlir::AffineExpr lhs =
          SymbolicExprToAffineExprImpl(symbolic_expr.GetLHS(), num_dims, cache);
      if (!lhs) {
        break;
      }
      mlir::AffineExpr rhs =
          SymbolicExprToAffineExprImpl(symbolic_expr.GetRHS(), num_dims, cache);
      if (!rhs) {
        break;
      }
      switch (symbolic_expr.GetType()) {
        case SymbolicExprType::kAdd:
          result = lhs + rhs;
          break;
        case SymbolicExprType::kMul:
          result = lhs * rhs;
          break;
        case SymbolicExprType::kFloorDiv:
          result = mlir::getAffineBinaryOpExpr(mlir::AffineExprKind::FloorDiv,
                                               lhs, rhs);
          break;
        case SymbolicExprType::kCeilDiv:
          result = mlir::getAffineBinaryOpExpr(mlir::AffineExprKind::CeilDiv,
                                               lhs, rhs);
          break;
        case SymbolicExprType::kMod:
          result =
              mlir::getAffineBinaryOpExpr(mlir::AffineExprKind::Mod, lhs, rhs);
          break;
        default:
          break;
      }
      break;
    }
    default:
      // kMax and kMin are not supported in mlir::AffineExpr.
      break;
  }
  cache[symbolic_expr] = result;
  return result;
}

SymbolicExpr AffineExprToSymbolicExprImpl(
    mlir::AffineExpr affine_expr, int num_dims,
    llvm::DenseMap<mlir::AffineExpr, SymbolicExpr>& cache) {
  if (!affine_expr) {
    return SymbolicExpr();
  }
  if (auto it = cache.find(affine_expr); it != cache.end()) {
    return it->second;
  }
  mlir::MLIRContext* context = affine_expr.getContext();
  SymbolicExpr result;
  switch (affine_expr.getKind()) {
    case mlir::AffineExprKind::Constant:
      result = CreateSymbolicConstant(
          mlir::cast<mlir::AffineConstantExpr>(affine_expr).getValue(),
          context);
      break;
    case mlir::AffineExprKind::DimId:
      result = CreateSymbolicVariable(
          mlir::cast<mlir::AffineDimExpr>(affine_expr).getPosition(), context);
      break;
    case mlir::AffineExprKind::SymbolId:
      result = CreateSymbolicVariable(
          mlir::cast<mlir::AffineSymbolExpr>(affine_expr).getPosition() +
              num_dims,
          context);
      break;
    case mlir::AffineExprKind::Add: {
      auto bin_op = mlir::cast<mlir::AffineBinaryOpExpr>(affine_expr);
      result = AffineExprToSymbolicExprImpl(bin_op.getLHS(), num_dims, cache) +
               AffineExprToSymbolicExprImpl(bin_op.getRHS(), num_dims, cache);
      break;
    }
    case mlir::AffineExprKind::Mul: {
      auto bin_op = mlir::cast<mlir::AffineBinaryOpExpr>(affine_expr);
      result = AffineExprToSymbolicExprImpl(bin_op.getLHS(), num_dims, cache) *
               AffineExprToSymbolicExprImpl(bin_op.getRHS(), num_dims, cache);
      break;
    }
    case mlir::AffineExprKind::FloorDiv: {
      auto bin_op = mlir::cast<mlir::AffineBinaryOpExpr>(affine_expr);
      result = AffineExprToSymbolicExprImpl(bin_op.getLHS(), num_dims, cache)
                   .floorDiv(AffineExprToSymbolicExprImpl(bin_op.getRHS(),
                                                          num_dims, cache));
      break;
    }
    case mlir::AffineExprKind::CeilDiv: {
      auto bin_op = mlir::cast<mlir::AffineBinaryOpExpr>(affine_expr);
      result = AffineExprToSymbolicExprImpl(bin_op.getLHS(), num_dims, cache)
                   .ceilDiv(AffineExprToSymbolicExprImpl(bin_op.getRHS(),
                                                         num_dims, cache));
      break;
    }
    case mlir::AffineExprKind::Mod: {
      auto bin_op = mlir::cast<mlir::AffineBinaryOpExpr>(affine_expr);
      result = AffineExprToSymbolicExprImpl(bin_op.getLHS(), num_dims, cache) %
               AffineExprToSymbolicExprImpl(bin_op.getRHS(), num_dims, cache);
      break;
    }
  }
  cache[affine_expr] = result;
  return result;
}

}  // namespace

// Helper function to convert xla::SymbolicExpr to mlir::AffineExpr.
mlir::AffineExpr SymbolicExprToAffineExpr(SymbolicExpr symbolic_expr,
                                          int num_dims) {
  llvm::DenseMap<SymbolicExpr, mlir::AffineExpr> cache;
  return SymbolicExprToAffineExprImpl(symbolic_expr, num_dims, cache);
}

llvm::SmallVector<SymbolicExpr> AffineExprsToSymbolicExprs(
    llvm::ArrayRef<mlir::AffineExpr> affine_exprs, int num_dims) {
  llvm::SmallVector<SymbolicExpr> symbolic_exprs;
  symbolic_exprs.reserve(affine_exprs.size());
  llvm::DenseMap<mlir::AffineExpr, SymbolicExpr> cache;
  for (mlir::AffineExpr expr : affine_exprs) {
    symbolic_exprs.push_back(
        AffineExprToSymbolicExprImpl(expr, num_dims, cache));
  }
  return symbolic_exprs;
}

SymbolicExpr AffineExprToSymbolicExpr(mlir::AffineExpr affine_expr,
                                      int num_dims) {
  llvm::DenseMap<mlir::AffineExpr, SymbolicExpr> cache;
  return AffineExprToSymbolicExprImpl(affine_expr, num_dims, cache);
}

SymbolicMap AffineMapToSymbolicMap(const mlir::AffineMap& affine_map) {
  if (!affine_map) {
    return SymbolicMap();
  }
  llvm::SmallVector<SymbolicExpr> results;
  results.reserve(affine_map.getNumResults());
  int num_dims = affine_map.getNumDims();
  llvm::DenseMap<mlir::AffineExpr, SymbolicExpr> cache;
  for (mlir::AffineExpr expr : affine_map.getResults()) {
    results.push_back(AffineExprToSymbolicExprImpl(expr, num_dims, cache));
  }
  return SymbolicMap::Get(affine_map.getContext(), num_dims,
                          affine_map.getNumSymbols(), results);
}

mlir::AffineMap SymbolicMapToAffineMap(SymbolicMap symbolic_map) {
  if (!symbolic_map) {
    return mlir::AffineMap();
  }
  int num_dims = symbolic_map.GetNumDims();
  int num_symbols = symbolic_map.GetNumSymbols();
  llvm::SmallVector<mlir::AffineExpr> results;
  results.reserve(symbolic_map.GetNumResults());
  llvm::DenseMap<SymbolicExpr, mlir::AffineExpr> cache;
  for (SymbolicExpr expr : symbolic_map.GetResults()) {
    mlir::AffineExpr affine_expr =
        SymbolicExprToAffineExprImpl(expr, num_dims, cache);
    if (!affine_expr) {
      // Conversion failed.
      return mlir::AffineMap();
    }
    results.push_back(affine_expr);
  }

  return mlir::AffineMap::get(num_dims, num_symbols, results,
                              symbolic_map.GetContext());
}

llvm::MapVector<SymbolicExpr, Interval>
ConvertAffineConstraintsToSymbolicConstraints(
    const llvm::MapVector<mlir::AffineExpr, Interval>& affine_constraints,
    int num_dims) {
  llvm::MapVector<SymbolicExpr, Interval> symbolic_constraints;
  llvm::DenseMap<mlir::AffineExpr, SymbolicExpr> cache;
  for (const auto& [affine_expr, interval] : affine_constraints) {
    SymbolicExpr expr =
        AffineExprToSymbolicExprImpl(affine_expr, num_dims, cache);
    symbolic_constraints[expr] = interval;
  }
  return symbolic_constraints;
}

}  // namespace xla
