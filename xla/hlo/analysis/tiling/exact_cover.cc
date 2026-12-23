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

#include "xla/hlo/analysis/tiling/exact_cover.h"

#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "xla/hlo/analysis/indexing/indexing_map.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape.h"

namespace xla {
namespace {

constexpr int64_t kMaxSafeConstantAbs = int64_t{1} << 61;

struct PeerBufferPartition {
  int64_t output_dim;
  TiledDimId replica_dim;
};

struct OffsetTerm {
  VariableID var;
  int64_t coeff;
};

struct DecomposedOffset {
  SymbolicExpr canonical_offset;
  llvm::SmallVector<OffsetTerm, 4> terms;
};

bool IsScheduledDimension(const TilingSpace::DimensionInfo& dim,
                          std::optional<PeerBufferPartition> partition) {
  switch (dim.type) {
    case TilingSpace::DimensionSemantics::kParallel:
      return true;
    case TilingSpace::DimensionSemantics::kReplica:
      return !partition.has_value() || dim.id != partition->replica_dim;
    case TilingSpace::DimensionSemantics::kSequential:
      // Tiled scans open a loop over the scan dimension around root stores.
      return dim.hlo != nullptr && dim.hlo->opcode() == HloOpcode::kScan;
    case TilingSpace::DimensionSemantics::kWindowIndex:
      return false;
  }
  return false;
}

bool IsSafeConstant(int64_t value) {
  return value > -kMaxSafeConstantAbs && value < kMaxSafeConstantAbs;
}

bool HasSafeConstants(SymbolicExpr expr) {
  bool safe = true;
  expr.Walk([&](SymbolicExpr node) {
    if (!safe || node.GetType() != SymbolicExprType::kConstant) {
      return;
    }
    if (!IsSafeConstant(node.GetValue())) {
      safe = false;
    }
  });
  return safe;
}

bool CanScaleConstants(SymbolicExpr expr, int64_t coeff) {
  bool safe = true;
  expr.Walk([&](SymbolicExpr node) {
    if (!safe || node.GetType() != SymbolicExprType::kConstant) {
      return;
    }
    int64_t scaled = 0;
    if (llvm::MulOverflow(node.GetValue(), coeff, scaled) ||
        !IsSafeConstant(scaled)) {
      safe = false;
    }
  });
  return safe;
}

// Returns true iff `expr` is safe to canonicalize and evaluate with
// `RangeEvaluator`: non-null, all variable IDs in `[0, total_vars)`, positive
// constant divisors for `kFloorDiv`/`kMod`, no `kCeilDiv` (unsupported by
// `RangeEvaluator::ComputeExpressionRange`, which aborts with `LOG(FATAL)`),
// and all constants strictly within `(-2^61, 2^61)` (leaving headroom against
// `INT64_MIN` negation and signed 64-bit overflow during canonicalization and
// difference arithmetic).
bool IsSupportedExpr(SymbolicExpr expr, int64_t total_vars) {
  if (!expr) {
    return false;
  }
  bool supported = true;
  expr.Walk([&](SymbolicExpr node) {
    if (!supported) {
      return;
    }
    switch (node.GetType()) {
      case SymbolicExprType::kVariable: {
        const VariableID var_id = node.GetValue();
        if (var_id < 0 || var_id >= total_vars) {
          supported = false;
        }
        break;
      }
      case SymbolicExprType::kConstant: {
        if (!IsSafeConstant(node.GetValue())) {
          supported = false;
        }
        break;
      }
      case SymbolicExprType::kCeilDiv:
        supported = false;
        break;
      case SymbolicExprType::kFloorDiv:
      case SymbolicExprType::kMod: {
        SymbolicExpr rhs = node.GetRHS();
        if (rhs.GetType() != SymbolicExprType::kConstant ||
            rhs.GetValue() <= 0) {
          supported = false;
        }
        break;
      }
      case SymbolicExprType::kAdd:
      case SymbolicExprType::kMul:
      case SymbolicExprType::kMin:
      case SymbolicExprType::kMax:
        break;
    }
  });
  return supported;
}

// Checks that `expr` passes `IsSupportedExpr`, references no unsubstituted
// tile-size symbols (`ts_*`), references only scheduled tile indices (`tid_*`),
// and rejects runtime variables (`rt_*`) unless `allow_rt_vars` is true.
absl::Status ValidateExprVars(SymbolicExpr expr,
                              absl::Span<const TilingSpace::DimensionInfo> dims,
                              int64_t num_rt_vars,
                              std::optional<PeerBufferPartition> partition,
                              int64_t dim_index, absl::string_view expr_kind,
                              bool allow_rt_vars) {
  const int64_t num_dims = dims.size();
  const int64_t total_vars = 2 * num_dims + num_rt_vars;
  if (!IsSupportedExpr(expr, total_vars)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Output dimension ", dim_index, " has unsupported ",
                     expr_kind, " expression."));
  }

  llvm::DenseSet<VariableID> used_vars;
  expr.GetUsedVariables(used_vars);
  llvm::SmallVector<VariableID, 8> sorted_vars(used_vars.begin(),
                                               used_vars.end());
  absl::c_sort(sorted_vars);
  for (VariableID var : sorted_vars) {
    if (var >= num_dims) {
      if (var < 2 * num_dims) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Output dimension ", dim_index, " ", expr_kind,
            " references tile-size symbol ts_", var - num_dims, "."));
      }
      if (!allow_rt_vars) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Output dimension ", dim_index, " ", expr_kind,
            " references runtime variable rt_", var - 2 * num_dims, "."));
      }
      continue;
    }
    if (!IsScheduledDimension(dims[var], partition)) {
      if (partition.has_value() && dims[var].id == partition->replica_dim) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Output dimension ", dim_index, " ", expr_kind,
            " must not reference peer-buffer replica dimension tid_", var,
            "."));
      }
      return absl::InvalidArgumentError(
          absl::StrCat("Output dimension ", dim_index, " ", expr_kind,
                       " references non-scheduled dimension tid_", var, "."));
    }
  }
  return absl::OkStatus();
}

// Validates `raw_offset`, canonicalizes it, and decomposes it into a
// shift-free positive linear combination of scheduled tile indices (empty
// `terms` for constant `0`). Returns `InvalidArgumentError` on unsupported
// ops, disallowed variables, non-zero constant shifts, non-positive
// coefficients, or non-linear terms.
absl::StatusOr<DecomposedOffset> DecomposeLinearOffset(
    SymbolicExpr raw_offset, const TilingSpace& space,
    absl::Span<const TilingSpace::DimensionInfo> dims,
    std::optional<PeerBufferPartition> partition, int64_t dim_index) {
  ABSL_RETURN_IF_ERROR(ValidateExprVars(raw_offset, dims, space.num_rt_vars(),
                                        partition, dim_index, "offset",
                                        /*allow_rt_vars=*/false));

  SymbolicExpr canonical = raw_offset.Canonicalize();
  llvm::SmallVector<OffsetTerm, 4> terms;
  auto visit = [&](auto& self, SymbolicExpr expr) -> absl::Status {
    switch (expr.GetType()) {
      case SymbolicExprType::kConstant: {
        const int64_t value = expr.GetValue();
        if (value == 0) {
          return absl::OkStatus();
        }
        return absl::InvalidArgumentError(
            absl::StrCat("Output dimension ", dim_index, " offset ",
                         space.ToString(canonical),
                         " has non-zero constant shift ", value, "."));
      }
      case SymbolicExprType::kVariable:
        terms.push_back(OffsetTerm{expr.GetValue(), 1});
        return absl::OkStatus();
      case SymbolicExprType::kAdd:
        ABSL_RETURN_IF_ERROR(self(self, expr.GetLHS()));
        return self(self, expr.GetRHS());
      case SymbolicExprType::kMul: {
        SymbolicExpr lhs = expr.GetLHS();
        SymbolicExpr rhs = expr.GetRHS();
        if (rhs.GetType() != SymbolicExprType::kConstant ||
            lhs.GetType() != SymbolicExprType::kVariable) {
          return absl::InvalidArgumentError(
              absl::StrCat("Output dimension ", dim_index, " offset ",
                           space.ToString(canonical),
                           " is not a linear combination of tile indices."));
        }
        const int64_t coeff = rhs.GetValue();
        if (coeff <= 0) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Output dimension ", dim_index, " offset ",
              space.ToString(canonical), " has non-positive coefficient ",
              coeff, " for tid_", lhs.GetValue(), "."));
        }
        terms.push_back(OffsetTerm{lhs.GetValue(), coeff});
        return absl::OkStatus();
      }
      default:
        return absl::InvalidArgumentError(
            absl::StrCat("Output dimension ", dim_index, " offset ",
                         space.ToString(canonical),
                         " is not a linear combination of tile indices."));
    }
  };

  ABSL_RETURN_IF_ERROR(visit(visit, canonical));
  return DecomposedOffset{canonical, std::move(terms)};
}

// Flattens `expr` into branch expressions in `out` such that `expr == min(out)`
// across the domain. Distributes `kMin` over positive-constant `kMul` and
// `kAdd`, returning `false` if expansion would exceed `max_branches` or produce
// a constant outside `(-2^61, 2^61)`. On `false`, `out` may contain partial
// results and must be ignored by the caller.
bool CollectLinearMinBranches(SymbolicExpr expr, int max_branches,
                              llvm::SmallVectorImpl<SymbolicExpr>& out) {
  switch (expr.GetType()) {
    case SymbolicExprType::kMin:
      return CollectLinearMinBranches(expr.GetLHS(), max_branches, out) &&
             CollectLinearMinBranches(expr.GetRHS(), max_branches, out);
    case SymbolicExprType::kMul: {
      SymbolicExpr rhs = expr.GetRHS();
      if (rhs.GetType() != SymbolicExprType::kConstant || rhs.GetValue() <= 0) {
        break;
      }
      const int64_t coeff = rhs.GetValue();
      llvm::SmallVector<SymbolicExpr, 8> lhs_branches;
      if (!CollectLinearMinBranches(expr.GetLHS(), max_branches,
                                    lhs_branches)) {
        return false;
      }
      if (lhs_branches.size() <= 1) {
        break;
      }
      if (static_cast<int64_t>(out.size()) +
              static_cast<int64_t>(lhs_branches.size()) >
          max_branches) {
        return false;
      }
      for (SymbolicExpr branch : lhs_branches) {
        if (!CanScaleConstants(branch, coeff)) {
          return false;
        }
        SymbolicExpr scaled_branch = (branch * coeff).Canonicalize();
        if (!HasSafeConstants(scaled_branch)) {
          return false;
        }
        out.push_back(scaled_branch);
      }
      return true;
    }
    case SymbolicExprType::kAdd: {
      llvm::SmallVector<SymbolicExpr, 8> lhs_branches;
      llvm::SmallVector<SymbolicExpr, 8> rhs_branches;
      if (!CollectLinearMinBranches(expr.GetLHS(), max_branches,
                                    lhs_branches) ||
          !CollectLinearMinBranches(expr.GetRHS(), max_branches,
                                    rhs_branches)) {
        return false;
      }
      if (lhs_branches.size() <= 1 && rhs_branches.size() <= 1) {
        break;
      }
      if (static_cast<int64_t>(out.size()) +
              static_cast<int64_t>(lhs_branches.size()) *
                  static_cast<int64_t>(rhs_branches.size()) >
          max_branches) {
        return false;
      }
      for (SymbolicExpr lhs_branch : lhs_branches) {
        for (SymbolicExpr rhs_branch : rhs_branches) {
          SymbolicExpr sum = (lhs_branch + rhs_branch).Canonicalize();
          if (!HasSafeConstants(sum)) {
            return false;
          }
          out.push_back(sum);
        }
      }
      return true;
    }
    default:
      break;
  }
  if (static_cast<int>(out.size()) >= max_branches) {
    return false;
  }
  out.push_back(expr);
  return true;
}

// Verifies that `raw_ub` does not clip any element in
// `[canonical_offset, canonical_offset + padded_size) ∩ [0, extent)` across
// all scheduled tile indices and feasible runtime variable values.
//
// Proof stages:
// 1. Validate variables (`ts_*` and non-scheduled `tid_*` rejected; `rt_*`
//    allowed) and fast-path constant `canonical_ub >= extent`.
// 2. Simplify `canonical_ub` over concrete tile-index, tile-size, and `rt_*`
//    bounds (folding 1-tile point dimensions) and re-check the constant path.
// 3. Prove `simplified_ub` directly via `RangeEvaluator`: either its minimum is
//    `>= extent` or the minimum of `simplified_ub - (canonical_offset +
//    padded_size)` is `>= 0`.
// 4. Distribute linear `kMin` expressions into at most 8 branches with
//    `CollectLinearMinBranches` and require every branch to satisfy stage 3.
absl::Status VerifyUpperBoundNonClipping(
    const TilingSpace& space, absl::Span<const TilingSpace::DimensionInfo> dims,
    SymbolicExpr raw_ub, SymbolicExpr canonical_offset, int64_t padded_size,
    int64_t extent, std::optional<PeerBufferPartition> partition,
    int64_t dim_index) {
  const int64_t num_dims = dims.size();
  const int64_t num_rt_vars = space.num_rt_vars();
  const int64_t total_vars = 2 * num_dims + num_rt_vars;
  ABSL_RETURN_IF_ERROR(ValidateExprVars(raw_ub, dims, num_rt_vars, partition,
                                        dim_index, "upper_bound",
                                        /*allow_rt_vars=*/true));

  SymbolicExpr canonical_ub = raw_ub.Canonicalize();
  if (canonical_ub.GetType() == SymbolicExprType::kConstant) {
    if (canonical_ub.GetValue() >= extent) {
      return absl::OkStatus();
    }
    return absl::InvalidArgumentError(absl::StrCat(
        "Output dimension ", dim_index, " upper_bound ",
        canonical_ub.GetValue(), " clips output extent ", extent, "."));
  }

  IndexingMap domain_map = space.BuildIndexingMap({canonical_ub});
  domain_map.Simplify(IndexingMap::SimplifyPointDimensions::kReplace);
  if (domain_map.IsKnownEmpty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Output dimension ", dim_index, " upper_bound domain is empty."));
  }

  SymbolicExpr simplified_ub = domain_map.GetSymbolicMap().GetResult(0);
  if (simplified_ub.GetType() == SymbolicExprType::kConstant) {
    if (simplified_ub.GetValue() >= extent) {
      return absl::OkStatus();
    }
    return absl::InvalidArgumentError(absl::StrCat(
        "Output dimension ", dim_index, " upper_bound ",
        simplified_ub.GetValue(), " clips output extent ", extent, "."));
  }

  RangeEvaluator eval = domain_map.GetRangeEvaluator();
  SymbolicExpr tile_end = (canonical_offset + padded_size).Canonicalize();

  auto branch_ok = [&](SymbolicExpr branch) -> bool {
    if (branch.GetType() == SymbolicExprType::kConstant) {
      return branch.GetValue() >= extent;
    }
    if (!IsSupportedExpr(branch, total_vars)) {
      return false;
    }
    Interval range = eval.ComputeExpressionRange(branch);
    if (range.IsFeasible() && range.lower >= extent) {
      return true;
    }
    SymbolicExpr diff = (branch - tile_end).Canonicalize();
    if (IsSupportedExpr(diff, total_vars)) {
      Interval diff_range = eval.ComputeExpressionRange(diff);
      if (diff_range.IsFeasible() && diff_range.lower >= 0) {
        return true;
      }
    }
    return false;
  };

  if (branch_ok(simplified_ub)) {
    return absl::OkStatus();
  }

  llvm::SmallVector<SymbolicExpr, 8> branches;
  if (CollectLinearMinBranches(simplified_ub, /*max_branches=*/8, branches) &&
      branches.size() > 1 && absl::c_all_of(branches, branch_ok)) {
    return absl::OkStatus();
  }

  return absl::InvalidArgumentError(absl::StrCat(
      "Output dimension ", dim_index, " upper_bound ", space.ToString(raw_ub),
      " may clip an in-bounds element in [", space.ToString(canonical_offset),
      ", ", space.ToString(canonical_offset), " + ", padded_size,
      ") for extent ", extent, "."));
}

// Verifies one output dimension tile: constant positive tile size (padded up to
// a power of two for store-lane spacing), unit stride, shift-free linear offset
// with a contiguous coefficient chain covering `extent` (and matching `extent`
// exactly on a peer-buffer partitioned dimension), no reuse of tile indices
// already claimed in `var_to_output_dim`, and non-clipping `upper_bound`.
// Records each tile index claimed by `dim_index` in `var_to_output_dim`.
absl::Status VerifyDimTile(const DimTile& dt, const TilingSpace& space,
                           absl::Span<const TilingSpace::DimensionInfo> dims,
                           int64_t extent,
                           std::optional<PeerBufferPartition> partition,
                           int64_t dim_index,
                           llvm::SmallVectorImpl<int64_t>& var_to_output_dim) {
  const int64_t total_vars =
      2 * static_cast<int64_t>(dims.size()) + space.num_rt_vars();

  if (!IsSupportedExpr(dt.size, total_vars)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Output dimension ", dim_index,
                     " has unsupported tile size expression."));
  }
  std::optional<int64_t> raw_size = dt.size.TryGetConstantValue();
  if (!raw_size.has_value() || *raw_size <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Output dimension ", dim_index,
                     " tile size must be a positive constant."));
  }
  if (*raw_size > (int64_t{1} << 62)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Output dimension ", dim_index, " tile size ", *raw_size,
                     " exceeds maximum supported tile size."));
  }
  const int64_t padded_size = static_cast<int64_t>(
      llvm::PowerOf2Ceil(static_cast<uint64_t>(*raw_size)));

  if (!IsSupportedExpr(dt.stride, total_vars)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Output dimension ", dim_index,
                     " has unsupported tile stride expression."));
  }
  std::optional<int64_t> stride = dt.stride.TryGetConstantValue();
  if (!stride.has_value() || *stride != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Output dimension ", dim_index, " stride must be constant 1."));
  }

  ABSL_ASSIGN_OR_RETURN(
      DecomposedOffset decomposed,
      DecomposeLinearOffset(dt.offset, space, dims, partition, dim_index));
  for (const OffsetTerm& term : decomposed.terms) {
    if (var_to_output_dim[term.var] != -1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Tile index tid_", term.var, " is reused in output dimensions ",
          var_to_output_dim[term.var], " and ", dim_index, "."));
    }
    var_to_output_dim[term.var] = dim_index;
  }

  absl::c_sort(
      decomposed.terms, [](const OffsetTerm& lhs, const OffsetTerm& rhs) {
        return std::tie(lhs.coeff, lhs.var) < std::tie(rhs.coeff, rhs.var);
      });

  int64_t step = padded_size;
  bool step_overflowed = false;
  for (const OffsetTerm& term : decomposed.terms) {
    if (step_overflowed) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Output dimension ", dim_index, " coefficient mismatch for tid_",
          term.var, ": expected coefficient overflowed, got ", term.coeff,
          "."));
    }
    if (term.coeff != step) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Output dimension ", dim_index, " coefficient mismatch for tid_",
          term.var, ": expected ", step, ", got ", term.coeff, "."));
    }
    const int64_t num_tiles = space.GetNumTiles(dims[term.var]);
    int64_t next_step = 0;
    if (llvm::MulOverflow(step, num_tiles, next_step)) {
      step_overflowed = true;
    } else {
      step = next_step;
    }
  }

  if (partition.has_value() && dim_index == partition->output_dim) {
    if (step_overflowed) {
      return absl::InvalidArgumentError(
          absl::StrCat("Partitioned output dimension ", dim_index,
                       " grid span overflows and must equal local shard size ",
                       extent, "."));
    }
    if (step != extent) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Partitioned output dimension ", dim_index, " grid span ", step,
          " must equal local shard size ", extent, "."));
    }
  } else if (!step_overflowed && step < extent) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Output dimension ", dim_index, " is not fully covered: grid covers ",
        step, " elements, extent is ", extent, "."));
  }

  return VerifyUpperBoundNonClipping(space, dims, dt.upper_bound,
                                     decomposed.canonical_offset, padded_size,
                                     extent, partition, dim_index);
}

// Core exact-cover verifier over concrete `output_dimensions` (with local shard
// extent substituted for any `partition`). Assumes `VerifyOutputTileGrid` has
// already checked `!space.IsSymbolic()`, `!space.HasPerOutputTiles()`, and
// valid `partition` indices. Validates tile-level metadata and tiling-space
// feasibility, verifies every dimension with `VerifyDimTile`, and checks that
// every multi-tile scheduled dimension appears in some output dimension.
absl::Status VerifyOutputTileGridImpl(
    const OpTile& tile, absl::Span<const int64_t> output_dimensions,
    std::optional<PeerBufferPartition> partition) {
  const TilingSpace& space = tile.tiling_space();
  llvm::SmallVector<TilingSpace::DimensionInfo, 4> dims = space.dimensions();
  const int64_t num_dims = space.num_dimensions();

  DCHECK(!space.IsSymbolic());
  DCHECK(!space.HasPerOutputTiles());
  if (partition.has_value()) {
    DCHECK_GE(partition->output_dim, 0);
    DCHECK_LT(partition->output_dim,
              static_cast<int64_t>(output_dimensions.size()));
    DCHECK_GE(partition->replica_dim.value(), 0);
    DCHECK_LT(partition->replica_dim.value(), num_dims);
    DCHECK_EQ(dims[partition->replica_dim.value()].type,
              TilingSpace::DimensionSemantics::kReplica);
  }

  if (tile.num_replica_ids() > 0) {
    return absl::InvalidArgumentError(
        "Output tile must not carry replica_ids.");
  }
  if (!tile.constraints().empty()) {
    return absl::InvalidArgumentError(
        "Output tile with constraints is not supported by the regular grid "
        "check.");
  }
  if (tile.num_dim_tiles() != static_cast<int64_t>(output_dimensions.size())) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Output tile rank ", tile.num_dim_tiles(),
        " does not match output shape rank ", output_dimensions.size(), "."));
  }
  for (int64_t dim_index = 0;
       dim_index < static_cast<int64_t>(output_dimensions.size());
       ++dim_index) {
    if (output_dimensions[dim_index] <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Output dimension ", dim_index, " has non-positive extent ",
          output_dimensions[dim_index], "."));
    }
  }

  for (const TilingSpace::DimensionInfo& dim : dims) {
    const int64_t num_tiles = space.GetNumTiles(dim);
    if (num_tiles <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Dimension tid_", dim.id.value(), " has ", num_tiles, " tiles."));
    }
  }
  for (const TilingSpace::RTVarInfo& rt_var : space.rt_vars()) {
    if (!rt_var.bounds.IsFeasible()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Runtime variable rt_", rt_var.id, " has empty bounds."));
    }
  }

  llvm::SmallVector<int64_t, 8> var_to_output_dim(num_dims, -1);
  for (int64_t dim_index = 0;
       dim_index < static_cast<int64_t>(output_dimensions.size());
       ++dim_index) {
    ABSL_RETURN_IF_ERROR(VerifyDimTile(tile.dim_tiles()[dim_index], space, dims,
                                       output_dimensions[dim_index], partition,
                                       dim_index, var_to_output_dim));
  }

  for (const TilingSpace::DimensionInfo& dim : dims) {
    const int64_t num_tiles = space.GetNumTiles(dim);
    if (IsScheduledDimension(dim, partition) && num_tiles > 1 &&
        var_to_output_dim[dim.id.value()] == -1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Scheduled dimension tid_", dim.id.value(), " has ", num_tiles,
          " tiles but does not appear in any output dimension."));
    }
  }

  return absl::OkStatus();
}

}  // namespace

absl::Status VerifyOutputTileGrid(const OpTile& tile,
                                  const HloInstruction& root,
                                  int64_t output_index) {
  const TilingSpace& space = tile.tiling_space();
  if (space.IsSymbolic()) {
    return absl::InvalidArgumentError(
        "TilingSpace must have concrete tile sizes assigned before verifying "
        "an output tile grid.");
  }
  if (space.HasPerOutputTiles()) {
    return absl::InvalidArgumentError(
        "Per-output collective schedules (HasPerOutputTiles) are not "
        "supported.");
  }
  if (root.opcode() == HloOpcode::kTuple) {
    return absl::InvalidArgumentError(
        "Pass unwrapped tuple operands instead of a kTuple root.");
  }
  if (root.opcode() == HloOpcode::kScatter) {
    return absl::InvalidArgumentError(
        "Indirect-write scatter outputs are not supported by the regular grid "
        "check.");
  }

  if (root.shape().IsTuple()) {
    if (output_index < 0 ||
        output_index >=
            static_cast<int64_t>(root.shape().tuple_shapes().size())) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Invalid output_index ", output_index, " for tuple root with ",
          root.shape().tuple_shapes().size(), " elements."));
    }
  } else if (output_index != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Invalid output_index ", output_index, " for non-tuple root."));
  }

  const Shape& shape = GetFirstShape(&root, output_index);
  if (!shape.IsArray()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Output shape must be an array, got ", shape.ToString(), "."));
  }
  if (shape.is_dynamic()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Dynamic output shapes are not supported, got ",
                     shape.ToString(), "."));
  }

  llvm::SmallVector<int64_t, 4> extents(shape.dimensions().begin(),
                                        shape.dimensions().end());
  std::optional<PeerBufferPartition> partition;
  const int64_t dim_offset = GetResultDimensionOffset(root, output_index);
  for (int64_t d = 0; d < static_cast<int64_t>(extents.size()); ++d) {
    if (space.HasPerPeerBuffer(root, dim_offset + d)) {
      if (partition.has_value()) {
        return absl::InvalidArgumentError(
            "Multiple peer-buffer partitioned output dimensions are not "
            "supported.");
      }
      const TilingSpace::DimensionInfo& dim_info =
          space.GetDimensionInfo(root, dim_offset + d);
      const TiledDimId replica_id = dim_info.peer_dim->dim_id;
      const int64_t num_replicas =
          space.dimensions()[replica_id.value()].dimension_size;
      if (num_replicas <= 0 || extents[d] % num_replicas != 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Partitioned output dimension ", d, " extent ", extents[d],
            " is not evenly divisible by replica count ", num_replicas, "."));
      }
      extents[d] /= num_replicas;
      partition = PeerBufferPartition{d, replica_id};
    }
  }

  return VerifyOutputTileGridImpl(tile, extents, partition);
}

}  // namespace xla
