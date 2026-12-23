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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

struct DimSpec {
  int64_t size;
  TilingSpace::DimensionSemantics type =
      TilingSpace::DimensionSemantics::kParallel;
};

class ExactCoverTest : public HloHardwareIndependentTestBase {
 protected:
  ExactCoverTest()
      : dummy_hlo_(HloInstruction::CreateParameter(
            0, ShapeUtil::MakeShape(F32, {}), "dummy")) {
    RegisterSymbolicExprStorage(&mlir_context_);
  }

  SymbolicExpr Cst(int64_t value) {
    return CreateSymbolicConstant(value, &mlir_context_);
  }

  SymbolicExpr Tid(int64_t id) { return CreateDimExpr(id, &mlir_context_); }

  SymbolicExpr Ts(int64_t id, const TilingSpace& space) {
    return CreateSymbolExpr(id, space.num_dimensions(), &mlir_context_);
  }

  SymbolicExpr Rt(int64_t id, const TilingSpace& space) {
    return CreateSymbolExpr(space.num_dimensions() + id, space.num_dimensions(),
                            &mlir_context_);
  }

  absl::StatusOr<std::unique_ptr<TilingSpace>> MakeConcreteSpace(
      absl::Span<const DimSpec> dim_specs, absl::Span<const int64_t> tile_sizes,
      absl::Span<const int64_t> rt_upper_bounds = {}) {
    std::unique_ptr<TilingSpace> space = TilingSpace().Clone(&mlir_context_);
    for (int64_t i = 0; i < static_cast<int64_t>(dim_specs.size()); ++i) {
      space->AppendDimension(dummy_hlo_.get(), i, dim_specs[i].size,
                             dim_specs[i].type);
    }
    for (int64_t i = 0; i < static_cast<int64_t>(rt_upper_bounds.size()); ++i) {
      space->AppendRTVar(dummy_hlo_.get(), i, dummy_hlo_.get(),
                         rt_upper_bounds[i]);
    }
    ABSL_RETURN_IF_ERROR(space->AssignTileSizes(tile_sizes));
    return space;
  }

  std::unique_ptr<HloInstruction> MakeSyntheticRoot(
      absl::Span<const int64_t> dims) {
    return HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, dims),
                                           "root");
  }

  // Brute-force write counter over every scheduled tile ID and every padded
  // lane masked against `store_shape` (for peer buffers, shifted by
  // `rank * shard_size`). Verifies every element is written once, `upper_bound`
  // excludes no in-bounds lane, and peer-buffer ranks never write across
  // shards.
  absl::Status VerifyExactCoverByEnumeration(
      const OpTile& tile, absl::Span<const int64_t> store_shape,
      std::optional<int64_t> peer_dim = std::nullopt,
      int64_t num_replicas = 1) {
    const TilingSpace& space = tile.tiling_space();
    llvm::SmallVector<TilingSpace::DimensionInfo, 4> dims = space.dimensions();
    const int64_t rank = store_shape.size();
    int64_t total_elems = 1;
    llvm::SmallVector<int64_t, 4> strides(rank, 1);
    for (int64_t k = rank - 1; k >= 0; --k) {
      strides[k] = total_elems;
      total_elems *= store_shape[k];
    }
    const int64_t shard_size =
        peer_dim.has_value() ? store_shape[*peer_dim] / num_replicas : 0;

    llvm::SmallVector<int64_t, 4> sched_dims;
    for (const TilingSpace::DimensionInfo& dim : dims) {
      const bool is_sched =
          dim.type == TilingSpace::DimensionSemantics::kParallel ||
          (dim.type == TilingSpace::DimensionSemantics::kReplica &&
           !peer_dim.has_value()) ||
          (dim.type == TilingSpace::DimensionSemantics::kSequential &&
           dim.hlo != nullptr && dim.hlo->opcode() == HloOpcode::kScan);
      if (is_sched) {
        sched_dims.push_back(dim.id.value());
      }
    }

    std::vector<int> counts(total_elems, 0);
    std::vector<int64_t> var_values(
        2 * space.num_dimensions() + space.num_rt_vars(), 0);
    for (const TilingSpace::DimensionInfo& dim : dims) {
      var_values[space.num_dimensions() + dim.id.value()] = *dim.tile_size;
    }

    for (int64_t replica = 0; replica < num_replicas; ++replica) {
      auto enumerate_tiles = [&](auto& self_tile, int64_t idx) -> absl::Status {
        if (idx < static_cast<int64_t>(sched_dims.size())) {
          const int64_t dim_id = sched_dims[idx];
          const int64_t num_tiles = space.GetNumTiles(dims[dim_id]);
          for (int64_t t = 0; t < num_tiles; ++t) {
            var_values[dim_id] = t;
            ABSL_RETURN_IF_ERROR(self_tile(self_tile, idx + 1));
          }
          return absl::OkStatus();
        }
        llvm::SmallVector<int64_t, 4> offsets(rank);
        llvm::SmallVector<int64_t, 4> padded_sizes(rank);
        llvm::SmallVector<int64_t, 4> ubs(rank);
        for (int64_t k = 0; k < rank; ++k) {
          const DimTile& dt = tile.dim_tiles()[k];
          std::optional<int64_t> off = dt.offset.SafeEvaluate(var_values);
          std::optional<int64_t> sz = dt.size.SafeEvaluate(var_values);
          std::optional<int64_t> ub = dt.upper_bound.SafeEvaluate(var_values);
          if (!off.has_value() || !sz.has_value() || !ub.has_value()) {
            return absl::InternalError("Failed to evaluate tile expression.");
          }
          offsets[k] = *off;
          padded_sizes[k] = static_cast<int64_t>(
              llvm::PowerOf2Ceil(static_cast<uint64_t>(*sz)));
          ubs[k] = *ub;
        }
        auto enumerate_lanes = [&](auto& self_lane, int64_t d,
                                   int64_t linear_idx, bool in_store,
                                   bool in_ub) -> absl::Status {
          if (d == rank) {
            if (in_store && !in_ub) {
              return absl::InternalError("upper_bound clipped in-bounds lane.");
            }
            if (in_store) {
              ++counts[linear_idx];
            }
            return absl::OkStatus();
          }
          for (int64_t lane = 0; lane < padded_sizes[d]; ++lane) {
            const int64_t local_coord = offsets[d] + lane;
            const int64_t full_coord =
                local_coord + (peer_dim.has_value() && d == *peer_dim
                                   ? replica * shard_size
                                   : 0);
            const bool dim_in_store =
                full_coord >= 0 && full_coord < store_shape[d];
            if (peer_dim.has_value() && d == *peer_dim && dim_in_store &&
                (full_coord < replica * shard_size ||
                 full_coord >= (replica + 1) * shard_size)) {
              return absl::InternalError("Cross-shard write detected.");
            }
            ABSL_RETURN_IF_ERROR(self_lane(
                self_lane, d + 1, linear_idx + full_coord * strides[d],
                in_store && dim_in_store, in_ub && local_coord < ubs[d]));
          }
          return absl::OkStatus();
        };
        return enumerate_lanes(enumerate_lanes, 0, 0, true, true);
      };
      ABSL_RETURN_IF_ERROR(enumerate_tiles(enumerate_tiles, 0));
    }

    for (int64_t i = 0; i < total_elems; ++i) {
      if (counts[i] != 1) {
        return absl::InternalError(absl::StrCat(
            "Element ", i, " written ", counts[i], " times (expected 1)."));
      }
    }
    return absl::OkStatus();
  }

  mlir::MLIRContext mlir_context_;
  std::unique_ptr<HloInstruction> dummy_hlo_;
};

TEST_F(ExactCoverTest, AcceptsExactRegularGridAndPartialFinalTile) {
  // 2D exact grid: [8, 6] with tiles [4, 2] -> num_tiles = [2, 3].
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> exact_space,
                       MakeConcreteSpace({{8}, {6}}, {4, 2}));
  OpTile exact_tile(*exact_space,
                    {DimTile{Tid(0) * 4, Cst(4), Cst(1), Cst(8)},
                     DimTile{Tid(1) * 2, Cst(2), Cst(1), Cst(6)}});
  std::unique_ptr<HloInstruction> exact_root = MakeSyntheticRoot({8, 6});
  EXPECT_THAT(VerifyOutputTileGrid(exact_tile, *exact_root), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(exact_tile, {8, 6}), IsOk());

  // Partial final tile: extent = 10, size = 4, num_tiles = 3 (grid spans 12).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> partial_space,
                       MakeConcreteSpace({{10}}, {4}));
  OpTile partial_tile(*partial_space,
                      {DimTile{Tid(0) * 4, Cst(4), Cst(1), Cst(10)}});
  std::unique_ptr<HloInstruction> partial_root = MakeSyntheticRoot({10});
  EXPECT_THAT(VerifyOutputTileGrid(partial_tile, *partial_root), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(partial_tile, {10}), IsOk());

  // No-index dim covered by one padded tile: offset = 0, size = 5 -> padded 8
  // >= extent 7 (single-tile schedule).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> padded_space,
                       MakeConcreteSpace({{7}}, {7}));
  OpTile padded_tile(*padded_space, {DimTile{Cst(0), Cst(5), Cst(1), Cst(7)}});
  std::unique_ptr<HloInstruction> padded_root = MakeSyntheticRoot({7});
  EXPECT_THAT(VerifyOutputTileGrid(padded_tile, *padded_root), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(padded_tile, {7}), IsOk());

  // Unit tile size: bare `tid_0` offset on [4] with size = 1.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> unit_space,
                       MakeConcreteSpace({{4}}, {1}));
  OpTile unit_tile(*unit_space, {DimTile{Tid(0), Cst(1), Cst(1), Cst(4)}});
  std::unique_ptr<HloInstruction> unit_root = MakeSyntheticRoot({4});
  EXPECT_THAT(VerifyOutputTileGrid(unit_tile, *unit_root), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(unit_tile, {4}), IsOk());
}

TEST_F(ExactCoverTest, AcceptsMultiIndexDimensionInNonAscendingOrder) {
  // 1D dim extent = 11, size = 2, num_tiles = {2, 3}, offset = 6*tid_0 +
  // 2*tid_1 (coefficients are non-ascending in variable ID order).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       MakeConcreteSpace({{2}, {3}}, {1, 1}));
  OpTile tile(*space,
              {DimTile{Tid(0) * 6 + Tid(1) * 2, Cst(2), Cst(1), Cst(11)}});
  std::unique_ptr<HloInstruction> root = MakeSyntheticRoot({11});
  EXPECT_THAT(VerifyOutputTileGrid(tile, *root), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(tile, {11}), IsOk());
}

TEST_F(ExactCoverTest, AcceptsAndRejectsRankZeroScalarTiles) {
  std::unique_ptr<HloInstruction> scalar_root = MakeSyntheticRoot({});

  // Empty schedule on rank-0 scalar passes.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> empty_space,
                       MakeConcreteSpace({}, {}));
  OpTile empty_tile(*empty_space, llvm::SmallVector<DimTile>{});
  EXPECT_THAT(VerifyOutputTileGrid(empty_tile, *scalar_root), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(empty_tile, {}), IsOk());

  // Single-tile schedule on rank-0 scalar passes.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> one_tile_space,
                       MakeConcreteSpace({{4}}, {4}));
  OpTile one_tile(*one_tile_space, llvm::SmallVector<DimTile>{});
  EXPECT_THAT(VerifyOutputTileGrid(one_tile, *scalar_root), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(one_tile, {}), IsOk());

  // Multi-tile schedule on rank-0 scalar fails missing index.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> multi_tile_space,
                       MakeConcreteSpace({{8}}, {4}));
  OpTile multi_tile(*multi_tile_space, llvm::SmallVector<DimTile>{});
  EXPECT_THAT(VerifyOutputTileGrid(multi_tile, *scalar_root),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("tid_0")));
}

TEST_F(ExactCoverTest, RejectsZeroExtentsZeroTilesAndInfeasibleRtVars) {
  // extent == 0 fails.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> pos_space,
                       MakeConcreteSpace({{4}}, {4}));
  OpTile zero_extent_tile(*pos_space,
                          {DimTile{Cst(0), Cst(4), Cst(1), Cst(0)}});
  std::unique_ptr<HloInstruction> zero_root = MakeSyntheticRoot({0});
  EXPECT_THAT(VerifyOutputTileGrid(zero_extent_tile, *zero_root),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("non-positive extent")));

  // 0-tile dimension fails upfront.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> zero_tile_space,
                       MakeConcreteSpace({{0}}, {4}));
  OpTile tile_on_zero_dim(*zero_tile_space,
                          {DimTile{Cst(0), Cst(4), Cst(1), Cst(4)}});
  std::unique_ptr<HloInstruction> root4 = MakeSyntheticRoot({4});
  EXPECT_THAT(VerifyOutputTileGrid(tile_on_zero_dim, *root4),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("tid_0 has 0 tiles")));

  // Infeasible rt_var fails upfront.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> bad_rt_space,
                       MakeConcreteSpace({{4}}, {4}, /*rt_upper_bounds=*/{-1}));
  OpTile tile_on_bad_rt(*bad_rt_space,
                        {DimTile{Cst(0), Cst(4), Cst(1), Cst(4)}});
  EXPECT_THAT(VerifyOutputTileGrid(tile_on_bad_rt, *root4),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("rt_0 has empty bounds")));
}

TEST_F(ExactCoverTest, AcceptsTighterUpperBoundThatClipsNoInBoundsLane) {
  // Symbolic ub = 64*tid_0 + 64 on [128].
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space128,
                       MakeConcreteSpace({{128}}, {64}));
  OpTile tile128(*space128,
                 {DimTile{Tid(0) * 64, Cst(64), Cst(1), Tid(0) * 64 + 64}});
  std::unique_ptr<HloInstruction> root128 = MakeSyntheticRoot({128});
  EXPECT_THAT(VerifyOutputTileGrid(tile128, *root128), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(tile128, {128}), IsOk());

  // Collapse-reshape ub = min(2*tid_0 + 1, 2)*16 + 16 on [48].
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space48,
                       MakeConcreteSpace({{48}}, {16}));
  SymbolicExpr collapse_ub = (Tid(0) * 2 + 1).min(2) * 16 + 16;
  OpTile tile48(*space48, {DimTile{Tid(0) * 16, Cst(16), Cst(1), collapse_ub}});
  std::unique_ptr<HloInstruction> root48 = MakeSyntheticRoot({48});
  EXPECT_THAT(VerifyOutputTileGrid(tile48, *root48), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(tile48, {48}), IsOk());

  // Unpadded partial tile: extent = 3, size = 3 (padded 4), ub = 3.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space3,
                       MakeConcreteSpace({{3}}, {3}));
  OpTile tile3(*space3, {DimTile{Cst(0), Cst(3), Cst(1), Cst(3)}});
  std::unique_ptr<HloInstruction> root3 = MakeSyntheticRoot({3});
  EXPECT_THAT(VerifyOutputTileGrid(tile3, *root3), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(tile3, {3}), IsOk());

  // Multi-var ub = 6*tid_0 + 6 on [11] with offset 6*tid_0 + 2*tid_1 and
  // num_tiles = {2, 3}.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space11,
                       MakeConcreteSpace({{2}, {3}}, {1, 1}));
  OpTile tile11(*space11, {DimTile{Tid(0) * 6 + Tid(1) * 2, Cst(2), Cst(1),
                                   Tid(0) * 6 + 6}});
  std::unique_ptr<HloInstruction> root11 = MakeSyntheticRoot({11});
  EXPECT_THAT(VerifyOutputTileGrid(tile11, *root11), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(tile11, {11}), IsOk());

  // Multi-branch kAdd distribution on [128] with size = 16: neither min folds
  // away and the sum splits into 4 branches.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space128_16,
                       MakeConcreteSpace({{128}}, {16}));
  SymbolicExpr add_min_ub =
      (Tid(0) * 16 + 8).min(64) + (Tid(0) * 16 + 10).min(64);
  OpTile tile_add_min(*space128_16,
                      {DimTile{Tid(0) * 16, Cst(16), Cst(1), add_min_ub}});
  EXPECT_THAT(VerifyOutputTileGrid(tile_add_min, *root128), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(tile_add_min, {128}), IsOk());

  // Post-simplification constant-folded 1-tile point dimension:
  // ub = 4*tid_0 + 4 simplifies to 4 >= 4.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> point_space,
                       MakeConcreteSpace({{4}}, {4}));
  OpTile point_tile(*point_space,
                    {DimTile{Cst(0), Cst(4), Cst(1), Tid(0) * 4 + 4}});
  std::unique_ptr<HloInstruction> root4 = MakeSyntheticRoot({4});
  EXPECT_THAT(VerifyOutputTileGrid(point_tile, *root4), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(point_tile, {4}), IsOk());

  // Provably non-clipping rt_var bound: rt_0 in [0, 10] => rt_0 + 8 >= 8.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> rt_space,
                       MakeConcreteSpace({{8}}, {4}, /*rt_upper_bounds=*/{10}));
  OpTile rt_tile(*rt_space,
                 {DimTile{Tid(0) * 4, Cst(4), Cst(1), Rt(0, *rt_space) + 8}});
  std::unique_ptr<HloInstruction> root8 = MakeSyntheticRoot({8});
  EXPECT_THAT(VerifyOutputTileGrid(rt_tile, *root8), IsOk());
}

TEST_F(ExactCoverTest, RejectsUpperBoundThatClipsInBoundsLane) {
  // Constant clipping: ub = 9 on [10].
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space10,
                       MakeConcreteSpace({{10}}, {4}));
  OpTile const_clip(*space10, {DimTile{Tid(0) * 4, Cst(4), Cst(1), Cst(9)}});
  std::unique_ptr<HloInstruction> root10 = MakeSyntheticRoot({10});
  EXPECT_THAT(
      VerifyOutputTileGrid(const_clip, *root10),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("upper_bound")));

  // Symbolic clipping: ub = 4*tid_0 + 3 on [10].
  OpTile sym_clip(*space10,
                  {DimTile{Tid(0) * 4, Cst(4), Cst(1), Tid(0) * 4 + 3}});
  EXPECT_THAT(
      VerifyOutputTileGrid(sym_clip, *root10),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("upper_bound")));

  // Padded-lane clipping: extent = 4, offset = 0, size = 3 -> padded 4, ub = 3.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space4,
                       MakeConcreteSpace({{4}}, {4}));
  OpTile padded_clip(*space4, {DimTile{Cst(0), Cst(3), Cst(1), Cst(3)}});
  std::unique_ptr<HloInstruction> root4 = MakeSyntheticRoot({4});
  EXPECT_THAT(
      VerifyOutputTileGrid(padded_clip, *root4),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("upper_bound")));

  // Post-simplification constant-folded 1-tile point dimension clipping:
  // ub = 4*tid_0 + 3 simplifies to 3 < 4.
  OpTile point_clip(*space4, {DimTile{Cst(0), Cst(4), Cst(1), Tid(0) * 4 + 3}});
  EXPECT_THAT(
      VerifyOutputTileGrid(point_clip, *root4),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("upper_bound")));

  // Clipping kMin: min(2*tid_0 + 1, 2)*16 + 15 on [48].
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space48,
                       MakeConcreteSpace({{48}}, {16}));
  std::unique_ptr<HloInstruction> root48 = MakeSyntheticRoot({48});
  OpTile min_clip(*space48, {DimTile{Tid(0) * 16, Cst(16), Cst(1),
                                     (Tid(0) * 2 + 1).min(2) * 16 + 15}});
  EXPECT_THAT(
      VerifyOutputTileGrid(min_clip, *root48),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("upper_bound")));

  // Negative-scaled kMin: 48 - min(2*tid_0 + 1, 2)*16 on [48].
  OpTile neg_min_clip(*space48,
                      {DimTile{Tid(0) * 16, Cst(16), Cst(1),
                               Cst(48) - (Tid(0) * 2 + 1).min(2) * 16}});
  EXPECT_THAT(
      VerifyOutputTileGrid(neg_min_clip, *root48),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("upper_bound")));
}

TEST_F(ExactCoverTest, RejectsUnprovableOrUnsafeUpperBound) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> space,
      MakeConcreteSpace({{8, TilingSpace::DimensionSemantics::kParallel},
                         {8, TilingSpace::DimensionSemantics::kSequential}},
                        {4, 4}, /*rt_upper_bounds=*/{10}));
  std::unique_ptr<HloInstruction> root = MakeSyntheticRoot({8});

  auto verify_ub = [&](SymbolicExpr ub) {
    OpTile tile(*space, {DimTile{Tid(0) * 4, Cst(4), Cst(1), ub}});
    return VerifyOutputTileGrid(tile, *root);
  };

  // Unprovable rt_0 bound (rt_0 in [0, 10] can be 0 < 8).
  EXPECT_THAT(
      verify_ub(Rt(0, *space)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("upper_bound")));
  // Tile-size symbol ts_0 in upper_bound.
  EXPECT_THAT(verify_ub(Ts(0, *space)),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("ts_0")));
  // Non-scan kSequential tid_1 in upper_bound.
  EXPECT_THAT(verify_ub(Tid(1) + 8),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("tid_1")));
  // kCeilDiv in upper_bound.
  EXPECT_THAT(verify_ub(Tid(0).ceilDiv(Tid(1) + 1)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported upper_bound")));
  // Modulo by 0 in upper_bound.
  EXPECT_THAT(verify_ub(CreateSymbolicBinaryOp(SymbolicExprType::kMod, Tid(0),
                                               Cst(0), &mlir_context_)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported upper_bound")));
  // Modulo by negative constant in upper_bound.
  EXPECT_THAT(verify_ub(CreateSymbolicBinaryOp(SymbolicExprType::kMod, Tid(0),
                                               Cst(-2), &mlir_context_)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported upper_bound")));
  // Out-of-range VariableID in upper_bound.
  EXPECT_THAT(verify_ub(CreateSymbolicVariable(100, &mlir_context_)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported upper_bound")));
  // INT64_MIN constant in upper_bound.
  EXPECT_THAT(verify_ub(Tid(0) + std::numeric_limits<int64_t>::min()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported upper_bound")));
  // Constant >= 2^61 in upper_bound.
  EXPECT_THAT(verify_ub(Tid(0) + (int64_t{1} << 61)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported upper_bound")));
  // Exceeds max_branches = 8 (16 > 8 from 4 non-folding kMin summands).
  EXPECT_THAT(
      verify_ub(Cst(4) + (Tid(0) * 2).min(1) + (Tid(0) * 3).min(2) +
                (Tid(0) * 4).min(3) + (Tid(0) * 5).min(4)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("upper_bound")));
  // Scaling a kMin branch past kMaxSafeConstantAbs (2^61).
  EXPECT_THAT(
      verify_ub(((Tid(0) * (int64_t{1} << 60) - (int64_t{1} << 59)).min(0)) *
                4),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("upper_bound")));
}

TEST_F(ExactCoverTest, RejectsInvalidTileSizeAndStride) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       MakeConcreteSpace({{8}}, {4}));
  std::unique_ptr<HloInstruction> root = MakeSyntheticRoot({8});

  auto verify_size = [&](SymbolicExpr size) {
    OpTile tile(*space, {DimTile{Tid(0) * 4, size, Cst(1), Cst(8)}});
    return VerifyOutputTileGrid(tile, *root);
  };

  EXPECT_THAT(
      verify_size(Tid(0) + 4),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("tile size")));
  EXPECT_THAT(
      verify_size(Ts(0, *space)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("tile size")));
  EXPECT_THAT(verify_size(Cst(0)), StatusIs(absl::StatusCode::kInvalidArgument,
                                            HasSubstr("tile size")));
  EXPECT_THAT(verify_size(Cst(-4)), StatusIs(absl::StatusCode::kInvalidArgument,
                                             HasSubstr("tile size")));
  EXPECT_THAT(
      verify_size(Cst((int64_t{1} << 62) + 1)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("tile size")));
  // Cancelling variables bypass the literal-constant cap and hit the
  // PowerOf2Ceil overflow guard (> 2^62).
  EXPECT_THAT(verify_size((Tid(0) + (int64_t{1} << 60)) + (int64_t{1} << 60) +
                          (int64_t{1} << 60) + (int64_t{1} << 60) + 1 - Tid(0)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds maximum supported tile size")));
  EXPECT_THAT(verify_size(CreateSymbolicBinaryOp(SymbolicExprType::kMod, Tid(0),
                                                 Cst(0), &mlir_context_)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported tile size")));

  auto verify_stride = [&](SymbolicExpr stride) {
    OpTile tile(*space, {DimTile{Tid(0) * 4, Cst(4), stride, Cst(8)}});
    return VerifyOutputTileGrid(tile, *root);
  };

  EXPECT_THAT(
      verify_stride(Cst(2)),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("stride")));
  EXPECT_THAT(
      verify_stride(Tid(0) + 1),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("stride")));
  EXPECT_THAT(verify_stride(CreateSymbolicBinaryOp(
                  SymbolicExprType::kMod, Tid(0), Cst(0), &mlir_context_)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported tile stride")));
}

TEST_F(ExactCoverTest, RejectsShiftedAndNonlinearOffsets) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> space,
      MakeConcreteSpace({{8, TilingSpace::DimensionSemantics::kParallel},
                         {8, TilingSpace::DimensionSemantics::kParallel}},
                        {4, 4}, /*rt_upper_bounds=*/{4}));
  std::unique_ptr<HloInstruction> root = MakeSyntheticRoot({8, 8});

  auto verify_offset = [&](SymbolicExpr offset) {
    OpTile tile(*space, {DimTile{offset, Cst(4), Cst(1), Cst(8)},
                         DimTile{Tid(1) * 4, Cst(4), Cst(1), Cst(8)}});
    return VerifyOutputTileGrid(tile, *root);
  };

  EXPECT_THAT(verify_offset(Tid(0) * 4 + 1),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("constant shift")));
  EXPECT_THAT(verify_offset(Tid(0) * 4 - 1),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("constant shift")));
  EXPECT_THAT(verify_offset(Cst(2)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("constant shift")));
  EXPECT_THAT(verify_offset(Tid(0) * -4),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("non-positive coefficient")));
  EXPECT_THAT(verify_offset(Tid(0).floorDiv(2)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("linear combination")));
  EXPECT_THAT(verify_offset(Tid(0) % 2),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("linear combination")));
  EXPECT_THAT(verify_offset(Tid(0) * Tid(1)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("linear combination")));
  EXPECT_THAT(verify_offset(CreateSymbolicBinaryOp(
                  SymbolicExprType::kMod, Tid(0), Cst(0), &mlir_context_)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported offset")));
  EXPECT_THAT(verify_offset(Ts(0, *space)),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("ts_0")));
  EXPECT_THAT(verify_offset(Rt(0, *space)),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("rt_0")));

  // Raw cancelling tile-size symbol before canonicalization.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space1d,
                       MakeConcreteSpace({{8}}, {4}));
  std::unique_ptr<HloInstruction> root1d = MakeSyntheticRoot({8});
  OpTile cancelling_tile(
      *space1d, {DimTile{Tid(0) * 4 + (Ts(0, *space1d) - Ts(0, *space1d)),
                         Cst(4), Cst(1), Cst(8)}});
  EXPECT_THAT(VerifyOutputTileGrid(cancelling_tile, *root1d),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("ts_0")));
}

TEST_F(ExactCoverTest, RejectsOverlappingGappedAndOverflowingCoefficients) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space1d,
                       MakeConcreteSpace({{8}}, {4}));
  std::unique_ptr<HloInstruction> root8 = MakeSyntheticRoot({8});

  // First coeff < padded_size: size = 4, coeff = 2.
  OpTile overlap_tile(*space1d, {DimTile{Tid(0) * 2, Cst(4), Cst(1), Cst(8)}});
  EXPECT_THAT(VerifyOutputTileGrid(overlap_tile, *root8),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 4, got 2")));

  // Unpadded-size overlap: size = 3 -> padded 4, coeff = 3.
  OpTile unpadded_overlap(*space1d,
                          {DimTile{Tid(0) * 3, Cst(3), Cst(1), Cst(8)}});
  EXPECT_THAT(VerifyOutputTileGrid(unpadded_overlap, *root8),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 4, got 3")));

  // First coeff > padded_size: size = 4, coeff = 8.
  OpTile gap_tile(*space1d, {DimTile{Tid(0) * 8, Cst(4), Cst(1), Cst(8)}});
  EXPECT_THAT(VerifyOutputTileGrid(gap_tile, *root8),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 4, got 8")));

  // Wrong second coeff: num_tiles = {3, 2}, size = 4 -> expected second coeff
  // is 12, test 8 (overlap) and 16 (gap).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space2v,
                       MakeConcreteSpace({{3}, {2}}, {1, 1}));
  std::unique_ptr<HloInstruction> root24 = MakeSyntheticRoot({24});
  OpTile second_overlap(
      *space2v, {DimTile{Tid(0) * 4 + Tid(1) * 8, Cst(4), Cst(1), Cst(24)}});
  EXPECT_THAT(VerifyOutputTileGrid(second_overlap, *root24),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 12, got 8")));
  OpTile second_gap(
      *space2v, {DimTile{Tid(0) * 4 + Tid(1) * 16, Cst(4), Cst(1), Cst(24)}});
  EXPECT_THAT(VerifyOutputTileGrid(second_gap, *root24),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("expected 12, got 16")));

  // MulOverflow in step * num_tiles: padded_size = 2^32, num_tiles = 2^32
  // overflows int64_t before checking tid_1.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> overflow_space,
      MakeConcreteSpace({{int64_t{1} << 62}, {2}}, {int64_t{1} << 30, 1}));
  std::unique_ptr<HloInstruction> large_root =
      MakeSyntheticRoot({int64_t{1} << 60});
  OpTile overflow_tile(
      *overflow_space,
      {DimTile{Tid(0) * (int64_t{1} << 32) + Tid(1) * (int64_t{1} << 33),
               Cst(int64_t{1} << 32), Cst(1), Cst(int64_t{1} << 60)}});
  EXPECT_THAT(
      VerifyOutputTileGrid(overflow_tile, *large_root),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("overflowed")));
}

TEST_F(ExactCoverTest, RejectsIncompleteCoverage) {
  // Multi-tile dim stops short: extent = 17, size = 4, num_tiles = 4 -> 16 <
  // 17.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space16,
                       MakeConcreteSpace({{16}}, {4}));
  OpTile short_multi(*space16, {DimTile{Tid(0) * 4, Cst(4), Cst(1), Cst(17)}});
  std::unique_ptr<HloInstruction> root17 = MakeSyntheticRoot({17});
  EXPECT_THAT(VerifyOutputTileGrid(short_multi, *root17),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("not fully covered")));

  // No-index dim too small: extent = 10, offset = 0, size = 8 -> 8 < 10.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space1,
                       MakeConcreteSpace({{8}}, {8}));
  OpTile short_single(*space1, {DimTile{Cst(0), Cst(8), Cst(1), Cst(10)}});
  std::unique_ptr<HloInstruction> root10 = MakeSyntheticRoot({10});
  EXPECT_THAT(VerifyOutputTileGrid(short_single, *root10),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("not fully covered")));
}

TEST_F(ExactCoverTest, RejectsMissingReusedAndNonScheduledIndices) {
  // Missing multi-tile kParallel index (tid_1).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space2d,
                       MakeConcreteSpace({{8}, {8}}, {4, 4}));
  std::unique_ptr<HloInstruction> root8x8 = MakeSyntheticRoot({8, 8});
  OpTile missing_tile(*space2d, {DimTile{Tid(0) * 4, Cst(4), Cst(1), Cst(8)},
                                 DimTile{Cst(0), Cst(8), Cst(1), Cst(8)}});
  EXPECT_THAT(VerifyOutputTileGrid(missing_tile, *root8x8),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("tid_1")));

  // Reused kParallel index (tid_0) across two dims.
  OpTile reused_tile(*space2d, {DimTile{Tid(0) * 4, Cst(4), Cst(1), Cst(8)},
                                DimTile{Tid(0) * 4, Cst(4), Cst(1), Cst(8)}});
  EXPECT_THAT(VerifyOutputTileGrid(reused_tile, *root8x8),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("tid_0 is reused")));

  // Non-scan kSequential and kWindowIndex rejected in offset; unused multi-tile
  // kWindowIndex allowed when absent.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> space_non_sched,
      MakeConcreteSpace({{8, TilingSpace::DimensionSemantics::kParallel},
                         {8, TilingSpace::DimensionSemantics::kSequential},
                         {3, TilingSpace::DimensionSemantics::kWindowIndex}},
                        {4, 4}));
  std::unique_ptr<HloInstruction> root8 = MakeSyntheticRoot({8});
  OpTile seq_in_offset(*space_non_sched,
                       {DimTile{Tid(1) * 4, Cst(4), Cst(1), Cst(8)}});
  EXPECT_THAT(VerifyOutputTileGrid(seq_in_offset, *root8),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("non-scheduled dimension tid_1")));

  OpTile win_in_offset(*space_non_sched,
                       {DimTile{Tid(2) * 4, Cst(4), Cst(1), Cst(8)}});
  EXPECT_THAT(VerifyOutputTileGrid(win_in_offset, *root8),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("non-scheduled dimension tid_2")));

  OpTile unused_win_ok(*space_non_sched,
                       {DimTile{Tid(0) * 4, Cst(4), Cst(1), Cst(8)}});
  EXPECT_THAT(VerifyOutputTileGrid(unused_win_ok, *root8), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(unused_win_ok, {8}), IsOk());
}

TEST_F(ExactCoverTest, RejectsPreconditionViolations) {
  std::unique_ptr<HloInstruction> root8 = MakeSyntheticRoot({8});

  // Symbolic TilingSpace.
  std::unique_ptr<TilingSpace> sym_space = TilingSpace().Clone(&mlir_context_);
  sym_space->AppendDimension(dummy_hlo_.get(), 0, 8,
                             TilingSpace::DimensionSemantics::kParallel);
  OpTile sym_tile(*sym_space, {DimTile{Tid(0) * 4, Cst(4), Cst(1), Cst(8)}});
  EXPECT_THAT(VerifyOutputTileGrid(sym_tile, *root8),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("concrete tile sizes")));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       MakeConcreteSpace({{8}}, {4}));
  OpTile valid_tile(*space, {DimTile{Tid(0) * 4, Cst(4), Cst(1), Cst(8)}});

  // Rank mismatch.
  std::unique_ptr<HloInstruction> root8x4 = MakeSyntheticRoot({8, 4});
  EXPECT_THAT(VerifyOutputTileGrid(valid_tile, *root8x4),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("rank")));

  // Non-empty replica_ids.
  OpTile with_replica_ids(*space, {DimTile{Tid(0) * 4, Cst(4), Cst(1), Cst(8)}},
                          /*replica_ids=*/{GetFullDimTile(4, &mlir_context_)});
  EXPECT_THAT(
      VerifyOutputTileGrid(with_replica_ids, *root8),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("replica_ids")));

  // Non-empty constraints.
  OpTile with_constraints(*space, {DimTile{Tid(0) * 4, Cst(4), Cst(1), Cst(8)}},
                          /*replica_ids=*/{},
                          /*constraints=*/{{Tid(0), Interval{0, 1}}});
  EXPECT_THAT(
      VerifyOutputTileGrid(with_constraints, *root8),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("constraints")));

  // Invalid output_index on tuple-shaped non-kTuple root and non-tuple root.
  std::unique_ptr<HloInstruction> tuple_param = HloInstruction::CreateParameter(
      0,
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeShape(F32, {8}), ShapeUtil::MakeShape(F32, {8})}),
      "tuple_param");
  EXPECT_THAT(
      VerifyOutputTileGrid(valid_tile, *tuple_param, -1),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("output_index")));
  EXPECT_THAT(
      VerifyOutputTileGrid(valid_tile, *tuple_param, 2),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("output_index")));
  EXPECT_THAT(
      VerifyOutputTileGrid(valid_tile, *root8, 1),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("output_index")));
  EXPECT_THAT(
      VerifyOutputTileGrid(valid_tile, *root8, -1),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("output_index")));

  // Non-array token shape.
  std::unique_ptr<HloInstruction> token_root =
      HloInstruction::CreateParameter(0, ShapeUtil::MakeTokenShape(), "token");
  EXPECT_THAT(VerifyOutputTileGrid(valid_tile, *token_root),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be an array")));

  // Dynamic shape.
  std::unique_ptr<HloInstruction> dynamic_root =
      HloInstruction::CreateParameter(
          0, ShapeUtil::MakeShape(F32, {8}, /*dynamic_dimensions=*/{true}),
          "dynamic");
  EXPECT_THAT(
      VerifyOutputTileGrid(valid_tile, *dynamic_root),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("Dynamic")));

  // kTuple root.
  std::unique_ptr<HloInstruction> tuple_root =
      HloInstruction::CreateTuple({root8.get()});
  EXPECT_THAT(
      VerifyOutputTileGrid(valid_tile, *tuple_root),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("kTuple")));

  // kScatter root.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> scatter_module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    add_fn {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY e {
      operand = f32[16,8] parameter(0)
      indices = s32[4,1] parameter(1)
      updates = f32[4,1,8] parameter(2)
      ROOT scatter = f32[16,8] scatter(operand, indices, updates),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_fn
    }
  )hlo"));
  const HloInstruction* scatter =
      scatter_module->entry_computation()->root_instruction();
  EXPECT_THAT(
      VerifyOutputTileGrid(valid_tile, *scatter),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("scatter")));
}

TEST_F(ExactCoverTest, AcceptsDotDefaultTileWithMultiTileSequentialDim) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    ENTRY e {
      p0 = f32[16,64] parameter(0)
      p1 = f32[64,12] parameter(1)
      ROOT dot = f32[16,12] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )hlo"));
  HloInstruction* root = module->entry_computation()->root_instruction();
  std::unique_ptr<HloFusionAdaptor> fusion =
      HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       TilingSpace::Create(*fusion, &mlir_context_));
  // ts_K = 16 < 64 gives 4 sequential tiles along K.
  ASSERT_THAT(space->AssignTileSizes({4, 4, 16}), IsOk());
  EXPECT_GT(space->GetNumTiles(space->dimensions()[2]), 1);
  EXPECT_THAT(VerifyOutputTileGrid(space->tiled_roots()[0], *root), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(space->tiled_roots()[0], {16, 12}),
              IsOk());
}

TEST_F(ExactCoverTest, AcceptsVariadicReduceTupleOutputs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    min_fn {
      a0 = f32[] parameter(0)
      a1 = s32[] parameter(1)
      b0 = f32[] parameter(2)
      b1 = s32[] parameter(3)
      cmp = pred[] compare(a0, b0), direction=GE
      select0 = f32[] select(cmp, a0, b0)
      select1 = s32[] select(cmp, a1, b1)
      ROOT out = (f32[], s32[]) tuple(select0, select1)
    }
    ENTRY e {
      p0 = f32[32,10] parameter(0)
      p1 = s32[32,10] parameter(1)
      c0 = f32[] constant(-inf)
      c1 = s32[] constant(0)
      ROOT reduce = (f32[10], s32[10]) reduce(p0, p1, c0, c1),
        dimensions={0}, to_apply=min_fn
    }
  )hlo"));
  HloInstruction* root = module->entry_computation()->root_instruction();
  std::unique_ptr<HloFusionAdaptor> fusion =
      HloFusionAdaptor::ForInstruction(root);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       TilingSpace::Create(*fusion, &mlir_context_));
  ASSERT_THAT(space->AssignTileSizes({4, 16}), IsOk());
  EXPECT_THAT(
      VerifyOutputTileGrid(space->tiled_roots()[0], *root, /*output_index=*/0),
      IsOk());
  EXPECT_THAT(
      VerifyOutputTileGrid(space->tiled_roots()[1], *root, /*output_index=*/1),
      IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(space->tiled_roots()[0], {10}),
              IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(space->tiled_roots()[1], {10}),
              IsOk());
}

TEST_F(ExactCoverTest, ValidatesTwoShotAllGatherPartitionedOutput) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    f {
      p0 = f32[6,16] parameter(0)
      ROOT ag = f32[12,16] all-gather(p0),
        replica_groups={{0,1}}, dimensions={0},
        backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
    }
    ENTRY e {
      p0 = f32[6,16] parameter(0)
      ROOT fusion = f32[12,16] fusion(p0), kind=kCustom, calls=f
    }
  )hlo"));
  HloInstruction* fusion_instr =
      module->entry_computation()->root_instruction();
  const HloInstruction* ag = fusion_instr->fused_expression_root();
  std::unique_ptr<HloFusionAdaptor> fusion =
      HloFusionAdaptor::ForInstruction(fusion_instr);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> base_space,
                       TilingSpace::Create(*fusion, &mlir_context_));

  // Local shard size is 12 / 2 = 6. size = 2 gives 3 tiles -> span = 6 passes.
  std::unique_ptr<TilingSpace> space_ok = base_space->Clone();
  ASSERT_THAT(space_ok->AssignTileSizes({2, 8}), IsOk());
  EXPECT_THAT(VerifyOutputTileGrid(space_ok->tiled_roots()[0], *ag), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(space_ok->tiled_roots()[0],
                                            {12, 16}, /*peer_dim=*/0,
                                            /*num_replicas=*/2),
              IsOk());

  // size = 4 gives 2 tiles -> span = 8 > 6 rejects.
  std::unique_ptr<TilingSpace> space_spill = base_space->Clone();
  ASSERT_THAT(space_spill->AssignTileSizes({4, 8}), IsOk());
  EXPECT_THAT(VerifyOutputTileGrid(space_spill->tiled_roots()[0], *ag),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must equal local shard size 6")));

  // Modified tile size = 3 -> padded 4, offset = 4*tid_0 rejects (span 8 != 6).
  std::unique_ptr<TilingSpace> space_unpadded = base_space->Clone();
  ASSERT_THAT(space_unpadded->AssignTileSizes({3, 8}), IsOk());
  OpTile unpadded_tile(*space_unpadded,
                       {DimTile{Tid(0) * 4, Cst(3), Cst(1), Cst(6)},
                        space_unpadded->tiled_roots()[0].dim_tiles()[1]});
  EXPECT_THAT(VerifyOutputTileGrid(unpadded_tile, *ag),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must equal local shard size 6")));

  // Multi-index spillover: padded = 2, offset = 2*tid_0 + 4*tid_1 with
  // num_tiles = {2, 2} gives span 8 > 6 even though 6 % 2 == 0.
  OpTile multi_spill_tile(
      *space_unpadded,
      {DimTile{Tid(0) * 2 + Tid(1) * 4, Cst(2), Cst(1), Cst(6)},
       DimTile{Cst(0), Cst(16), Cst(1), Cst(16)}});
  EXPECT_THAT(VerifyOutputTileGrid(multi_spill_tile, *ag),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must equal local shard size 6")));

  // Upper bound clipping local shard (ub = 1 < 6) rejects.
  OpTile clipped_tile(*space_ok, {DimTile{Tid(0) * 2, Cst(2), Cst(1), Cst(1)},
                                  space_ok->tiled_roots()[0].dim_tiles()[1]});
  EXPECT_THAT(
      VerifyOutputTileGrid(clipped_tile, *ag),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("upper_bound")));

  // Peer-buffer kReplica (tid_2) in spatial offset rejects.
  OpTile replica_in_offset(
      *space_ok, {DimTile{Tid(0) * 2 + Tid(2) * 6, Cst(2), Cst(1), Cst(6)},
                  space_ok->tiled_roots()[0].dim_tiles()[1]});
  EXPECT_THAT(VerifyOutputTileGrid(replica_in_offset, *ag),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("peer-buffer replica dimension tid_2")));
}

TEST_F(ExactCoverTest, RejectsMultiplePeerBufferPartitionedDims) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    f {
      p0 = f32[6,16] parameter(0)
      p1 = f32[12,8] parameter(1)
      ag0 = f32[12,16] all-gather(p0),
        replica_groups={{0,1}}, dimensions={0},
        backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
      ag1 = f32[12,16] all-gather(p1),
        replica_groups={{0,1}}, dimensions={1},
        backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
      ROOT sum = f32[12,16] add(ag0, ag1)
    }
    ENTRY e {
      p0 = f32[6,16] parameter(0)
      p1 = f32[12,8] parameter(1)
      ROOT fusion = f32[12,16] fusion(p0, p1), kind=kCustom, calls=f
    }
  )hlo"));
  HloInstruction* fusion_instr =
      module->entry_computation()->root_instruction();
  const HloInstruction* sum = fusion_instr->fused_expression_root();
  std::unique_ptr<HloFusionAdaptor> fusion =
      HloFusionAdaptor::ForInstruction(fusion_instr);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       TilingSpace::Create(*fusion, &mlir_context_));
  ASSERT_THAT(space->AssignTileSizes({2, 4}), IsOk());
  EXPECT_THAT(VerifyOutputTileGrid(space->tiled_roots()[0], *sum),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Multiple peer-buffer partitioned")));
}

TEST_F(ExactCoverTest, ValidatesReduceScatterPartitionedOutput) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    f {
      p0 = f32[64,16] parameter(0)
      ROOT rs = f32[16,16] reduce-scatter(p0),
        replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=add
    }
    ENTRY e {
      p0 = f32[64,16] parameter(0)
      ROOT fusion = f32[16,16] fusion(p0), kind=kCustom, calls=f
    }
  )hlo"));
  HloInstruction* fusion_instr =
      module->entry_computation()->root_instruction();
  const HloInstruction* rs = fusion_instr->fused_expression_root();
  std::unique_ptr<HloFusionAdaptor> fusion =
      HloFusionAdaptor::ForInstruction(fusion_instr);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       TilingSpace::Create(*fusion, &mlir_context_));
  // R = 4, ts_0 = 2 -> offset = 8*tid_0 + 2*tid_2, both multi-tile.
  ASSERT_THAT(space->AssignTileSizes({2, 8}), IsOk());
  EXPECT_THAT(VerifyOutputTileGrid(space->tiled_roots()[0], *rs), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(space->tiled_roots()[0], {16, 16}),
              IsOk());

  // Dropping kReplica (tid_2) while keeping coverage via size = 8 fires the
  // missing-scheduled-index check on tid_2.
  OpTile missing_replica(*space, {DimTile{Tid(0) * 8, Cst(8), Cst(1), Cst(16)},
                                  space->tiled_roots()[0].dim_tiles()[1]});
  EXPECT_THAT(VerifyOutputTileGrid(missing_replica, *rs),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("tid_2")));
}

TEST_F(ExactCoverTest, ValidatesTiledScanWithScanLoopDimension) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      sum = f32[] add(p0, p1)
      ROOT t = (f32[], f32[]) tuple(sum, sum)
    }
    f {
      p0 = f32[150] parameter(0)
      p1 = f32[] constant(0.0)
      scan = (f32[150], f32[]) scan(p0, p1), dimensions={0}, num_carries=1,
        is_associative=false, to_apply=add
      ROOT gte = f32[150] get-tuple-element(scan), index=0
    }
    ENTRY e {
      p0 = f32[150] parameter(0)
      ROOT fusion = f32[150] fusion(p0), kind=kLoop, calls=f
    }
  )hlo"));
  HloInstruction* fusion_instr =
      module->entry_computation()->root_instruction();
  const HloInstruction* gte = fusion_instr->fused_expression_root();
  std::unique_ptr<HloFusionAdaptor> fusion =
      HloFusionAdaptor::ForInstruction(fusion_instr);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       TilingSpace::Create(*fusion, &mlir_context_));
  ASSERT_THAT(space->AssignTileSizes({32}), IsOk());
  EXPECT_THAT(VerifyOutputTileGrid(space->tiled_roots()[0], *gte), IsOk());
  EXPECT_THAT(VerifyExactCoverByEnumeration(space->tiled_roots()[0], {150}),
              IsOk());

  // Dropping the kScan kSequential dimension while covering extent 150 with
  // size = 256 fires the missing-scheduled-index check on tid_0.
  OpTile missing_scan(*space, {DimTile{Cst(0), Cst(256), Cst(1), Cst(150)}});
  EXPECT_THAT(VerifyOutputTileGrid(missing_scan, *gte),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("tid_0")));
}

TEST_F(ExactCoverTest, RejectsVariadicCollectivePerOutputSchedule) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
    HloModule m
    f {
      p0 = f32[1,2,8,16] parameter(0)
      p1 = s32[1,2] parameter(1)
      ag = (f32[4,2,8,16], s32[4,2]) all-gather(p0, p1),
        replica_groups={{0,1,2,3}}, dimensions={0}
      gte0 = f32[4,2,8,16] get-tuple-element(ag), index=0
      gte1 = s32[4,2] get-tuple-element(ag), index=1
      ROOT t = (f32[4,2,8,16], s32[4,2]) tuple(gte0, gte1)
    }
    ENTRY e {
      p0 = f32[1,2,8,16] parameter(0)
      p1 = s32[1,2] parameter(1)
      ROOT fusion = (f32[4,2,8,16], s32[4,2]) fusion(p0, p1), kind=kCustom,
        calls=f
    }
  )hlo"));
  HloInstruction* fusion_instr =
      module->entry_computation()->root_instruction();
  const HloInstruction* gte0 =
      fusion_instr->fused_expression_root()->operand(0);
  std::unique_ptr<HloFusionAdaptor> fusion =
      HloFusionAdaptor::ForInstruction(fusion_instr);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       TilingSpace::Create(*fusion, &mlir_context_));
  ASSERT_THAT(space->AssignTileSizes({2, 2, 4, 8, 2, 2}), IsOk());
  EXPECT_THAT(VerifyOutputTileGrid(space->tiled_roots()[0], *gte0),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("HasPerOutputTiles")));
}

}  // namespace
}  // namespace xla
