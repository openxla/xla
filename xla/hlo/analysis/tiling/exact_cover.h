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

#ifndef XLA_HLO_ANALYSIS_TILING_EXACT_COVER_H_
#define XLA_HLO_ANALYSIS_TILING_EXACT_COVER_H_

#include <cstdint>

#include "absl/status/status.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla {

// Verifies that `tile` writes every element of output `output_index` of `root`
// exactly once on a regular grid under `tile.tiling_space()`.
//
// Preconditions:
// - `tile.tiling_space()` has concrete tile sizes assigned (`!IsSymbolic()`).
// - `tile` has already had tile-size symbols substituted with concrete sizes
//   (for example via `TilingSpace::AssignTileSizes` or
//   `OpTile::Replace(GetTileSizeReplacementMap(space))` + `Simplify()`).
//
// Scheduled dimensions are `kParallel`, `kReplica` (except a peer-buffer
// replica dimension), and `kScan`-owned `kSequential` dimensions.
//
// Enforced checks:
// - `root` is a non-dynamic array (or non-`kTuple` tuple root with a valid
//   `output_index`), not `kScatter`, with positive dimensions; `tile` carries
//   no `replica_ids` or `constraints`, and its tiling space does not use
//   per-output collective schedules (`HasPerOutputTiles()`). Callers must skip
//   `kScatter` roots and `HasPerOutputTiles()` spaces.
// - Every dimension in `tile.tiling_space()` has positive tile count, and every
//   runtime variable has feasible bounds.
// - Per output dimension: constant positive tile size (rounded up to a power of
//   two when checking store lanes; production callers pad before
//   `AssignTileSizes` and codegen DCHECKs power-of-two sizes) and unit stride
//   (1); shift-free linear offset over scheduled tile indices with positive
//   integer coefficients starting at the padded tile size where each next
//   coefficient equals the previous coefficient times `GetNumTiles`; enough
//   tiles (or one padded tile when no index appears) to cover the extent.
// - Cross-dimension: every multi-tile scheduled index occurs in exactly one
//   output dimension.
// - Upper bound: `DimTile::upper_bound` excludes no element in
//   `[offset, offset + padded_size) ∩ [0, extent)`. On `OkStatus()`, callers
//   can safely replace `upper_bound` with the output (or local shard) extent
//   before emission.
// - For a `PeerIndexing::kPerPeerBuffer` partitioned output, checks against the
//   local shard size (`dim_size / num_replicas`), requires the covered span on
//   the partitioned dimension to equal the local shard size (because stores
//   mask against the full buffer rather than the local shard), and forbids the
//   peer-buffer `kReplica` dimension from appearing in spatial offsets.
//
// Returns `InvalidArgumentError` with a specific reason on any rejection.
absl::Status VerifyOutputTileGrid(const OpTile& tile,
                                  const HloInstruction& root,
                                  int64_t output_index = 0);

}  // namespace xla

#endif  // XLA_HLO_ANALYSIS_TILING_EXACT_COVER_H_
