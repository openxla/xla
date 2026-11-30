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

#ifndef XLA_CODEGEN_TILING_SCHEDULING_H_
#define XLA_CODEGEN_TILING_SCHEDULING_H_

#include <cstdint>
#include <string>

#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/MapVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/codegen/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"

namespace xla::gpu {

struct Schedule {
  // Maps from the parallel dimension ID to the symbolic expression that depends
  // on the program ID and the tile ID.
  //
  // On GPU the program ID corresponds to the block ID and the tile ID
  // corresponds to the induction variable of the scf.for loop over the tiles
  // within the block.
  //
  // On CPU the program ID corresponds to the thread ID and the tile ID
  // corresponds to the induction variable of the scf.for loop over the tiles
  // within the thread.
  llvm::MapVector<int64_t, SymbolicExpr> dim_id_to_pid_expr;

  // The number of program IDs.
  int64_t num_pids;

  // The number of tiles.
  int64_t num_tiles;

  // This allows GUnit to print the tile.
  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Schedule& tiled_hlo) {
    sink.Append(tiled_hlo.ToString());
  }
  SymbolicExpr GetPidExpr(int64_t dim_id) const {
    auto it = dim_id_to_pid_expr.find(dim_id);
    CHECK(it != dim_id_to_pid_expr.end())
        << "Dimension ID " << dim_id << " not found in the schedule.";
    return it->second;
  }

  int64_t GetNumTilesPerPid() const;

  // Returns how many tiles program `local_pid` (variable 0) runs, with
  // k = GetNumTilesPerPid():
  //   max(0, min(k, num_tiles - local_pid * k))
  // `local_pid` counts from the first program of this schedule. Programs past
  // the last tile get 0. Example: 9 tiles on 8 programs (k = 2) gives
  // {2, 2, 2, 2, 1, 0, 0, 0}.
  SymbolicExpr GetNumTilesForPidExpr(mlir::MLIRContext* ctx) const;

  std::string ToString() const;
};

// Returns a map from pid to the tile indices.
absl::StatusOr<Schedule> GetSchedule(
    const TiledHloComputation& tiled_computation,
    int64_t num_tiles_per_pid = 1);

// Schedules the tiles of `tiled_computation` on exactly `num_pids` programs,
// e.g. the pid range of one phase in a kernel shared by several phases. Each
// program runs ceil(num_tiles / num_pids) tiles and the trailing programs run
// fewer or none, see `Schedule::GetNumTilesForPidExpr`. The schedule uses
// local pids 0..num_pids-1. Shifting them to the start of the phase's pid
// range is left to the caller.
//
// When num_pids > num_tiles, GetNumTilesPerPid() is 1 but programs with
// local_pid >= num_tiles have no tile. The caller must skip them, e.g. with
// the loop bound from `Schedule::GetNumTilesForPidExpr`.
absl::StatusOr<Schedule> GetScheduleForNumPids(
    const TiledHloComputation& tiled_computation, int64_t num_pids);

}  // namespace xla::gpu

namespace xla {
using ::xla::gpu::GetSchedule;
using ::xla::gpu::GetScheduleForNumPids;
using ::xla::gpu::Schedule;
}  // namespace xla

#endif  // XLA_CODEGEN_TILING_SCHEDULING_H_
