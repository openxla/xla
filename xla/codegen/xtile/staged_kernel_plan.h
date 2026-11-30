/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#ifndef XLA_CODEGEN_XTILE_STAGED_KERNEL_PLAN_H_
#define XLA_CODEGEN_XTILE_STAGED_KERNEL_PLAN_H_

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "xla/codegen/xtile/staged_kernel_plan.pb.h"

namespace xla {
class HloInstruction;
}  // namespace xla

namespace xla::xtile {

// One phase of a staged kernel. It runs on pids
// [pid_offset, pid_offset + num_pids). There are two kinds:
//  - kCompute: runs the fusion `roots` with one tiling. Each pid loops over
//    ceil(num_tiles / num_pids) tiles, e.g. 8 tiles on 4 pids is 2.
//  - kBarrier: the pids in the range sync with the same pids on the peer
//    GPUs, so writes made before it are visible to them after it.
//    signal_stride 0 means each pid syncs with the same pid on every peer.
//    A value > 0 means pids that far apart pair up, one per peer.
struct StagedKernelPhase {
  enum class Kind { kCompute, kBarrier };

  std::string name;  // Only used for debugging.
  int64_t pid_offset = 0;
  int64_t num_pids = 0;
  std::vector<const HloInstruction*> roots;      // Fusion roots. Not owned.
  std::vector<std::vector<int64_t>> tile_sizes;  // One per root.
  int64_t num_tiles = 0;
  Kind kind = Kind::kCompute;
  int64_t signal_stride = 0;  // kBarrier only.
};

// Phases in one step run side by side on disjoint pid ranges. A step holds
// either compute phases or barrier phases, not both.
struct StagedKernelStep {
  std::vector<StagedKernelPhase> phases;
};

// Steps run in order. A barrier is a step of its own, so both
// "A || B, barrier, C || D" and "A, B, barrier, C || D" are plans.
struct StagedKernelPlan {
  std::vector<StagedKernelStep> steps;

  // Pids to launch: the largest end of any non-empty phase pid range. For
  // example, phases on [0, 4) and [4, 8) give 8.
  int64_t GridSize() const {
    int64_t grid_size = 0;
    for (const StagedKernelStep& step : steps) {
      for (const StagedKernelPhase& phase : step.phases) {
        if (phase.num_pids > 0) {
          grid_size = std::max(grid_size, phase.pid_offset + phase.num_pids);
        }
      }
    }
    return grid_size;
  }

  // Only for dumps. Roots are written by instruction name.
  StagedKernelPlanProto ToProto() const;
};

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_STAGED_KERNEL_PLAN_H_
