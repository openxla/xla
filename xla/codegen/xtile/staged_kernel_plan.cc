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

#include "xla/codegen/xtile/staged_kernel_plan.h"

#include <cstdint>
#include <string>
#include <vector>

#include "xla/codegen/xtile/staged_kernel_plan.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla::xtile {

StagedKernelPlanProto StagedKernelPlan::ToProto() const {
  StagedKernelPlanProto proto;
  for (const StagedKernelStep& step : steps) {
    StagedKernelStepProto* step_proto = proto.add_steps();
    for (const StagedKernelPhase& phase : step.phases) {
      StagedKernelPhaseProto* phase_proto = step_proto->add_phases();
      phase_proto->set_name(phase.name);
      phase_proto->set_pid_offset(phase.pid_offset);
      phase_proto->set_num_pids(phase.num_pids);
      for (const HloInstruction* root : phase.roots) {
        phase_proto->add_roots(std::string(root->name()));
      }
      for (const std::vector<int64_t>& sizes : phase.tile_sizes) {
        phase_proto->add_tile_sizes()->mutable_sizes()->Add(sizes.begin(),
                                                            sizes.end());
      }
      phase_proto->set_num_tiles(phase.num_tiles);
      phase_proto->set_kind(phase.kind == StagedKernelPhase::Kind::kBarrier
                                ? StagedKernelPhaseProto::KIND_BARRIER
                                : StagedKernelPhaseProto::KIND_COMPUTE);
      phase_proto->set_signal_stride(phase.signal_stride);
    }
  }
  return proto;
}

}  // namespace xla::xtile
