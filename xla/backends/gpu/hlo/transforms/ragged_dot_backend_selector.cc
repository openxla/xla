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

#include "xla/backends/gpu/hlo/transforms/ragged_dot_backend_selector.h"

#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/decision.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

absl::StatusOr<bool> RaggedDotBackendSelector::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  const DebugOptions& debug_options = module->config().debug_options();
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() != HloOpcode::kRaggedDot) {
        continue;
      }
      absl::InlinedVector<RaggedDotBackend, 3> backends =
          SelectRaggedDotBackends(*instruction, gpu_compute_capability_,
                                  cudnn_version_, toolkit_version_,
                                  debug_options);
      if (!backends.empty() && backends.front() == RAGGED_DOT_BACKEND_CUDNN) {
        Decision decision =
            is_supported_by_cudnn_fusion_ == nullptr
                ? Decision::Forbid("no cuDNN ragged-dot support callback")
                : is_supported_by_cudnn_fusion_(instruction);
        if (!decision.IsAllowed()) {
          VLOG(3) << "Not using cuDNN fusion for " << instruction->name()
                  << ": " << decision.Explain();
          backends.erase(backends.begin());
        }
      }
      RaggedDotBackend backend =
          backends.empty() ? RAGGED_DOT_BACKEND_EXPAND : backends.front();
      if (GetRaggedDotBackend(*instruction) == backend) {
        continue;
      }
      ABSL_RETURN_IF_ERROR(SetRaggedDotBackend(instruction, backend));
      changed = true;
    }
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
