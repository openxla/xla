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

#include "xla/backends/gpu/hlo/transforms/pdl_non_invariant_operands.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/utils/hlo_utils.h"
#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/frontend_attributes.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/status_macros.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

// Whether `operand` may hold a value written by `producer`. Operations that
// emit no thunks pass on the buffers of their operands, so look through them.
bool OriginatesFrom(const HloInstruction& operand,
                    const HloInstruction& producer) {
  std::vector<const HloInstruction*> worklist = {&operand};
  absl::flat_hash_set<const HloInstruction*> visited;
  while (!worklist.empty()) {
    const HloInstruction* current = worklist.back();
    worklist.pop_back();
    if (current == &producer) {
      return true;
    }
    if (!visited.insert(current).second || !EmitsNoThunks(*current)) {
      continue;
    }
    if (current->opcode() == HloOpcode::kGetTupleElement &&
        current->operand(0)->opcode() == HloOpcode::kTuple) {
      worklist.push_back(current->operand(0)->operand(current->tuple_index()));
    } else {
      absl::c_copy(current->operands(), std::back_inserter(worklist));
    }
  }
  return false;
}

// Whether `hlo` may be emitted as a kernel that reads operands with
// non-coherent loads. These are the operations whose thunks are built from
// KernelArguments, which honors the annotation, so all custom calls are
// included except library calls: cuBLAS and cuDNN don't read the annotation,
// and it would change the fingerprints that compiled cuDNN graphs and cuBLAS
// matmul plans are found by.
bool MayUseNonCoherentLoads(const HloInstruction& hlo) {
  if (IsCustomCallToCudnnGraph(hlo) || IsCublasGemm(hlo) ||
      IsCustomCallToDnnConvolution(hlo)) {
    return false;
  }
  return HloPredicateIsOp<HloOpcode::kFusion, HloOpcode::kSort,
                          HloOpcode::kCustomCall>(&hlo);
}

// Whether command buffers may run kernels in an order other than the
// schedule's: then the operation before a kernel in the schedule is not
// necessarily the one before it on the device.
bool KernelsMayRunOutOfScheduleOrder(const DebugOptions& options) {
  if (!absl::c_linear_search(options.xla_gpu_enable_command_buffer(),
                             DebugOptions::FUSION)) {
    return false;
  }
  return options.xla_gpu_command_buffer_scheduling_mode() ==
             DebugOptions::CONCURRENT ||
         options.xla_gpu_command_buffer_scheduling_mode() ==
             DebugOptions::CONCURRENT_REGIONS;
}

}  // namespace

absl::StatusOr<bool> PdlNonInvariantOperandsPass::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  TF_RET_CHECK(module->has_schedule());
  const bool out_of_order =
      KernelsMayRunOutOfScheduleOrder(module->config().debug_options());

  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    TF_RET_CHECK(module->schedule().is_computation_scheduled(computation));
    const std::vector<HloInstruction*>& sequence =
        module->schedule().sequence(computation).instructions();

    for (int64_t i = 0; i < sequence.size(); ++i) {
      HloInstruction* kernel = sequence[i];
      if (!MayUseNonCoherentLoads(*kernel)) {
        continue;
      }
      absl::flat_hash_set<int> non_invariant =
          frontend::NonInvariantOperands(*kernel);
      const size_t num_annotated = non_invariant.size();

      if (out_of_order) {
        // Any operation before the kernel may still run when it starts.
        for (int64_t k = 0; k < kernel->operand_count(); ++k) {
          if (kernel->operand(k)->opcode() != HloOpcode::kConstant) {
            non_invariant.insert(k);
          }
        }
      }
      // The kernel may start before the operation right before it has
      // completed. Walk back to it and mark the operands it writes. If it
      // waits for the operations before it, they have completed; otherwise
      // they may still run too.
      bool waited = false;
      for (int64_t j = i - 1; j >= 0 && !out_of_order && !waited; --j) {
        const HloInstruction& predecessor = *sequence[j];
        if (EmitsNoThunks(predecessor)) {
          continue;
        }
        for (int64_t k = 0; k < kernel->operand_count(); ++k) {
          if (OriginatesFrom(*kernel->operand(k), predecessor)) {
            non_invariant.insert(k);
          }
        }
        waited = LaunchesWorkOnStream(predecessor);
      }
      // Whatever ran before the computation may still run too.
      if (!out_of_order && !waited) {
        for (const HloInstruction* parameter :
             computation->parameter_instructions()) {
          for (int64_t k = 0; k < kernel->operand_count(); ++k) {
            if (OriginatesFrom(*kernel->operand(k), *parameter)) {
              non_invariant.insert(k);
            }
          }
        }
      }

      if (non_invariant.size() == num_annotated) {
        continue;
      }
      std::vector<int> sorted(non_invariant.begin(), non_invariant.end());
      absl::c_sort(sorted);
      kernel->set_frontend_attribute(frontend::kXlaNoInvariantOperands,
                                     absl::StrJoin(sorted, ","));
      changed = true;
    }
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
