/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/collectives/convert_async_collectives_to_sync.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/collectives/convert_async_collectives_to_sync.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/scheduling_annotations_util.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"

namespace xla::gpu {
namespace {

constexpr double kRocmAsyncCollectiveSyncOverheadUs = 30.0;
constexpr double kKernelLaunchOverheadUs = 1.0;

// Sinks hoisted pure parameter/constant fusions adjacent to their earliest
// consumer within sync-free segments, and out of standalone low-overlap ROCm
// async collective windows so the base overlap pass converts them to sync.
bool SinkHoistedParamFusions(HloComputation* computation,
                             const se::DeviceDescription& device_info) {
  if (device_info.memory_bandwidth() <= 0) {
    return false;
  }
  HloModule* module = computation->parent();
  std::vector<HloInstruction*> seq =
      module->schedule().sequence(computation).instructions();
  auto is_nop =
      HloPredicateIsOp<HloOpcode::kParameter, HloOpcode::kConstant,
                       HloOpcode::kBitcast, HloOpcode::kGetTupleElement>;
  auto is_async_start = [](const HloInstruction* h) {
    return hlo_query::IsAsyncCollectiveStartOp(h, /*include_send_recv=*/true) ||
           h->opcode() == HloOpcode::kAsyncStart ||
           h->opcode() == HloOpcode::kCopyStart;
  };
  auto is_async_done = [](const HloInstruction* h) {
    return hlo_query::IsAsyncCollectiveDoneOp(h, /*include_send_recv=*/true) ||
           h->opcode() == HloOpcode::kAsyncDone ||
           h->opcode() == HloOpcode::kCopyDone;
  };
  auto is_boundary = [&](const HloInstruction* h) {
    return is_async_start(h) || is_async_done(h) ||
           hlo_query::IsCollectiveCommunicationOp(h->opcode());
  };
  auto is_sinkable = [&](const HloInstruction* h) {
    if (!(h->IsLoopFusion() || h->IsInputFusion()) || !h->shape().IsArray() ||
        h->HasSideEffect() || !h->control_predecessors().empty() ||
        !h->control_successors().empty() || h->user_count() == 0 ||
        h == computation->root_instruction() ||
        absl::c_any_of(h->users(), is_nop)) {
      return false;
    }
    return absl::c_all_of(h->operands(), [&](const HloInstruction* op) {
      if (!op->shape().IsArray()) {
        return false;
      }
      while (op->opcode() == HloOpcode::kBitcast) {
        op = op->operand(0);
      }
      if (op->opcode() == HloOpcode::kConstant) {
        return true;
      }
      return op->opcode() == HloOpcode::kParameter &&
             computation->IsEntryComputation() &&
             !module->input_output_alias_config().ParameterHasAlias(
                 op->parameter_number(), {});
    });
  };
  auto find_target = [&](size_t idx,
                         const absl::flat_hash_set<const HloInstruction*>& ok) {
    size_t target = seq.size();
    for (const HloInstruction* u : seq[idx]->users()) {
      auto it = absl::c_find(seq, u);
      if (it != seq.end()) {
        target = std::min(target, static_cast<size_t>(it - seq.begin()));
      }
    }
    if (target <= idx + 1 || target == seq.size()) {
      return seq.size();
    }
    for (size_t k = idx + 1; k < target; ++k) {
      if (is_boundary(seq[k]) && !ok.contains(seq[k])) {
        return seq.size();
      }
    }
    return target;
  };

  absl::flat_hash_set<const HloInstruction*> collapsible_dones;
  int open_async = 0;
  for (size_t i = 0; i < seq.size(); ++i) {
    HloInstruction* instr = seq[i];
    if (open_async == 0 && hlo_query::IsAsyncCollectiveStartOp(instr) &&
        instr->user_count() == 1 &&
        hlo_query::IsAsyncCollectiveDoneOp(instr->users()[0])) {
      HloInstruction* done = instr->users()[0];
      if (done->operand_count() == 1 && done->operand(0) == instr &&
          instr->control_successors().empty() &&
          done->control_predecessors().empty() &&
          !HasSchedulingAnnotation(instr) && !HasSchedulingAnnotation(done)) {
        double est_us = 0.0;
        size_t done_idx = seq.size();
        bool eligible = false;
        for (size_t j = i + 1; j < seq.size(); ++j) {
          if (seq[j] == done) {
            done_idx = j;
            break;
          }
          if (is_boundary(seq[j])) {
            eligible = false;
            break;
          }
          if (is_nop(seq[j])) {
            continue;
          }
          if (!is_sinkable(seq[j]) || find_target(j, {done}) == seq.size()) {
            eligible = false;
            break;
          }
          eligible = true;
          double bytes = ShapeUtil::ByteSizeOf(seq[j]->shape(), 8);
          for (const HloInstruction* op : seq[j]->operands()) {
            bytes += ShapeUtil::ByteSizeOf(op->shape(), 8);
          }
          est_us += bytes / device_info.memory_bandwidth() * 1e6 +
                    kKernelLaunchOverheadUs;
        }
        if (done_idx < seq.size()) {
          if (eligible && est_us < kRocmAsyncCollectiveSyncOverheadUs) {
            collapsible_dones.insert(done);
          }
          i = done_idx;
          continue;
        }
      }
    }
    if (is_async_start(instr)) {
      ++open_async;
    } else if (is_async_done(instr) && open_async > 0) {
      --open_async;
    }
  }

  bool changed = false;
  for (size_t idx = seq.size(); idx-- > 0;) {
    if (!is_sinkable(seq[idx])) {
      continue;
    }
    size_t target = find_target(idx, collapsible_dones);
    if (target < seq.size()) {
      std::rotate(seq.begin() + idx, seq.begin() + idx + 1,
                  seq.begin() + target);
      changed = true;
    }
  }
  if (changed) {
    module->schedule().set_sequence(computation, seq);
  }
  return changed;
}

}  // namespace

GpuConvertAsyncCollectivesToSync::GpuConvertAsyncCollectivesToSync(
    std::optional<se::DeviceDescription> device_info)
    : ConvertAsyncCollectivesToSync(/*is_nop=*/
                                    HloPredicateIsOp<
                                        HloOpcode::kParameter,
                                        HloOpcode::kConstant,
                                        HloOpcode::kBitcast,
                                        HloOpcode::kGetTupleElement>),
      device_info_(std::move(device_info)) {}

absl::Status GpuConvertAsyncCollectivesToSync::ConvertAsyncInstructionsToSync(
    HloComputation* computation,
    absl::Span<const std::pair<HloInstruction*, HloInstruction*>> async_pairs)
    const {
  for (auto& [async_start, async_done] : async_pairs) {
    // Tag the async start with is_sync = true.
    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                          async_start->backend_config<GpuBackendConfig>());
    gpu_config.mutable_collective_backend_config()->set_is_sync(true);
    ABSL_RETURN_IF_ERROR(async_start->set_backend_config(gpu_config));
  }
  return computation->ReplaceAsyncInstructionsWithSync(async_pairs);
}

absl::StatusOr<bool> GpuConvertAsyncCollectivesToSync::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;

  // The pre-scheduling annotator marks collectives that must execute
  // synchronously. After scheduling, restore their canonical synchronous form
  // independently of the overlap analysis below.
  if (module->has_schedule()) {
    for (HloComputation* computation :
         module->MakeNonfusionComputations(execution_threads)) {
      if (!module->schedule().is_computation_scheduled(computation)) {
        continue;
      }

      std::vector<std::pair<HloInstruction*, HloInstruction*>> async_pairs;
      for (HloInstruction* instruction : computation->instructions()) {
        if (!hlo_query::IsAsyncCollectiveStartOp(instruction) ||
            !IsGPUSyncCollective(*instruction)) {
          continue;
        }
        if (instruction->user_count() != 1 ||
            !hlo_query::IsAsyncCollectiveDoneOp(instruction->users()[0])) {
          continue;
        }
        HloInstruction* async_done = instruction->users()[0];
        async_pairs.push_back({instruction, async_done});
      }

      if (!async_pairs.empty()) {
        ABSL_RETURN_IF_ERROR(
            computation->ReplaceAsyncInstructionsWithSync(async_pairs));
        changed = true;
      }

      if (device_info_.has_value() &&
          device_info_->gpu_compute_capability().IsRocm()) {
        changed |= SinkHoistedParamFusions(computation, *device_info_);
      }
    }
  }

  ABSL_ASSIGN_OR_RETURN(
      bool converted_unoverlapped,
      ConvertAsyncCollectivesToSync::RunImpl(module, execution_threads));
  return changed || converted_unoverlapped;
}

}  // namespace xla::gpu
