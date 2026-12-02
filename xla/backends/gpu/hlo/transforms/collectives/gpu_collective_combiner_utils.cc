/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/collectives/gpu_collective_combiner_utils.h"

#include <cstdint>
#include <optional>
#include <string>

#include "absl/functional/function_ref.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_domain.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/side_effect_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"

namespace xla::gpu {
namespace {
constexpr char kCollectiveSyncAttr[] = "sync_collective";
constexpr char kSuggestedCombinerThresholdAttr[] =
    "suggested_combiner_threshold";
}  // namespace

absl::Status AppendPipelinedInstruction(HloInstruction* instr,
                                        HloInstruction* new_while_instr) {
  if (!IsCollective(instr)) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(auto config,
                        instr->backend_config<gpu::GpuBackendConfig>());
  config.mutable_collective_backend_config()->set_is_pipelined(true);
  return instr->set_backend_config(config);
}

bool IsPipelinedCollective(const HloInstruction& instr) {
  auto backend_config = instr.backend_config<GpuBackendConfig>();
  if (!backend_config.ok()) {
    VLOG(2) << "Cannot read backend config for: " << instr.ToString();
    return false;
  }
  return backend_config->collective_backend_config().is_pipelined();
}

bool ContainsPipelinedInstruction(const HloModule& module) {
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instr : computation->instructions()) {
      if (IsPipelinedCollective(*instr)) {
        return true;
      }
    }
  }
  return false;
}

bool EnableHeuristicCollectiveCombining(
    const HloModuleConfig& config,
    const se::DeviceDescription& device_description,
    int64_t nvlink_slice_size) {
  if (!config.debug_options()
           .xla_gpu_experimental_enable_heuristic_collective_combining()) {
    return false;
  }
  se::CudaComputeCapability cc = device_description.cuda_compute_capability();
  // Heuristic collective combining is not turned on before Ampere GPUs.
  if (!cc.IsAtLeastAmpere()) {
    return false;
  }
  if (IsIntraNVLinkDomain(config, nvlink_slice_size)) {
    VLOG(1) << "Disabled heuristic collective combining for intra-NVLink "
               "domain communication: HLO device count "
            << (config.num_partitions() * config.replica_count())
            << " <= NVLink slice size " << nvlink_slice_size;
    return false;
  }
  VLOG(1) << "Enabled heuristic collective combining for inter-NVLink domain "
             "communication: HLO device count "
          << (config.num_partitions() * config.replica_count())
          << " > NVLink slice size " << nvlink_slice_size;
  return true;
}

absl::Status MergeCollectiveBackendConfig(
    absl::Span<HloInstruction* const> to_combine, HloInstruction* combined) {
  ABSL_ASSIGN_OR_RETURN(auto config,
                        combined->backend_config<gpu::GpuBackendConfig>());
  bool any_pipelined = false;
  bool any_spmd_generated = false;
  CollectiveCommunicationDomain communication_domain =
      kUnspecifiedCollectiveDomain;

  for (const HloInstruction* inst : to_combine) {
    auto src_config = inst->backend_config<GpuBackendConfig>();
    if (src_config.ok()) {
      const CollectiveBackendConfig& collective_config =
          src_config->collective_backend_config();
      any_pipelined |= collective_config.is_pipelined();
      ABSL_ASSIGN_OR_RETURN(
          communication_domain,
          JoinCollectiveCommunicationDomains(
              communication_domain, collective_config.communication_domain()));
    }
    // IsSpmdGenerated checks both the frontend attribute (set by the SPMD
    // partitioner) and the backend config field (set on earlier combines).
    any_spmd_generated |= IsSpmdGenerated(*inst);
  }

  CollectiveBackendConfig* collective_config =
      config.mutable_collective_backend_config();
  collective_config->set_is_pipelined(any_pipelined);
  collective_config->set_is_spmd_generated(any_spmd_generated);
  collective_config->set_communication_domain(communication_domain);

  return combined->set_backend_config(config);
}

void AppendFrontendAttributesToCombinerKey(const HloInstruction* instruction,
                                           std::string& extra_args) {
  if (!instruction->has_frontend_attributes()) {
    return;
  }

  auto append_attribute = [&](absl::string_view name, absl::string_view value) {
    absl::StrAppend(&extra_args, " frontend_attribute=", name.size(), ":", name,
                    value.size(), ":", value);
  };

  if (std::optional<std::string> combiner_key =
          instruction->get_frontend_attribute(kCombinerKeyAttr)) {
    append_attribute(kCombinerKeyAttr, *combiner_key);
  }

  std::optional<std::string> collective_group_key =
      instruction->get_frontend_attribute(kCollectiveGroupKeyAttr);
  if (!collective_group_key.has_value() || collective_group_key->empty()) {
    return;
  }
  append_attribute(kCollectiveGroupKeyAttr, *collective_group_key);
}

void AnnotateAsCombinableSyncCollective(HloInstruction* instr) {
  instr->add_frontend_attribute(kCollectiveSyncAttr, "true");
}

bool IsCombinableSyncCollective(const HloInstruction& instr) {
  return instr.get_frontend_attribute(kCollectiveSyncAttr).value_or("false") ==
         "true";
}

bool ContainsCombinableSyncCollective(const HloModule& module) {
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instr : computation->instructions()) {
      if (IsCombinableSyncCollective(*instr)) {
        return true;
      }
    }
  }
  return false;
}

std::optional<int64_t> SuggestedCombinerThreshold(const HloModule& module) {
  auto it =
      module.frontend_attributes().map().find(kSuggestedCombinerThresholdAttr);
  if (it == module.frontend_attributes().map().end()) {
    return std::nullopt;
  }
  int64_t combiner_threshold;
  if (!absl::SimpleAtoi(it->second, &combiner_threshold)) {
    return std::nullopt;
  }
  return combiner_threshold;
}

void AnnotateWithSuggestedCombinerThreshold(HloModule* module,
                                            int64_t combiner_threshold) {
  module->add_frontend_attribute(kSuggestedCombinerThresholdAttr,
                                 absl::StrCat(combiner_threshold));
}

absl::StatusOr<bool> RunGpuCollectiveCombiner(
    const HloModule& module, int64_t* combine_threshold_in_bytes,
    int64_t default_combine_threshold_in_bytes,
    absl::FunctionRef<absl::StatusOr<bool>()> run_default_combiner,
    absl::FunctionRef<absl::StatusOr<bool>()> run_custom_combiner) {
  if (combine_threshold_in_bytes == nullptr) {
    return absl::InvalidArgumentError(
        "combine_threshold_in_bytes must not be null.");
  }
  if (*combine_threshold_in_bytes != default_combine_threshold_in_bytes) {
    return run_default_combiner();
  }
  // Combine pipelined and sync collectives up to the suggested threshold first,
  // then combine the remaining collectives up to the default threshold.
  bool changed = false;
  if (std::optional<int64_t> suggested_threshold =
          SuggestedCombinerThreshold(module)) {
    *combine_threshold_in_bytes = *suggested_threshold;
    absl::StatusOr<bool> combined = run_custom_combiner();
    *combine_threshold_in_bytes = default_combine_threshold_in_bytes;
    ABSL_ASSIGN_OR_RETURN(bool custom_changed, combined);
    changed |= custom_changed;
  }
  ABSL_ASSIGN_OR_RETURN(bool default_changed, run_default_combiner());
  return changed || default_changed;
}

}  // namespace xla::gpu
