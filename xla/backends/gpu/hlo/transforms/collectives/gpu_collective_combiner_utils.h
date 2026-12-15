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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_COLLECTIVES_GPU_COLLECTIVE_COMBINER_UTILS_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_COLLECTIVES_GPU_COLLECTIVE_COMBINER_UTILS_H_

#include <cstdint>
#include <optional>
#include <string>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {

// Adds information that `instr` has been pipelined to the
// `CollectiveBackendInfo`. It is up to the caller to decide when to invoke
// this.
absl::Status AppendPipelinedInstruction(HloInstruction* instr,
                                        HloInstruction* new_while_instr);

// Returns true if `instr` is a pipelined collective instruction.
bool IsPipelinedCollective(const HloInstruction& instr);

// Returns true if module contains any pipelined instruction. False otherwise.
bool ContainsPipelinedInstruction(const HloModule& module);

// Returns true if heuristic collective combining is enabled.
// Heuristic collective combining enables more aggressive optimizations based
// on the platform and HLO's topology.
bool EnableHeuristicCollectiveCombining(
    const HloModuleConfig& config,
    const se::DeviceDescription& device_description, int64_t nvlink_slice_size);

// Merges the CollectiveBackendConfig from all combined instructions onto the
// target instruction. The is_pipelined and is_spmd_generated fields are
// logical ORs over the source instructions. An explicitly known communication
// domain propagates over UNSPECIFIED; conflicting known domains are rejected.
absl::Status MergeCollectiveBackendConfig(
    absl::Span<HloInstruction* const> to_combine, HloInstruction* combined);

// Appends frontend attributes that constrain collective combining to
// `extra_args`. Values are length-prefixed so arbitrary frontend strings cannot
// produce colliding combiner keys.
void AppendFrontendAttributesToCombinerKey(const HloInstruction* instruction,
                                           std::string& extra_args);

// Marks `instr` as a combinable sync collective, or queries that annotation.
void AnnotateAsCombinableSyncCollective(HloInstruction* instr);
bool IsCombinableSyncCollective(const HloInstruction& instr);
bool ContainsCombinableSyncCollective(const HloModule& module);

// Annotates or reads the suggested combiner byte threshold on `module`.
void AnnotateWithSuggestedCombinerThreshold(HloModule* module,
                                            int64_t combiner_threshold);
std::optional<int64_t> SuggestedCombinerThreshold(const HloModule& module);

// Augments `Combiner::CombineKey` with pipelined status and frontend attrs.
template <typename Combiner, typename... Args>
std::optional<typename Combiner::GroupKey> DefaultGpuCombinerKey(
    const HloInstruction* instruction, Args... args) {
  std::optional<typename Combiner::GroupKey> key =
      Combiner::CombineKey(instruction, args...);
  if (!key.has_value()) {
    return std::nullopt;
  }
  std::string& extra_args = Combiner::GetGroupKeyExtraArgs(*key);
  if (IsPipelinedCollective(*instruction)) {
    absl::StrAppend(&extra_args, " pipelined=true");
  }
  AppendFrontendAttributesToCombinerKey(instruction, extra_args);
  return key;
}

// Like `DefaultGpuCombinerKey`, but only matches pipelined or combinable sync
// collectives (returns std::nullopt for other instructions).
template <typename Combiner, typename... Args>
std::optional<typename Combiner::GroupKey> CustomGpuCombinerKey(
    const HloInstruction* instruction, Args... args) {
  std::optional<typename Combiner::GroupKey> key =
      Combiner::CombineKey(instruction, args...);
  if (!key.has_value()) {
    return std::nullopt;
  }
  std::string& extra_args = Combiner::GetGroupKeyExtraArgs(*key);
  if (IsPipelinedCollective(*instruction)) {
    absl::StrAppend(&extra_args, " pipelined=true");
  } else if (IsCombinableSyncCollective(*instruction)) {
    absl::StrAppend(&extra_args, " sync=true");
  } else {
    return std::nullopt;
  }
  AppendFrontendAttributesToCombinerKey(instruction, extra_args);
  return key;
}

// Runs a GPU collective combiner with optional two-phase suggested-threshold
// heuristics when `*combine_threshold_in_bytes` equals the default threshold.
absl::StatusOr<bool> RunGpuCollectiveCombiner(
    const HloModule& module, int64_t* combine_threshold_in_bytes,
    int64_t default_combine_threshold_in_bytes,
    absl::FunctionRef<absl::StatusOr<bool>()> run_default_combiner,
    absl::FunctionRef<absl::StatusOr<bool>()> run_custom_combiner);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_COLLECTIVES_GPU_COLLECTIVE_COMBINER_UTILS_H_
