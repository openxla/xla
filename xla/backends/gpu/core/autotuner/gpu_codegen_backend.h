/* Copyright 2025 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_CORE_AUTOTUNER_GPU_CODEGEN_BACKEND_H_
#define XLA_BACKENDS_GPU_CORE_AUTOTUNER_GPU_CODEGEN_BACKEND_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu_topology.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tools/hlo_decomposer.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

// Abstract base class for GPU backends, implementing the Backend interface.
class GpuCodegenBackend : public CodegenBackend {
 public:
  // target_config, debug_options and compiler should outlive the backend.
  // TODO(b/447096292): Remove stream_executor from GpuCodegenBackend.
  GpuCodegenBackend(autotuner::Backend backend,
                    const DebugOptions* debug_options, Compiler* compiler,
                    const Compiler::GpuTargetConfig* target_config,
                    stream_executor::StreamExecutor* stream_executor = nullptr,
                    bool uses_last_output_for_scratch = false)
      : backend_(backend),
        stream_executor_(stream_executor),
        target_config_(*target_config),
        debug_options_(*debug_options),
        compiler_(compiler),
        uses_last_output_for_scratch_(uses_last_output_for_scratch) {}

  absl::string_view name() const override { return Backend_Name(backend_); }

  autotuner::Backend backend() const override { return backend_; }

  const Compiler::GpuTargetConfig& target_config() const {
    return target_config_;
  }
  const DebugOptions& debug_options() const { return debug_options_; }
  stream_executor::StreamExecutor* stream_executor() {
    return stream_executor_;
  }

  absl::StatusOr<std::unique_ptr<Executable>> Compile(
      const HloInstruction& hlo_instruction,
      const BackendConfig& config) override {
    // We only check that all the n-1 users are get tuple instructions,
    // ideally we should also check if they are extracting the first n-1
    // elements of the tuple and ignoring the last one. But for codegen backends
    // which uses last output for scratch, this is enough.
    bool instr_discards_last_output =
        hlo_instruction.shape().IsTuple() &&
        hlo_instruction.users().size() ==
            hlo_instruction.shape().tuple_shapes().size() - 1 &&
        absl::c_all_of(hlo_instruction.users(), [](const HloInstruction* user) {
          return user->opcode() == HloOpcode::kGetTupleElement;
        });
    bool extract_consumers =
        uses_last_output_for_scratch_ && instr_discards_last_output;

    std::unique_ptr<HloModule> hlo_module;
    HloInstruction* instruction_to_tune = nullptr;
    if (extract_consumers) {
      hlo_module = ExtractProducerConsumersIntoNewModule(hlo_instruction);
      instruction_to_tune =
          hlo_module->entry_computation()->GetInstructionWithName(
              hlo_instruction.name());
      TF_RET_CHECK(instruction_to_tune != nullptr);
    } else {
      hlo_module = ExtractInstructionIntoNewModule(hlo_instruction);
      instruction_to_tune = hlo_module->entry_computation()->root_instruction();
      // Backends with `uses_last_output_for_scratch_` (e.g. cuBLASLt inside a
      // dynamic_slice_fusion where CreateFusionBody attaches a GTE to every
      // tuple element) still store algorithm-dependent scratch workspace in the
      // trailing tuple element. Strip that trailing element from the autotuning
      // module's entry root so output verification never compares scratch data.
      if (uses_last_output_for_scratch_) {
        StripTrailingScratchOutput(*hlo_module);
      }
    }
    ABSL_RETURN_IF_ERROR(ApplyConfig(*instruction_to_tune, config));
    ABSL_RETURN_IF_ERROR(ClearDynamicSliceConfigs(*hlo_module));

    hlo_module->mutable_config().set_debug_options(debug_options_);
    AdjustDebugOptionsForAutotuning(
        hlo_module->mutable_config().mutable_debug_options());

    Compiler::CompileOptions options;
    options.gpu_topology = GetSingleDeviceGpuTopology("", target_config_);
    options.embed_hlo_module = false;
    ABSL_ASSIGN_OR_RETURN(auto optimized_module,
                          RunHloPasses(std::move(hlo_module), options));
    return compiler_->RunBackend(std::move(optimized_module), stream_executor_,
                                 options);
  }

  bool CanProduceWrongResults() const override { return false; }

  // Returns true if `shape` is a static rank-1 `s8` scratch workspace buffer.
  static bool IsRank1S8Workspace(const Shape& shape) {
    return shape.IsArray() && shape.is_static() && shape.element_type() == S8 &&
           shape.dimensions().size() == 1;
  }

  // Validates that resizing the trailing rank-1 `s8` workspace tuple element
  // (`ws_idx`) of an in-fusion custom call `instr` can be safely propagated
  // through inner GTEs, the enclosing fusion instruction, and any outer
  // `kTuple` users (without mutating the module).
  static absl::Status ValidateInFusionWorkspaceResize(
      const HloInstruction& instr, int64_t ws_idx) {
    const HloComputation* fusion_comp = instr.parent();
    if (fusion_comp == nullptr || !fusion_comp->IsFusionComputation()) {
      return absl::OkStatus();
    }
    auto has_output_alias_at_index = [](const HloInstruction* hlo,
                                        int64_t tuple_idx) {
      const auto* callable = DynCast<HloCallableInstruction>(hlo);
      if (callable == nullptr) {
        return false;
      }
      return absl::c_any_of(
          callable->output_to_operand_aliasing(), [&](const auto& alias) {
            return alias.first.empty() || alias.first.front() == tuple_idx;
          });
    };
    if (has_output_alias_at_index(&instr, ws_idx)) {
      return absl::FailedPreconditionError(
          "Cannot resize aliased in-fusion cuBLASLt workspace output.");
    }
    auto is_entry_root = [](const HloInstruction& hlo) {
      const HloModule* module = hlo.GetModule();
      return module != nullptr && module->entry_computation() != nullptr &&
             module->entry_computation()->root_instruction() == &hlo;
    };
    bool reached_entry_root = false;
    absl::flat_hash_set<int64_t> resized_fusion_indices;
    absl::flat_hash_set<const HloInstruction*> resized_arrays;
    auto validate_outer_tuple_propagation =
        [&is_entry_root, &reached_entry_root](
            auto&& self, const HloInstruction* hlo,
            absl::flat_hash_set<const HloInstruction*>& visited)
        -> absl::Status {
      if (!visited.insert(hlo).second) {
        return absl::OkStatus();
      }
      const HloComputation* parent = hlo->parent();
      if (parent != nullptr && parent->root_instruction() == hlo) {
        if (!is_entry_root(*hlo)) {
          return absl::FailedPreconditionError(
              "Cannot resize cuBLASLt workspace rooted in a non-entry "
              "computation.");
        }
        reached_entry_root = true;
      }
      for (const HloInstruction* user : hlo->users()) {
        if (user->opcode() != HloOpcode::kTuple) {
          return absl::FailedPreconditionError(
              "Cannot propagate resized cuBLASLt workspace through non-tuple "
              "user.");
        }
        ABSL_RETURN_IF_ERROR(self(self, user, visited));
      }
      return absl::OkStatus();
    };
    auto validate_fusion_element =
        [&is_entry_root, &has_output_alias_at_index, &reached_entry_root,
         &resized_fusion_indices, &resized_arrays,
         &validate_outer_tuple_propagation](
            const HloInstruction* fusion, int64_t tuple_idx,
            absl::flat_hash_set<const HloInstruction*>& visited)
        -> absl::Status {
      if (fusion == nullptr || !fusion->shape().IsTuple() || tuple_idx < 0 ||
          tuple_idx >=
              static_cast<int64_t>(fusion->shape().tuple_shapes().size()) ||
          !IsRank1S8Workspace(fusion->shape().tuple_shapes(tuple_idx))) {
        return absl::FailedPreconditionError(
            "Enclosing fusion shape does not match resized cuBLASLt "
            "workspace.");
      }
      if (has_output_alias_at_index(fusion, tuple_idx)) {
        return absl::FailedPreconditionError(
            "Cannot resize aliased enclosing fusion cuBLASLt workspace "
            "output.");
      }
      resized_fusion_indices.insert(tuple_idx);
      const HloComputation* parent = fusion->parent();
      if (parent != nullptr && parent->root_instruction() == fusion) {
        if (!is_entry_root(*fusion)) {
          return absl::FailedPreconditionError(
              "Cannot resize cuBLASLt workspace rooted in a non-entry "
              "computation.");
        }
        reached_entry_root = true;
      }
      for (const HloInstruction* user : fusion->users()) {
        if (user->opcode() == HloOpcode::kGetTupleElement) {
          if (user->tuple_index() == tuple_idx) {
            if (!IsRank1S8Workspace(user->shape())) {
              return absl::FailedPreconditionError(
                  "Enclosing fusion workspace GTE does not have rank-1 s8 "
                  "shape.");
            }
            resized_arrays.insert(user);
            ABSL_RETURN_IF_ERROR(validate_outer_tuple_propagation(
                validate_outer_tuple_propagation, user, visited));
          }
        } else if (user->opcode() == HloOpcode::kTuple) {
          ABSL_RETURN_IF_ERROR(validate_outer_tuple_propagation(
              validate_outer_tuple_propagation, user, visited));
        } else {
          return absl::FailedPreconditionError(
              "Cannot propagate resized cuBLASLt workspace through unsupported "
              "fusion user.");
        }
      }
      return absl::OkStatus();
    };

    const HloInstruction* root = fusion_comp->root_instruction();
    const HloInstruction* fusion = fusion_comp->FusionInstruction();

    std::vector<const HloInstruction*> ws_gtes;
    for (const HloInstruction* user : instr.users()) {
      if (user->opcode() == HloOpcode::kGetTupleElement) {
        if (user->tuple_index() == ws_idx) {
          if (!IsRank1S8Workspace(user->shape())) {
            return absl::FailedPreconditionError(
                "In-fusion cuBLASLt workspace GTE does not have rank-1 s8 "
                "shape.");
          }
          ws_gtes.push_back(user);
        }
      } else {
        return absl::FailedPreconditionError(
            "Cannot resize in-fusion cuBLASLt workspace with non-GTE user.");
      }
    }

    for (const HloInstruction* ws_gte : ws_gtes) {
      for (const HloInstruction* gte_user : ws_gte->users()) {
        if (gte_user != root || root->opcode() != HloOpcode::kTuple) {
          return absl::FailedPreconditionError(
              "Cannot resize in-fusion cuBLASLt workspace consumed by a "
              "non-root-tuple instruction.");
        }
      }
    }

    absl::flat_hash_set<const HloInstruction*> visited;
    if (root == &instr) {
      ABSL_RETURN_IF_ERROR(validate_fusion_element(fusion, ws_idx, visited));
    } else if (absl::c_linear_search(ws_gtes, root)) {
      if (fusion == nullptr || !IsRank1S8Workspace(fusion->shape())) {
        return absl::FailedPreconditionError(
            "Enclosing fusion root shape does not match resized cuBLASLt "
            "workspace GTE.");
      }
      if (const auto* fusion_callable = DynCast<HloCallableInstruction>(fusion);
          fusion_callable != nullptr &&
          !fusion_callable->output_to_operand_aliasing().empty()) {
        return absl::FailedPreconditionError(
            "Cannot resize aliased enclosing fusion cuBLASLt workspace "
            "output.");
      }
      resized_arrays.insert(fusion);
      ABSL_RETURN_IF_ERROR(validate_outer_tuple_propagation(
          validate_outer_tuple_propagation, fusion, visited));
    } else if (root->opcode() == HloOpcode::kTuple && !ws_gtes.empty()) {
      for (int64_t r_idx = 0; r_idx < root->operand_count(); ++r_idx) {
        if (!absl::c_linear_search(ws_gtes, root->operand(r_idx))) {
          continue;
        }
        if (!IsRank1S8Workspace(root->shape().tuple_shapes(r_idx))) {
          return absl::FailedPreconditionError(
              "Fusion root tuple element does not match rank-1 s8 workspace.");
        }
        ABSL_RETURN_IF_ERROR(validate_fusion_element(fusion, r_idx, visited));
      }
    }

    if (reached_entry_root && fusion != nullptr) {
      const HloModule* module = fusion->GetModule();
      if (module != nullptr && module->entry_computation() != nullptr &&
          module->input_output_alias_config().OutputHasAnyAlias()) {
        const HloInstruction* entry_root =
            module->entry_computation()->root_instruction();
        ABSL_RETURN_IF_ERROR(
            module->input_output_alias_config().ForEachAliasWithStatus(
                [&](const ShapeIndex& output_index,
                    const HloInputOutputAliasConfig::Alias&) -> absl::Status {
                  const HloInstruction* cur = entry_root;
                  for (int64_t depth = 0;
                       depth < static_cast<int64_t>(output_index.size());
                       ++depth) {
                    if (resized_arrays.contains(cur)) {
                      return absl::FailedPreconditionError(
                          "Cannot resize cuBLASLt workspace with entry "
                          "input-output alias.");
                    }
                    const int64_t elem_idx = output_index[depth];
                    if (cur == fusion) {
                      if (resized_fusion_indices.contains(elem_idx)) {
                        return absl::FailedPreconditionError(
                            "Cannot resize cuBLASLt workspace with entry "
                            "input-output alias.");
                      }
                      return absl::OkStatus();
                    }
                    if (cur->opcode() == HloOpcode::kTuple && elem_idx >= 0 &&
                        elem_idx < cur->operand_count()) {
                      cur = cur->operand(elem_idx);
                      continue;
                    }
                    return absl::OkStatus();
                  }
                  if (cur == fusion || resized_arrays.contains(cur) ||
                      visited.contains(cur)) {
                    return absl::FailedPreconditionError(
                        "Cannot resize cuBLASLt workspace with entry "
                        "input-output alias.");
                  }
                  return absl::OkStatus();
                }));
      }
    }
    return absl::OkStatus();
  }

  // Returns true if `instr` either has no trailing rank-1 `s8` workspace tuple
  // element (or is not inside a fusion), or its workspace can be safely resized
  // through the enclosing fusion instruction and outer `kTuple` users.
  static bool CanResizeInFusionWorkspace(const HloInstruction& instr) {
    if (!instr.shape().IsTuple() || instr.shape().tuple_shapes().empty()) {
      return true;
    }
    const int64_t ws_idx = instr.shape().tuple_shapes().size() - 1;
    if (!IsRank1S8Workspace(instr.shape().tuple_shapes(ws_idx))) {
      return true;
    }
    return ValidateInFusionWorkspaceResize(instr, ws_idx).ok();
  }

  // If `module`'s entry root is a tuple of size >= 2 whose trailing element is
  // a rank-1 `s8` scratch workspace buffer, strips that trailing element from
  // the entry root and updates the entry result layout so output verification
  // never compares algorithm-dependent scratch data. Non-scratch trailing
  // elements (e.g. epilogue aux outputs or scalar amax) are left untouched.
  static void StripTrailingScratchOutput(HloModule& module) {
    HloComputation* entry = module.entry_computation();
    HloInstruction* root = entry->root_instruction();
    if (!root->shape().IsTuple() || root->shape().tuple_shapes().size() < 2) {
      return;
    }
    const Shape& last_shape = root->shape().tuple_shapes().back();
    if (!IsRank1S8Workspace(last_shape)) {
      return;
    }
    const int64_t num_outputs = root->shape().tuple_shapes().size() - 1;
    HloInstruction* new_root = nullptr;
    if (num_outputs == 1) {
      new_root =
          entry->AddInstruction(HloInstruction::CreateGetTupleElement(root, 0));
    } else {
      std::vector<HloInstruction*> outputs;
      outputs.reserve(num_outputs);
      for (int64_t i = 0; i < num_outputs; ++i) {
        outputs.push_back(entry->AddInstruction(
            HloInstruction::CreateGetTupleElement(root, i)));
      }
      new_root = entry->AddInstruction(HloInstruction::CreateTuple(outputs));
    }
    entry->set_root_instruction(new_root, /*accept_different_shape=*/true);
    *module.mutable_entry_computation_layout()->mutable_result_layout() =
        ShapeLayout(new_root->shape());
  }

  // Clears all `DynamicSliceConfig`s in `module`. Extracted autotuning modules
  // have no enclosing while loop and synthetic offset operands, so slice
  // offsets must be computed from the operands.
  static absl::Status ClearDynamicSliceConfigs(HloModule& module) {
    for (HloComputation* computation : module.computations()) {
      for (HloInstruction* instr : computation->instructions()) {
        if (instr->opcode() != HloOpcode::kDynamicSlice &&
            instr->opcode() != HloOpcode::kDynamicUpdateSlice) {
          continue;
        }
        if (!instr->has_backend_config()) {
          continue;
        }
        ABSL_ASSIGN_OR_RETURN(GpuBackendConfig backend_config,
                              instr->backend_config<GpuBackendConfig>());
        if (!backend_config.has_dynamic_slice_config()) {
          continue;
        }
        backend_config.clear_dynamic_slice_config();
        ABSL_RETURN_IF_ERROR(instr->set_backend_config(backend_config));
      }
    }
    return absl::OkStatus();
  }

  static void AdjustDebugOptionsForAutotuning(DebugOptions& debug_options) {
    debug_options.set_xla_enable_dumping(false);
    debug_options.set_xla_gpu_dump_llvmir(false);
    // Avoid using another thread pool.
    debug_options.set_xla_gpu_force_compilation_parallelism(1);
    // Avoid using GPU graphs as we don't want to measure graph construction
    // time.
    debug_options.clear_xla_gpu_enable_command_buffer();
    // Avoid using async dot as we don't want to measure event overheads.
    debug_options.set_xla_gpu_async_dot(false);
    // Extracted autotuning modules are single instructions, so skip latency
    // hiding and cost-model stats collection instead of rebuilding the SoL
    // latency estimator for every candidate.
    debug_options.set_xla_gpu_enable_latency_hiding_scheduler(false);
    debug_options.set_xla_gpu_collect_cost_model_stats(false);
    debug_options.set_xla_embed_ir_in_executable(false);
    debug_options.set_xla_gpu_kernel_cache_file("");
    debug_options.set_xla_gpu_experimental_enable_checksum_tracing_on_thunks(
        false);
    debug_options.set_xla_gpu_detect_nan(DebugOptions::DETECTION_MODE_NONE);
    debug_options.set_xla_enable_scoped_logging_timers(false);
    debug_options.set_xla_gpu_executable_embed_debug_info(false);
    // Avoid dumping compilation steps.
    debug_options.set_xla_gpu_dump_autotune_results_to("");
    debug_options.set_xla_dump_autotune_cache_to("");
    debug_options.set_xla_gpu_load_autotune_results_from("");
    debug_options.set_xla_load_autotune_cache_from("");
    debug_options.set_xla_dump_autotune_logs_to("");
    debug_options.clear_xla_run_hlo_passes_starting_from();
  }

 private:
  // Optimize the HLO module.
  // TODO(b/407494653): Remove this when XLA pipelines is fixed and we autotune
  // only optimized and fused HLOs.
  virtual absl::StatusOr<std::unique_ptr<HloModule>> RunHloPasses(
      std::unique_ptr<HloModule> hlo_module,
      const Compiler::CompileOptions& options) {
    // No additional passes needed for most backends.
    return hlo_module;
  };

  virtual bool IsSupported(const HloInstruction& instr) = 0;

  friend class FissionBackend;

  autotuner::Backend backend_;
  stream_executor::StreamExecutor* stream_executor_;
  const Compiler::GpuTargetConfig& target_config_;
  const DebugOptions& debug_options_;
  // TODO(b/407494653): remove compiler when we don't need to run any HLO passes
  // and the codegen backend can directly produce an executable without a
  // compiler instance.
  Compiler* compiler_;
  bool uses_last_output_for_scratch_ = false;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_CORE_AUTOTUNER_GPU_CODEGEN_BACKEND_H_
