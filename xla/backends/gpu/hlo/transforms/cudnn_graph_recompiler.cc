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

#include "xla/backends/gpu/hlo/transforms/cudnn_graph_recompiler.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend.h"
#include "tsl/platform/protobuf.h"
#include "xla/backends/gpu/executable/gpu_executable.pb.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_custom_call_compiler.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_compiler.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_utils.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/buffer_assignment.pb.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/shaped_slice.pb.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/abi/executable_abi_version.pb.h"
#include "xla/stream_executor/cuda/cuda_platform_id.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

std::optional<se::SemanticVersion> GetGraphCudnnVersion(
    absl::string_view serialized_graph) {
  nlohmann::json graph_json = nlohmann::json::from_ubjson(
      serialized_graph.begin(), serialized_graph.end(),
      /*strict=*/true, /*allow_exceptions=*/false);
  if (graph_json.is_discarded() || !graph_json.is_object()) {
    return std::nullopt;
  }
  auto it = graph_json.find("cudnn_backend_version");
  if (it == graph_json.end() || !it->is_string()) {
    return std::nullopt;
  }
  absl::StatusOr<se::SemanticVersion> version =
      se::SemanticVersion::ParseFromString(it->get_ref<const std::string&>());
  if (!version.ok()) {
    return std::nullopt;
  }
  return *version;
}

struct CompiledSnippet {
  std::string serialized_graph;
  int64_t workspace_size = 0;
  bool has_workspace_arg = false;
  std::string instr_name;
};

std::optional<se::SemanticVersion> FindStaleCudnnVersion(
    const GpuExecutableProto& executable_proto,
    const se::DeviceDescription& device_description) {
  if (executable_proto.dnn_compiled_graphs().empty() ||
      !device_description.gpu_compute_capability().IsCuda()) {
    return std::nullopt;
  }
  if (executable_proto.has_gpu_compute_capability()) {
    absl::StatusOr<se::GpuComputeCapability> proto_cc =
        se::GpuComputeCapability::FromProto(
            executable_proto.gpu_compute_capability());
    if (proto_cc.ok() &&
        *proto_cc != device_description.gpu_compute_capability()) {
      return std::nullopt;
    }
  }
  const se::SemanticVersion loaded_version = device_description.dnn_version();
  if (loaded_version == se::SemanticVersion{0, 0, 0}) {
    return std::nullopt;
  }
  // Read `cudnn_backend_version` from the serialized graph instead of
  // `executable_abi_version`, because deviceless AOT builds stamp the target
  // spec's `dnn_version` rather than the linked cuDNN that built the graphs.
  std::optional<se::SemanticVersion> compiled_version = GetGraphCudnnVersion(
      executable_proto.dnn_compiled_graphs().begin()->second);
  if (!compiled_version.has_value() || *compiled_version == loaded_version) {
    return std::nullopt;
  }
  return compiled_version;
}

absl::StatusOr<se::dnn::DnnSupport*> GetDnnSupport(
    const se::DeviceDescription& device_description) {
  auto fail = [&] {
    return absl::FailedPreconditionError(absl::StrCat(
        "No initialized CUDA StreamExecutor with DnnSupport matches target "
        "device (",
        device_description.gpu_compute_capability().ToString(), ", core_count=",
        device_description.core_count(), ") to recompile cuDNN graphs."));
  };
  absl::StatusOr<se::Platform*> platform =
      se::PlatformManager::PlatformWithId(se::cuda::kCudaPlatformId);
  if (!platform.ok()) {
    return fail();
  }
  absl::StatusOr<se::StreamExecutor*> executor = (*platform)->FindExisting(0);
  if (!executor.ok()) {
    return fail();
  }
  const se::DeviceDescription& exec_desc = (*executor)->GetDeviceDescription();
  if (exec_desc.gpu_compute_capability() !=
          device_description.gpu_compute_capability() ||
      exec_desc.core_count() != device_description.core_count()) {
    return fail();
  }
  se::dnn::DnnSupport* dnn = (*executor)->AsDnn();
  return dnn != nullptr ? absl::StatusOr<se::dnn::DnnSupport*>(dnn) : fail();
}

absl::StatusOr<int64_t> GetAllocatedWorkspaceSize(const CudnnThunkProto& cudnn,
                                                  bool has_workspace_arg) {
  if (!has_workspace_arg) {
    return 0;
  }
  TF_RET_CHECK(cudnn.args_size() > 0);
  return cudnn.args(cudnn.args_size() - 1).slice().size();
}

absl::StatusOr<CompiledSnippet> CompileCudnnSnippet(
    const HloModuleProto& snippet_proto, const CudnnThunkProto& cudnn,
    const se::DeviceDescription& device_description,
    const DebugOptions& debug_options, se::dnn::DnnSupport*& dnn_support) {
  ABSL_ASSIGN_OR_RETURN(
      HloModuleConfig config,
      HloModule::CreateModuleConfigFromProto(snippet_proto, debug_options));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> snippet_module,
                        HloModule::CreateFromProto(snippet_proto, config));
  const HloComputation* entry = snippet_module->entry_computation();
  TF_RET_CHECK(entry != nullptr && entry->root_instruction() != nullptr);
  const HloInstruction* root = entry->root_instruction();
  if (!IsCudnnFusion(*root) && root->opcode() != HloOpcode::kCustomCall) {
    return absl::InternalError(absl::StrCat(
        "Expected cuDNN fusion or custom-call root in HLO snippet for "
        "fingerprint '",
        cudnn.fingerprint(), "', got ", HloOpcodeString(root->opcode())));
  }

  const bool has_workspace_arg =
      root->opcode() == HloOpcode::kCustomCall ||
      IsWorkspaceAllocationRoot(
          *Cast<HloFusionInstruction>(root)->fused_expression_root());
  ABSL_ASSIGN_OR_RETURN(const int64_t allocated_workspace,
                        GetAllocatedWorkspaceSize(cudnn, has_workspace_arg));

  if (dnn_support == nullptr) {
    ABSL_ASSIGN_OR_RETURN(dnn_support, GetDnnSupport(device_description));
  }
  absl::StatusOr<SerializedCudnnGraph> compiled =
      root->opcode() == HloOpcode::kFusion
          ? CuDnnFusionCompiler::CompileFusion(
                *dnn_support, device_description,
                *Cast<HloFusionInstruction>(root), allocated_workspace)
          : CuDnnCustomCallCompiler::CompileCustomCall(
                *dnn_support, device_description,
                *Cast<HloCustomCallInstruction>(root), allocated_workspace);
  ABSL_RETURN_IF_ERROR(compiled.status());
  TF_RET_CHECK(compiled->workspace_size >= 0);
  return CompiledSnippet{std::move(compiled->serialized_graph),
                         compiled->workspace_size, has_workspace_arg,
                         std::string(root->name())};
}

void ApplyRecompiledGraphs(
    GpuExecutableProto& executable_proto,
    const se::SemanticVersion& loaded_version,
    absl::Span<CudnnThunkProto* const> cudnn_thunks,
    absl::flat_hash_map<absl::string_view, CompiledSnippet>& compiled_by_fp) {
  executable_proto.mutable_executable_abi_version()
      ->mutable_cuda_platform_version()
      ->set_cudnn_version(loaded_version.ToString());

  for (CudnnThunkProto* cudnn : cudnn_thunks) {
    const CompiledSnippet& cached = compiled_by_fp.at(cudnn->fingerprint());
    const int64_t allocated_workspace =
        cached.has_workspace_arg
            ? cudnn->args(cudnn->args_size() - 1).slice().size()
            : 0;
    if (cached.workspace_size == 0 && allocated_workspace > 0) {
      ShapedSliceProto* ws = cudnn->mutable_args(cudnn->args_size() - 1);
      ws->mutable_slice()->set_size(0);
      *ws->mutable_shape() =
          ShapeUtil::MakeShape(ws->shape().element_type(), {0}).ToProto();
    }
    cudnn->clear_target_device();
  }

  executable_proto.mutable_dnn_compiled_graphs()->clear();
  for (auto& [fingerprint, compiled] : compiled_by_fp) {
    executable_proto.mutable_dnn_compiled_graphs()->emplace(
        std::string(fingerprint), std::move(compiled.serialized_graph));
  }
}

void CollectCudnnThunkProtos(
    tsl::protobuf::RepeatedPtrField<ThunkProto>* thunks,
    std::vector<CudnnThunkProto*>& out) {
  for (ThunkProto& thunk : *thunks) {
    switch (thunk.impl_case()) {
      case ThunkProto::kCudnnThunk:
        out.push_back(thunk.mutable_cudnn_thunk());
        break;
      case ThunkProto::kSequentialThunk:
        CollectCudnnThunkProtos(
            thunk.mutable_sequential_thunk()->mutable_thunks(), out);
        break;
      case ThunkProto::kConditionalThunk:
        for (ThunkSequenceProto& branch :
             *thunk.mutable_conditional_thunk()->mutable_branch_thunks()) {
          CollectCudnnThunkProtos(branch.mutable_thunks(), out);
        }
        break;
      case ThunkProto::kWhileThunk:
        CollectCudnnThunkProtos(thunk.mutable_while_thunk()
                                    ->mutable_condition_thunk_sequence()
                                    ->mutable_thunks(),
                                out);
        CollectCudnnThunkProtos(thunk.mutable_while_thunk()
                                    ->mutable_body_thunk_sequence()
                                    ->mutable_thunks(),
                                out);
        break;
      case ThunkProto::kAsyncStartThunk:
        CollectCudnnThunkProtos(thunk.mutable_async_start_thunk()
                                    ->mutable_thunks()
                                    ->mutable_thunks(),
                                out);
        break;
      case ThunkProto::kDynamicSliceFusionThunk:
        CollectCudnnThunkProtos(thunk.mutable_dynamic_slice_fusion_thunk()
                                    ->mutable_embedded_thunks()
                                    ->mutable_thunks(),
                                out);
        break;
      default:
        break;
    }
  }
}

}  // namespace

absl::Status RecompileCudnnGraphsIfNeeded(
    GpuExecutableProto& executable_proto,
    const se::DeviceDescription& device_description,
    const DebugOptions& debug_options) {
  std::optional<se::SemanticVersion> compiled_version =
      FindStaleCudnnVersion(executable_proto, device_description);
  if (!compiled_version.has_value()) {
    return absl::OkStatus();
  }

  std::vector<CudnnThunkProto*> cudnn_thunks;
  CollectCudnnThunkProtos(executable_proto.mutable_thunks(), cudnn_thunks);
  if (cudnn_thunks.empty()) {
    return absl::OkStatus();
  }

  const se::SemanticVersion loaded_version = device_description.dnn_version();
  LOG(INFO) << "Recompiling cuDNN graphs (compiled with cuDNN "
            << compiled_version->ToString() << ", loaded cuDNN "
            << loaded_version.ToString() << ").";

  const DebugOptions& recompile_debug_options =
      executable_proto.hlo_module_with_config().config().has_debug_options()
          ? executable_proto.hlo_module_with_config().config().debug_options()
          : debug_options;

  se::dnn::DnnSupport* dnn_support = nullptr;
  const auto& snippets = executable_proto.dnn_compiled_graphs_hlo();
  absl::flat_hash_map<absl::string_view, CompiledSnippet> compiled_by_fp;
  for (const CudnnThunkProto* cudnn : cudnn_thunks) {
    const std::string& fingerprint = cudnn->fingerprint();
    auto [it, inserted] = compiled_by_fp.try_emplace(fingerprint);
    if (inserted) {
      if (!snippets.contains(fingerprint)) {
        return absl::FailedPreconditionError(
            absl::StrCat("Cannot recompile cuDNN graphs after cuDNN version "
                         "change (compiled with ",
                         compiled_version->ToString(), ", loaded ",
                         loaded_version.ToString(),
                         ") because no HLO snippet for fingerprint '",
                         fingerprint, "' is available."));
      }
      ABSL_ASSIGN_OR_RETURN(
          it->second, CompileCudnnSnippet(
                          snippets.at(fingerprint), *cudnn, device_description,
                          recompile_debug_options, dnn_support));
    }

    const CompiledSnippet& cached = it->second;
    ABSL_ASSIGN_OR_RETURN(
        const int64_t allocated_workspace,
        GetAllocatedWorkspaceSize(*cudnn, cached.has_workspace_arg));
    if (cached.workspace_size > allocated_workspace) {
      return absl::InternalError(absl::StrCat(
          "Recompiled cuDNN graph for '", cached.instr_name, "' requires ",
          cached.workspace_size, " bytes of workspace, exceeding allocated ",
          allocated_workspace, " bytes."));
    }
  }

  ApplyRecompiledGraphs(executable_proto, loaded_version, cudnn_thunks,
                        compiled_by_fp);
  return absl::OkStatus();
}

}  // namespace xla::gpu
