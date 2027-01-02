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

#include "xla/stream_executor/cuda/cuda_command_buffer_device_updater.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/command_buffer_device_updater.h"
#include "xla/stream_executor/cuda/command_buffer_kernels.h"
#include "xla/stream_executor/cuda/cuda_executor.h"
#include "xla/stream_executor/cuda/cuda_kernel.h"
#include "xla/stream_executor/cuda/cuda_status.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_handle.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/gpu_command_buffer.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/typed_kernel_factory.h"  // IWYU pragma: keep, required for FactoryType::Create
#include "xla/util.h"

namespace stream_executor::gpu {
namespace {

absl::StatusOr<CUgraphDeviceNode> SetDeviceUpdatableNode(CUgraphNode node) {
  CUkernelNodeAttrValue attr{};
  attr.deviceUpdatableKernelNode.deviceUpdatable = 1;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuGraphKernelNodeSetAttribute(
          node, CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, &attr),
      "Failed to mark CUDA graph kernel node as device-updatable"));
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuGraphKernelNodeGetAttribute(
          node, CU_LAUNCH_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, &attr),
      "Failed to query device-updatable handle for CUDA graph kernel node"));
  return attr.deviceUpdatableKernelNode.devNode;
}

CUgraphNode ToCudaGraphNode(const CommandBuffer::Command* cmd) {
  return absl::bit_cast<CUgraphNode>(
      static_cast<const GpuCommandBuffer::GpuCommand*>(cmd)->handle);
}

std::pair<ThreadDim, BlockDim> GetGrid(uint32_t num_total) {
  constexpr uint32_t kWarpSize = 32;
  constexpr uint32_t kMaxThreadsPerBlock = 256;
  constexpr uint32_t kMaxBlocks = 1024;
  const uint32_t threads_per_block = std::min(
      xla::RoundUpTo<uint32_t>(num_total, kWarpSize), kMaxThreadsPerBlock);
  const uint32_t num_blocks =
      std::min(xla::CeilOfRatio(num_total, threads_per_block), kMaxBlocks);
  return {ThreadDim(threads_per_block, 1, 1), BlockDim(num_blocks, 1, 1)};
}

absl::StatusOr<uint32_t> GetValidatedParamOffset(CUfunction func,
                                                 uint32_t param_index,
                                                 uint32_t param_byte_offset) {
  size_t param_offset = 0;
  size_t param_size = 0;
  const CUresult result =
      cuFuncGetParamInfo(func, param_index, &param_offset, &param_size);
  if (result == CUDA_ERROR_INVALID_VALUE) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid kernel parameter index %u for cuFuncGetParamInfo.",
        param_index));
  }
  ABSL_RETURN_IF_ERROR(
      cuda::ToStatus(result, "Failed to query kernel param info"));
  if (param_byte_offset > param_size ||
      param_size - param_byte_offset < sizeof(uint64_t)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Kernel parameter %u relocation [%u, %zu) exceeds param size %zu.",
        param_index, param_byte_offset,
        static_cast<size_t>(param_byte_offset) + sizeof(uint64_t), param_size));
  }
  if (param_offset > std::numeric_limits<uint32_t>::max() - param_byte_offset) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Kernel parameter %u total offset %zu overflows uint32_t.", param_index,
        param_offset + param_byte_offset));
  }
  return static_cast<uint32_t>(param_offset + param_byte_offset);
}

}  // namespace

bool CudaCommandBufferDeviceUpdater::IsSupported(
    CommandBuffer::Mode mode, const DeviceDescription& desc) {
  return mode == CommandBuffer::Mode::kPrimary &&
         desc.driver_version() >= SemanticVersion{12, 4, 0} &&
         desc.cuda_compute_capability().IsAtLeastHopper();
}

CudaCommandBufferDeviceUpdater::CudaCommandBufferDeviceUpdater(
    GpuCommandBuffer* command_buffer, StreamExecutor* executor)
    : command_buffer_(command_buffer),
      executor_(static_cast<CudaExecutor*>(executor)) {}

absl::StatusOr<const CommandBuffer::Command*>
CudaCommandBufferDeviceUpdater::CreateLaunch(
    const ThreadDim& threads, const BlockDim& blocks,
    const std::optional<ClusterDim>& cluster_dims, const Kernel& kernel,
    const KernelArgs& args,
    absl::Span<const CommandBuffer::Command* const> dependencies,
    StreamPriority priority, absl::Span<const KernelParamMetadata> metadata) {
  auto* staging = std::get_if<Staging>(&state_);
  if (staging == nullptr) {
    return absl::FailedPreconditionError(
        "CreateLaunch cannot be called after device updater finalization.");
  }
  const CUfunction func = static_cast<const CudaKernel&>(kernel).gpu_function();
  absl::InlinedVector<uint32_t, 8> param_offsets;
  param_offsets.reserve(metadata.size());
  if (!metadata.empty()) {
    std::unique_ptr<ActivateContext> activation = executor_->Activate();
    for (const KernelParamMetadata& param_meta : metadata) {
      ABSL_ASSIGN_OR_RETURN(
          uint32_t total_offset,
          GetValidatedParamOffset(func, param_meta.param_index,
                                  param_meta.param_byte_offset));
      param_offsets.push_back(total_offset);
    }
  }
  ABSL_ASSIGN_OR_RETURN(
      const CommandBuffer::Command* cmd,
      command_buffer_->CreateLaunch(threads, blocks, cluster_dims, kernel, args,
                                    dependencies, priority));
  const CUgraphNode node_handle = ToCudaGraphNode(cmd);
  staging->pending_metadata.reserve(staging->pending_metadata.size() +
                                    metadata.size());
  for (size_t i = 0; i < metadata.size(); ++i) {
    staging->pending_metadata.push_back(PendingParamMetadata{
        /*node=*/node_handle,
        /*total_param_offset=*/param_offsets[i],
        /*allocation_id=*/metadata[i].allocation_id,
        /*byte_offset=*/metadata[i].byte_offset,
    });
  }
  return cmd;
}

absl::Status CudaCommandBufferDeviceUpdater::Finalize(CUgraph graph) {
  if (auto* patcher = std::get_if<Patcher>(&state_)) {
    patcher->needs_graph_upload = true;
    return absl::OkStatus();
  }
  auto& pending = std::get<Staging>(state_).pending_metadata;
  if (pending.empty()) {
    return absl::OkStatus();
  }

  std::unique_ptr<ActivateContext> activation = executor_->Activate();

  // Mark each node device-updatable (entries are grouped by node).
  std::vector<cuda::ParamMetadata> host_metadatas;
  host_metadatas.reserve(pending.size());
  CUgraphNode last_node = nullptr;
  CUgraphDeviceNode last_dev_node = nullptr;
  size_t num_allocations = 0;
  for (const PendingParamMetadata& entry : pending) {
    if (entry.node != last_node) {
      ABSL_ASSIGN_OR_RETURN(last_dev_node, SetDeviceUpdatableNode(entry.node));
      last_node = entry.node;
    }
    host_metadatas.push_back(cuda::ParamMetadata{
        /*graph_node_id=*/absl::bit_cast<uint64_t>(last_dev_node),
        /*byte_offset=*/entry.byte_offset,
        /*param_offset=*/entry.total_param_offset,
        /*allocation_id=*/entry.allocation_id,
    });
    num_allocations =
        std::max(num_allocations, static_cast<size_t>(entry.allocation_id) + 1);
  }
  const uint32_t num_metadatas = static_cast<uint32_t>(host_metadatas.size());

  // Capture current roots before inserting the patcher ahead of them.
  size_t num_roots = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuGraphGetRootNodes(graph, /*rootNodes=*/nullptr, &num_roots),
      "Failed to query CUDA graph root node count"));
  DCHECK_GT(num_roots, 0);
  std::vector<CUgraphNode> root_nodes(num_roots);
  ABSL_RETURN_IF_ERROR(
      cuda::ToStatus(cuGraphGetRootNodes(graph, root_nodes.data(), &num_roots),
                     "Failed to query CUDA graph root nodes"));

  // Device arena layout: [base_addresses | metadatas] (64-byte aligned).
  constexpr uint64_t kArenaAlignment = 64;
  const uint64_t base_addresses_bytes =
      static_cast<uint64_t>(num_allocations) * sizeof(uint64_t);
  const uint64_t metadatas_offset =
      xla::RoundUpTo<uint64_t>(base_addresses_bytes, kArenaAlignment);
  const uint64_t metadatas_bytes =
      static_cast<uint64_t>(host_metadatas.size()) *
      sizeof(cuda::ParamMetadata);
  const uint64_t total_arena_bytes = metadatas_offset + metadatas_bytes;

  Patcher patcher;
  patcher.device_update_buffer = DeviceAddressHandle(
      executor_, executor_->Allocate(total_arena_bytes, /*memory_space=*/0));
  const DeviceAddressBase arena = patcher.device_update_buffer.address();
  if (arena.is_null()) {
    return absl::ResourceExhaustedError(
        absl::StrFormat("Failed to allocate %u bytes for device-update arena.",
                        total_arena_bytes));
  }
  patcher.host_base_addresses.resize(num_allocations);

  const DeviceAddressBase device_base_addresses =
      arena.GetByteSlice(0, base_addresses_bytes);
  DeviceAddressBase device_metadatas =
      arena.GetByteSlice(metadatas_offset, metadatas_bytes);
  ABSL_RETURN_IF_ERROR(executor_->SynchronousMemcpy(
      &device_metadatas, host_metadatas.data(), metadatas_bytes));

  const auto [threads, blocks] = GetGrid(num_metadatas);

  ABSL_ASSIGN_OR_RETURN(KernelLoaderSpec spec,
                        cuda::GetUpdateNodeParamsKernelLoaderSpec());
  ABSL_ASSIGN_OR_RETURN(patcher.patcher_kernel,
                        PatcherKernel::FactoryType::Create(executor_, spec));
  ABSL_ASSIGN_OR_RETURN(
      const CommandBuffer::Command* patcher_cmd,
      command_buffer_->CreateLaunch(
          patcher.patcher_kernel, threads, blocks,
          /*cluster_dims=*/std::nullopt,
          /*dependencies=*/{},
          DeviceAddress<cuda::ParamMetadata>(device_metadatas), num_metadatas,
          DeviceAddress<uint64_t>(device_base_addresses)));
  patcher.patcher_node = ToCudaGraphNode(patcher_cmd);

  std::vector<CUgraphNode> from_nodes(root_nodes.size(), patcher.patcher_node);
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuGraphAddDependencies_v2(graph, from_nodes.data(), root_nodes.data(),
                                /*dependencyData=*/nullptr, root_nodes.size()),
      "Failed to wire device-update patcher node ahead of graph roots"));

  VLOG(3) << "Prepended device-update patcher node " << patcher.patcher_node
          << " for " << num_metadatas << " parameter metadatas ("
          << num_allocations << " base slots) ahead of " << root_nodes.size()
          << " root nodes";
  state_.emplace<Patcher>(std::move(patcher));
  return absl::OkStatus();
}

absl::Status CudaCommandBufferDeviceUpdater::UpdateBaseAddresses(
    Stream* stream, absl::Span<const DeviceAddressBase> base_addresses) {
  if (command_buffer_->state() != CommandBuffer::State::kFinalized) {
    return absl::FailedPreconditionError(
        "UpdateBaseAddresses requires a finalized command buffer.");
  }
  auto* patcher = std::get_if<Patcher>(&state_);
  if (patcher == nullptr) {
    return absl::OkStatus();
  }
  const size_t num_allocations = patcher->host_base_addresses.size();
  if (base_addresses.size() < num_allocations) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "UpdateBaseAddresses requires at least %zu base addresses, got %zu.",
        num_allocations, base_addresses.size()));
  }

  for (size_t i = 0; i < num_allocations; ++i) {
    patcher->host_base_addresses[i] =
        absl::bit_cast<uint64_t>(base_addresses[i].opaque());
  }

  ABSL_RETURN_IF_ERROR(stream->Memcpy(
      patcher->device_update_buffer.address_ptr(),
      patcher->host_base_addresses.data(), num_allocations * sizeof(uint64_t)));
  patcher->run_on_next_launch = true;
  return absl::OkStatus();
}

absl::Status CudaCommandBufferDeviceUpdater::BeforeLaunch(
    CUgraphExec graph_exec, Stream* stream) {
  auto* patcher = std::get_if<Patcher>(&state_);
  if (patcher == nullptr) {
    return absl::OkStatus();
  }
  const bool should_run = patcher->run_on_next_launch;
  if (should_run != patcher->node_enabled || patcher->needs_graph_upload) {
    std::unique_ptr<ActivateContext> activation = executor_->Activate();
    if (should_run != patcher->node_enabled) {
      ABSL_RETURN_IF_ERROR(cuda::ToStatus(
          cuGraphNodeSetEnabled(graph_exec, patcher->patcher_node,
                                should_run ? 1u : 0u),
          "Failed to toggle CUDA graph device-update patcher node"));
      patcher->node_enabled = should_run;
    }
    if (patcher->needs_graph_upload) {
      CUstream cu_stream =
          absl::bit_cast<CUstream>(stream->platform_specific_handle().stream);
      ABSL_RETURN_IF_ERROR(cuda::ToStatus(
          cuGraphUpload(graph_exec, cu_stream),
          "Failed to upload CUDA graph with device-updatable nodes"));
      patcher->needs_graph_upload = false;
    }
  }
  patcher->run_on_next_launch = false;
  return absl::OkStatus();
}

}  // namespace stream_executor::gpu
