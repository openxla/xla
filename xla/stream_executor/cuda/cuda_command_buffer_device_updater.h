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

#ifndef XLA_STREAM_EXECUTOR_CUDA_CUDA_COMMAND_BUFFER_DEVICE_UPDATER_H_
#define XLA_STREAM_EXECUTOR_CUDA_CUDA_COMMAND_BUFFER_DEVICE_UPDATER_H_

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/command_buffer_device_updater.h"
#include "xla/stream_executor/cuda/command_buffer_kernels.h"
#include "xla/stream_executor/cuda/cuda_executor.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_handle.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/gpu_command_buffer.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace stream_executor::gpu {

// CUDA device-side graph parameter updater (driver >= 12.4, Hopper+).
class CudaCommandBufferDeviceUpdater final : public CommandBufferDeviceUpdater {
 public:
  // Returns whether device-side updates are supported (primary mode, CUDA
  // driver >= 12.4, Hopper+).
  static bool IsSupported(CommandBuffer::Mode mode,
                          const DeviceDescription& desc);

  CudaCommandBufferDeviceUpdater(GpuCommandBuffer* command_buffer,
                                 StreamExecutor* executor);
  CudaCommandBufferDeviceUpdater(const CudaCommandBufferDeviceUpdater&) =
      delete;
  CudaCommandBufferDeviceUpdater& operator=(
      const CudaCommandBufferDeviceUpdater&) = delete;

  absl::StatusOr<const CommandBuffer::Command*> CreateLaunch(
      const ThreadDim& threads, const BlockDim& blocks,
      const std::optional<ClusterDim>& cluster_dims, const Kernel& kernel,
      const KernelArgs& args,
      absl::Span<const CommandBuffer::Command* const> dependencies,
      StreamPriority priority,
      absl::Span<const KernelParamMetadata> metadata) override;

  absl::Status UpdateBaseAddresses(
      Stream* stream,
      absl::Span<const DeviceAddressBase> base_addresses) override;

  // Builds the device arena and prepends the patcher (kCreate), or flags graph
  // re-upload (kUpdate).
  absl::Status Finalize(CUgraph graph);

  // Syncs patcher state for this launch and uploads `graph_exec` if needed.
  absl::Status BeforeLaunch(CUgraphExec graph_exec, Stream* stream);

 private:
  struct PendingParamMetadata {
    CUgraphNode node = nullptr;
    uint32_t total_param_offset = 0;
    uint32_t allocation_id = 0;
    int64_t byte_offset = 0;
  };

  using PatcherKernel = TypedKernel<DeviceAddress<cuda::ParamMetadata>,
                                    uint32_t, DeviceAddress<uint64_t>>;

  // Pre-finalize state (kCreate): stages parameter relocations for Finalize().
  struct Staging {
    std::vector<PendingParamMetadata> pending_metadata;
  };

  // Post-finalize state: owns the GPU patcher node, device arena, and launch
  // flags. Entered once Finalize() wires a patcher into the graph.
  struct Patcher {
    // Host staging buffer for base-address uploads.
    std::vector<uint64_t> host_base_addresses;
    // Device arena: [base_addresses | metadatas] (64-byte aligned).
    DeviceAddressHandle device_update_buffer;
    // Keeps patcher CUmodule loaded for graph_exec.
    PatcherKernel patcher_kernel;
    CUgraphNode patcher_node = nullptr;
    // Current CUDA enabled state of `patcher_node` in `graph_exec` (new nodes
    // start enabled).
    bool node_enabled = true;
    // Set by UpdateBaseAddresses(); consumed by BeforeLaunch().
    bool run_on_next_launch = false;
    // Set by Finalize() (create or host kUpdate); cleared by cuGraphUpload().
    bool needs_graph_upload = true;
  };

  GpuCommandBuffer* command_buffer_;  // not owned
  CudaExecutor* executor_;            // not owned
  std::variant<Staging, Patcher> state_;
};

}  // namespace stream_executor::gpu

#endif  // XLA_STREAM_EXECUTOR_CUDA_CUDA_COMMAND_BUFFER_DEVICE_UPDATER_H_
