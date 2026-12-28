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

#ifndef XLA_STREAM_EXECUTOR_COMMAND_BUFFER_DEVICE_UPDATER_H_
#define XLA_STREAM_EXECUTOR_COMMAND_BUFFER_DEVICE_UPDATER_H_

#include <cstdint>
#include <optional>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"

namespace stream_executor {

class Stream;

// Interface for device-side command buffer parameter updates.
class CommandBufferDeviceUpdater : public CommandBuffer::Resource {
 public:
  // Returns the updater if supported by `command_buffer`, or nullptr otherwise.
  static CommandBufferDeviceUpdater* Get(CommandBuffer* command_buffer) {
    return command_buffer->GetOrNullResource<CommandBufferDeviceUpdater>();
  }

  // Relocates a 64-bit parameter at `(param_index, param_byte_offset)` to
  // `base_addresses[allocation_id] + byte_offset`.
  struct KernelParamMetadata {
    uint32_t param_index = 0;
    uint32_t param_byte_offset = 0;
    uint32_t allocation_id = 0;
    int64_t byte_offset = 0;
  };

  // Records a kernel launch with device-side parameter relocations (kCreate).
  virtual absl::StatusOr<const CommandBuffer::Command*> CreateLaunch(
      const ThreadDim& threads, const BlockDim& blocks,
      const std::optional<ClusterDim>& cluster_dims, const Kernel& kernel,
      const KernelArgs& args,
      absl::Span<const CommandBuffer::Command* const> dependencies,
      StreamPriority priority, absl::Span<const KernelParamMetadata> metadata) {
    return absl::UnimplementedError(
        "Device-side command buffer updates are not supported.");
  }

  // Uploads updated base addresses on `stream` for the next `Submit(stream)`
  // (kFinalized). `base_addresses` must cover `max(allocation_id) + 1` with
  // 16-byte-aligned TMA bases. Skip when unchanged to auto-disable the patcher.
  virtual absl::Status UpdateBaseAddresses(
      Stream* stream, absl::Span<const DeviceAddressBase> base_addresses) {
    return absl::UnimplementedError(
        "Device-side command buffer updates are not supported.");
  }
};

}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_COMMAND_BUFFER_DEVICE_UPDATER_H_
