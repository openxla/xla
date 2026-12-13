/* Copyright 2019 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_RUNTIME_ALL_TO_ALL_THUNK_H_
#define XLA_BACKENDS_GPU_RUNTIME_ALL_TO_ALL_THUNK_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/core/collectives/communicator.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/device_assignment.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/stream.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

struct AllToAllConfig {
  CollectiveConfig config;
  bool has_split_dimension = false;
  bool skip_self_copy = false;
};

// Thunk that performs an All-to-All among CUDA GPU-based replicas.
class AllToAllThunk : public CollectiveThunk {
 public:
  AllToAllThunk(ThunkInfo thunk_info, const HloAllToAllInstruction* instr,
                std::vector<Buffer> buffers, bool p2p_memcpy_enabled,
                int devices_per_host,
                CommunicationId communication_id = CommunicationId(0));

  AllToAllThunk(ThunkInfo thunk_info, const AllToAllConfig& config,
                std::vector<CollectiveThunk::Buffer> buffers,
                bool p2p_memcpy_enabled, int devices_per_host,
                CommunicationId communication_id = CommunicationId(0));

  // Returns whether the given instruction can be lowered to an all-to-all
  // call.
  static absl::Status CheckImplementable(const HloAllToAllInstruction* instr,
                                         int64_t replica_count,
                                         int64_t partition_count);

  absl::Status Initialize(const InitializeParams& params) override;

  static absl::string_view GetHloOpName() { return "all-to-all-start"; }

  static CollectiveOpGroupMode GetGroupMode(
      const HloAllToAllInstruction* instr);

  static absl::StatusOr<std::unique_ptr<AllToAllThunk>> FromProto(
      ThunkInfo thunk_info, const AllToAllThunkProto& thunk_proto,
      absl::Span<const BufferAllocation> buffer_allocations,
      int devices_per_host);

  absl::StatusOr<ThunkProto> ToProto() const override;

  const CollectiveConfig& config() const override { return config_.config; }
  bool has_split_dimension() const { return config_.has_split_dimension; }
  bool p2p_memcpy_enabled() const { return p2p_memcpy_enabled_; }
  bool skip_self_copy() const { return config_.skip_self_copy; }

  absl::StatusOr<bool> SupportsLaunchCompletion(
      const ExecuteParams& params) const override;

 protected:
  // Only the NCCL path requires the one-shot first-call rendezvous; local P2P
  // memcpy skips it so a later NCCL fallback or command-buffer capture stays
  // guarded against concurrent CUDA driver init deadlocks.
  bool RequiresRendezvous() const override { return !p2p_memcpy_enabled_; }

  bool RequiresRendezvousForCall(const ExecuteParams& params,
                                 const GpuCliqueKey& clique_key) const override;

  absl::Status RunCollective(const ExecuteParams& params,
                             const GpuCliqueKey& clique_key, se::Stream& stream,
                             Communicator& comm) override;

  bool CanUseSymmetricBuffer() const override { return true; }

 private:
  bool ShouldUseP2pMemcpy(int local_device_count,
                          const DeviceAssignment* device_assn,
                          const GpuCliqueKey& clique_key) const;

  const AllToAllConfig config_;
  bool p2p_memcpy_enabled_ = false;
};

// Takes the launch event only if the launch records it.
absl::Status RunAllToAll(
    bool has_split_dimension, std::vector<DeviceBufferPair>& buffers,
    se::Stream& stream, Communicator& comm,
    absl::FunctionRef<absl::StatusOr<se::Event*>()> take_launch_event =
        []() -> absl::StatusOr<se::Event*> { return nullptr; });

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_RUNTIME_ALL_TO_ALL_THUNK_H_
