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

#ifndef XLA_BACKENDS_GPU_RUNTIME_COMMAND_BUFFER_THUNK_H_
#define XLA_BACKENDS_GPU_RUNTIME_COMMAND_BUFFER_THUNK_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_memory.h"
#include "xla/backends/gpu/runtime/command_executor.h"
#include "xla/backends/gpu/runtime/command_state.h"
#include "xla/backends/gpu/runtime/per_device_state.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/service/buffer_allocation.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/util/tied_ref.h"

namespace xla::gpu {

struct CommandBufferThunkOptions {
  // When true, allows command buffers to be used while profiling is active.
  // When false, the thunk runs its thunk sequence op-by-op while a profiler
  // session is active, to work around b/290773547 (CUPTI tracing of CUDA
  // graphs has corrupted memory).
  // TODO(b/355487968): Remove this option when validation complete.
  bool enable_command_buffers_during_profiling = false;

  // When true, requests that the HLO annotation of each command buffer graph
  // node be recorded into the backend's annotation registry whenever the
  // command buffer is recorded or updated. Recording happens only if the
  // command buffer `SupportsNodeAnnotations()` (CUDA 13.2+); otherwise the
  // request is ignored with a one-time warning.
  bool enable_command_buffer_telemetry = false;

  // Maximum number of distinct flat loop iterations cached as separate
  // instantiated `se::CommandBuffer`s per `CommandBufferThunk` per device.
  // Defaults to 0 (disabled). Set to 0 or 1 to disable multi-iteration command
  // buffer caching.
  static constexpr size_t kDefaultMaxCachedLoopIterations = 0;
  size_t max_cached_loop_iterations = kDefaultMaxCachedLoopIterations;
};

class CommandBufferThunk : public Thunk {
 public:
  CommandBufferThunk(CommandExecutor commands, ThunkInfo thunk_info,
                     int devices_in_process,
                     std::unique_ptr<SequentialThunk> thunks = nullptr,
                     CommandBufferThunkOptions options = {});

  const std::unique_ptr<SequentialThunk>& thunks() const { return thunks_; }

  // Returns buffer allocation indices referenced by commands in this thunk.
  absl::Span<const BufferAllocation::Index> allocs_indices() const {
    return commands_.allocs_indices();
  }

  // Walks all commands in this thunk, invoking the callback for each.
  absl::Status WalkCommands(
      absl::FunctionRef<absl::Status(const Command*)> callback) const {
    return commands_.Walk(callback);
  }

  absl::Status Prepare(const PrepareParams& params) override;
  absl::Status Initialize(const InitializeParams& params) override;
  absl::Status ExecuteOnStream(const ExecuteParams& params) override;

  // Return the allocation address that was lazilly allocated inside command
  // buffer. This API is required when the buffers are allocated inside command
  // buffer but will be consumed by non-command buffer operations.
  absl::StatusOr<se::DeviceAddressBase> GetCommandBufferAllocationAddress(
      const ExecuteParams& params, int64_t index);

  BufferUses buffer_uses() const override { return {}; }

  absl::Status WalkNested(Walker pre_order, Walker post_order) override;

  std::string ToString(int indent) const override;

  absl::StatusOr<ThunkProto> ToProto() const override;

  // Returns whether command buffers are enabled during profiling.
  // When this is false, and there's an active profiler session, the thunks will
  // be evaluated as a regular thunk sequence.
  bool IsEnabledDuringProfiling() const {
    return enable_command_buffers_during_profiling_;
  }

  // Returns whether command buffer telemetry was requested for this thunk.
  // Annotations are recorded only if the command buffer also
  // `SupportsNodeAnnotations()`.
  bool IsCommandBufferTelemetryEnabled() const {
    return enable_command_buffer_telemetry_;
  }

 private:
  struct CliqueState;

  // Command buffer instantiated on a `se::StreamExecutor` instance, and
  // auxiliary state required for efficient command buffer updates.
  struct ExecutorCommandBuffer {
    explicit ExecutorCommandBuffer(
        std::unique_ptr<se::CommandBuffer> command_buffer);

    // Updates recorded buffer allocation for the given `commands` using the
    // buffer allocations passed in `params`. Returns buffer allocations that
    // changed since the last update. Returned buffer allocations are sorted by
    // the buffer allocation index. `persistent_alloc_indices` must be sorted.
    std::vector<BufferAllocation::Index> UpdateBufferAllocations(
        const CommandExecutor& commands, const Thunk::ExecuteParams& params,
        absl::Span<const BufferAllocation::Index> persistent_alloc_indices)
        ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex);

    // Returns true if `commands` references any allocation whose address is not
    // persistent under the current allocation address policy.
    bool HasDynamicAllocations(
        const CommandExecutor& commands,
        absl::Span<const BufferAllocation::Index> persistent_alloc_indices)
        ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex);

    // Returns the sorted allocation indices referenced by `commands` that are
    // not persistent. Computed on the first call and cached afterwards:
    // persistent allocation indices never change once they are present (see
    // `Thunk::ExecuteParams::persistent_alloc_indices`).
    absl::Span<const BufferAllocation::Index> DynamicAllocIndices(
        const CommandExecutor& commands,
        absl::Span<const BufferAllocation::Index> persistent_alloc_indices)
        ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex);

    // se::CommandBuffer is not thread safe, and we guard it with a mutex to
    // guarantee that we do not mutate it concurrently.
    absl::Mutex mutex;
    std::unique_ptr<se::CommandBuffer> command_buffer ABSL_GUARDED_BY(mutex);

    // A manager for an external state attached by commands in a command
    // sequence to a command buffer.
    CommandStateManager state ABSL_GUARDED_BY(mutex);

    // Mapping from buffer allocation index to the device memory passed at
    // that index to the last call of `commands_.Record(...)` for
    // `command_buffer`. We can just use a vector instead of map because
    // `BufferAllocation::Index` is a unique identifier assigned
    // contiguously and thus can be used as array index.
    //
    // If no device memory addresses changed from a previous call to
    // `Record`, we can skip command buffer update and simply submit it for
    // execution on a stream. All other pieces of information (like thread
    // and block sizes) captured by commands at construction time and do not
    // change.
    std::vector<se::DeviceAddressBase> recorded_allocs ABSL_GUARDED_BY(mutex);

    // Cached result of `DynamicAllocIndices`. Unset until the first call, which
    // distinguishes a cache that was not computed yet from an empty list.
    std::optional<std::vector<BufferAllocation::Index>> dynamic_alloc_indices
        ABSL_GUARDED_BY(mutex);

    // Number of command buffer executions since last update.
    int64_t num_executions ABSL_GUARDED_BY(mutex) = 0;

    // Loop iterations (`WhileLoopState::loop_iteration`, outermost to
    // innermost) with which this command buffer was last recorded. Only used
    // when `commands_.has_loop_dependent_update_on_execute()` is true so stale
    // loop-dependent slices (e.g. uncached dynamic loops sharing slot 0) force
    // a re-record even when buffer base addresses are unchanged.
    std::vector<size_t> recorded_loop_iterations ABSL_GUARDED_BY(mutex);
    bool has_recorded_loop_iterations ABSL_GUARDED_BY(mutex) = false;

    // Handles tied to the GPU cliques active when this command buffer was
    // created.
    std::vector<tsl::TiedRef<CliqueState>> clique_refs;
  };

  struct CommandBufferSlot {
    std::shared_ptr<ExecutorCommandBuffer> command_buffer;

    // Symmetric memories (see `CollectiveMemory::symmetric_memory_ids`) that
    // were passed to the last successful `commands_.Record(...)` into
    // `command_buffer`. Unset until `command_buffer` is recorded for the first
    // time.
    std::optional<std::vector<CollectiveMemory::SymmetricMemoryId>>
        recorded_symmetric_memory_ids;

    // True once `command_buffer` has been successfully recorded at least once.
    // Guarded by the enclosing `DeviceState::mutex` so non-zero slot reuse
    // checks stay atomic with eviction and `~CliqueState()` resets.
    bool is_recorded = false;
  };

  struct DeviceState {
    // Serializes fallback warmup executions per device without holding `mutex`
    // across stream execution (lock order: `warmup_mutex` before `mutex`).
    absl::Mutex warmup_mutex;
    absl::Mutex mutex;
    // Slot 0 stores the default command buffer (also used for empty loop nest /
    // all-zero loop iterations and uncached dynamic loops). Additional slots
    // cache separate per-iteration command buffers when `commands_` contains
    // loop-iteration-dependent commands inside a statically bounded while loop.
    std::vector<CommandBufferSlot> command_buffers ABSL_GUARDED_BY(mutex);

    // For GPU backend, NCCL may call cuda-graph unsupported host-side APIs
    // during graph capturing (e.g. cuCtxEnablePeerAccess), which breaks CUDA
    // graph runs. A warm-up iteration runs the fallback thunk sequence once per
    // device so subsequent command buffer recordings across all cached slots do
    // not invoke those setup APIs.
    bool warmup_done ABSL_GUARDED_BY(mutex) = false;
    // Monotonically incremented whenever `warmup_done` is reset to false
    // (`EvictCommandBuffers()` or `~CliqueState()`), preventing a concurrent
    // in-flight warmup from clobbering the reset.
    uint64_t warmup_epoch ABSL_GUARDED_BY(mutex) = 0;
  };

  // Command buffer thunk owns one command buffer for each executor it runs on.
  struct State {
    explicit State(int devices_in_process)
        : device_states(devices_in_process) {}

    PerDeviceState<DeviceState> device_states;
  };

  // Returns a command buffer for `executor` (at `slot`) or creates a new one.
  // Replaces the existing command buffer with a new one if it was recorded with
  // different symmetric memories than `collective_memory` has (or might have)
  // now. When `fallback_to_slot_zero_if_uninitialized` is true and `slot > 0`
  // has no compatible recorded command buffer yet, atomically falls back to
  // slot `0` under `DeviceState::mutex` to avoid lazily instantiating a graph
  // while collective cliques are active.
  absl::StatusOr<std::shared_ptr<ExecutorCommandBuffer>>
  GetOrCreateCommandBuffer(se::StreamExecutor* executor,
                           CollectiveCliques* collective_cliques = nullptr,
                           const CollectiveMemory* collective_memory = nullptr,
                           size_t slot = 0,
                           bool fallback_to_slot_zero_if_uninitialized = false,
                           size_t* resolved_slot = nullptr);

  // Records `commands_` into `cmd_buffer` and remembers the symmetric memory
  // IDs of `collective_memory` that were captured.
  absl::Status RecordCommands(se::StreamExecutor* executor,
                              const Thunk::ExecuteParams& execute_params,
                              Command::RecordParams record_params,
                              ExecutorCommandBuffer* cmd_buffer,
                              const CollectiveMemory* collective_memory)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(cmd_buffer->mutex);

  // Marks `cmd_buffer`'s slot as recorded and remembers the symmetric memories
  // of `collective_memory` (if non-null) as the ones recorded into
  // `cmd_buffer`, if it is still stored on `executor`. Must be called after a
  // successful `commands_.Record(...)` while holding `cmd_buffer->mutex` (lock
  // order: `ExecutorCommandBuffer` mutex before `DeviceState` mutex).
  void MarkCommandBufferSlotRecorded(se::StreamExecutor* executor,
                                     const ExecutorCommandBuffer* cmd_buffer,
                                     const CollectiveMemory* collective_memory);

  // Evicts every recorded command-buffer slot whose symmetric-memory IDs differ
  // from `collective_memory->symmetric_memory_ids()`, moving the dropped graph
  // pointers into `stale_command_buffers` (callers MUST destroy them after
  // releasing `device_state->mutex` to avoid reentrant `~CliqueState()`
  // locking). When any slot is evicted, resets `warmup_done` to false and
  // bumps `warmup_epoch` to match `~CliqueState()` and `EvictCommandBuffers()`.
  static bool EvictStaleSymmetricMemorySlots(
      int device_ordinal, DeviceState* device_state,
      const CollectiveMemory* collective_memory,
      std::vector<std::shared_ptr<ExecutorCommandBuffer>>*
          stale_command_buffers)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(device_state->mutex);

  // Each individual command buffer allocates state on device (CUDA graph) and
  // it adds up pretty quickly. To prevent OOM errors we proactively evict
  // command buffers from device by clearing command buffer thunk state. We use
  // global state to track all command buffer thunks in a process and coordinate
  // command buffer eviction.
  struct GlobalState;

  // Returns a global state of tracked command buffers thunks.
  static GlobalState* GetGlobalState();

  // Adds command buffer thunk state for tracking.
  static void TrackCommandBuffers(std::weak_ptr<State> state);

  // Evicts all previously instantiated command buffers.
  static void EvictCommandBuffers();

  // Returns true if telemetry is requested and `cmd_buffer` supports node
  // annotations; logs a warning once otherwise.
  bool ShouldRecordTelemetry(const se::CommandBuffer& cmd_buffer) const;

  // Commands executor that initializes command buffers on each stream executor.
  CommandExecutor commands_;

  // Thunk sequence that executes the same commands as in `commands_` but using
  // thunk mechanism. We use it as a fallback mechanism to work around CUPTI
  // bugs that lead to memory corruption when CUPTI traces CUDA graph execution,
  // and to execute the thunk while `persistent_alloc_indices` is not yet
  // available (e.g. during the VA remapping profiling window), in which case
  // command buffer lowering is disabled for the step.
  std::unique_ptr<SequentialThunk> thunks_;

  // When true, allows command buffers to be used while profiling active.
  // TODO(b/355487968): Remove this option when validation complete.
  bool enable_command_buffers_during_profiling_;

  // See `CommandBufferThunkOptions::enable_command_buffer_telemetry`.
  bool enable_command_buffer_telemetry_;

  // See `CommandBufferThunkOptions::max_cached_loop_iterations`.
  size_t max_cached_loop_iterations_;

  // Command buffer thunk state allocated in heap to allow global (per-process)
  // management of instantiated command buffers.
  std::shared_ptr<State> state_;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_RUNTIME_COMMAND_BUFFER_THUNK_H_
