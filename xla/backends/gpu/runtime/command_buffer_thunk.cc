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

#include "xla/backends/gpu/runtime/command_buffer_thunk.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "tsl/profiler/lib/profiler_lock.h"
#include "tsl/profiler/lib/traceme.h"
#include "tsl/profiler/lib/traceme_encode.h"
#include "xla/backends/gpu/runtime/annotation.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_memory.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/command_executor.h"
#include "xla/backends/gpu/runtime/per_device_state.h"
#include "xla/backends/gpu/runtime/sequential_thunk.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/while_loop.h"
#include "xla/service/buffer_allocation.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/gpu/scoped_command_buffer_annotation.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/util/tied_ref.h"
#include "xla/util.h"

namespace xla::gpu {

using tsl::profiler::TraceMe;
using tsl::profiler::TraceMeEncode;

namespace {

// Returns the current module's top-level annotation, or an empty view when the
// thunk runs outside `GpuExecutable::ExecuteThunksImpl` (e.g. in tests), which
// installs the module annotations.
absl::string_view ModuleTopLevelAnnotation() {
  const ModuleAnnotations* mod = GetCurrentModuleAnnotations();
  return mod != nullptr ? static_cast<absl::string_view>(mod->top_level)
                        : absl::string_view();
}

// Computes total flat slots in `[1, max_cached_loop_iterations]` for
// `loop_nest`. Returns `1` when outside any loop and `std::nullopt` if any
// enclosing loop has an unknown/zero trip count or if the product exceeds
// `max_cached_loop_iterations`.
std::optional<size_t> ComputeTotalLoopCacheSlots(
    absl::Span<const WhileLoopState> loop_nest,
    size_t max_cached_loop_iterations) {
  if (max_cached_loop_iterations == 0) {
    return std::nullopt;
  }
  size_t total_slots = 1;
  for (const WhileLoopState& state : loop_nest) {
    if (!state.loop_trip_count.has_value() || *state.loop_trip_count == 0) {
      return std::nullopt;
    }
    const size_t trip_count = *state.loop_trip_count;
    if (total_slots > max_cached_loop_iterations / trip_count) {
      return std::nullopt;
    }
    total_slots *= trip_count;
  }
  return total_slots;
}

// Computes a flat slot in `[0, max_cached_loop_iterations)` for `loop_nest`.
// Returns `0` when outside any loop and `std::nullopt` if any enclosing loop
// has an unknown/zero trip count, an out-of-range iteration index, or if the
// product of enclosing trip counts exceeds `max_cached_loop_iterations`.
std::optional<size_t> ComputeLoopCacheSlot(
    absl::Span<const WhileLoopState> loop_nest,
    size_t max_cached_loop_iterations) {
  if (max_cached_loop_iterations == 0) {
    return std::nullopt;
  }
  size_t slot = 0;
  size_t total_slots = 1;
  for (const WhileLoopState& state : loop_nest) {
    if (!state.loop_trip_count.has_value() || *state.loop_trip_count == 0) {
      return std::nullopt;
    }
    const size_t trip_count = *state.loop_trip_count;
    if (state.loop_iteration >= trip_count) {
      return std::nullopt;
    }
    if (total_slots > max_cached_loop_iterations / trip_count) {
      return std::nullopt;
    }
    slot = slot * trip_count + state.loop_iteration;
    total_slots *= trip_count;
  }
  return slot;
}

// Returns the innermost `max_depth` entries of `loop_nest`, or the entire nest
// when `max_depth` is unset (`std::nullopt`) or exceeds `loop_nest.size()`.
absl::Span<const WhileLoopState> ScopeLoopNest(
    absl::Span<const WhileLoopState> loop_nest,
    std::optional<size_t> max_depth) {
  if (!max_depth.has_value() || *max_depth >= loop_nest.size()) {
    return loop_nest;
  }
  return loop_nest.subspan(loop_nest.size() - *max_depth);
}

// Inverse of `ComputeLoopCacheSlot`: decodes flat `slot` into per-loop
// iterations from outermost to innermost.
void DecodeLoopCacheSlot(size_t slot, absl::Span<const size_t> trip_counts,
                         std::vector<size_t>& iterations) {
  iterations.resize(trip_counts.size());
  for (size_t i = trip_counts.size(); i > 0; --i) {
    const size_t idx = i - 1;
    iterations[idx] = slot % trip_counts[idx];
    slot /= trip_counts[idx];
  }
}

// Returns true if the innermost-aligned loop iterations in `recorded` match
// `loop_nest`. Missing outer entries default to iteration 0, matching
// `DynamicSliceFusionV2Thunk`'s `ComputeSliceOffset` semantics (so an empty
// loop nest during `Initialize()` matches all-zero loop iteration `[0, ...]`).
bool LoopIterationsMatch(absl::Span<const size_t> recorded,
                         absl::Span<const WhileLoopState> loop_nest) {
  const size_t max_len = std::max(recorded.size(), loop_nest.size());
  for (size_t offset = 0; offset < max_len; ++offset) {
    const size_t recorded_iter =
        offset < recorded.size() ? recorded[recorded.size() - 1 - offset] : 0;
    const size_t current_iter =
        offset < loop_nest.size()
            ? loop_nest[loop_nest.size() - 1 - offset].loop_iteration
            : 0;
    if (recorded_iter != current_iter) {
      return false;
    }
  }
  return true;
}

void RecordLoopIterations(std::vector<size_t>& dst,
                          absl::Span<const WhileLoopState> loop_nest) {
  dst.resize(loop_nest.size());
  for (size_t i = 0; i < loop_nest.size(); ++i) {
    dst[i] = loop_nest[i].loop_iteration;
  }
}

}  // namespace

//===----------------------------------------------------------------------===//
// CommandBufferThunk
//===----------------------------------------------------------------------===//

CommandBufferThunk::ExecutorCommandBuffer::ExecutorCommandBuffer(
    std::unique_ptr<se::CommandBuffer> command_buffer)
    : command_buffer(std::move(command_buffer)) {}

bool CommandBufferThunk::ExecutorCommandBuffer::HasDynamicAllocations(
    const CommandExecutor& commands,
    absl::Span<const BufferAllocation::Index> persistent_alloc_indices) {
  return !DynamicAllocIndices(commands, persistent_alloc_indices).empty();
}

bool CommandBufferThunk::ShouldRecordTelemetry(
    const se::CommandBuffer& cmd_buffer) const {
  if (!enable_command_buffer_telemetry_) {
    return false;
  }
  if (cmd_buffer.SupportsNodeAnnotations()) {
    return true;
  }
  LOG_FIRST_N(WARNING, 1)
      << "Ignoring --xla_gpu_enable_command_buffer_telemetry: the command "
         "buffer backend does not support node annotations (requires CUDA "
         "13.2+).";
  return false;
}

CommandBufferThunk::CommandBufferThunk(CommandExecutor commands,
                                       ThunkInfo thunk_info,
                                       int devices_in_process,
                                       std::unique_ptr<SequentialThunk> thunks,
                                       CommandBufferThunkOptions options)
    : Thunk(Thunk::kCommandBuffer, std::move(thunk_info)),
      commands_(std::move(commands)),
      thunks_(std::move(thunks)),
      enable_command_buffers_during_profiling_(
          options.enable_command_buffers_during_profiling),
      enable_command_buffer_telemetry_(options.enable_command_buffer_telemetry),
      max_cached_loop_iterations_(options.max_cached_loop_iterations),
      state_(std::make_shared<State>(devices_in_process)) {
  if (VLOG_IS_ON(5)) {
    absl::StatusOr<std::string> graph = commands_.RenderExecutionGraph();
    if (graph.ok()) {
      VLOG(5) << "Rendered command buffer execution graph: " << *graph;
    } else {
      VLOG(5) << "Failed to render command buffer execution graph: "
              << graph.status();
    }
  }

  // When we create a new command buffer thunk (which happens when we
  // instantiate a new Gpu executable) we evict command buffers for all
  // previously instantiated executables. If previously instantiated executable
  // will be executed again, it will simply reconstruct command buffer from
  // a command buffer cmd sequence which is not terribly expensive (few
  // milliseconds for large command buffers). With this approach we keep command
  // buffers (CUDA graphs) resident in device memory only for executable that
  // are actually used.
  //
  // In a perfect world higher level framework (JAX, Tensorflow, PyTorch) would
  // be more aggressive with destroying unused executables, however today they
  // all have a pretty large LRU cache for keeping O(1000) XLA executables.
  EvictCommandBuffers();
  TrackCommandBuffers(state_);
}

absl::Span<const BufferAllocation::Index>
CommandBufferThunk::ExecutorCommandBuffer::DynamicAllocIndices(
    const CommandExecutor& commands,
    absl::Span<const BufferAllocation::Index> persistent_alloc_indices) {
  DCHECK(absl::c_is_sorted(persistent_alloc_indices));
  // Persistent allocation indices never change once they are present (see
  // `Thunk::ExecuteParams::persistent_alloc_indices`), so the dynamic
  // allocation indices are computed once and reused for every later call.
  if (!dynamic_alloc_indices.has_value()) {
    dynamic_alloc_indices.emplace();
    absl::c_set_difference(commands.allocs_indices(), persistent_alloc_indices,
                           std::back_inserter(*dynamic_alloc_indices));
  }
  return *dynamic_alloc_indices;
}

std::vector<BufferAllocation::Index>
CommandBufferThunk::ExecutorCommandBuffer::UpdateBufferAllocations(
    const CommandExecutor& commands, const Thunk::ExecuteParams& params,
    absl::Span<const BufferAllocation::Index> persistent_alloc_indices) {
  std::vector<BufferAllocation::Index> updated_allocs;
  const BufferAllocations* allocs = params.buffer_allocations;

  // We check only dynamic allocations referenced by commands in a cmd
  // sequence, and leave every other entry default initialized (nullptr device
  // memory). Only index membership is cached: dynamic addresses are compared
  // on every invocation.
  for (BufferAllocation::Index index :
       DynamicAllocIndices(commands, persistent_alloc_indices)) {
    se::DeviceAddressBase alloc = allocs->GetDeviceAddress(index);
    bool first_record = recorded_allocs.size() <= index;
    if (first_record) {
      recorded_allocs.resize(index + 1);
    }
    if (first_record || !recorded_allocs[index].IsSameAs(alloc)) {
      recorded_allocs[index] = alloc;
      updated_allocs.push_back(index);
    }
  }
  return updated_allocs;
}

absl::Status CommandBufferThunk::Prepare(const PrepareParams& params) {
  // We might end up with empty command sequence if all of the captured fusions
  // are no-op (e.g. memcpy of size 0) and we have no emitted thunks for them.
  if (commands_.empty()) {
    return absl::OkStatus();
  }

  // `commands_` borrows pointers to the same Thunk objects owned by `thunks_`,
  // so preparing `thunks_` (when present) already prepares all commands.
  if (thunks_) {
    return thunks_->Prepare(params);
  }

  return commands_.Prepare(params);
}

absl::Status CommandBufferThunk::Initialize(const InitializeParams& params) {
  // We might end up with empty command sequence if all of the captured fusions
  // are no-op (e.g. memcpy of size 0) and we have no emitted thunks for them.
  if (commands_.empty()) {
    return absl::OkStatus();
  }

  // Always initialize fallback thunks (or commands when there are no fallback
  // thunks). `commands_` borrows pointers to the same Thunk objects owned by
  // `thunks_`, so initializing `thunks_` (when present) already initializes all
  // commands.
  if (thunks_) {
    ABSL_RETURN_IF_ERROR(thunks_->Initialize(params));
  } else {
    ABSL_RETURN_IF_ERROR(commands_.Initialize(params));
  }

  // TODO(b/290773547): Disabled CUDA graphs when profiling is active because of
  // memory corruption.
  if (tsl::profiler::ProfilerLock::HasActiveSession() && thunks_ &&
      !enable_command_buffers_during_profiling_) {
    VLOG(1) << "Initialize command buffer thunk as a regular thunk sequence "
               "because we detected active profiling session";
    TraceMe trace("WARNING: CommandBuffer disabled when profiling");
    return absl::OkStatus();
  }

  // Command buffer lowering is enabled only when persistent allocation
  // indices are available; until then the thunk executes its fallback thunk
  // sequence, so there is no command buffer to initialize.
  if (!params.persistent_alloc_indices.has_value()) {
    VLOG(1) << "Skip command buffer initialization because persistent "
               "allocation indices are not yet available (falling back to "
               "thunk sequence)";
    return absl::OkStatus();
  }

  // Determine device-level warmup state so all cached loop slots share the
  // same warmup decision without repeating fallback runs per slot. Check and
  // evict any stale symmetric-memory slots BEFORE inspecting `warmup_done` so
  // a symmetric-memory reallocation re-runs warmup just like `~CliqueState()`.
  {
    ABSL_ASSIGN_OR_RETURN(
        DeviceState * device_state,
        state_->device_states.GetOrCreate(params.executor->device_ordinal()));
    std::vector<std::shared_ptr<ExecutorCommandBuffer>> stale_command_buffers;
    bool warmup_done = false;
    {
      absl::MutexLock device_lock(device_state->mutex);
      EvictStaleSymmetricMemorySlots(params.executor->device_ordinal(),
                                     device_state, params.collective_memory,
                                     &stale_command_buffers);
      if (!device_state->warmup_done) {
        if (thunks_ == nullptr) {
          device_state->warmup_done = true;
        } else {
          TF_RET_CHECK(params.command_buffer_requests != nullptr);
          device_state->warmup_done =
              !commands_.requires_warmup(*params.command_buffer_requests);
        }
      }
      warmup_done = device_state->warmup_done;
    }
    stale_command_buffers.clear();
    if (!warmup_done) {
      return absl::OkStatus();
    }
  }

  // Construct ExecuteParams with empty fields for everything that is not needed
  // for recording commands.
  Thunk::ExecuteParams execute_params(
      params.buffer_allocations, params.stream,
      params.command_buffer_trace_stream, params.collective_params,
      params.collective_cliques, params.collective_memory,
      /*device_to_host_stream=*/nullptr,
      /*host_to_device_stream=*/nullptr,
      /*send_device_memory_function=*/nullptr,
      /*recv_device_memory_function=*/nullptr, params.custom_options,
      params.ffi_execution_context,
      /*additional_compute_streams=*/{}, params.execution_scoped_state,
      /*mock_collectives=*/false, /*execution_id=*/0, /*rng_seed=*/0,
      params.persistent_alloc_indices, params.locality_domain_streams);

  // If this thunk is initialized inside a statically bounded while-loop nest
  // (e.g. `WhileThunk::Initialize`), pre-instantiate every cached slot before
  // execution so multi-GPU runs never invoke `cuGraphInstantiate` mid-execution
  // while NCCL collectives are in flight.
  std::vector<size_t> loop_trip_counts;
  size_t num_init_slots = 1;
  std::vector<size_t> full_iterations;
  size_t outer_prefix = 0;
  {
    const absl::Span<const WhileLoopState> full_loop_nest =
        IsInsideWhileLoopNest();
    const absl::Span<const WhileLoopState> scoped_loop_nest =
        ScopeLoopNest(full_loop_nest, commands_.max_referenced_loop_depth());
    if (commands_.has_skippable_loop_dependent_update_on_execute() &&
        !commands_.requires_update_on_initialize() &&
        max_cached_loop_iterations_ > 1) {
      if (!scoped_loop_nest.empty()) {
        if (std::optional<size_t> total_slots = ComputeTotalLoopCacheSlots(
                scoped_loop_nest, max_cached_loop_iterations_);
            total_slots.has_value() && *total_slots > 1) {
          num_init_slots = *total_slots;
          loop_trip_counts.reserve(scoped_loop_nest.size());
          for (const WhileLoopState& state : scoped_loop_nest) {
            loop_trip_counts.push_back(*state.loop_trip_count);
          }
        }
      }
    }
    if (num_init_slots > 1) {
      full_iterations.reserve(full_loop_nest.size());
      for (const WhileLoopState& state : full_loop_nest) {
        full_iterations.push_back(state.loop_iteration);
      }
    }
    outer_prefix = full_loop_nest.size() - scoped_loop_nest.size();
  }
  std::vector<size_t> slot_iterations(loop_trip_counts.size(), 0);
  for (size_t slot = 0; slot < num_init_slots; ++slot) {
    std::optional<ScopedWhileLoopIterations> iteration_override;
    if (num_init_slots > 1) {
      DecodeLoopCacheSlot(slot, loop_trip_counts, slot_iterations);
      for (size_t i = 0; i < slot_iterations.size(); ++i) {
        full_iterations[outer_prefix + i] = slot_iterations[i];
      }
      iteration_override.emplace(full_iterations);
    }

    ABSL_ASSIGN_OR_RETURN(
        std::shared_ptr<ExecutorCommandBuffer> cmd_buffer,
        GetOrCreateCommandBuffer(params.executor, params.collective_cliques,
                                 params.collective_memory, slot));
    absl::MutexLock lock(cmd_buffer->mutex);

    // If command buffer is in `kCreate` state it means that command buffer
    // sequence was never recorded into it. We initialize all command buffers
    // before execution, because command buffers when instantiated will allocate
    // memory on device and this might lead to deadlocks when we have concurrent
    // NCCL operations in flight.

    // If commands require an update during initialization (and VA remapping is
    // not enabled), we also record them into the command buffer before
    // execution. This is required to guarantee that collective commands are
    // recorded on all participating ranks to avoid deadlocks.
    bool has_dynamic_allocations = cmd_buffer->HasDynamicAllocations(
        commands_, *params.persistent_alloc_indices);
    bool is_first_record = cmd_buffer->command_buffer->state() ==
                           se::CommandBuffer::State::kCreate;
    if (is_first_record || (has_dynamic_allocations &&
                            commands_.requires_update_on_initialize())) {
      VLOG(3) << "Initialize command buffer on device #"
              << params.executor->device_ordinal()
              << " by recoding command buffer cmd sequence"
              << "; slot=" << slot << "; num_commands=" << commands_.size();

      TraceMe trace([&] {
        return TraceMeEncode("command_buffer::initialize",
                             {{"device", params.executor->device_ordinal()},
                              {"num_commands", commands_.size()}});
      });

      uint64_t start_micros = tsl::Env::Default()->NowMicros();

      // Update recorded buffer allocations.
      std::optional<std::vector<BufferAllocation::Index>> updated_allocs =
          cmd_buffer->UpdateBufferAllocations(commands_, execute_params,
                                              *params.persistent_alloc_indices);

      const bool loop_iterations_match =
          !commands_.has_loop_dependent_update_on_execute() ||
          (!is_first_record && cmd_buffer->has_recorded_loop_iterations &&
           LoopIterationsMatch(
               cmd_buffer->recorded_loop_iterations,
               ScopeLoopNest(IsInsideWhileLoopNest(),
                             commands_.max_referenced_loop_depth())));
      Command::RecordParams record_params = {
          cmd_buffer->state, std::move(updated_allocs),
          /*is_initialization=*/true,
          /*loop_iteration_fixed=*/loop_iterations_match};
      // The root spans `Record`, including `Finalize`, so stream_executor sees
      // recording on for the whole recording when telemetry is enabled.
      auto telemetry_root = se::ScopedCommandBufferAnnotation::Root(
          ShouldRecordTelemetry(*cmd_buffer->command_buffer),
          ModuleTopLevelAnnotation());
      // Clear cached loop coordinates before mutating the command buffer so a
      // failed partial update never leaves stale iteration state claiming the
      // previous iteration is still intact.
      if (commands_.has_loop_dependent_update_on_execute()) {
        cmd_buffer->has_recorded_loop_iterations = false;
        cmd_buffer->recorded_loop_iterations.clear();
      }
      ABSL_RETURN_IF_ERROR(RecordCommands(
          params.executor, execute_params, std::move(record_params),
          cmd_buffer.get(), params.collective_memory));
      if (commands_.has_loop_dependent_update_on_execute()) {
        // Re-query `IsInsideWhileLoopNest()` after `RecordCommands()`: an
        // unrolled nested `WhileThunk::Record()` pushes `ScopedWhileLoop` onto
        // `while_loop_stack`, which can reallocate and invalidate prior spans.
        RecordLoopIterations(
            cmd_buffer->recorded_loop_iterations,
            ScopeLoopNest(IsInsideWhileLoopNest(),
                          commands_.max_referenced_loop_depth()));
        cmd_buffer->has_recorded_loop_iterations = true;
      }

      uint64_t end_micros = tsl::Env::Default()->NowMicros();
      VLOG(3) << "Initialized command buffer on device #"
              << params.executor->device_ordinal() << " in "
              << (end_micros - start_micros) << " μs; slot=" << slot
              << "; num_commands=" << commands_.size();
      cmd_buffer->num_executions = 0;
    }
  }
  return absl::OkStatus();
}

absl::Status CommandBufferThunk::ExecuteOnStream(const ExecuteParams& params) {
  // We might end up with empty command sequence if all of the captured fusions
  // are no-op (e.g. memcpy of size 0) and we have no emitted thunks for them.
  if (commands_.empty()) {
    return absl::OkStatus();
  }

  // TODO(b/290773547): Profiler (CUPTI) + CUDA graphs lead to memory
  // corruption. As a work around disable command buffers (CUDA graphs) and run
  // everything in op-by-op mode.
  if (tsl::profiler::ProfilerLock::HasActiveSession() && thunks_ &&
      !enable_command_buffers_during_profiling_) {
    VLOG(1) << "Execute command buffer thunk as a regular thunk sequence "
               "because we detected active profiling session";
    TraceMe trace("WARNING: CommandBuffer disabled when profiling");
    return thunks_->ExecuteOnStream(params);
  }

  // Command buffer lowering is enabled only when persistent allocation
  // indices are available. Until then (e.g. during the VA remapping profiling
  // window) execute the fallback thunk sequence in op-by-op mode.
  if (!params.persistent_alloc_indices.has_value()) {
    if (thunks_ == nullptr) {
      return Internal(
          "CommandBufferThunk requires either valid persistent allocation "
          "indices or a fallback thunk sequence");
    }
    VLOG(2) << "Execute command buffer thunk as a regular thunk sequence "
               "because persistent allocation indices are not yet available";
    return thunks_->ExecuteOnStream(params);
  }

  se::StreamExecutor* executor = params.stream->parent();

  // Warm-up iteration: run through fallback thunks once per device so all
  // cached loop slots share the completed warmup state. Serialized via
  // `warmup_mutex` (outside `mutex`) with epoch check so concurrent evictions
  // or `~CliqueState()` resets are never clobbered. Check symmetric-memory
  // staleness BEFORE checking `warmup_done` so reallocation triggers warmup.
  if (thunks_ != nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        DeviceState * device_state,
        state_->device_states.GetOrCreate(executor->device_ordinal()));
    bool warmup_done = false;
    {
      std::vector<std::shared_ptr<ExecutorCommandBuffer>> stale_command_buffers;
      {
        absl::MutexLock device_lock(device_state->mutex);
        EvictStaleSymmetricMemorySlots(executor->device_ordinal(), device_state,
                                       params.collective_memory,
                                       &stale_command_buffers);
        warmup_done = device_state->warmup_done;
      }
      stale_command_buffers.clear();
    }
    if (!warmup_done) {
      absl::MutexLock warmup_lock(device_state->warmup_mutex);
      uint64_t warmup_epoch = 0;
      {
        std::vector<std::shared_ptr<ExecutorCommandBuffer>>
            stale_command_buffers;
        {
          absl::MutexLock device_lock(device_state->mutex);
          EvictStaleSymmetricMemorySlots(executor->device_ordinal(),
                                         device_state, params.collective_memory,
                                         &stale_command_buffers);
          warmup_done = device_state->warmup_done;
          warmup_epoch = device_state->warmup_epoch;
        }
        stale_command_buffers.clear();
      }
      if (!warmup_done) {
        VLOG(2) << "Executing warm up iteration of command buffer thunk";
        ABSL_RETURN_IF_ERROR(thunks_->ExecuteOnStream(params));
        absl::MutexLock device_lock(device_state->mutex);
        if (device_state->warmup_epoch == warmup_epoch) {
          device_state->warmup_done = true;
        }
        return absl::OkStatus();
      }
    }
  }

  size_t cache_slot = 0;
  if (commands_.has_skippable_loop_dependent_update_on_execute() &&
      !commands_.requires_update_on_initialize() &&
      max_cached_loop_iterations_ > 1) {
    const absl::Span<const WhileLoopState> scoped_loop_nest = ScopeLoopNest(
        IsInsideWhileLoopNest(), commands_.max_referenced_loop_depth());
    if (!scoped_loop_nest.empty()) {
      if (std::optional<size_t> slot = ComputeLoopCacheSlot(
              scoped_loop_nest, max_cached_loop_iterations_);
          slot.has_value()) {
        cache_slot = *slot;
      }
    }
  }

  // Never lazily instantiate a brand-new per-iteration command buffer during
  // ExecuteOnStream while collective cliques are active: `cuGraphInstantiate`
  // allocates device memory under the CUDA driver lock and can deadlock
  // concurrent in-flight NCCL collectives. Fold the fallback check into
  // `GetOrCreateCommandBuffer` under `device_state->mutex` to avoid TOCTOU
  // gaps and redundant lock acquisitions.
  const bool restrict_lazy_nonzero_slot =
      params.collective_cliques != nullptr &&
      !params.collective_cliques->empty();
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<ExecutorCommandBuffer> cmd_buffer,
      GetOrCreateCommandBuffer(executor, params.collective_cliques,
                               params.collective_memory, cache_slot,
                               restrict_lazy_nonzero_slot, &cache_slot));

  absl::MutexLock lock(cmd_buffer->mutex);

  bool is_first_record =
      cmd_buffer->command_buffer->state() == se::CommandBuffer::State::kCreate;

  bool has_dynamic_allocations = cmd_buffer->HasDynamicAllocations(
      commands_, *params.persistent_alloc_indices);
  auto updated_allocs = cmd_buffer->UpdateBufferAllocations(
      commands_, params, *params.persistent_alloc_indices);

  const bool loop_iterations_match =
      !commands_.has_loop_dependent_update_on_execute() ||
      (cmd_buffer->has_recorded_loop_iterations &&
       LoopIterationsMatch(
           cmd_buffer->recorded_loop_iterations,
           ScopeLoopNest(IsInsideWhileLoopNest(),
                         commands_.max_referenced_loop_depth())));

  // TODO(ezhulenev): Commands captured into the command buffer can't depend on
  // `params.custom_options` as they can change between executions without
  // triggering an update. Commands that read custom options must currently
  // set `requires_update_on_execute()`.
  bool needs_update = commands_.requires_non_loop_update_on_execute() ||
                      !loop_iterations_match || !updated_allocs.empty();

  if (is_first_record || needs_update) {
    XLA_VLOG_DEVICE(3, executor->device_ordinal())
        << "Create/Update command buffer"
        << " by recoding command buffer cmd sequence after "
        << cmd_buffer->num_executions << " executions since last update"
        << "; num_commands=" << commands_.size()
        << "; cache_slot=" << cache_slot
        << "; updated_allocs=" << updated_allocs.size()
        << "; is_first_record=" << is_first_record
        << "; loop_iterations_match=" << loop_iterations_match
        << "; needs_update=" << needs_update;

    TraceMe trace([&] {
      cmd_buffer->mutex.AssertHeld();
      return TraceMeEncode(
          is_first_record ? "command_buffer::record" : "command_buffer::update",
          {{"device", executor->device_ordinal()},
           {"num_commands", commands_.size()}});
    });

    uint64_t start_micros = tsl::Env::Default()->NowMicros();

    Command::RecordParams record_params = {
        cmd_buffer->state, std::move(updated_allocs),
        /*is_initialization=*/is_first_record && !has_dynamic_allocations,
        /*loop_iteration_fixed=*/loop_iterations_match};
    // The root spans `Record`, including `Finalize`, so stream_executor sees
    // recording on for the whole recording when telemetry is enabled.
    auto telemetry_root = se::ScopedCommandBufferAnnotation::Root(
        ShouldRecordTelemetry(*cmd_buffer->command_buffer),
        ModuleTopLevelAnnotation());
    // Clear cached loop coordinates before mutating the command buffer so a
    // failed partial update never leaves stale iteration state claiming the
    // previous iteration is still intact.
    if (commands_.has_loop_dependent_update_on_execute()) {
      cmd_buffer->has_recorded_loop_iterations = false;
      cmd_buffer->recorded_loop_iterations.clear();
    }
    ABSL_RETURN_IF_ERROR(
        RecordCommands(executor, params, std::move(record_params),
                       cmd_buffer.get(), params.collective_memory));
    if (commands_.has_loop_dependent_update_on_execute()) {
      // Re-query `IsInsideWhileLoopNest()` after `RecordCommands()`: an
      // unrolled nested `WhileThunk::Record()` pushes `ScopedWhileLoop` onto
      // `while_loop_stack`, which can reallocate and invalidate prior spans.
      RecordLoopIterations(
          cmd_buffer->recorded_loop_iterations,
          ScopeLoopNest(IsInsideWhileLoopNest(),
                        commands_.max_referenced_loop_depth()));
      cmd_buffer->has_recorded_loop_iterations = true;
    }

    uint64_t end_micros = tsl::Env::Default()->NowMicros();
    XLA_VLOG_DEVICE(3, executor->device_ordinal())
        << (is_first_record ? "Recorded" : "Updated") << " command buffer in "
        << (end_micros - start_micros)
        << " μs; num_commands=" << commands_.size();
    cmd_buffer->num_executions = 0;
  }

  ++cmd_buffer->num_executions;

  XLA_VLOG_DEVICE(3, executor->device_ordinal())
      << "Execute command buffer"
      << "; num_executions=" << cmd_buffer->num_executions;

  TraceMe trace([&] {
    cmd_buffer->mutex.AssertHeld();
    return TraceMeEncode("command_buffer::execute",
                         {{"device", executor->device_ordinal()},
                          {"num_commands", commands_.size()},
                          {"num_executions", cmd_buffer->num_executions}});
  });

  return cmd_buffer->command_buffer->Submit(params.stream);
}

absl::Status CommandBufferThunk::RecordCommands(
    se::StreamExecutor* executor, const Thunk::ExecuteParams& execute_params,
    Command::RecordParams record_params, ExecutorCommandBuffer* cmd_buffer,
    const CollectiveMemory* collective_memory) {
  ABSL_RETURN_IF_ERROR(commands_.Record(execute_params, record_params,
                                        cmd_buffer->command_buffer.get()));
  MarkCommandBufferSlotRecorded(executor, cmd_buffer, collective_memory);
  return absl::OkStatus();
}

// State tied to each acquired GPU clique. When any tied clique is destroyed,
// `~CliqueState()` resets the matching slot in `DeviceState::command_buffers`
// so the captured CUDA graph is destroyed before `ncclCommDestroy`.
struct CommandBufferThunk::CliqueState {
  CliqueState(std::weak_ptr<State> state, int device_ordinal,
              const ExecutorCommandBuffer* cmd_buffer)
      : state(std::move(state)),
        device_ordinal(device_ordinal),
        cmd_buffer(cmd_buffer) {}

  ~CliqueState() {
    std::shared_ptr<State> locked = state.lock();
    if (!locked) {
      return;
    }
    absl::StatusOr<DeviceState*> device_state =
        locked->device_states.GetOrCreate(device_ordinal);
    if (!device_state.ok()) {
      return;
    }
    std::shared_ptr<ExecutorCommandBuffer> to_destroy;
    {
      absl::MutexLock lock((*device_state)->mutex);
      for (CommandBufferSlot& slot : (*device_state)->command_buffers) {
        if (slot.command_buffer.get() == cmd_buffer) {
          to_destroy = std::move(slot.command_buffer);
          slot.recorded_symmetric_memory_ids.reset();
          slot.is_recorded = false;
          (*device_state)->warmup_done = false;
          ++(*device_state)->warmup_epoch;
          break;
        }
      }
    }
    to_destroy.reset();
  }

  std::weak_ptr<State> state;
  int device_ordinal;
  const ExecutorCommandBuffer* cmd_buffer;
};

bool CommandBufferThunk::EvictStaleSymmetricMemorySlots(
    int device_ordinal, DeviceState* device_state,
    const CollectiveMemory* collective_memory,
    std::vector<std::shared_ptr<ExecutorCommandBuffer>>*
        stale_command_buffers) {
  if (collective_memory == nullptr) {
    return false;
  }
  bool evicted = false;
  for (CommandBufferSlot& candidate : device_state->command_buffers) {
    if (candidate.command_buffer != nullptr &&
        candidate.recorded_symmetric_memory_ids.has_value() &&
        !absl::c_equal(*candidate.recorded_symmetric_memory_ids,
                       collective_memory->symmetric_memory_ids())) {
      if (!evicted) {
        XLA_VLOG_DEVICE(3, device_ordinal)
            << "Symmetric memories changed since the command buffer was "
               "recorded; replacing stale command buffer slots";
        evicted = true;
      }
      stale_command_buffers->push_back(std::move(candidate.command_buffer));
      candidate.recorded_symmetric_memory_ids.reset();
      candidate.is_recorded = false;
    }
  }
  if (evicted) {
    device_state->warmup_done = false;
    ++device_state->warmup_epoch;
  }
  return evicted;
}

absl::StatusOr<std::shared_ptr<CommandBufferThunk::ExecutorCommandBuffer>>
CommandBufferThunk::GetOrCreateCommandBuffer(
    se::StreamExecutor* executor, CollectiveCliques* collective_cliques,
    const CollectiveMemory* collective_memory, size_t slot,
    bool fallback_to_slot_zero_if_uninitialized, size_t* resolved_slot) {
  ABSL_ASSIGN_OR_RETURN(
      DeviceState * device_state,
      state_->device_states.GetOrCreate(executor->device_ordinal()));

  // Evict stale command buffers after `device_state->mutex` is released (or
  // later, by an execution still holding a reference) so `~CliqueState()` can
  // acquire `device_state->mutex` without self-deadlocking.
  std::vector<std::shared_ptr<ExecutorCommandBuffer>> stale_command_buffers;
  {
    absl::MutexLock lock(device_state->mutex);

    // Replace all slots whose recorded symmetric memories differ from the
    // current `collective_memory`, not just `slot`. Symmetric memories are
    // created collectively, so checking all slots prevents stale non-zero
    // `CommandBufferSlot` graphs from holding GPU memory until eviction.
    EvictStaleSymmetricMemorySlots(executor->device_ordinal(), device_state,
                                   collective_memory, &stale_command_buffers);

    if (fallback_to_slot_zero_if_uninitialized && slot > 0) {
      bool slot_ready = false;
      if (slot < device_state->command_buffers.size()) {
        const CommandBufferSlot& candidate =
            device_state->command_buffers[slot];
        slot_ready =
            candidate.command_buffer != nullptr && candidate.is_recorded;
      }
      if (!slot_ready) {
        slot = 0;
      }
    }
    if (resolved_slot != nullptr) {
      *resolved_slot = slot;
    }

    if (slot < device_state->command_buffers.size() &&
        device_state->command_buffers[slot].command_buffer != nullptr) {
      return device_state->command_buffers[slot].command_buffer;
    }
  }

  // Drop stale graphs before allocating a replacement and outside
  // `device_state->mutex` to avoid driver peak-memory pressure and lock
  // reentrancy in `~CliqueState()`.
  stale_command_buffers.clear();

  // Create and tie the new `CommandBuffer` outside `device_state->mutex`. On
  // `TieAll` failure, destroying `clique_states` invokes `~CliqueState()`,
  // which locks `device_state->mutex` — doing it unlocked prevents a
  // self-deadlock.
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<se::CommandBuffer> command_buffer,
      executor->CreateCommandBuffer(se::CommandBuffer::Mode::kPrimary));
  auto cmd_buffer =
      std::make_shared<ExecutorCommandBuffer>(std::move(command_buffer));
  if (collective_cliques != nullptr && !collective_cliques->empty()) {
    std::vector<std::unique_ptr<CliqueState>> clique_states;
    clique_states.reserve(collective_cliques->num_cliques());
    for (size_t i = 0; i < collective_cliques->num_cliques(); ++i) {
      clique_states.push_back(std::make_unique<CliqueState>(
          state_, executor->device_ordinal(), cmd_buffer.get()));
    }
    ABSL_ASSIGN_OR_RETURN(cmd_buffer->clique_refs,
                          collective_cliques->TieAll(std::move(clique_states)));
  }

  {
    absl::MutexLock lock(device_state->mutex);
    if (device_state->command_buffers.size() <= slot) {
      device_state->command_buffers.resize(slot + 1);
    }
    CommandBufferSlot& buffer_slot = device_state->command_buffers[slot];
    if (buffer_slot.command_buffer != nullptr) {
      const bool winner_is_stale =
          collective_memory != nullptr &&
          buffer_slot.recorded_symmetric_memory_ids.has_value() &&
          !absl::c_equal(*buffer_slot.recorded_symmetric_memory_ids,
                         collective_memory->symmetric_memory_ids());
      if (!winner_is_stale) {
        // Another thread concurrently initialized this slot; keep the existing
        // instance. Our redundant `cmd_buffer` is declared outside `lock`, so
        // it is destroyed after `device_state->mutex` is released.
        return buffer_slot.command_buffer;
      }
      stale_command_buffers.push_back(std::move(buffer_slot.command_buffer));
      buffer_slot.recorded_symmetric_memory_ids.reset();
      buffer_slot.is_recorded = false;
      device_state->warmup_done = false;
      ++device_state->warmup_epoch;
    }
    if (absl::c_any_of(cmd_buffer->clique_refs,
                       [](const tsl::TiedRef<CliqueState>& ref) {
                         return ref.Expired();
                       })) {
      return cmd_buffer;
    }
    buffer_slot.command_buffer = std::move(cmd_buffer);
    buffer_slot.recorded_symmetric_memory_ids.reset();
    buffer_slot.is_recorded = false;
    return buffer_slot.command_buffer;
  }
}

void CommandBufferThunk::MarkCommandBufferSlotRecorded(
    se::StreamExecutor* executor, const ExecutorCommandBuffer* cmd_buffer,
    const CollectiveMemory* collective_memory) {
  absl::StatusOr<DeviceState*> device_state =
      state_->device_states.GetOrCreate(executor->device_ordinal());
  if (!device_state.ok()) {
    return;
  }
  absl::MutexLock lock((*device_state)->mutex);
  for (CommandBufferSlot& slot : (*device_state)->command_buffers) {
    if (slot.command_buffer.get() == cmd_buffer) {
      slot.is_recorded = true;
      if (collective_memory != nullptr) {
        std::optional<std::vector<CollectiveMemory::SymmetricMemoryId>>&
            recorded = slot.recorded_symmetric_memory_ids;
        // Commands are re-recorded whenever buffer addresses change, but
        // symmetric memories change rarely: copy them only if they differ.
        if (!(recorded.has_value() &&
              absl::c_equal(*recorded,
                            collective_memory->symmetric_memory_ids()))) {
          recorded.emplace(collective_memory->symmetric_memory_ids().begin(),
                           collective_memory->symmetric_memory_ids().end());
        }
      }
      break;
    }
  }
}

//===----------------------------------------------------------------------===//
// Command buffer eviction
//===----------------------------------------------------------------------===//

struct CommandBufferThunk::GlobalState {
  absl::Mutex mutex;
  std::vector<std::weak_ptr<CommandBufferThunk::State>> state
      ABSL_GUARDED_BY(mutex);
};

CommandBufferThunk::GlobalState* CommandBufferThunk::GetGlobalState() {
  static auto* const global_state = new GlobalState();
  return global_state;
}

void CommandBufferThunk::TrackCommandBuffers(
    std::weak_ptr<CommandBufferThunk::State> state) {
  auto* global_state = GetGlobalState();
  absl::MutexLock global_state_lock(global_state->mutex);
  global_state->state.push_back(state);
}

void CommandBufferThunk::EvictCommandBuffers() {
  TraceMe trace("EvictCommandBuffers");

  auto* global_state = GetGlobalState();
  absl::MutexLock global_state_lock(global_state->mutex);
  VLOG(3) << "Evict command buffer thunk command buffers; tracked thunks = "
          << global_state->state.size();

  // Erase state for already destroyed thunks.
  std::erase_if(global_state->state,
                [](auto& weak_ptr) { return weak_ptr.expired(); });

  // Evict command buffers for all tracked thunks.
  int64_t num_evicted = 0;
  for (auto& weak_ptr : global_state->state) {
    auto ptr = weak_ptr.lock();
    if (!ptr) {
      continue;
    }

    // Evict all command buffers.
    ptr->device_states.ForEach([&](DeviceState& device_state) {
      std::vector<std::shared_ptr<ExecutorCommandBuffer>> to_destroy;
      {
        absl::MutexLock state_lock(device_state.mutex);
        for (CommandBufferSlot& slot : device_state.command_buffers) {
          if (slot.command_buffer != nullptr) {
            to_destroy.push_back(std::move(slot.command_buffer));
            slot.recorded_symmetric_memory_ids.reset();
          }
        }
        device_state.command_buffers.clear();
        device_state.warmup_done = false;
        ++device_state.warmup_epoch;
      }
      num_evicted += to_destroy.size();
      to_destroy.clear();
    });
  }

  if (num_evicted > 0) {
    VLOG(3) << "Evicted " << num_evicted
            << " command buffer thunk command buffers";
  }
}

absl::Status CommandBufferThunk::WalkNested(Walker pre_order,
                                            Walker post_order) {
  if (thunks_ != nullptr) {
    ABSL_RETURN_IF_ERROR(thunks_->Walk(pre_order, post_order));
  }
  return absl::OkStatus();
}

std::string CommandBufferThunk::ToString(int indent) const {
  std::string result = "\n";
  absl::StrAppend(&result, thunks_->ToString(indent + 1));
  return result;
}
absl::StatusOr<ThunkProto> CommandBufferThunk::ToProto() const {
  return absl::InvalidArgumentError("CommandBufferThunk can't be serialized.");
}

}  // namespace xla::gpu
