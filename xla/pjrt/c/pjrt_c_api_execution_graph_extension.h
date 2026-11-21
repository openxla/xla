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

#ifndef XLA_PJRT_C_PJRT_C_API_EXECUTION_GRAPH_EXTENSION_H_
#define XLA_PJRT_C_PJRT_C_API_EXECUTION_GRAPH_EXTENSION_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "xla/pjrt/c/pjrt_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Experimental PJRT extension for capturing, validating, patching, and
// replaying device-resident execution graphs composed of pre-compiled
// PJRT_LoadedExecutable and copy nodes bound to fixed PJRT_Buffer addresses.
//
// Lifetime & concurrency contracts:
// - Every `PJRT_ExecutionGraphBuilder` and `PJRT_ExecutionGraph` must be
//   destroyed before the `PJRT_Client` that created it.
// - `PJRT_ExecutionGraphBuilder` is not thread-safe; callers must synchronize
//   concurrent mutations during capture.
// - `PJRT_ExecutionGraph` is thread-safe: concurrent calls to `execute` and
//   `update_node_buffers` serialize internally. Updates order after all
//   previously submitted `execute` calls on that graph and before all
//   subsequently submitted `execute` calls.
// - `PJRT_LoadedExecutable*` handles may be destroyed after `builder_build`
//   succeeds; the built graph retains the underlying device programs.
// - External (boundary) `PJRT_Buffer*` handles (`is_internal_* == false`) must
//   outlive the `PJRT_ExecutionGraph` or remain alive until patched out via
//   `update_node_buffers` and its `update_done_event` completes. Internal
//   scratch `PJRT_Buffer*` wrappers (`is_internal_* == true`) may be destroyed
//   after `builder_build` succeeds, as the graph retains their device memory.
// - Multi-device executables: if an added executable spans multiple devices,
//   callers must build and replay per-device graphs in lockstep across all
//   participating devices.
// - In-place output definition events: backends implementing in-place writes
//   must synchronously replace the definition event of every external output
//   `PJRT_Buffer*` written by a replay (including executable outputs, copy
//   destinations, and patched slots) before `execute` returns, so subsequent
//   PJRT operations on those buffers (e.g., `ToHostBuffer`, `CopyToDevice`,
//   `CopyToRemoteDevice`, or executable launches) order after the replay
//   without waiting on `done_event` on the host.

#define PJRT_API_EXECUTION_GRAPH_EXTENSION_VERSION 1

typedef struct PJRT_ExecutionGraphBuilder PJRT_ExecutionGraphBuilder;
typedef struct PJRT_ExecutionGraph PJRT_ExecutionGraph;

// Advisory processor/engine target to which a virtual queue inside an execution
// graph is bound. Backends map these onto hardware queues (e.g., primary
// compute stream / TensorCore vs. auxiliary offload engine / SparseCore).
typedef enum {
  // Uses the default processor(s) targeted by each added executable.
  PJRT_GraphCoreTarget_Default = 0,
  // Pins the queue to the device's primary compute engine (e.g. TensorCore).
  PJRT_GraphCoreTarget_PrimaryCompute = 1,
  PJRT_GraphCoreTarget_TensorCore = 1,
  // Pins the queue to the device's auxiliary offload engine (e.g. SparseCore).
  PJRT_GraphCoreTarget_AuxiliaryCompute = 2,
  PJRT_GraphCoreTarget_SparseCore = 2,
} PJRT_GraphCoreTarget;

// Queries whether `executable` can execute inside a resident execution graph
// node without per-launch host rendezvous (false if it uses host transfers,
// host executions, debug/output callbacks, multi-slice host coordination, or
// unaliased buffer donors).
struct PJRT_ExecutionGraph_IsExecutableSupported_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_Client* client;
  PJRT_LoadedExecutable* executable;
  bool is_supported;  // out
  // Static/plugin-owned diagnostic byte view `(unsupported_reason,
  // unsupported_reason_size)` populated when `is_supported` is false (NOT
  // guaranteed NUL-terminated; valid for the lifetime of the plugin). Set to
  // `nullptr` with `unsupported_reason_size == 0` when `is_supported` is true.
  const char* unsupported_reason;  // out
  size_t unsupported_reason_size;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_IsExecutableSupported_Args,
                          unsupported_reason_size);

typedef PJRT_Error* PJRT_ExecutionGraph_IsExecutableSupported(
    PJRT_ExecutionGraph_IsExecutableSupported_Args* args);

// Creates a graph builder bound to a single addressable `device`. Queue 0 is
// pre-created with `PJRT_GraphCoreTarget_Default`.
struct PJRT_ExecutionGraph_Builder_Create_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_Client* client;
  PJRT_Device* device;
  PJRT_ExecutionGraphBuilder* builder;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_Create_Args, builder);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_Create(
    PJRT_ExecutionGraph_Builder_Create_Args* args);

// Frees an unbuilt `builder`. `builder` may be nullptr. Must not be called on a
// builder that was already consumed by a successful `builder_build` call.
struct PJRT_ExecutionGraph_Builder_Destroy_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_Destroy_Args, builder);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_Destroy(
    PJRT_ExecutionGraph_Builder_Destroy_Args* args);

// Allocates an additional virtual execution queue within `builder` pinned to
// `core_target`. Every non-zero queue that contains nodes must causally fork
// from queue 0 and join back into queue 0 via sync events before completion.
struct PJRT_ExecutionGraph_Builder_CreateQueue_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  PJRT_GraphCoreTarget core_target;
  uint32_t queue_id;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_CreateQueue_Args,
                          queue_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_CreateQueue(
    PJRT_ExecutionGraph_Builder_CreateQueue_Args* args);

// Allocates a symbolic synchronization event for cross-queue fork/join
// dependencies or external post-replay observation. Each sync event must be
// signaled exactly once (by a node or `builder_record_sync_event`). Internal
// sync events (`is_external == false`) must also be waited on at least once
// inside the graph; external sync events (`is_external == true`) may have zero
// internal waiters and can be exported as `PJRT_Event*` handles on `execute`.
struct PJRT_ExecutionGraph_Builder_CreateSyncEvent_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  bool is_external;
  uint32_t sync_event_id;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_CreateSyncEvent_Args,
                          sync_event_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_CreateSyncEvent(
    PJRT_ExecutionGraph_Builder_CreateSyncEvent_Args* args);

// Records `sync_event_id` at the current tail of `queue_id` without requiring
// an executable node (e.g., to fork immediately at capture start or export an
// arbitrary queue point as an external event).
struct PJRT_ExecutionGraph_Builder_RecordSyncEvent_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  uint32_t queue_id;
  uint32_t sync_event_id;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_RecordSyncEvent_Args,
                          sync_event_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_RecordSyncEvent(
    PJRT_ExecutionGraph_Builder_RecordSyncEvent_Args* args);

// Enqueues a wait on `sync_event_id` onto `queue_id` without requiring a
// trailing executable node (e.g., to join a forked queue back into queue 0 at
// the end of capture).
struct PJRT_ExecutionGraph_Builder_WaitSyncEvent_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  uint32_t queue_id;
  uint32_t sync_event_id;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_WaitSyncEvent_Args,
                          sync_event_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_WaitSyncEvent(
    PJRT_ExecutionGraph_Builder_WaitSyncEvent_Args* args);

// Appends an executable launch node onto `queue_id` with fixed input and output
// `PJRT_Buffer` slots and optional cross-queue wait/signal `sync_event_id`s.
struct PJRT_ExecutionGraph_Builder_AddExecutableNode_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  uint32_t queue_id;
  PJRT_LoadedExecutable* executable;
  PJRT_Buffer* const* inputs;
  size_t num_inputs;
  PJRT_Buffer* const* outputs;
  size_t num_outputs;
  // Optional `[num_inputs]` flags (may be nullptr). When true, slot `i` is
  // produced exclusively inside the graph and never read/written externally,
  // allowing the runtime to skip per-replay PJRT buffer lock acquisition.
  const bool* is_internal_input;
  // Optional `[num_outputs]` flags (may be nullptr). When true, slot `o` is
  // consumed exclusively inside the graph and never observed externally,
  // allowing the runtime to skip per-replay PJRT buffer lock acquisition.
  const bool* is_internal_output;
  const uint32_t* wait_sync_events;
  size_t num_wait_sync_events;
  const uint32_t* signal_sync_events;
  size_t num_signal_sync_events;
  // Per-node launch_id used when `PJRT_ExecutionGraph_Execute_Args::launch_id`
  // is 0 (0 uses the executable/runtime default). Overridden on replays that
  // pass a non-zero `PJRT_ExecutionGraph_Execute_Args::launch_id`.
  int32_t launch_id;
  uint32_t node_id;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_AddExecutableNode_Args,
                          node_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_AddExecutableNode(
    PJRT_ExecutionGraph_Builder_AddExecutableNode_Args* args);

// Appends an asynchronous host-to-device copy node onto `queue_id` that reads
// `src_host_ptr` anew on each replay, linearizes it into device layout, and
// writes `dst_buffer` in place. Caller must keep `src_host_ptr` valid and
// immutable during each `execute` until completion (e.g., pinned host memory).
struct PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  uint32_t queue_id;
  const void* src_host_ptr;
  // Optional host element type and dimensions. When `type` is
  // `PJRT_Buffer_Type_INVALID` (0), defaults to `dst_buffer`'s element type and
  // logical dimensions.
  PJRT_Buffer_Type type;
  const int64_t* dims;
  size_t num_dims;
  // Optional per-dimension byte strides (`[num_byte_strides]`). When nullptr or
  // `num_byte_strides == 0`, assumes compact major-to-minor host layout.
  const int64_t* byte_strides;
  size_t num_byte_strides;
  PJRT_Buffer* dst_buffer;
  bool is_internal_output;
  const uint32_t* wait_sync_events;
  size_t num_wait_sync_events;
  const uint32_t* signal_sync_events;
  size_t num_signal_sync_events;
  uint32_t node_id;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(
    PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode_Args, node_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode(
    PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode_Args* args);

// Appends an asynchronous device-to-device buffer copy node onto `queue_id`
// that copies `src_buffer` into `dst_buffer` in place.
struct PJRT_ExecutionGraph_Builder_AddDeviceToDeviceCopyNode_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  uint32_t queue_id;
  PJRT_Buffer* src_buffer;
  bool is_internal_input;
  PJRT_Buffer* dst_buffer;
  bool is_internal_output;
  const uint32_t* wait_sync_events;
  size_t num_wait_sync_events;
  const uint32_t* signal_sync_events;
  size_t num_signal_sync_events;
  uint32_t node_id;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(
    PJRT_ExecutionGraph_Builder_AddDeviceToDeviceCopyNode_Args, node_id);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_AddDeviceToDeviceCopyNode(
    PJRT_ExecutionGraph_Builder_AddDeviceToDeviceCopyNode_Args* args);

// Validates the graph DAG, eagerly preloads all referenced executables on
// device, and materializes the executable graph. Consumes and frees `builder`
// on success; on error, `builder` is poisoned (cannot be built again) and must
// be destroyed with `builder_destroy`. Caller owns both `graph` and
// `ready_event` (`ready_event` signals once asynchronous device program/table
// staging completes, though `execute` may be called immediately without
// host-waiting on `ready_event`).
struct PJRT_ExecutionGraph_Builder_Build_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraphBuilder* builder;
  PJRT_ExecutionGraph* graph;  // out
  PJRT_Event* ready_event;     // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Builder_Build_Args, ready_event);

typedef PJRT_Error* PJRT_ExecutionGraph_Builder_Build(
    PJRT_ExecutionGraph_Builder_Build_Args* args);

// Describes a single in-place external buffer slot replacement on an existing
// node (`is_internal_*` scratch slots cannot be patched).
struct PJRT_ExecutionGraph_BufferPatch {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  uint32_t node_id;
  bool is_output;
  size_t slot_index;
  PJRT_Buffer* new_buffer;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_BufferPatch, new_buffer);

// Describes a single host source pointer replacement on an existing
// host-to-device copy node.
struct PJRT_ExecutionGraph_HostPointerPatch {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  uint32_t node_id;
  const void* new_host_ptr;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_HostPointerPatch, new_host_ptr);

// Validates and patches one or more external input/output buffer slots and/or
// host copy source pointers without rebuilding the graph. Array elements are
// strided by `patches[0].struct_size` and `host_patches[0].struct_size` for
// forward ABI compatibility. Updates order after all previously submitted
// `execute` calls on `graph` and before all subsequent `execute` calls (without
// requiring the caller to host-wait on `update_done_event` before calling
// `execute`, though old replaced `PJRT_Buffer*` handles must remain alive until
// `update_done_event` completes). Caller owns `update_done_event`.
struct PJRT_ExecutionGraph_UpdateNodeBuffers_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraph* graph;
  const PJRT_ExecutionGraph_BufferPatch* patches;
  size_t num_patches;
  const PJRT_ExecutionGraph_HostPointerPatch* host_patches;
  size_t num_host_patches;
  PJRT_Event* update_done_event;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_UpdateNodeBuffers_Args,
                          update_done_event);

typedef PJRT_Error* PJRT_ExecutionGraph_UpdateNodeBuffers(
    PJRT_ExecutionGraph_UpdateNodeBuffers_Args* args);

// Replays `graph` once on its bound device after any `wait_events`, prior
// replays/updates on `graph`, and boundary input definition events complete,
// synchronously updating each overwritten external output buffer's definition
// event before returning. Caller owns `done_event` and any events written to
// `exported_events`.
struct PJRT_ExecutionGraph_Execute_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraph* graph;
  PJRT_ExecuteContext* context;    // optional (may be nullptr)
  PJRT_Event* const* wait_events;  // optional (may be nullptr if count is 0)
  size_t num_wait_events;
  // Base launch_id override: when non-zero, assigns modular 32-bit
  // `launch_id + topological_node_index` to each executable node; when 0, uses
  // each node's recorded `AddExecutableNode_Args::launch_id`.
  int32_t launch_id;
  // Per-replay PRNG seed: when 0, the runtime generates a fresh random seed;
  // when non-zero, derives deterministic per-node seeds from `rng_seed` plus
  // each node's topological offset.
  uint64_t rng_seed;
  // Optional `[num_exported_sync_events]` IDs of sync events created with
  // `is_external = true`. When non-empty, `exported_events` must point to a
  // caller-allocated `PJRT_Event*` array of length `num_exported_sync_events`,
  // and each entry receives a newly owned `PJRT_Event*` that completes when
  // that sync event is signaled during this replay.
  const uint32_t* exported_sync_event_ids;
  size_t num_exported_sync_events;
  PJRT_Event** exported_events;  // out (optional if count is 0)
  PJRT_Event* done_event;        // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Execute_Args, done_event);

typedef PJRT_Error* PJRT_ExecutionGraph_Execute(
    PJRT_ExecutionGraph_Execute_Args* args);

// Frees `graph`. `graph` may be nullptr. Any in-flight executions continue to
// hold underlying program and buffer references until device completion.
struct PJRT_ExecutionGraph_Destroy_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_ExecutionGraph* graph;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Destroy_Args, graph);

typedef PJRT_Error* PJRT_ExecutionGraph_Destroy(
    PJRT_ExecutionGraph_Destroy_Args* args);

typedef struct PJRT_ExecutionGraph_Extension {
  PJRT_Extension_Base base;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_IsExecutableSupported*
      is_executable_supported;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_Create* builder_create;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_Destroy* builder_destroy;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_CreateQueue* builder_create_queue;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_CreateSyncEvent*
      builder_create_sync_event;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_RecordSyncEvent*
      builder_record_sync_event;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_WaitSyncEvent*
      builder_wait_sync_event;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_AddExecutableNode*
      builder_add_executable_node;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode*
      builder_add_host_to_device_copy_node;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_AddDeviceToDeviceCopyNode*
      builder_add_device_to_device_copy_node;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Builder_Build* builder_build;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_UpdateNodeBuffers* update_node_buffers;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Execute* execute;
  PJRT_NO_DISCARD PJRT_ExecutionGraph_Destroy* destroy;
} PJRT_ExecutionGraph_Extension;
PJRT_DEFINE_STRUCT_TRAITS(PJRT_ExecutionGraph_Extension, destroy);

#ifdef __cplusplus
}
#endif

#endif  // XLA_PJRT_C_PJRT_C_API_EXECUTION_GRAPH_EXTENSION_H_
