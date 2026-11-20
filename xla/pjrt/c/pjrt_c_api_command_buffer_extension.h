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

#ifndef XLA_PJRT_C_PJRT_C_API_COMMAND_BUFFER_EXTENSION_H_
#define XLA_PJRT_C_PJRT_C_API_COMMAND_BUFFER_EXTENSION_H_

#ifndef __cplusplus
#include <stdbool.h>
#endif
#include <stddef.h>
#include <stdint.h>

#include "xla/pjrt/c/pjrt_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// This extension is optional and experimental; its ABI may break at any time.
//
// PJRT extension for capturing, validating, patching, and replaying
// device-resident command buffer DAGs composed of pre-compiled
// `PJRT_LoadedExecutable` and host-to-device (H2D) copy nodes bound to
// external `PJRT_Buffer` or internal `PJRT_CommandBuffer_InternalBuffer` slots.
//
// Lifetime, memory, and concurrency contracts:
// - Every `PJRT_CommandBufferBuilder` and `PJRT_CommandBuffer` must be
//   destroyed before the `PJRT_Client` that created it.
// - `PJRT_CommandBufferBuilder` is not thread-safe; callers must synchronize
//   concurrent mutations during capture.
// - `builder_build` does NOT free `builder`; the caller must ALWAYS call
//   `builder_destroy` whether `builder_build` succeeded, failed, or was
//   skipped. Once `builder_build` is called, `builder` becomes immutable.
// - `PJRT_LoadedExecutable*` handles may be destroyed after `builder_build`
//   returns; the built command buffer retains the underlying device programs.
// - `PJRT_CommandBuffer_InternalBuffer*` handles are owned by the builder and
//   command buffer and are never destroyed individually; physical device
//   memory allocation occurs in the backend at `builder_build` time.
// - External (boundary) `PJRT_Buffer*` handles must outlive the
//   `PJRT_CommandBuffer` or remain alive until patched out via `update` and its
//   `update_done_event` completes.
// - HBM compaction: bound external and internal device allocations remain
//   unpinned; backends that compact or relocate device memory must track and
//   refresh relocated buffer addresses before executing or patching the command
//   buffer.
// - Thread safety and replay serialization: `PJRT_CommandBuffer` is
//   thread-safe. Concurrent calls to `execute` and `update` on the same
//   command buffer serialize internally in a total order: each `update` orders
//   after all previously submitted `execute` calls and before all subsequently
//   submitted `execute` calls.
// - Non-poisoning error handling: non-fatal replay errors (e.g., an upstream
//   input buffer error or invalid runtime arguments) fail only that replay's
//   `done_event` (or return an error synchronously) without poisoning the
//   `PJRT_CommandBuffer` for subsequent `update` or `execute` calls. Poisoning
//   is reserved for unrecoverable internal state corruption (such as a failed
//   partial update).
// - In-place output definition events: backends implementing in-place writes
//   must synchronously replace the definition event of every external output
//   `PJRT_Buffer*` written by a replay (including executable outputs, copy
//   destinations, and patched slots) before `execute` returns, so subsequent
//   PJRT operations on those buffers order after the replay without waiting on
//   `done_event` on the host. Note: C++ wrappers such as
//   `PjRtCApiBuffer::GetReadyFuture()` may memoize an earlier readiness future;
//   callers holding C++ wrapper objects must account for in-place definition
//   updates accordingly.
// - Collective causal order: any command buffer containing two or more
//   executable nodes that perform cross-device collective communication must
//   specify a causal path between them via `deps`; `builder_build` rejects
//   concurrent unordered collective nodes on the same command buffer.

#define PJRT_API_COMMAND_BUFFER_EXTENSION_VERSION 1

typedef struct PJRT_CommandBufferBuilder PJRT_CommandBufferBuilder;
typedef struct PJRT_CommandBuffer PJRT_CommandBuffer;
typedef struct PJRT_CommandBuffer_InternalBuffer
    PJRT_CommandBuffer_InternalBuffer;
typedef struct PJRT_Stream PJRT_Stream;
typedef uint32_t PJRT_CommandBuffer_NodeId;

// Tagged buffer reference passed to node creation APIs. Exactly one of
// `external` or `internal` must be non-null.
typedef struct PJRT_CommandBuffer_BufferRef {
  // Boundary buffer visible outside the command buffer.
  PJRT_Buffer* external;
  // Command-buffer-private scratch buffer created by
  // `builder_create_internal_buffer`.
  PJRT_CommandBuffer_InternalBuffer* internal;
} PJRT_CommandBuffer_BufferRef;
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_BufferRef, internal);

// Queries whether `executable` can execute inside a resident command buffer
// node without per-launch host rendezvous (false if it uses host transfers,
// host executions, debug/output callbacks, multi-slice host coordination, or
// unaliased buffer donors).
struct PJRT_CommandBuffer_IsExecutableSupported_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_Client* client;
  PJRT_LoadedExecutable* executable;
  bool is_supported;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_IsExecutableSupported_Args,
                          is_supported);

typedef PJRT_Error* PJRT_CommandBuffer_IsExecutableSupported(
    PJRT_CommandBuffer_IsExecutableSupported_Args* args);

// Creates a command buffer builder bound to a single addressable `device`.
struct PJRT_CommandBuffer_Builder_Create_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_Client* client;
  PJRT_Device* device;
  PJRT_CommandBufferBuilder* builder;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_Builder_Create_Args, builder);

typedef PJRT_Error* PJRT_CommandBuffer_Builder_Create(
    PJRT_CommandBuffer_Builder_Create_Args* args);

// Frees `builder`. `builder` may be nullptr. Must always be called to free a
// builder created by `builder_create`, regardless of whether `builder_build`
// succeeded, failed, or was never called.
struct PJRT_CommandBuffer_Builder_Destroy_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_CommandBufferBuilder* builder;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_Builder_Destroy_Args, builder);

typedef PJRT_Error* PJRT_CommandBuffer_Builder_Destroy(
    PJRT_CommandBuffer_Builder_Destroy_Args* args);

// Allocates a command-buffer-private scratch buffer descriptor on `builder`.
// Physical device memory is allocated in the backend at `builder_build` time
// if referenced by nodes in the built command buffer. If `shape_layout` is
// nullptr, the backend's default device layout is used. If `memory` is nullptr,
// the builder device's default memory space is used. The returned handle is
// owned by `builder` (and transferred to the built `PJRT_CommandBuffer`) and is
// never destroyed individually.
struct PJRT_CommandBuffer_Builder_CreateInternalBuffer_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_CommandBufferBuilder* builder;
  const int64_t* shape_dims;
  size_t shape_num_dims;
  PJRT_Buffer_Type shape_element_type;
  PJRT_Buffer_MemoryLayout* shape_layout;     // optional
  PJRT_Memory* memory;                        // optional
  PJRT_CommandBuffer_InternalBuffer* buffer;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_Builder_CreateInternalBuffer_Args,
                          buffer);

typedef PJRT_Error* PJRT_CommandBuffer_Builder_CreateInternalBuffer(
    PJRT_CommandBuffer_Builder_CreateInternalBuffer_Args* args);

// Adds an executable launch node with bound input and output buffer references
// and explicit DAG dependencies `deps`. Every `dep` in `deps` must refer to a
// previously added node (`dep < node_id`), guaranteeing an acyclic DAG by
// construction.
struct PJRT_CommandBuffer_Builder_AddExecutableNode_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_CommandBufferBuilder* builder;
  PJRT_LoadedExecutable* executable;
  const PJRT_CommandBuffer_BufferRef* inputs;
  size_t num_inputs;
  const PJRT_CommandBuffer_BufferRef* outputs;
  size_t num_outputs;
  const PJRT_CommandBuffer_NodeId* deps;
  size_t num_deps;
  PJRT_CommandBuffer_NodeId node_id;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_Builder_AddExecutableNode_Args,
                          node_id);

typedef PJRT_Error* PJRT_CommandBuffer_Builder_AddExecutableNode(
    PJRT_CommandBuffer_Builder_AddExecutableNode_Args* args);

// Adds an asynchronous host-to-device copy node with explicit DAG dependencies
// `deps` that reads `src_host_ptr` anew on each replay (using `dst_buffer`'s
// element type, logical dimensions, and compact major-to-minor host layout),
// linearizes it into device layout, and writes `dst_buffer` in place. Caller
// must keep `src_host_ptr` valid and immutable during each `execute` until
// completion (e.g., pinned host memory).
struct PJRT_CommandBuffer_Builder_AddH2DCopyNode_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_CommandBufferBuilder* builder;
  const void* src_host_ptr;
  PJRT_CommandBuffer_BufferRef dst_buffer;
  const PJRT_CommandBuffer_NodeId* deps;
  size_t num_deps;
  PJRT_CommandBuffer_NodeId node_id;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_Builder_AddH2DCopyNode_Args,
                          node_id);

typedef PJRT_Error* PJRT_CommandBuffer_Builder_AddH2DCopyNode(
    PJRT_CommandBuffer_Builder_AddH2DCopyNode_Args* args);

// Validates the command buffer DAG, eagerly preloads all referenced
// executables on device, allocates referenced internal buffers, and builds the
// `PJRT_CommandBuffer`. Does not free `builder`; the caller must still call
// `builder_destroy` whether build succeeds or fails, and `builder` becomes
// immutable once `builder_build` is called. Asynchronous device staging orders
// before any subsequent `execute` or `update` call and also signals
// `ready_event`. Caller owns both `command_buffer` and `ready_event`.
struct PJRT_CommandBuffer_Builder_Build_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_CommandBufferBuilder* builder;
  PJRT_CommandBuffer* command_buffer;  // out
  PJRT_Event* ready_event;             // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_Builder_Build_Args, ready_event);

typedef PJRT_Error* PJRT_CommandBuffer_Builder_Build(
    PJRT_CommandBuffer_Builder_Build_Args* args);

// Describes a single in-place external buffer slot replacement on an existing
// node (`PJRT_CommandBuffer_InternalBuffer` scratch slots cannot be patched).
struct PJRT_CommandBuffer_BufferPatch {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_CommandBuffer_NodeId node_id;
  bool is_output;
  size_t slot_index;
  PJRT_Buffer* new_buffer;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_BufferPatch, new_buffer);

// Describes a single host source pointer replacement on an existing
// host-to-device copy node.
struct PJRT_CommandBuffer_HostPtrPatch {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_CommandBuffer_NodeId node_id;
  const void* new_host_ptr;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_HostPtrPatch, new_host_ptr);

// Atomically validates and patches one or more external input/output buffer
// slots and/or H2D host copy source pointers without rebuilding the command
// buffer. Array elements are strided by `buffer_patches[0].struct_size` and
// `host_ptr_patches[0].struct_size` for forward ABI compatibility. Updates
// order after all previously submitted `execute` calls and before all
// subsequent `execute` calls (without requiring the caller to host-wait on
// `update_done_event` before calling `execute`, though replaced `PJRT_Buffer*`
// handles must remain alive until `update_done_event` completes). Caller owns
// `update_done_event`.
struct PJRT_CommandBuffer_Update_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_CommandBuffer* command_buffer;
  const PJRT_CommandBuffer_BufferPatch* buffer_patches;
  size_t num_buffer_patches;
  const PJRT_CommandBuffer_HostPtrPatch* host_ptr_patches;
  size_t num_host_ptr_patches;
  PJRT_Event* update_done_event;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_Update_Args, update_done_event);

typedef PJRT_Error* PJRT_CommandBuffer_Update(
    PJRT_CommandBuffer_Update_Args* args);

// Executes `command_buffer` once on its bound device after build staging,
// prior replays/updates on `command_buffer`, and boundary input definition
// events complete, synchronously updating each overwritten external output
// buffer's definition event before returning.
// - `stream`: Optional target stream (nullable). Non-null streams return
//   `PJRT_Error_Code_UNIMPLEMENTED` in v1.
// - `launch_id`: Base launch ID; 0 uses each executable's compiled default, and
//   non-zero launches executable node at topological index `k` with
//   `launch_id + k`.
// - `seed`: Base RNG seed; 0 samples a fresh non-zero RNG seed per replay, and
//   non-zero launches executable node at topological index `k` with
//   deterministic offset `k` from `seed`.
// Caller owns `done_event`.
struct PJRT_CommandBuffer_Execute_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_CommandBuffer* command_buffer;
  PJRT_Stream* stream;  // optional
  int launch_id;
  int64_t seed;
  PJRT_Event* done_event;  // out
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_Execute_Args, done_event);

typedef PJRT_Error* PJRT_CommandBuffer_Execute(
    PJRT_CommandBuffer_Execute_Args* args);

// Frees `command_buffer`. `command_buffer` may be nullptr. Any in-flight
// executions continue to hold underlying program and buffer references until
// device completion.
struct PJRT_CommandBuffer_Destroy_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_CommandBuffer* command_buffer;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_Destroy_Args, command_buffer);

typedef PJRT_Error* PJRT_CommandBuffer_Destroy(
    PJRT_CommandBuffer_Destroy_Args* args);

typedef struct PJRT_CommandBuffer_Extension {
  PJRT_Extension_Base base;
  PJRT_NO_DISCARD PJRT_CommandBuffer_IsExecutableSupported*
      is_executable_supported;
  PJRT_NO_DISCARD PJRT_CommandBuffer_Builder_Create* builder_create;
  PJRT_NO_DISCARD PJRT_CommandBuffer_Builder_Destroy* builder_destroy;
  PJRT_NO_DISCARD PJRT_CommandBuffer_Builder_CreateInternalBuffer*
      builder_create_internal_buffer;
  PJRT_NO_DISCARD PJRT_CommandBuffer_Builder_AddExecutableNode*
      builder_add_executable_node;
  PJRT_NO_DISCARD PJRT_CommandBuffer_Builder_AddH2DCopyNode*
      builder_add_h2d_copy_node;
  PJRT_NO_DISCARD PJRT_CommandBuffer_Builder_Build* builder_build;
  PJRT_NO_DISCARD PJRT_CommandBuffer_Update* update;
  PJRT_NO_DISCARD PJRT_CommandBuffer_Execute* execute;
  PJRT_NO_DISCARD PJRT_CommandBuffer_Destroy* destroy;
} PJRT_CommandBuffer_Extension;
PJRT_DEFINE_STRUCT_TRAITS(PJRT_CommandBuffer_Extension, destroy);

#ifdef __cplusplus
}
#endif

#endif  // XLA_PJRT_C_PJRT_C_API_COMMAND_BUFFER_EXTENSION_H_
