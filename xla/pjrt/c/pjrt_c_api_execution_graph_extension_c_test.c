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

#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_execution_graph_extension.h"

int PjRtExecutionGraphCApiHeaderCompilesAsPureC(void);

int PjRtExecutionGraphCApiHeaderCompilesAsPureC(void) {
  PJRT_ExecutionGraph_Extension ext = {
      .base =
          {
              .struct_size = PJRT_ExecutionGraph_Extension_STRUCT_SIZE,
              .type = PJRT_Extension_Type_ExecutionGraph,
              .next = NULL,
          },
  };
  struct PJRT_ExecutionGraph_IsExecutableSupported_Args sup = {
      .struct_size = PJRT_ExecutionGraph_IsExecutableSupported_Args_STRUCT_SIZE,
  };
  struct PJRT_ExecutionGraph_Builder_Create_Args create = {
      .struct_size = PJRT_ExecutionGraph_Builder_Create_Args_STRUCT_SIZE,
  };
  struct PJRT_ExecutionGraph_Builder_Destroy_Args bdestroy = {
      .struct_size = PJRT_ExecutionGraph_Builder_Destroy_Args_STRUCT_SIZE,
  };
  struct PJRT_ExecutionGraph_Builder_CreateQueue_Args cqueue = {
      .struct_size = PJRT_ExecutionGraph_Builder_CreateQueue_Args_STRUCT_SIZE,
      .core_target = PJRT_GraphCoreTarget_PrimaryCompute,
  };
  struct PJRT_ExecutionGraph_Builder_CreateSyncEvent_Args cevent = {
      .struct_size =
          PJRT_ExecutionGraph_Builder_CreateSyncEvent_Args_STRUCT_SIZE,
  };
  struct PJRT_ExecutionGraph_Builder_RecordSyncEvent_Args revent = {
      .struct_size =
          PJRT_ExecutionGraph_Builder_RecordSyncEvent_Args_STRUCT_SIZE,
  };
  struct PJRT_ExecutionGraph_Builder_WaitSyncEvent_Args wevent = {
      .struct_size = PJRT_ExecutionGraph_Builder_WaitSyncEvent_Args_STRUCT_SIZE,
  };
  struct PJRT_ExecutionGraph_Builder_AddExecutableNode_Args add_exec = {
      .struct_size =
          PJRT_ExecutionGraph_Builder_AddExecutableNode_Args_STRUCT_SIZE,
  };
  struct PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode_Args add_h2d = {
      .struct_size =
          PJRT_ExecutionGraph_Builder_AddHostToDeviceCopyNode_Args_STRUCT_SIZE,
  };
  struct PJRT_ExecutionGraph_Builder_AddDeviceToDeviceCopyNode_Args add_d2d = {
      .struct_size =
          PJRT_ExecutionGraph_Builder_AddDeviceToDeviceCopyNode_Args_STRUCT_SIZE,
  };
  struct PJRT_ExecutionGraph_Builder_Build_Args build = {
      .struct_size = PJRT_ExecutionGraph_Builder_Build_Args_STRUCT_SIZE,
  };
  struct PJRT_ExecutionGraph_BufferPatch patch = {
      .struct_size = PJRT_ExecutionGraph_BufferPatch_STRUCT_SIZE,
      .extension_start = NULL,
      .node_id = 0,
      .is_output = true,
      .slot_index = 0,
      .new_buffer = NULL,
  };
  struct PJRT_ExecutionGraph_HostPointerPatch host_patch = {
      .struct_size = PJRT_ExecutionGraph_HostPointerPatch_STRUCT_SIZE,
      .extension_start = NULL,
      .node_id = 1,
      .new_host_ptr = NULL,
  };
  struct PJRT_ExecutionGraph_UpdateNodeBuffers_Args update = {
      .struct_size = PJRT_ExecutionGraph_UpdateNodeBuffers_Args_STRUCT_SIZE,
  };
  struct PJRT_ExecutionGraph_Execute_Args exec = {
      .struct_size = PJRT_ExecutionGraph_Execute_Args_STRUCT_SIZE,
  };
  struct PJRT_ExecutionGraph_Destroy_Args gdestroy = {
      .struct_size = PJRT_ExecutionGraph_Destroy_Args_STRUCT_SIZE,
  };
  return (ext.base.type == PJRT_Extension_Type_ExecutionGraph &&
          sup.struct_size > 0 && create.struct_size > 0 &&
          bdestroy.struct_size > 0 && cqueue.struct_size > 0 &&
          cevent.struct_size > 0 && revent.struct_size > 0 &&
          wevent.struct_size > 0 && add_exec.struct_size > 0 &&
          add_h2d.struct_size > 0 && add_d2d.struct_size > 0 &&
          build.struct_size > 0 && patch.is_output && host_patch.node_id == 1 &&
          update.struct_size > 0 && exec.struct_size > 0 &&
          gdestroy.struct_size > 0 &&
          PJRT_API_EXECUTION_GRAPH_EXTENSION_VERSION == 1 &&
          PJRT_GraphCoreTarget_Default == 0 &&
          PJRT_GraphCoreTarget_PrimaryCompute == 1 &&
          PJRT_GraphCoreTarget_TensorCore == 1 &&
          PJRT_GraphCoreTarget_AuxiliaryCompute == 2 &&
          PJRT_GraphCoreTarget_SparseCore == 2)
             ? 1
             : 0;
}
