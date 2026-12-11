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

#include "xla/pjrt/c/pjrt_c_api_execution_graph_extension.h"

#include <gtest/gtest.h>

#include <cstddef>

#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_helpers.h"

extern "C" int PjRtExecutionGraphCApiHeaderCompilesAsPureC(void);

namespace pjrt {
namespace {

static_assert(offsetof(PJRT_ExecutionGraph_Extension, base) == 0,
              "PJRT_Extension_Base must be at offset 0");
static_assert(offsetof(PJRT_ExecutionGraph_Extension, destroy) +
                      sizeof(PJRT_ExecutionGraph_Destroy*) ==
                  PJRT_ExecutionGraph_Extension_STRUCT_SIZE,
              "Extension struct_size must span through destroy");
static_assert(offsetof(PJRT_ExecutionGraph_Execute_Args, done_event) +
                      sizeof(PJRT_Event*) ==
                  PJRT_ExecutionGraph_Execute_Args_STRUCT_SIZE,
              "Execute_Args struct_size must span through done_event");
static_assert(offsetof(PJRT_ExecutionGraph_BufferPatch, new_buffer) +
                      sizeof(PJRT_Buffer*) ==
                  PJRT_ExecutionGraph_BufferPatch_STRUCT_SIZE,
              "BufferPatch struct_size must span through new_buffer");

TEST(PjRtCApiExecutionGraphExtensionTest, PureCHeaderCompatibility) {
  EXPECT_EQ(PjRtExecutionGraphCApiHeaderCompilesAsPureC(), 1);
}

TEST(PjRtCApiExecutionGraphExtensionTest, ExtensionChainLookup) {
  PJRT_ExecutionGraph_Extension outer_ext{};
  outer_ext.base.struct_size = PJRT_Extension_Base_STRUCT_SIZE;
  outer_ext.base.type = PJRT_Extension_Type_Gpu_Custom_Call;

  PJRT_ExecutionGraph_Extension graph_ext{};
  graph_ext.base.struct_size = PJRT_ExecutionGraph_Extension_STRUCT_SIZE;
  graph_ext.base.type = PJRT_Extension_Type_ExecutionGraph;
  graph_ext.base.next = nullptr;
  outer_ext.base.next = &graph_ext.base;

  PJRT_Api api{};
  api.struct_size = PJRT_Api_STRUCT_SIZE;
  api.extension_start = &outer_ext.base;

  EXPECT_EQ(FindExtension<PJRT_ExecutionGraph_Extension>(
                &api, PJRT_Extension_Type_ExecutionGraph),
            &graph_ext);
}

}  // namespace
}  // namespace pjrt
