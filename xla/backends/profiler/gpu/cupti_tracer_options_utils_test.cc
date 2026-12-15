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

#include "xla/backends/profiler/gpu/cupti_tracer_options_utils.h"

#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "third_party/gpus/cuda/extras/CUPTI/include/cupti_driver_cbid.h"
#include "xla/backends/profiler/gpu/cupti_collector.h"
#include "xla/backends/profiler/gpu/cupti_tracer.h"
#include "tsl/profiler/protobuf/profiler_options.pb.h"

namespace xla {
namespace profiler {
namespace {

using ::testing::Contains;
using ::testing::ElementsAreArray;
using ::testing::Not;

// CUDA graph node updates run for every updated command buffer node, so they
// are only traced on request.
TEST(CuptiTracerOptionsUtilsTest, GraphNodeUpdatesNotDefault) {
  std::vector<CUpti_driver_api_trace_cbid_enum> defaults =
      CuptiTracer::CreateDefaultCallbackIds();
  std::vector<CUpti_driver_api_trace_cbid_enum> updates =
      CuptiTracer::CreateCudaGraphNodeUpdateCallbackIds();
  EXPECT_THAT(updates,
              Contains(CUPTI_DRIVER_TRACE_CBID_cuGraphKernelNodeSetAttribute));
  for (CUpti_driver_api_trace_cbid_enum cbid : updates) {
    EXPECT_THAT(defaults, Not(Contains(cbid)));
  }
}

TEST(CuptiTracerOptionsUtilsTest, GraphNodeUpdates) {
  tensorflow::ProfileOptions profile_options;
  (*profile_options
        .mutable_advanced_configuration())["gpu_trace_cuda_graph_node_updates"]
      .set_bool_value(true);
  CuptiTracerOptions tracer_options;
  CuptiTracerCollectorOptions collector_options;
  ASSERT_OK(UpdateCuptiTracerOptionsFromProfilerOptions(
      profile_options, tracer_options, collector_options));
  EXPECT_THAT(
      tracer_options.cbids_selected,
      ElementsAreArray(CuptiTracer::CreateCudaGraphNodeUpdateCallbackIds()));
}

}  // namespace
}  // namespace profiler
}  // namespace xla
