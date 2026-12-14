/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/collectives/all_gather_combiner.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>

#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_combiner_annotator.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/service/collective_utils.h"
#include "xla/service/gpu/backend_configs.pb.h"

namespace xla::gpu {
namespace {

using ::testing::Matcher;

namespace op = xla::testing::opcode_matchers;

using GpuAllGatherCombinerTest = HloHardwareIndependentTestBase;

absl::StatusOr<bool> RunCombiner(
    HloModule* module, int64_t combine_threshold_bytes,
    int64_t default_threshold_bytes = kDefaultAllGatherCombineThreshold) {
  return GpuAllGatherCombiner(default_threshold_bytes, combine_threshold_bytes,
                              /*combine_threshold_count=*/256,
                              /*combine_by_dim=*/false,
                              /*combine_different_dtypes=*/true)
      .Run(module);
}

TEST_F(GpuAllGatherCombinerTest,
       CombinesPipelinedCollectivesUpToSuggestedThreshold) {
  // The IR is the minimal valid example of a while loop with AG inside. Three
  // are annotated as pipelined and three are not. Various configurations of the
  // combiner are tested to ensure the expected behaviour.
  constexpr absl::string_view kHloString = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128],
    bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(8)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128],
    bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) parameter(0)
  param.0 = s32[] get-tuple-element(param), index=0
  param.pipelined.0 = bf16[6,8,128] get-tuple-element(param), index=1
  param.pipelined.1 = bf16[6,8,128] get-tuple-element(param), index=2
  param.pipelined.2 = bf16[6,8,128] get-tuple-element(param), index=3
  param.nonpipelined.0 = bf16[6,8,128] get-tuple-element(param), index=4
  param.nonpipelined.1 = bf16[6,8,128] get-tuple-element(param), index=5
  param.nonpipelined.2 = bf16[6,8,128] get-tuple-element(param), index=6
  param.7 = bf16[3,1,2,128] get-tuple-element(param), index=7
  zero = bf16[] constant(0)
  one = s32[] constant(1)
  it = s32[] add(param.0, one)
  ag.pipelined.0 = bf16[6,8,128] all-gather(param.pipelined.0), dimensions={0},
    backend_config={"collective_backend_config": {"is_pipelined": true}}
  ag.pipelined.1 = bf16[6,8,128] all-gather(param.pipelined.1), dimensions={0},
    backend_config={"collective_backend_config": {"is_pipelined": true}}
  ag.pipelined.2 = bf16[6,8,128] all-gather(param.pipelined.2), dimensions={0},
    backend_config={"collective_backend_config": {"is_pipelined": true}}
  ag.nonpipelined.0 = bf16[6,8,128] all-gather(param.nonpipelined.0),
    dimensions={0}
  ag.nonpipelined.1 = bf16[6,8,128] all-gather(param.nonpipelined.1),
    dimensions={0}
  ag.nonpipelined.2 = bf16[6,8,128] all-gather(param.nonpipelined.2),
    dimensions={0}
  ROOT tuple = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) tuple(it, ag.pipelined.0, ag.pipelined.1, ag.pipelined.2, ag.nonpipelined.0, ag.nonpipelined.1, ag.nonpipelined.2, param.7)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[6,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  tuple = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) tuple(c0, p0, p0, p0, p0, p0, p0, p1)
  while = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT _ = bf16[6,8,128] get-tuple-element(while), index=1
}
)";
  int collective_size = 2 * 6 * 8 * 128;
  // Combine at most 2 collectives by default
  int default_threshold_bytes = 2 * collective_size;
  // Combine at most 4 pipelined collectives.
  int suggested_threshold_bytes = 4 * collective_size;

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  AnnotateWithSuggestedCombinerThreshold(module.get(),
                                         suggested_threshold_bytes);
  EXPECT_THAT(RunCombiner(module.get(), default_threshold_bytes,
                          default_threshold_bytes),
              absl_testing::IsOkAndHolds(true));

  VLOG(1) << module->ToString();
  // Pipelined all gathers were combined up to the predefined max available
  // device mem limit.
  const absl::string_view kExpected = R"(
    // CHECK-DAG: %[[PIPELINED_PARAM_0:.*]] = {{.*}} index=1
    // CHECK-DAG: %[[PIPELINED_PARAM_1:.*]] = {{.*}} index=2
    // CHECK-DAG: %[[PIPELINED_PARAM_2:.*]] = {{.*}} index=3
    // CHECK-DAG: %[[NONPIPELINED_PARAM_0:.*]] = {{.*}} index=4
    // CHECK-DAG: %[[NONPIPELINED_PARAM_1:.*]] = {{.*}} index=5
    // CHECK-DAG: %[[NONPIPELINED_PARAM_2:.*]] = {{.*}} index=6
    // CHECK-DAG: all-gather(%[[PIPELINED_PARAM_0]], %[[PIPELINED_PARAM_1]], %[[PIPELINED_PARAM_2]])
    // CHECK-DAG: all-gather(%[[NONPIPELINED_PARAM_0]], %[[NONPIPELINED_PARAM_1]])
    // CHECK-DAG: all-gather(%[[NONPIPELINED_PARAM_2]])
  )";
  EXPECT_TRUE(
      *RunFileCheck(module->ToString(HloPrintOptions()
                                         .set_print_operand_shape(false)
                                         .set_print_result_shape(false)),
                    kExpected));
}

TEST_F(GpuAllGatherCombinerTest,
       CombinesNonPipelinedCollectivesWithAFallbackCombiner) {
  // The IR is the minimal valid example of a while loop with AG inside.
  // All collectives are not pipelined.
  constexpr absl::string_view kHloString = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128],
    bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(8)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128],
    bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) parameter(0)
  param.0 = s32[] get-tuple-element(param), index=0
  param.nonpipelined.0 = bf16[6,8,128] get-tuple-element(param), index=1
  param.nonpipelined.1 = bf16[6,8,128] get-tuple-element(param), index=2
  param.nonpipelined.2 = bf16[6,8,128] get-tuple-element(param), index=3
  param.nonpipelined.3 = bf16[6,8,128] get-tuple-element(param), index=4
  param.nonpipelined.4 = bf16[6,8,128] get-tuple-element(param), index=5
  param.nonpipelined.5 = bf16[6,8,128] get-tuple-element(param), index=6
  param.7 = bf16[3,1,2,128] get-tuple-element(param), index=7
  zero = bf16[] constant(0)
  one = s32[] constant(1)
  it = s32[] add(param.0, one)
  ag.nonpipelined.0 = bf16[6,8,128] all-gather(param.nonpipelined.0), dimensions={0}
  ag.nonpipelined.1 = bf16[6,8,128] all-gather(param.nonpipelined.1), dimensions={0}
  ag.nonpipelined.2 = bf16[6,8,128] all-gather(param.nonpipelined.2), dimensions={0}
  ag.nonpipelined.3 = bf16[6,8,128] all-gather(param.nonpipelined.3),
    dimensions={0}
  ag.nonpipelined.4 = bf16[6,8,128] all-gather(param.nonpipelined.4),
    dimensions={0}
  ag.nonpipelined.6 = bf16[6,8,128] all-gather(param.nonpipelined.5),
    dimensions={0}
  ROOT tuple = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) tuple(it, ag.nonpipelined.0, ag.nonpipelined.1, ag.nonpipelined.2, ag.nonpipelined.3, ag.nonpipelined.4, ag.nonpipelined.6, param.7)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[6,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  tuple = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) tuple(c0, p0, p0, p0, p0, p0, p0, p1)
  while = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT _ = bf16[6,8,128] get-tuple-element(while), index=1
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  EXPECT_THAT(RunCombiner(module.get(), kDefaultAllGatherCombineThreshold),
              absl_testing::IsOkAndHolds(true));

  VLOG(1) << module->ToString();
  const absl::string_view kExpected = R"(
    // CHECK-DAG: %[[NONPIPELINED_PARAM_0:.*]] = {{.*}} index=1
    // CHECK-DAG: %[[NONPIPELINED_PARAM_1:.*]] = {{.*}} index=2
    // CHECK-DAG: %[[NONPIPELINED_PARAM_2:.*]] = {{.*}} index=3
    // CHECK-DAG: %[[NONPIPELINED_PARAM_3:.*]] = {{.*}} index=4
    // CHECK-DAG: %[[NONPIPELINED_PARAM_4:.*]] = {{.*}} index=5
    // CHECK-DAG: %[[NONPIPELINED_PARAM_5:.*]] = {{.*}} index=6
    // CHECK: all-gather(%[[NONPIPELINED_PARAM_0]], %[[NONPIPELINED_PARAM_1]], %[[NONPIPELINED_PARAM_2]]
    // CHECK-SAME: %[[NONPIPELINED_PARAM_3]], %[[NONPIPELINED_PARAM_4]], %[[NONPIPELINED_PARAM_5]])
  )";
  EXPECT_TRUE(*RunFileCheck(
      module->ToString(HloPrintOptions()
                           .set_print_operand_shape(false)
                           .set_print_result_shape(false)
                           .set_print_operand_index_annotation_interval(10)),
      kExpected));
}

TEST_F(GpuAllGatherCombinerTest, CombinesCollectivesUpToSpecifiedThreshold) {
  // The IR is the minimal valid example of a while loop with AG inside. Three
  // are annotated as pipelined and three are not. Various configurations of the
  // combiner are tested to ensure the expected behaviour.
  constexpr absl::string_view kHloString = R"(
HloModule module

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128],
    bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) parameter(0)
  gte = s32[] get-tuple-element(param), index=0
  constant.1 = s32[] constant(8)
  ROOT cmp = pred[] compare(gte, constant.1), direction=LT
}

while_body {
  param = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128],
    bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) parameter(0)
  param.0 = s32[] get-tuple-element(param), index=0
  param.pipelined.0 = bf16[6,8,128] get-tuple-element(param), index=1
  param.pipelined.1 = bf16[6,8,128] get-tuple-element(param), index=2
  param.pipelined.2 = bf16[6,8,128] get-tuple-element(param), index=3
  param.nonpipelined.0 = bf16[6,8,128] get-tuple-element(param), index=4
  param.nonpipelined.1 = bf16[6,8,128] get-tuple-element(param), index=5
  param.nonpipelined.2 = bf16[6,8,128] get-tuple-element(param), index=6
  param.7 = bf16[3,1,2,128] get-tuple-element(param), index=7
  zero = bf16[] constant(0)
  one = s32[] constant(1)
  it = s32[] add(param.0, one)
  ag.pipelined.0 = bf16[6,8,128] all-gather(param.pipelined.0), dimensions={0},
    backend_config={"collective_backend_config": {"is_pipelined": true}}
  ag.pipelined.1 = bf16[6,8,128] all-gather(param.pipelined.1), dimensions={0},
    backend_config={"collective_backend_config": {"is_pipelined": true}}
  ag.pipelined.2 = bf16[6,8,128] all-gather(param.pipelined.2), dimensions={0},
    backend_config={"collective_backend_config": {"is_pipelined": true}}
  ag.nonpipelined.0 = bf16[6,8,128] all-gather(param.nonpipelined.0),
    dimensions={0}
  ag.nonpipelined.1 = bf16[6,8,128] all-gather(param.nonpipelined.1),
    dimensions={0}
  ag.nonpipelined.2 = bf16[6,8,128] all-gather(param.nonpipelined.2),
    dimensions={0}
  ROOT tuple = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) tuple(it, ag.pipelined.0, ag.pipelined.1, ag.pipelined.2, ag.nonpipelined.0, ag.nonpipelined.1, ag.nonpipelined.2, param.7)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[6,8,128] parameter(0)
  p1 = bf16[3,1,2,128] parameter(1)
  tuple = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) tuple(c0, p0, p0, p0, p0, p0, p0, p1)
  while = (s32[], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[6,8,128], bf16[3,1,2,128]) while(tuple), condition=while_cond, body=while_body
  ROOT _ = bf16[6,8,128] get-tuple-element(while), index=1
}
)";
  // Combine at most 2 collectives.
  int collective_size = 2 * 6 * 8 * 128;
  int threshold_bytes = 2 * collective_size;

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  EXPECT_THAT(RunCombiner(module.get(), threshold_bytes),
              absl_testing::IsOkAndHolds(true));

  VLOG(1) << module->ToString();
  // Pipelined all gathers were combined up to the predefined max available
  // device mem limit.
  const absl::string_view kExpected = R"(
    // CHECK-DAG: %[[PIPELINED_PARAM_0:.*]] = {{.*}} index=1
    // CHECK-DAG: %[[PIPELINED_PARAM_1:.*]] = {{.*}} index=2
    // CHECK-DAG: %[[PIPELINED_PARAM_2:.*]] = {{.*}} index=3
    // CHECK-DAG: %[[NONPIPELINED_PARAM_0:.*]] = {{.*}} index=4
    // CHECK-DAG: %[[NONPIPELINED_PARAM_1:.*]] = {{.*}} index=5
    // CHECK-DAG: %[[NONPIPELINED_PARAM_2:.*]] = {{.*}} index=6
    // CHECK-DAG: all-gather(%[[PIPELINED_PARAM_0]], %[[PIPELINED_PARAM_1]])
    // CHECK-DAG: all-gather(%[[PIPELINED_PARAM_2]])
    // CHECK-DAG: all-gather(%[[NONPIPELINED_PARAM_0]], %[[NONPIPELINED_PARAM_1]])
    // CHECK-DAG: all-gather(%[[NONPIPELINED_PARAM_2]])
  )";

  EXPECT_TRUE(
      *RunFileCheck(module->ToString(HloPrintOptions()
                                         .set_print_operand_shape(false)
                                         .set_print_result_shape(false)),
                    kExpected));
}

TEST_F(GpuAllGatherCombinerTest,
       CombinesSynchronousCollectivesUpToSuggestedThreshold) {
  absl::string_view kHloText = R"(
    HloModule m

    ENTRY main {
      p0 = f16[5000000]{0} parameter(0)
      p1 = f16[5000000]{0} parameter(1)

      // 20MB combinable all-gather collectives. Default combiner threshold is 30MB.
      ag0 = f16[10000000]{0} all-gather(p0), replica_groups={}, dimensions={0},
        frontend_attributes={sync_collective="true"}
      ag1 = f16[10000000]{0} all-gather(p1), replica_groups={}, dimensions={0},
        frontend_attributes={sync_collective="true"}
      ROOT result = tuple(ag0, ag1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  int64_t suggested_threshold_bytes = 10000000000;  // 10GB
  AnnotateWithSuggestedCombinerThreshold(module.get(),
                                         suggested_threshold_bytes);
  EXPECT_THAT(RunCombiner(module.get(), kDefaultAllGatherCombineThreshold),
              absl_testing::IsOkAndHolds(true));
  Matcher<const HloInstruction*> combined_all_gather =
      op::AllGather(op::Parameter(0), op::Parameter(1));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Tuple(op::GetTupleElement(combined_all_gather, 0),
                        op::GetTupleElement(combined_all_gather, 1)));
}

TEST_F(GpuAllGatherCombinerTest,
       DontCombinePipelinedAndSynchronousCollectives) {
  absl::string_view kHloText = R"(
    HloModule m

    ENTRY main {
      p0 = f16[1000000]{0} parameter(0)
      p1 = f16[1000000]{0} parameter(1)

      ag0 = f16[10000000]{0} all-gather(p0), replica_groups={}, dimensions={0},
        frontend_attributes={sync_collective="true"},
        backend_config={"collective_backend_config": {"is_pipelined": true}}
      ag1 = f16[10000000]{0} all-gather(p1), replica_groups={}, dimensions={0},
        frontend_attributes={sync_collective="true"}

      ROOT result = tuple(ag0, ag1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  int64_t suggested_threshold_bytes = 10000000000;  // 10GB
  AnnotateWithSuggestedCombinerThreshold(module.get(),
                                         suggested_threshold_bytes);

  EXPECT_THAT(RunCombiner(module.get(), kDefaultAllGatherCombineThreshold),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(GpuAllGatherCombinerTest, CombinerKeyPreventsCombiingAcrossGroups) {
  // Two all-gathers with combiner_key="layer_0" and one with
  // combiner_key="layer_1". Only the first two should be combined.
  constexpr absl::string_view kHloString = R"(
HloModule module

ENTRY entry {
  p0 = f32[32] parameter(0)
  p1 = f32[32] parameter(1)
  p2 = f32[32] parameter(2)
  ag0 = f32[128] all-gather(p0), dimensions={0}, replica_groups={},
    frontend_attributes={combiner_key="layer_0"}
  ag1 = f32[128] all-gather(p1), dimensions={0}, replica_groups={},
    frontend_attributes={combiner_key="layer_0"}
  ag2 = f32[128] all-gather(p2), dimensions={0}, replica_groups={},
    frontend_attributes={combiner_key="layer_1"}
  ROOT tuple = (f32[128], f32[128], f32[128]) tuple(ag0, ag1, ag2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  EXPECT_THAT(
      RunCombiner(module.get(), /*combine_threshold_bytes=*/1024 * 1024),
      absl_testing::IsOkAndHolds(true));

  // ag0 and ag1 (layer_0) should be combined into one tuple all-gather.
  // ag2 (layer_1) should remain separate.
  int ag_count = 0;
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kAllGather) {
      ag_count++;
    }
  }
  EXPECT_EQ(ag_count, 2);
}

TEST_F(GpuAllGatherCombinerTest, NoCombinerKeyCombinesFreely) {
  // All-gathers without combiner_key should be combined as usual.
  constexpr absl::string_view kHloString = R"(
HloModule module

ENTRY entry {
  p0 = f32[32] parameter(0)
  p1 = f32[32] parameter(1)
  p2 = f32[32] parameter(2)
  ag0 = f32[128] all-gather(p0), dimensions={0}, replica_groups={}
  ag1 = f32[128] all-gather(p1), dimensions={0}, replica_groups={}
  ag2 = f32[128] all-gather(p2), dimensions={0}, replica_groups={}
  ROOT tuple = (f32[128], f32[128], f32[128]) tuple(ag0, ag1, ag2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  EXPECT_THAT(
      RunCombiner(module.get(), /*combine_threshold_bytes=*/1024 * 1024),
      absl_testing::IsOkAndHolds(true));

  // All three should be combined into one.
  int ag_count = 0;
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kAllGather) {
      ag_count++;
    }
  }
  EXPECT_EQ(ag_count, 1);
}

TEST_F(GpuAllGatherCombinerTest, CollectiveGroupKeyConstrainsCombining) {
  constexpr absl::string_view kHloString = R"(
HloModule module

ENTRY entry {
  p0 = f32[32] parameter(0)
  p1 = f32[32] parameter(1)
  p2 = f32[32] parameter(2)
  p3 = f32[32] parameter(3)
  p4 = f32[32] parameter(4)
  ag0 = f32[128] all-gather(p0), dimensions={0}, replica_groups={},
    frontend_attributes={collective_group_key="g0"}
  ag1 = f32[128] all-gather(p1), dimensions={0}, replica_groups={},
    frontend_attributes={collective_group_key="g0"}
  ag2 = f32[128] all-gather(p2), dimensions={0}, replica_groups={},
    frontend_attributes={collective_group_key="g1"}
  ag3 = f32[128] all-gather(p3), dimensions={0}, replica_groups={}
  ag4 = f32[128] all-gather(p4), dimensions={0}, replica_groups={},
    frontend_attributes={collective_group_key="g0"}
  ROOT tuple = tuple(ag0, ag1, ag2, ag3, ag4)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  EXPECT_THAT(
      RunCombiner(module.get(), /*combine_threshold_bytes=*/1024 * 1024),
      absl_testing::IsOkAndHolds(true));

  const auto instrs = module->entry_computation()->instructions();
  EXPECT_EQ(absl::c_count_if(instrs, HloPredicateIsOp<HloOpcode::kAllGather>),
            3);

  auto combined = absl::c_find_if(instrs, [](const HloInstruction* hlo) {
    return HloPredicateIsOp<HloOpcode::kAllGather>(hlo) &&
           hlo->operand_count() == 3;
  });
  ASSERT_NE(combined, instrs.end());
  EXPECT_EQ((*combined)->get_frontend_attribute("collective_group_key"), "g0");
}

TEST_F(GpuAllGatherCombinerTest, CombinedPipelinedRetainsBackendConfig) {
  constexpr absl::string_view kHloString = R"(
HloModule module

ENTRY entry {
  p0 = f32[32] parameter(0)
  p1 = f32[32] parameter(1)
  ag0 = f32[128] all-gather(p0), dimensions={0}, replica_groups={},
    backend_config={"collective_backend_config": {"is_pipelined": true}}
  ag1 = f32[128] all-gather(p1), dimensions={0}, replica_groups={},
    backend_config={"collective_backend_config": {"is_pipelined": true}}
  ROOT tuple = (f32[128], f32[128]) tuple(ag0, ag1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  EXPECT_THAT(
      RunCombiner(module.get(), /*combine_threshold_bytes=*/1024 * 1024),
      absl_testing::IsOkAndHolds(true));

  // After combining, there should be exactly one all-gather.
  const HloInstruction* combined =
      module->entry_computation()->GetInstructionWithName("all-gather");
  ASSERT_NE(combined, nullptr);
  ASSERT_OK_AND_ASSIGN(auto config,
                       combined->backend_config<GpuBackendConfig>());
  EXPECT_TRUE(config.collective_backend_config().is_pipelined());
}

TEST_F(GpuAllGatherCombinerTest, CombinesLargeCoConsumedCoProducedAllGathers) {
  // Two 64 MiB all-gathers (above the 30 MiB default threshold) produced from
  // the same QKV dot with only lightweight ops in between, both feeding the
  // exact same attention custom-call.
  constexpr absl::string_view kHloString = R"(
HloModule module

ENTRY entry {
  x = bf16[2048,1024] parameter(0)
  w = bf16[1024,4096] parameter(1)
  qkv = bf16[2048,4096] dot(x, w), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  k_slice = bf16[2048,2048] slice(qkv), slice={[0:2048], [0:2048]}
  k_norm = bf16[2048,2048] exponential(k_slice)
  v_slice = bf16[2048,2048] slice(qkv), slice={[0:2048], [2048:4096]}
  ag_k = bf16[16384,2048] all-gather(k_norm), dimensions={0}, replica_groups={}
  ag_v = bf16[16384,2048] all-gather(v_slice), dimensions={0}, replica_groups={}
  k_bc = bf16[1,16384,2048] bitcast(ag_k)
  v_bc = bf16[1,16384,2048] bitcast(ag_v)
  ROOT attn = bf16[2048,2048] custom-call(k_bc, v_bc), custom_call_target="mosaic_gpu_v2"
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  EXPECT_THAT(RunCombiner(module.get(), kDefaultAllGatherCombineThreshold),
              absl_testing::IsOkAndHolds(true));

  const auto instrs = module->entry_computation()->instructions();
  EXPECT_EQ(absl::c_count_if(instrs, HloPredicateIsOp<HloOpcode::kAllGather>),
            1);
  auto combined =
      absl::c_find_if(instrs, HloPredicateIsOp<HloOpcode::kAllGather>);
  ASSERT_NE(combined, instrs.end());
  EXPECT_EQ((*combined)->operand_count(), 2);
}

TEST_F(GpuAllGatherCombinerTest,
       DoesNotCombineLargeAllGathersWithDifferentConsumers) {
  constexpr absl::string_view kHloString = R"(
HloModule module

ENTRY entry {
  x = bf16[2048,1024] parameter(0)
  w = bf16[1024,4096] parameter(1)
  qkv = bf16[2048,4096] dot(x, w), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  slice0 = bf16[2048,2048] slice(qkv), slice={[0:2048], [0:2048]}
  slice1 = bf16[2048,2048] slice(qkv), slice={[0:2048], [2048:4096]}
  ag0 = bf16[16384,2048] all-gather(slice0), dimensions={0}, replica_groups={}
  ag1 = bf16[16384,2048] all-gather(slice1), dimensions={0}, replica_groups={}
  c0 = bf16[2048,2048] custom-call(ag0), custom_call_target="mosaic_gpu_v2"
  c1 = bf16[2048,2048] custom-call(ag1), custom_call_target="mosaic_gpu_v2"
  ROOT res = (bf16[2048,2048], bf16[2048,2048]) tuple(c0, c1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  EXPECT_THAT(RunCombiner(module.get(), kDefaultAllGatherCombineThreshold),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(GpuAllGatherCombinerTest,
       DoesNotCombineLargeCoConsumedAllGathersSeparatedByHeavyProducer) {
  // ag0 is ready at entry while ag1 depends on a heavy dot; combining them
  // would prevent ag0 from overlapping with the dot.
  constexpr absl::string_view kHloString = R"(
HloModule module

ENTRY entry {
  p0 = bf16[2048,2048] parameter(0)
  x = bf16[2048,1024] parameter(1)
  w = bf16[1024,2048] parameter(2)
  ag0 = bf16[16384,2048] all-gather(p0), dimensions={0}, replica_groups={}
  d = bf16[2048,2048] dot(x, w), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ag1 = bf16[16384,2048] all-gather(d), dimensions={0}, replica_groups={}
  ROOT attn = bf16[2048,2048] custom-call(ag0, ag1), custom_call_target="mosaic_gpu_v2"
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  EXPECT_THAT(RunCombiner(module.get(), kDefaultAllGatherCombineThreshold),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(GpuAllGatherCombinerTest,
       DoesNotCombineLargeCoConsumedAllGathersWhenThresholdOverridden) {
  constexpr absl::string_view kHloString = R"(
HloModule module

ENTRY entry {
  x = bf16[2048,1024] parameter(0)
  w = bf16[1024,4096] parameter(1)
  qkv = bf16[2048,4096] dot(x, w), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  k_slice = bf16[2048,2048] slice(qkv), slice={[0:2048], [0:2048]}
  v_slice = bf16[2048,2048] slice(qkv), slice={[0:2048], [2048:4096]}
  ag_k = bf16[16384,2048] all-gather(k_slice), dimensions={0}, replica_groups={}
  ag_v = bf16[16384,2048] all-gather(v_slice), dimensions={0}, replica_groups={}
  ROOT attn = bf16[2048,2048] custom-call(ag_k, ag_v), custom_call_target="mosaic_gpu_v2"
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  EXPECT_THAT(RunCombiner(module.get(), /*combine_threshold_bytes=*/1),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(GpuAllGatherCombinerTest, CombinesMultipleLargeCoConsumedPairs) {
  constexpr absl::string_view kHloString = R"(
HloModule module

ENTRY entry {
  x = bf16[2048,1024] parameter(0)
  w0 = bf16[1024,4096] parameter(1)
  w1 = bf16[1024,4096] parameter(2)
  qkv0 = bf16[2048,4096] dot(x, w0), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  k0 = bf16[2048,2048] slice(qkv0), slice={[0:2048], [0:2048]}
  v0 = bf16[2048,2048] slice(qkv0), slice={[0:2048], [2048:4096]}
  ag_k0 = bf16[16384,2048] all-gather(k0), dimensions={0}, replica_groups={}
  ag_v0 = bf16[16384,2048] all-gather(v0), dimensions={0}, replica_groups={}
  attn0 = bf16[2048,2048] custom-call(ag_k0, ag_v0), custom_call_target="mosaic_gpu_v2"

  qkv1 = bf16[2048,4096] dot(x, w1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  k1 = bf16[2048,2048] slice(qkv1), slice={[0:2048], [0:2048]}
  v1 = bf16[2048,2048] slice(qkv1), slice={[0:2048], [2048:4096]}
  ag_k1 = bf16[16384,2048] all-gather(k1), dimensions={0}, replica_groups={}
  ag_v1 = bf16[16384,2048] all-gather(v1), dimensions={0}, replica_groups={}
  attn1 = bf16[2048,2048] custom-call(ag_k1, ag_v1), custom_call_target="mosaic_gpu_v2"

  ROOT res = (bf16[2048,2048], bf16[2048,2048]) tuple(attn0, attn1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  EXPECT_THAT(RunCombiner(module.get(), kDefaultAllGatherCombineThreshold),
              absl_testing::IsOkAndHolds(true));

  const auto instrs = module->entry_computation()->instructions();
  EXPECT_EQ(absl::c_count_if(instrs, HloPredicateIsOp<HloOpcode::kAllGather>),
            2);
  for (const HloInstruction* instr : instrs) {
    if (instr->opcode() == HloOpcode::kAllGather) {
      EXPECT_EQ(instr->operand_count(), 2);
    }
  }
}

TEST_F(GpuAllGatherCombinerTest,
       DoesNotCombineLargeCoConsumedAllGathersWithControlSuccessors) {
  constexpr absl::string_view kHloString = R"(
HloModule module

ENTRY entry {
  x = bf16[2048,1024] parameter(0)
  w = bf16[1024,4096] parameter(1)
  qkv = bf16[2048,4096] dot(x, w), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  k_slice = bf16[2048,2048] slice(qkv), slice={[0:2048], [0:2048]}
  v_slice = bf16[2048,2048] slice(qkv), slice={[0:2048], [2048:4096]}
  ag_k = bf16[16384,2048] all-gather(k_slice), dimensions={0}, replica_groups={}
  side = bf16[2048,2048] exponential(k_slice), control-predecessors={ag_k}
  ag_v = bf16[16384,2048] all-gather(v_slice), dimensions={0}, replica_groups={}
  attn = bf16[2048,2048] custom-call(ag_k, ag_v), custom_call_target="mosaic_gpu_v2"
  ROOT res = (bf16[2048,2048], bf16[2048,2048]) tuple(attn, side)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloString));
  EXPECT_THAT(RunCombiner(module.get(), kDefaultAllGatherCombineThreshold),
              absl_testing::IsOkAndHolds(false));
}

}  // namespace
}  // namespace xla::gpu
