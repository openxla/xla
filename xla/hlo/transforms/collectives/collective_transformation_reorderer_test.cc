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

#include "xla/hlo/transforms/collectives/collective_transformation_reorderer.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "tsl/platform/statusor.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/service/hlo_verifier.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
namespace op = xla::testing::opcode_matchers;

class CollectiveTransformationReordererTest
    : public HloHardwareIndependentTestBase {
 public:
  absl::StatusOr<bool> RunCollectiveTransformationReorderer(HloModule* module) {
    CollectiveTransformationReorder reorderer;
    return reorderer.Run(module, {});
  }
};

TEST_F(CollectiveTransformationReordererTest,
       ReshapeWithinShardAfterAllGatherDim) {
  absl::string_view hlo_string = R"(
  HloModule module
  ENTRY entry {
    param = bf16[8,4,1024] parameter(0)
    all-gather = bf16[8,32,1024] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    ROOT reshape = bf16[8,32,8,128] reshape(all-gather)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllGather(op::Reshape(op::Parameter())));
  HloInstruction* all_gather = module->entry_computation()->root_instruction();
  EXPECT_THAT(all_gather->dimensions(), ElementsAre(1));
}

TEST_F(CollectiveTransformationReordererTest,
       ReshapeWithinShardBeforeAllGatherDim) {
  absl::string_view hlo_string = R"(
  HloModule module
  ENTRY entry {
    param = bf16[8,32,8,4,1024] parameter(0)
    all-gather = bf16[8,32,8,32,1024] all-gather(param), dimensions={3}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    ROOT reshape = bf16[2048,32,1024] reshape(all-gather)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllGather(op::Reshape(op::Parameter())));
  HloInstruction* all_gather = module->entry_computation()->root_instruction();
  EXPECT_THAT(all_gather->dimensions(), ElementsAre(1));
}

TEST_F(CollectiveTransformationReordererTest,
       ReshapeWithinShardBeforeAndAfterAllGatherDim) {
  absl::string_view hlo_string = R"(
  HloModule module
  ENTRY entry {
    param = bf16[8,32,8,4,1024] parameter(0)
    all-gather = bf16[8,32,8,32,1024] all-gather(param), dimensions={3}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    ROOT reshape = bf16[2048,32,8,128] reshape(all-gather)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllGather(op::Reshape(op::Parameter())));
  HloInstruction* all_gather = module->entry_computation()->root_instruction();
  EXPECT_THAT(all_gather->dimensions(), ElementsAre(1));
}

TEST_F(CollectiveTransformationReordererTest, ReshapeAcrossShards) {
  absl::string_view hlo_string = R"(
  HloModule module
  ENTRY entry {
    param = bf16[8,1,8,128] parameter(0)
    all-gather = bf16[8,8,8,128] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    ROOT reshape = bf16[64,8,128] reshape(all-gather)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveTransformationReordererTest,
       SizeOneAllGatherDimensionReshapeConsumesFullRank) {
  // Regression test: when the all-gather dimension has size 1, the loop that
  // maps strides onto the reshaped operand can consume the entire reshaped
  // rank to reach the stride count, leaving the candidate reshaped all-gather
  // dimension equal to the rank. The transformation must be rejected rather
  // than performing an out-of-bounds dimensions() access on the reshape.
  absl::string_view hlo_string = R"(
  HloModule module
  ENTRY entry {
    param = bf16[4,2,1] parameter(0)
    all-gather = bf16[4,2,1] all-gather(param), dimensions={2}, replica_groups={{0}}, channel_id=1
    ROOT reshape = bf16[8] reshape(all-gather)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveTransformationReordererTest, MergeAllGatherDimensionWithNext) {
  absl::string_view hlo_string = R"(
  HloModule module
  ENTRY entry {
    param = bf16[8,8,16,16] parameter(0)
    all-gather = bf16[64,8,16,16] all-gather(param), dimensions={0}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    ROOT reshape = bf16[512,16,16] reshape(all-gather)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveTransformationReordererTest,
       MergeAllGatherDimensionWithPrevious) {
  absl::string_view hlo_string = R"(
  HloModule module
  ENTRY entry {
    param = bf16[8,8,16,16] parameter(0)
    all-gather = bf16[8,64,16,16] all-gather(param), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    ROOT reshape = bf16[512,16,16] reshape(all-gather)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveTransformationReordererTest, AllReduceSingleReshape) {
  absl::string_view hlo_string = R"(
  HloModule module

  add {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT s = bf16[] add(a, b)
  }

  ENTRY entry {
    param = bf16[16384,6144] parameter(0)
    reshape = bf16[1,16384,6144] reshape(param)
    all-reduce = bf16[1,16384,6144] all-reduce(reshape), channel_id=1, replica_groups={{0,1,2,3,4,5,6,7}}, to_apply=add
    constant = s32[] constant(0)
    ROOT dynamic-slice = bf16[1,16384,384] dynamic-slice(all-reduce, constant, constant, constant), dynamic_slice_sizes={1,16384,384}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_TRUE(changed);
  TF_ASSERT_OK(HloVerifier(/*layout_sensitive=*/false,
                           /*allow_mixed_precision=*/true)
                   .Run(module.get())
                   .status());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::DynamicSlice(op::Reshape(op::AllReduce(op::Parameter())),
                               op::Constant(), op::Constant(), op::Constant()));
}

TEST_F(CollectiveTransformationReordererTest, AllReduceTwoReshapes) {
  absl::string_view hlo_string = R"(
  HloModule module

  add {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT s = bf16[] add(a, b)
  }

  ENTRY entry {
    param = bf16[16384,3072,2] parameter(0)
    reshape.1 = bf16[16384,6144] reshape(param)
    reshape.2 = bf16[1,16384,6144] reshape(reshape.1)
    all-reduce = bf16[1,16384,6144] all-reduce(reshape.2), channel_id=1, replica_groups={{0,1,2,3,4,5,6,7}}, to_apply=add
    constant = s32[] constant(0)
    ROOT dynamic-slice = bf16[1,16384,384] dynamic-slice(all-reduce, constant, constant, constant), dynamic_slice_sizes={1,16384,384}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_TRUE(changed);
  TF_ASSERT_OK(HloVerifier(/*layout_sensitive=*/false,
                           /*allow_mixed_precision=*/true)
                   .Run(module.get())
                   .status());
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::DynamicSlice(op::Reshape(op::Reshape(op::AllReduce(op::Parameter()))),
                       op::Constant(), op::Constant(), op::Constant()));
}

TEST_F(CollectiveTransformationReordererTest, AllReduceReshapeWithTwoUsers) {
  absl::string_view hlo_string = R"(
  HloModule module

  add {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT s = bf16[] add(a, b)
  }

  ENTRY entry {
    param = bf16[16384,6144] parameter(0)
    reshape = bf16[1,16384,6144] reshape(param)
    all-reduce = bf16[1,16384,6144] all-reduce(reshape), channel_id=1, replica_groups={{0,1,2,3,4,5,6,7}}, to_apply=add
    constant = s32[] constant(0)
    dynamic-slice = bf16[1,16384,384] dynamic-slice(all-reduce, constant, constant, constant), dynamic_slice_sizes={1,16384,384}
    copy = bf16[1,16384,6144] copy(reshape)
    ROOT tuple = (bf16[1,16384,6144], bf16[1,16384,384]) tuple(copy, dynamic-slice)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveTransformationReordererTest, AllReduceWithTwoUsersReshape) {
  absl::string_view hlo_string = R"(
  HloModule module

  add {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT s = bf16[] add(a, b)
  }

  ENTRY entry {
    param = bf16[16384,6144] parameter(0)
    reshape = bf16[1,16384,6144] reshape(param)
    all-reduce = bf16[1,16384,6144] all-reduce(reshape), channel_id=1, replica_groups={{0,1,2,3,4,5,6,7}}, to_apply=add
    constant = s32[] constant(0)
    dynamic-slice = bf16[1,16384,384] dynamic-slice(all-reduce, constant, constant, constant), dynamic_slice_sizes={1,16384,384}
    copy = bf16[1,16384,6144] copy(all-reduce)
    ROOT tuple = (bf16[1,16384,6144], bf16[1,16384,384]) tuple(copy, dynamic-slice)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveTransformationReordererTest, AllReduceConstrainLayout) {
  absl::string_view hlo_string = R"(
  HloModule module

  add {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT s = bf16[] add(a, b)
  }

  ENTRY entry {
    param = bf16[16384,6144] parameter(0)
    reshape = bf16[1,16384,6144] reshape(param)
    all-reduce = bf16[1,16384,6144] all-reduce(reshape), channel_id=1, replica_groups={{0,1,2,3,4,5,6,7}}, constrain_layout=true, to_apply=add
    constant = s32[] constant(0)
    ROOT dynamic-slice = bf16[1,16384,384] dynamic-slice(all-reduce, constant, constant, constant), dynamic_slice_sizes={1,16384,384}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(CollectiveTransformationReordererTest,
       AllReduceWithFrontendAttributesSingleReshape) {
  static constexpr absl::string_view kHloString = R"(
  HloModule module

  add {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT s = bf16[] add(a, b)
  }

  ENTRY entry {
    param = bf16[16384,6144] parameter(0)
    reshape = bf16[1,16384,6144] reshape(param)
    all-reduce = bf16[1,16384,6144] all-reduce(reshape), channel_id=1, replica_groups={{0,1,2,3,4,5,6,7}}, to_apply=add
    constant = s32[] constant(0)
    ROOT dynamic-slice = bf16[1,16384,384] dynamic-slice(all-reduce, constant, constant, constant), dynamic_slice_sizes={1,16384,384}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(kHloString));

  // Set a front-end attribute on the all-reduce.
  FrontendAttributes frontend_attributes;
  (*frontend_attributes.mutable_map())["_xla_tpu_quantize_allreduce"] = "true";
  HloInstruction* all_reduce =
      FindInstruction(module.get(), HloOpcode::kAllReduce);
  all_reduce->set_frontend_attributes(frontend_attributes);

  // Run the transformation.
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));

  // Check the results.
  EXPECT_TRUE(changed);
  TF_ASSERT_OK(HloVerifier(/*layout_sensitive=*/false,
                           /*allow_mixed_precision=*/true)
                   .Run(module.get())
                   .status());
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::DynamicSlice(op::Reshape(op::AllReduce(op::Parameter())),
                               op::Constant(), op::Constant(), op::Constant()));

  // Check that the front-end attribute is still on the all-reduce.
  const HloInstruction* all_reduce_after_transformation =
      FindInstruction(module.get(), HloOpcode::kAllReduce);
  const FrontendAttributes& front_end_attributes_after_transformation =
      all_reduce_after_transformation->frontend_attributes();
  EXPECT_EQ(front_end_attributes_after_transformation.SerializeAsString(),
            frontend_attributes.SerializeAsString());
}

TEST_F(CollectiveTransformationReordererTest,
       AllGatherWithFrontEndAttributesWithReshape) {
  absl::string_view hlo_string = R"(
  HloModule module
  ENTRY entry {
    param = bf16[8,32,8,4,1024] parameter(0)
    all-gather = bf16[8,32,8,32,1024] all-gather(param), dimensions={3}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    ROOT reshape = bf16[2048,32,1024] reshape(all-gather)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));

  // Set a front-end attribute on the all-gather.
  FrontendAttributes frontend_attributes;
  (*frontend_attributes.mutable_map())["_xla_collective_matmul"] = "lhs_ag";
  HloInstruction* all_gather =
      FindInstruction(module.get(), HloOpcode::kAllGather);
  all_gather->set_frontend_attributes(frontend_attributes);

  // Run the transformation.
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunCollectiveTransformationReorderer(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::AllGather(op::Reshape(op::Parameter())));

  const HloInstruction* all_gather_after_transformation =
      module->entry_computation()->root_instruction();
  EXPECT_EQ(all_gather_after_transformation->opcode(), HloOpcode::kAllGather);
  EXPECT_THAT(all_gather_after_transformation->dimensions(), ElementsAre(1));

  // Check that the front-end attribute is still on the all-gather.
  const FrontendAttributes& front_end_attributes_after_transformation =
      all_gather_after_transformation->frontend_attributes();
  EXPECT_EQ(front_end_attributes_after_transformation.SerializeAsString(),
            frontend_attributes.SerializeAsString());
}

TEST_F(CollectiveTransformationReordererTest,
       InspectionDoesNotCrossCallBoundaries) {
  absl::string_view hlo_string = R"(
  HloModule module

  foo {
    p = bf16[8,4,1024] parameter(0)
    ROOT all-gather = bf16[8,32,1024] all-gather(p), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
  }

  ENTRY entry {
    param = bf16[8,4,1024] parameter(0)
    call = bf16[8,32,1024] call(param), to_apply=foo
    ROOT reshape = bf16[8,32,8,128] reshape(call)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(RunCollectiveTransformationReorderer(module.get()),
              IsOkAndHolds(false));
}

TEST_F(CollectiveTransformationReordererTest,
       EntryCallsFooTransformationInsideFoo) {
  absl::string_view hlo_string = R"(
  HloModule module

  // CHECK-LABEL: %foo (
  // CHECK: %[[PARAM:.*]] = bf16[8,4,1024]{{.*}} parameter(0)
  // CHECK: %[[RESHAPE:.*]] = bf16[8,4,8,128]{{.*}} reshape(%[[PARAM]])
  // CHECK: ROOT %[[ALL_GATHER:.*]] = bf16[8,32,8,128]{{.*}} all-gather(%[[RESHAPE]]){{.*}}dimensions={1}
  foo {
    p = bf16[8,4,1024] parameter(0)
    all-gather = bf16[8,32,1024] all-gather(p), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    ROOT reshape = bf16[8,32,8,128] reshape(all-gather)
  }

  // CHECK-LABEL: ENTRY %entry (
  // CHECK: %[[PARAM:.*]] = bf16[8,4,1024]{{.*}} parameter(0)
  // CHECK: ROOT %[[CALL:.*]] = bf16[8,32,8,128]{{.*}} call(%[[PARAM]]), to_apply=%foo
  ENTRY entry {
    param = bf16[8,4,1024] parameter(0)
    ROOT call = bf16[8,32,8,128] call(param), to_apply=foo
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(RunCollectiveTransformationReorderer(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(CollectiveTransformationReordererTest,
       EntryCallsFooAndBarFooCallsBarTransformationInsideBar) {
  absl::string_view hlo_string = R"(
  HloModule module

  // CHECK-LABEL: %bar (
  // CHECK: %[[PARAM:.*]] = bf16[8,4,1024]{{.*}} parameter(0)
  // CHECK: %[[RESHAPE:.*]] = bf16[8,4,8,128]{{.*}} reshape(%[[PARAM]])
  // CHECK: ROOT %[[ALL_GATHER:.*]] = bf16[8,32,8,128]{{.*}} all-gather(%[[RESHAPE]]){{.*}}dimensions={1}
  bar {
    p = bf16[8,4,1024] parameter(0)
    all-gather = bf16[8,32,1024] all-gather(p), dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    ROOT reshape = bf16[8,32,8,128] reshape(all-gather)
  }

  // CHECK-LABEL: %foo (
  // CHECK: %[[PARAM:.*]] = bf16[8,4,1024]{{.*}} parameter(0)
  // CHECK: ROOT %[[CALL:.*]] = bf16[8,32,8,128]{{.*}} call(%[[PARAM]]), to_apply=%bar
  foo {
    p = bf16[8,4,1024] parameter(0)
    ROOT call_bar = bf16[8,32,8,128] call(p), to_apply=bar
  }

  // CHECK-LABEL: ENTRY %entry (
  // CHECK: %[[PARAM:.*]] = bf16[8,4,1024]{{.*}} parameter(0)
  // CHECK-DAG: %[[CALL_FOO:.*]] = bf16[8,32,8,128]{{.*}} call(%[[PARAM]]), to_apply=%foo
  // CHECK-DAG: %[[CALL_BAR:.*]] = bf16[8,32,8,128]{{.*}} call(%[[PARAM]]), to_apply=%bar
  // CHECK: ROOT %[[ADD:.*]] = bf16[8,32,8,128]{{.*}} add(%[[CALL_FOO]], %[[CALL_BAR]])
  ENTRY entry {
    param = bf16[8,4,1024] parameter(0)
    call_foo = bf16[8,32,8,128] call(param), to_apply=foo
    call_bar = bf16[8,32,8,128] call(param), to_apply=bar
    ROOT add = bf16[8,32,8,128] add(call_foo, call_bar)
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(RunCollectiveTransformationReorderer(module.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(CollectiveTransformationReordererTest,
       ReshapeAcrossShardsLargePrefixStrideOverflow) {
  // 4 * 1073741825 == 2^32 + 4, which wraps to 4 if accumulated in 32-bit int
  // and falsely matches the incompatible [4, 8, 1073741825] reshape.
  absl::string_view hlo_string = R"hlo(
  HloModule module
  ENTRY entry {
    param = bf16[4,1073741825,2] parameter(0)
    all-gather = bf16[4,1073741825,8] all-gather(param), dimensions={2},
      replica_groups={{0,1,2,3}}, channel_id=1
    ROOT reshape = bf16[4,8,1073741825] reshape(all-gather)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(RunCollectiveTransformationReorderer(module.get()),
              IsOkAndHolds(false));
}

TEST_F(CollectiveTransformationReordererTest,
       ReshapeWithinShardBeforeAllGatherDimLargePrefixStride) {
  absl::string_view hlo_string = R"hlo(
  HloModule module
  ENTRY entry {
    param = bf16[2,1073741825,4] parameter(0)
    all-gather = bf16[2,1073741825,32] all-gather(param), dimensions={2},
      replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    ROOT reshape = bf16[2147483650,32] reshape(all-gather)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(RunCollectiveTransformationReorderer(module.get()),
              IsOkAndHolds(true));
  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_THAT(root, op::AllGather(op::Reshape(op::Parameter())));
  EXPECT_THAT(root->dimensions(), ElementsAre(1));
  EXPECT_THAT(root->shape().dimensions(), ElementsAre(2147483650, 32));
  EXPECT_THAT(root->operand(0)->shape().dimensions(),
              ElementsAre(2147483650, 4));
}

TEST_F(CollectiveTransformationReordererTest,
       PreservesAttributesMetadataOriginalValueAndStripsWindowBounds) {
  constexpr absl::string_view kHloString = R"hlo(
  HloModule module
  add {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT s = bf16[] add(a, b)
  }
  // CHECK-LABEL: ENTRY %entry
  // CHECK-DAG: %[[TOK:.*]] = token[] after-all()
  // CHECK-DAG: %[[AG_R0:.*]] = bf16[2048,4,1024]{{.*}} reshape(%ag_in), frontend_attributes={allow_excess_precision="false",r0_attr="1"}, metadata={op_name="ag_r0"}
  // CHECK-DAG: %[[AG_R1:.*]] = bf16[2048,4,8,128]{{.*}} reshape(%[[AG_R0]]), frontend_attributes={allow_excess_precision="false",r1_attr="2"}, metadata={op_name="ag_r1"}
  // CHECK-DAG: %[[NEW_AG:.*]] = bf16[2048,32,8,128]{{.*}} all-gather(%[[AG_R1]]), channel_id=1, replica_groups={{[{][{]}}0,1,2,3,4,5,6,7{{[}][}]}}, dimensions={1}, frontend_attributes={_xla_spmd_generated="true",allow_excess_precision="false",r1_attr="2"}, control-predecessors={%[[TOK]]}, origin={{[{][{]}}"orig_ag_out"{{[}][}]}}, metadata={op_name="spmd_ag"}
  // CHECK-DAG: %[[NEW_AR:.*]] = bf16[16384,3072,2]{{.*}} all-reduce(%ar_in), channel_id=2, replica_groups={{[{][{]}}0,1,2,3,4,5,6,7{{[}][}]}}, to_apply=%add, frontend_attributes={_xla_spmd_generated="true"}, control-predecessors={%[[TOK]]}, metadata={op_name="spmd_ar"}
  // CHECK-DAG: %[[AR_R0:.*]] = bf16[16384,6144]{{.*}} reshape(%[[NEW_AR]]), frontend_attributes={allow_excess_precision="false",ar0_attr="1"}, metadata={op_name="ar_r0"}
  // CHECK-DAG: %[[AR_R1:.*]] = bf16[1,16384,6144]{{.*}} reshape(%[[AR_R0]]), frontend_attributes={allow_excess_precision="false",ar1_attr="2"}, origin={{[{][{]}}"orig_ar_out"{{[}][}]}}, metadata={op_name="ar_r1"}
  // CHECK-DAG: %[[SINK:.*]] = token[] after-all(), control-predecessors={%[[NEW_AG]], %[[AR_R1]]}
  ENTRY entry {
    tok = token[] after-all()
    ag_in = bf16[8,32,8,4,1024] parameter(0)
    ag = bf16[8,32,8,32,1024] all-gather(ag_in), dimensions={3}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, frontend_attributes={_xla_spmd_generated="true", input_window_bounds="8,32,8,4,1024", iteration_bounds="1", kernel_window_bounds="1", output_reverse_dimensions="0", output_window_bounds="8,32,8,32,1024"}, metadata={op_name="spmd_ag"}
    ag_r0 = bf16[2048,32,1024] reshape(ag), frontend_attributes={allow_excess_precision="false", output_window_bounds="2048,32,1024", r0_attr="1"}, metadata={op_name="ag_r0"}
    ag_r1 = bf16[2048,32,8,128] reshape(ag_r0), control-predecessors={tok}, frontend_attributes={allow_excess_precision="false", kernel_window_bounds="1", output_window_bounds="2048,32,8,128", r1_attr="2"}, metadata={op_name="ag_r1"}, origin={{"orig_ag_out"}}
    ar_in = bf16[16384,3072,2] parameter(1)
    ar_r0 = bf16[16384,6144] reshape(ar_in), frontend_attributes={allow_excess_precision="false", ar0_attr="1", input_window_bounds="16384,3072,2"}, metadata={op_name="ar_r0"}
    ar_r1 = bf16[1,16384,6144] reshape(ar_r0), frontend_attributes={allow_excess_precision="false", ar1_attr="2", output_window_bounds="1,16384,6144"}, metadata={op_name="ar_r1"}
    ar = bf16[1,16384,6144] all-reduce(ar_r1), channel_id=2, replica_groups={{0,1,2,3,4,5,6,7}}, to_apply=add, control-predecessors={tok}, frontend_attributes={_xla_spmd_generated="true", iteration_bounds="1", kernel_window_bounds="1", output_reverse_dimensions="0", output_window_bounds="1,16384,6144"}, metadata={op_name="spmd_ar"}, origin={{"orig_ar_out"}}
    c0 = s32[] constant(0)
    ds = bf16[1,16384,384] dynamic-slice(ar, c0, c0, c0), dynamic_slice_sizes={1,16384,384}
    sink = token[] after-all(), control-predecessors={ag_r1, ar}
    ROOT out = (bf16[2048,32,8,128], bf16[1,16384,384], token[]) tuple(ag_r1, ds, sink)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunCollectiveTransformationReorderer(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(HloVerifier(false, true).Run(module.get()).status());
  EXPECT_THAT(RunFileCheck(module->ToString(), kHloString), IsOkAndHolds(true));
}

TEST_F(CollectiveTransformationReordererTest,
       RespectsControlDependenciesOnCollectivesAndIntermediateReshapes) {
  constexpr absl::string_view kHloString = R"hlo(
  HloModule module
  add {
    a = bf16[] parameter(0)
    b = bf16[] parameter(1)
    ROOT s = bf16[] add(a, b)
  }
  ENTRY entry {
    tok = token[] after-all()
    ag0_in = bf16[8,32,8,4,1024] parameter(0)
    ag0 = bf16[8,32,8,32,1024] all-gather(ag0_in), dimensions={3}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1, control-predecessors={tok}
    ag0_r0 = bf16[2048,32,1024] reshape(ag0)

    ag1_in = bf16[8,32,8,4,1024] parameter(1)
    ag1 = bf16[8,32,8,32,1024] all-gather(ag1_in), dimensions={3}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=2
    ag1_r0 = bf16[2048,32,1024] reshape(ag1), control-predecessors={tok}
    ag1_r1 = bf16[2048,32,8,128] reshape(ag1_r0)

    ar_in = bf16[16384,3072,2] parameter(2)
    ar_r0 = bf16[16384,6144] reshape(ar_in), control-predecessors={tok}
    ar_r1 = bf16[1,16384,6144] reshape(ar_r0)
    ar = bf16[1,16384,6144] all-reduce(ar_r1), channel_id=3, replica_groups={{0,1,2,3,4,5,6,7}}, to_apply=add
    c0 = s32[] constant(0)
    ds = bf16[1,16384,384] dynamic-slice(ar, c0, c0, c0), dynamic_slice_sizes={1,16384,384}
    ROOT out = (bf16[2048,32,1024], bf16[2048,32,8,128], bf16[1,16384,384]) tuple(ag0_r0, ag1_r1, ds)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunCollectiveTransformationReorderer(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(HloVerifier(false, true).Run(module.get()).status());

  HloComputation* entry = module->entry_computation();
  int all_gather_count = 0;
  int all_reduce_count = 0;
  for (const HloInstruction* inst : entry->instructions()) {
    if (inst->opcode() == HloOpcode::kAllGather) {
      ++all_gather_count;
    } else if (inst->opcode() == HloOpcode::kAllReduce) {
      ++all_reduce_count;
    }
  }
  EXPECT_EQ(all_gather_count, 2);
  EXPECT_EQ(all_reduce_count, 1);

  const HloInstruction* root = entry->root_instruction();
  // ag0 had a control dependency, so ag0 -> ag0_r0 is not reordered.
  EXPECT_THAT(root->operand(0), op::Reshape(op::AllGather(op::Parameter(0))));
  // ag1_r0 had a control dependency, so only ag1_r0 moves before ag1 and ag1_r1
  // stays after the replacement all-gather.
  EXPECT_THAT(root->operand(1),
              op::Reshape(op::AllGather(op::Reshape(op::Parameter(1)))));
  EXPECT_EQ(root->operand(1)->operand(0)->control_predecessors().size(), 1);
  // ar_r0 had a control dependency, so only ar_r1 moves after ar and ar_r0
  // stays before the replacement all-reduce.
  EXPECT_THAT(root->operand(2)->operand(0),
              op::Reshape(op::AllReduce(op::Reshape(op::Parameter(2)))));
  EXPECT_EQ(root->operand(2)
                ->operand(0)
                ->operand(0)
                ->operand(0)
                ->control_predecessors()
                .size(),
            1);

  // A ROOT all-gather with a dead reshape user must not be reordered or
  // removed.
  constexpr absl::string_view kRootAgWithDeadReshape = R"hlo(
  HloModule root_ag_module
  ENTRY entry {
    ag_in = bf16[8,32,8,4,1024] parameter(0)
    ROOT ag = bf16[8,32,8,32,1024] all-gather(ag_in), dimensions={3}, replica_groups={{0,1,2,3,4,5,6,7}}, channel_id=1
    dead_r0 = bf16[2048,32,1024] reshape(ag)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> root_ag_module,
                       ParseAndReturnVerifiedModule(kRootAgWithDeadReshape));
  EXPECT_THAT(RunCollectiveTransformationReorderer(root_ag_module.get()),
              IsOkAndHolds(false));
}

}  // namespace

TEST_F(CollectiveTransformationReordererTest,
       AllGatherReshapeClearsStaleRankShardingAndOverridesFrontendAttrs) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule ag_sharding_attr_override
ENTRY main {
  p = f32[2,4] parameter(0)
  ag = f32[4,4] all-gather(p), dimensions={0}, replica_groups={{0,1}},
      sharding={devices=[2,1]<=[2]},
      frontend_attributes={allow_excess_precision="true"}
  ROOT r = f32[4,2,2] reshape(ag),
      sharding={devices=[2,1,1]<=[2]},
      frontend_attributes={allow_excess_precision="false"}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunCollectiveTransformationReorderer(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(HloVerifier(false, true).Run(module.get()).status());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAllGather);
  EXPECT_EQ(root->get_frontend_attribute("allow_excess_precision"), "false");
  ASSERT_TRUE(root->has_sharding());
  EXPECT_EQ(root->sharding().ToString(), "{devices=[2,1,1]<=[2]}");
}

TEST_F(CollectiveTransformationReordererTest,
       ReshapeAllReduceClearsStaleRankSharding) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule ar_sharding_rank_change
add {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT s = f32[] add(x, y)
}
ENTRY main {
  p = f32[4,4,2] parameter(0), sharding={devices=[2,1,1]<=[2]}
  r = f32[4,8] reshape(p), sharding={devices=[2,1]<=[2]}
  ar = f32[4,8] all-reduce(r), to_apply=add, replica_groups={{0,1}},
      sharding={devices=[2,1]<=[2]}
  c0 = s32[] constant(0)
  ROOT ds = f32[4,4] dynamic-slice(ar, c0, c0), dynamic_slice_sizes={4,4}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunCollectiveTransformationReorderer(module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(HloVerifier(false, true).Run(module.get()).status());
  const HloInstruction* ds = module->entry_computation()->root_instruction();
  const HloInstruction* new_r = ds->operand(0);
  EXPECT_EQ(new_r->opcode(), HloOpcode::kReshape);
  const HloInstruction* new_ar = new_r->operand(0);
  EXPECT_EQ(new_ar->opcode(), HloOpcode::kAllReduce);
  ASSERT_TRUE(new_ar->has_sharding());
  EXPECT_EQ(new_ar->sharding().ToString(), "{devices=[2,1,1]<=[2]}");
}

}  // namespace xla
