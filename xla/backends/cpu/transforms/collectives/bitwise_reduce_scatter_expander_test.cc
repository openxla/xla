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

#include "xla/backends/cpu/transforms/collectives/bitwise_reduce_scatter_expander.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/status/status_matchers.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla::cpu {
namespace {

using BitwiseReduceScatterExpanderTest = HloHardwareIndependentTestBase;

TEST_F(BitwiseReduceScatterExpanderTest, PreservesGroupsAndScatterAxis) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
HloModule m, replica_count=4

and_reducer {
  x = s32[] parameter(0)
  y = s32[] parameter(1)
  ROOT result = s32[] and(x, y)
}

ENTRY main {
  arg = s32[3,8] parameter(0)
  ROOT result = s32[3,4] reduce-scatter(arg), replica_groups={{2,0},{1,3}},
      dimensions={1}, to_apply=and_reducer
}
)hlo"));
  BitwiseReduceScatterExpander pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(true));
  const auto* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kReduce);
  EXPECT_EQ(root->dimensions()[0], 1);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kNot);
  const auto* senders = root->operand(0);
  ASSERT_EQ(senders->opcode(), HloOpcode::kReshape);
  EXPECT_EQ(senders->shape().dimensions(0), 3);
  EXPECT_EQ(senders->shape().dimensions(1), 2);
  EXPECT_EQ(senders->shape().dimensions(2), 4);
  const auto* exchange = senders->operand(0);
  ASSERT_EQ(exchange->opcode(), HloOpcode::kAllToAll);
  EXPECT_EQ(exchange->replica_groups()[0].replica_ids(0), 2);
  EXPECT_EQ(exchange->replica_groups()[0].replica_ids(1), 0);
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(false));
}

TEST_F(BitwiseReduceScatterExpanderTest, MapsFlattenedIdsForOneReplica) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
HloModule m, replica_count=1, num_partitions=4

xor_reducer {
  x = u32[] parameter(0)
  y = u32[] parameter(1)
  ROOT result = u32[] xor(x, y)
}

ENTRY main {
  arg = u32[8] parameter(0)
  ROOT result = u32[4] reduce-scatter(arg), replica_groups={{2,0},{1,3}},
      channel_id=7, use_global_device_ids=true, dimensions={0},
      to_apply=xor_reducer
}
)hlo"));
  EXPECT_THAT(BitwiseReduceScatterExpander().Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  const auto* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kReduce);
  const auto* exchange = root->operand(0)->operand(0);
  ASSERT_EQ(exchange->opcode(), HloOpcode::kAllToAll);
  EXPECT_EQ(exchange->channel_id(), 7);
  EXPECT_EQ(exchange->replica_groups()[0].replica_ids(0), 2);
}

TEST_F(BitwiseReduceScatterExpanderTest, LeavesNativeSumAlone) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
HloModule m, replica_count=2

sum {
  x = s32[] parameter(0)
  y = s32[] parameter(1)
  ROOT result = s32[] add(x, y)
}

ENTRY main {
  arg = s32[4] parameter(0)
  ROOT result = s32[2] reduce-scatter(arg), replica_groups={{0,1}},
      dimensions={0}, to_apply=sum
}
)hlo"));
  EXPECT_THAT(BitwiseReduceScatterExpander().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

}  // namespace
}  // namespace xla::cpu
