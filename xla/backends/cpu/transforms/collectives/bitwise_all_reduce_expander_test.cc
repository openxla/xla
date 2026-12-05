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

#include "xla/backends/cpu/transforms/collectives/bitwise_all_reduce_expander.h"

#include <gtest/gtest.h>

#include "absl/status/status_matchers.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::cpu {
namespace {

using BitwiseAllReduceExpanderTest = HloHardwareIndependentTestBase;

TEST_F(BitwiseAllReduceExpanderTest, ExpandsIntegerAndWithAllOnesIdentity) {
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m, replica_count=4
and_reducer {
  x = s32[] parameter(0)
  y = s32[] parameter(1)
  ROOT result = s32[] and(x, y)
}
ENTRY main {
  arg = s32[3,5] parameter(0)
  ROOT result = s32[3,5] all-reduce(arg), replica_groups={{0,2},{1,3}}, to_apply=and_reducer
}
)"));
  BitwiseAllReduceExpander pass;
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(true));
  const auto* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kReduce);
  const auto* gather = root->operand(0);
  ASSERT_EQ(gather->opcode(), HloOpcode::kAllGather);
  EXPECT_EQ(gather->shape().dimensions(0), 2);
  EXPECT_EQ(gather->shape().dimensions(1), 3);
  EXPECT_EQ(gather->shape().dimensions(2), 5);
  EXPECT_EQ(gather->replica_groups()[0].replica_ids(1), 2);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kNot);
  EXPECT_THAT(pass.Run(module.get()), absl_testing::IsOkAndHolds(false));
}

TEST_F(BitwiseAllReduceExpanderTest, ExpandsPredicateXorButPreservesNativeOr) {
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m, replica_count=2
xor_reducer {
  x = pred[] parameter(0)
  y = pred[] parameter(1)
  ROOT result = pred[] xor(x, y)
}
or_reducer {
  x = pred[] parameter(0)
  y = pred[] parameter(1)
  ROOT result = pred[] or(x, y)
}
ENTRY main {
  arg = pred[] parameter(0)
  x = pred[] all-reduce(arg), replica_groups={{0,1}}, to_apply=xor_reducer
  y = pred[] all-reduce(arg), replica_groups={{0,1}}, to_apply=or_reducer
  ROOT result = (pred[], pred[]) tuple(x, y)
}
)"));
  EXPECT_THAT(BitwiseAllReduceExpander().Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  const auto* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kReduce);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kAllReduce);
}

}  // namespace
}  // namespace xla::cpu
