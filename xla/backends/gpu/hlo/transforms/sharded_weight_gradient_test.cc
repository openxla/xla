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

#include "xla/backends/gpu/hlo/transforms/sharded_weight_gradient.h"

#include <initializer_list>

#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/strings/str_replace.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla::gpu {
namespace {
using ShardedWeightGradientTest = HloHardwareIndependentTestBase;

// Two different gradients use the same activations. Each rank owns half the
// input-feature rows in both output tensors.
constexpr char kGradients[] = R"(
HloModule gradients, num_partitions=2

sum {
  a = bf16[] parameter(0)
  b = bf16[] parameter(1)
  ROOT c = bf16[] add(a,b)
}
ENTRY main {
  x = bf16[3,1,5,64] parameter(0)
  g0 = bf16[3,1,5,32] parameter(1)
  g1 = bf16[3,1,5,32] parameter(2)
  d0 = bf16[3,64,32] dot(x,g0), lhs_batch_dims={0}, rhs_batch_dims={0}, lhs_contracting_dims={1,2}, rhs_contracting_dims={1,2}
  d1 = bf16[3,64,32] dot(x,g1), lhs_batch_dims={0}, rhs_batch_dims={0}, lhs_contracting_dims={1,2}, rhs_contracting_dims={1,2}
  r0 = bf16[3,32,32] reduce-scatter(d0), dimensions={1}, replica_groups={{0,1}}, channel_id=1, use_global_device_ids=true, to_apply=sum
  r1 = bf16[3,32,32] reduce-scatter(d1), dimensions={1}, replica_groups={{0,1}}, channel_id=2, use_global_device_ids=true, to_apply=sum
  ROOT output = (bf16[3,32,32],bf16[3,32,32]) tuple(r0,r1)
})";

TEST_F(ShardedWeightGradientTest, SharesActivationExchangeAcrossGradients) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kGradients));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(ShardedWeightGradient(), module.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->operand(0)->opcode(), HloOpcode::kDot);
  ASSERT_EQ(root->operand(1)->opcode(), HloOpcode::kDot);
  EXPECT_EQ(root->operand(0)->operand(0), root->operand(1)->operand(0));
  EXPECT_EQ(root->operand(0)->operand(0)->shape().dimensions(1), 10);
  EXPECT_EQ(root->operand(0)->operand(0)->shape().dimensions(2), 32);
  EXPECT_EQ(root->operand(0)->operand(1)->opcode(), HloOpcode::kAllGather);
  int exchanges = 0;
  for (const HloInstruction* op : module->entry_computation()->instructions()) {
    exchanges += op->opcode() == HloOpcode::kAllToAll;
    EXPECT_NE(op->opcode(), HloOpcode::kReduceScatter);
  }
  EXPECT_EQ(exchanges, 1);
}

TEST_F(ShardedWeightGradientTest,
       SkipsUnsupportedCollectivesAndCostlyExchanges) {
  for (const auto& hlo :
       {absl::StrReplaceAll(kGradients, {{"add(a,b)", "maximum(a,b)"}}),
        absl::StrReplaceAll(kGradients, {{"{{0,1}}", "{{1,0}}"}}),
        absl::StrReplaceAll(kGradients, {{"3,1,5,", "3,1,512,"}})}) {
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(ShardedWeightGradient(), module.get()));
    EXPECT_FALSE(changed);
  }
}
}  // namespace
}  // namespace xla::gpu
