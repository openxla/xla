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
#include "absl/strings/substitute.h"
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
  x = bf16[32,1,5,4096] parameter(0)
  g0 = bf16[32,1,5,2048] parameter(1)
  g1 = bf16[32,1,5,2048] parameter(2)
  d0 = bf16[32,4096,2048] dot(x,g0), lhs_batch_dims={0}, rhs_batch_dims={0}, lhs_contracting_dims={1,2}, rhs_contracting_dims={1,2}
  d1 = bf16[32,4096,2048] dot(x,g1), lhs_batch_dims={0}, rhs_batch_dims={0}, lhs_contracting_dims={1,2}, rhs_contracting_dims={1,2}
  r0 = bf16[32,2048,2048] reduce-scatter(d0), dimensions={1}, replica_groups={{0,1}}, channel_id=1, use_global_device_ids=true, to_apply=sum
  r1 = bf16[32,2048,2048] reduce-scatter(d1), dimensions={1}, replica_groups={{0,1}}, channel_id=2, use_global_device_ids=true, to_apply=sum
  ROOT output = (bf16[32,2048,2048],bf16[32,2048,2048]) tuple(r0,r1)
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
  EXPECT_EQ(root->operand(0)->operand(0)->shape().dimensions(2), 2048);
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
        absl::StrReplaceAll(kGradients, {{"32,1,5,", "32,1,2048,"}})}) {
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(ShardedWeightGradient(), module.get()));
    EXPECT_FALSE(changed);
  }
}
TEST_F(ShardedWeightGradientTest, RequiresBandwidthSizedBatchedGradient) {
  constexpr char kProduct[] = R"(
HloModule product, num_partitions=2

sum {
  a = bf16[] parameter(0)
  b = bf16[] parameter(1)
  ROOT c = bf16[] add(a,b)
}
ENTRY main {
  x = bf16[$0,$1,$2] parameter(0)
  g = bf16[$0,$1,$3] parameter(1)
  d = bf16[$0,$2,$3] dot(x,g), lhs_batch_dims={0}, rhs_batch_dims={0}, lhs_contracting_dims={1}, rhs_contracting_dims={1}
  ROOT r = bf16[$0,$4,$5] reduce-scatter(d), dimensions={$6}, replica_groups={{0,1}}, channel_id=1, use_global_device_ids=true, to_apply=sum
})";
  struct Case {
    int batch;
    int tokens;
    int lhs_features;
    int rhs_features;
    int scatter_axis;
    bool should_rewrite;
  };
  for (const Case test : {
           // A singleton batch is decided by profitability alone.
           Case{1, 4, 32768, 32768, 1, true},
           Case{1, 4, 4096, 4096, 1, false},
           Case{8, 4, 4096, 4096, 1, false},  // Just below 128 MiB saved.
           Case{9, 4, 4096, 4096, 1, true},
           Case{128, 896, 3072, 3072, 1, true},  // Exactly 12.5% less traffic.
           Case{128, 897, 3072, 3072, 1, false},
           // Gathering the wider operand changes the decision.
           Case{512, 416, 4096, 1024, 1, true},
           Case{512, 416, 4096, 1024, 2, false},
       }) {
    const auto hlo = absl::Substitute(
        kProduct, test.batch, test.tokens, test.lhs_features, test.rhs_features,
        test.scatter_axis == 1 ? test.lhs_features / 2 : test.lhs_features,
        test.scatter_axis == 2 ? test.rhs_features / 2 : test.rhs_features,
        test.scatter_axis);
    SCOPED_TRACE(hlo);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(ShardedWeightGradient(), module.get()));
    EXPECT_EQ(changed, test.should_rewrite);
  }
}

// A dense feed-forward weight gradient has no expert batch dimension.
TEST_F(ShardedWeightGradientTest, SkipsDenseWeightGradient) {
  constexpr char kDense[] = R"(
HloModule dense, num_partitions=4

sum {
  a = bf16[] parameter(0)
  b = bf16[] parameter(1)
  ROOT c = bf16[] add(a,b)
}
ENTRY main {
  x = bf16[128,5120] parameter(0)
  g = bf16[128,13824] parameter(1)
  d = bf16[5120,13824] dot(x,g), lhs_contracting_dims={0}, rhs_contracting_dims={0}
  ROOT r = bf16[1280,13824] reduce-scatter(d), dimensions={0}, replica_groups={{0,1,2,3}}, channel_id=1, use_global_device_ids=true, to_apply=sum
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kDense));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(ShardedWeightGradient(), module.get()));
  EXPECT_FALSE(changed);
}

}  // namespace
}  // namespace xla::gpu
