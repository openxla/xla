/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/hlo/transforms/expanders/ragged_dot_rewriter.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/utils/ragged_dot_utils.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;

constexpr absl::string_view kRaggedNonContractingModule = R"(
  HloModule module

  ENTRY main {
    p0 = bf16[64,9]{1,0} parameter(0)
    p1 = bf16[2,9,8]{2,1,0} parameter(1)
    p2 = s64[2]{0} parameter(2)
    ROOT ragged-dot = bf16[64,8]{1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={1}, rhs_contracting_dims={1},
                      lhs_ragged_dims={0}, rhs_group_dims={0}
  })";

class RaggedDotRewriterTest : public HloHardwareIndependentTestBase {
 protected:
  // Runs the rewriter; if `expected` is present, checks it with FileCheck on
  // the output, otherwise checks that the module has not changed.
  void CheckRaggedDotRewrite(absl::string_view hlo,
                             std::optional<absl::string_view> expected) {
    RunAndFilecheckHloRewrite(hlo, RaggedDotRewriter(), expected);
  }

  // Records `backend` on every ragged-dot, as RaggedDotBackendSelector does.
  absl::Status Annotate(HloModule& module, gpu::RaggedDotBackend backend) {
    for (HloInstruction* instr :
         module.entry_computation()->MakeInstructionPostOrder()) {
      if (instr->opcode() == HloOpcode::kRaggedDot) {
        ABSL_RETURN_IF_ERROR(gpu::SetRaggedDotBackend(instr, backend));
      }
    }
    return absl::OkStatus();
  }

  // Runs the rewriter on `kRaggedNonContractingModule` annotated with
  // `backend`, and returns whether it expanded the ragged-dot.
  absl::StatusOr<bool> RunWithBackend(gpu::RaggedDotBackend backend) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(kRaggedNonContractingModule));
    ABSL_RETURN_IF_ERROR(Annotate(*module, backend));
    return RaggedDotRewriter().Run(module.get());
  }
};

TEST_F(RaggedDotRewriterTest, ExpandsOnlyWhatNoBackendClaims) {
  EXPECT_THAT(RunWithBackend(gpu::RAGGED_DOT_BACKEND_CUDNN),
              IsOkAndHolds(false));
  EXPECT_THAT(RunWithBackend(gpu::RAGGED_DOT_BACKEND_GPUBLASLT),
              IsOkAndHolds(false));
  EXPECT_THAT(RunWithBackend(gpu::RAGGED_DOT_BACKEND_TRITON),
              IsOkAndHolds(false));
  EXPECT_THAT(RunWithBackend(gpu::RAGGED_DOT_BACKEND_EXPAND),
              IsOkAndHolds(true));
}

TEST_F(RaggedDotRewriterTest, ExpandsUnannotatedRaggedDot) {
  // No annotation means RaggedDotBackendSelector did not run; expanding is the
  // lowering that always works.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kRaggedNonContractingModule));
  ASSERT_OK_AND_ASSIGN(bool changed, RaggedDotRewriter().Run(module.get()));
  EXPECT_TRUE(changed);
}

TEST_F(RaggedDotRewriterTest, DontDoAnythingIfNoRaggedDot) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[64,4]{1,0} parameter(0)
    p1 = f32[64,4]{1,0} parameter(1)
    ROOT dot = f32[64]{0} dot(p0, p1), lhs_batch_dims={0},
                                       lhs_contracting_dims={1},
                                       rhs_batch_dims={0},
                                       rhs_contracting_dims={1}
  })",
                        std::nullopt);
}

TEST_F(RaggedDotRewriterTest, RaggedNonContracting) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = bf16[64,9]{1,0} parameter(0)
    p1 = bf16[2,9,8]{2,1,0} parameter(1)
    p2 = s64[2]{0} parameter(2)
    ROOT ragged-dot = bf16[64,8]{1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={1}, rhs_contracting_dims={1},
                      lhs_ragged_dims={0}, rhs_group_dims={0}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = bf16[64,8]{1,0}
  // CHECK-SAME: lhs_contracting_dims={0,2}, rhs_contracting_dims={0,1}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedNonContractingWithBatchDimensions) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = bf16[3,64,9]{2,1,0} parameter(0)
    p1 = bf16[3,2,9,8]{3,2,1,0} parameter(1)
    p2 = s64[3,2]{1,0} parameter(2)
    ROOT ragged-dot = bf16[3,64,8]{2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={2}, rhs_contracting_dims={2},
                      lhs_batch_dims={0}, rhs_batch_dims={0},
                      lhs_ragged_dims={1}, rhs_group_dims={1}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = bf16[3,64,8]{2,1,0}
  // CHECK-SAME: lhs_batch_dims={0}, lhs_contracting_dims={1,3},
  // CHECK-SAME: rhs_batch_dims={0}, rhs_contracting_dims={1,2}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedNonContractingWithNonLeadingBatchDim) {
  // The batch dimension is not the leading one, so the group dimension the
  // expansion inserts shifts it.
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[64,2,16]{2,1,0} parameter(0)
    p1 = f32[3,2,16,8]{3,2,1,0} parameter(1)
    p2 = s32[2,3]{1,0} parameter(2)
    ROOT ragged-dot = f32[2,64,8]{2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={2}, rhs_contracting_dims={2},
                      lhs_batch_dims={1}, rhs_batch_dims={1},
                      lhs_ragged_dims={0}, rhs_group_dims={0}
  })",
                        R"(
  // CHECK: s32[64,3,2,16]{3,2,1,0} broadcast({{.*}}), dimensions={2,1}
  // CHECK: f32[64,3,2,16]{3,2,1,0} broadcast({{.*}}), dimensions={0,2,3}
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[2,64,8]{2,1,0}
  // CHECK-SAME: lhs_batch_dims={2}, lhs_contracting_dims={1,3},
  // CHECK-SAME: rhs_batch_dims={1}, rhs_contracting_dims={0,2}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedNonContractingWithFlatGroupSizes) {
  // group_sizes is a flat [G] shared by every batch element, rather than
  // carrying one row per batch element.
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[3,64,16]{2,1,0} parameter(0)
    p1 = f32[3,2,16,8]{3,2,1,0} parameter(1)
    p2 = s32[2]{0} parameter(2)
    ROOT ragged-dot = f32[3,64,8]{2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={2}, rhs_contracting_dims={2},
                      lhs_batch_dims={0}, rhs_batch_dims={0},
                      lhs_ragged_dims={1}, rhs_group_dims={1}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[3,64,8]{2,1,0}
  // CHECK-SAME: lhs_batch_dims={0}, lhs_contracting_dims={1,3},
  // CHECK-SAME: rhs_batch_dims={0}, rhs_contracting_dims={1,2}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedNonContractingWithExtraLhsDim) {
  // group_sizes ranges over the lhs non-contracting dimension outer to the
  // ragged one, not over a batch dimension.
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[2,6,4]{2,1,0} parameter(0)
    p1 = f32[3,4,5]{2,1,0} parameter(1)
    p2 = s64[2,3]{1,0} parameter(2)
    ROOT ragged-dot = f32[2,6,5]{2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={2}, rhs_contracting_dims={1},
                      lhs_ragged_dims={1}, rhs_group_dims={0}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[2,6,5]{2,1,0}
  // CHECK-SAME: lhs_contracting_dims={1,3}, rhs_contracting_dims={0,1}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedContractingWithExtraContractingDim) {
  // group_sizes ranges over the contracting dimension outer to the ragged
  // one, which the group dimension the expansion inserts shifts.
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[2,11,3,5]{3,2,1,0} parameter(0)
    p1 = f32[2,7,3,5]{3,2,1,0} parameter(1)
    p2 = s64[2,3,4]{2,1,0} parameter(2)
    ROOT ragged-dot = f32[4,2,11,7]{3,2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={2,3}, rhs_contracting_dims={2,3},
                      lhs_batch_dims={0}, rhs_batch_dims={0},
                      lhs_ragged_dims={3}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[4,2,11,7]{3,2,1,0}
  // CHECK-SAME: lhs_batch_dims={0,1}, lhs_contracting_dims={3,4},
  // CHECK-SAME: rhs_batch_dims={0,1}, rhs_contracting_dims={3,4}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedContracting) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[11,5]{1,0} parameter(0)
    p1 = f32[5,7]{1,0} parameter(1)
    p2 = s32[3]{0} parameter(2)
    ROOT ragged-dot = f32[3,11,7]{2,1,0} ragged-dot(p0, p1, p2),
                                      lhs_contracting_dims={1},
                                      rhs_contracting_dims={0},
                                      lhs_ragged_dims={1}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[3,11,7]{2,1,0}
  // CHECK-SAME: lhs_batch_dims={0}, lhs_contracting_dims={2},
  // CHECK-SAME: rhs_batch_dims={0}, rhs_contracting_dims={1}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedContractingWithBatchDims) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[2,11,5]{2,1,0} parameter(0)
    p1 = f32[2,5,7]{2,1,0} parameter(1)
    p2 = s32[2,3]{1,0} parameter(2)
    ROOT ragged-dot = f32[3,2,11,7]{3,2,1,0} ragged-dot(p0, p1, p2),
                                      lhs_contracting_dims={2},
                                      rhs_contracting_dims={1},
                                      lhs_batch_dims={0},
                                      rhs_batch_dims={0},
                                      lhs_ragged_dims={2}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[3,2,11,7]{3,2,1,0}
  // CHECK-SAME: lhs_batch_dims={0,1}, lhs_contracting_dims={3},
  // CHECK-SAME: rhs_batch_dims={0,1}, rhs_contracting_dims={2}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedContractingWithBatchDimsAtDifferentPos) {
  // The lhs and the rhs hold the batch dimension group_sizes ranges over at
  // different positions.
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[5,2,6]{2,1,0} parameter(0)
    p1 = f32[2,6,7]{2,1,0} parameter(1)
    p2 = s32[2,3]{1,0} parameter(2)
    ROOT ragged-dot = f32[3,2,5,7]{3,2,1,0} ragged-dot(p0, p1, p2),
                                      lhs_contracting_dims={2},
                                      rhs_contracting_dims={1},
                                      lhs_batch_dims={1},
                                      rhs_batch_dims={0},
                                      lhs_ragged_dims={2}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[3,2,5,7]{3,2,1,0}
  // CHECK-SAME: lhs_batch_dims={0,2}, lhs_contracting_dims={3},
  // CHECK-SAME: rhs_batch_dims={0,1}, rhs_contracting_dims={2}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedContractingWithMultipleBatchDims) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[2,4,11,5]{3,2,1,0} parameter(0)
    p1 = f32[2,4,5,7]{3,2,1,0} parameter(1)
    p2 = s32[2,4,6]{2,1,0} parameter(2)
    ROOT ragged-dot = f32[6,2,4,11,7]{4,3,2,1,0} ragged-dot(p0, p1, p2),
                                      lhs_contracting_dims={3},
                                      rhs_contracting_dims={2},
                                      lhs_batch_dims={0,1},
                                      rhs_batch_dims={0,1},
                                      lhs_ragged_dims={3}
  })",
                        R"(
  // CHECK: f32[6,2,4,11,5]{4,3,2,1,0} transpose({{.*}}), dimensions={2,0,1,3,4}
  // CHECK: f32[6,2,4,5,7]{4,3,2,1,0} transpose({{.*}}), dimensions={2,0,1,3,4}
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[6,2,4,11,7]{4,3,2,1,0}
  // CHECK-SAME: lhs_batch_dims={0,1,2}, lhs_contracting_dims={4},
  // CHECK-SAME: rhs_batch_dims={0,1,2}, rhs_contracting_dims={3}
  )");
}

TEST_F(RaggedDotRewriterTest, RaggedContractingWithMultipleContractingDims) {
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = f32[2,11,3,5]{3,2,1,0} parameter(0)
    p1 = f32[2,7,3,5]{3,2,1,0} parameter(1)
    p2 = s32[6]{0} parameter(2)
    ROOT ragged-dot = f32[6,2,11,7]{3,2,1,0} ragged-dot(p0, p1, p2),
                                      lhs_contracting_dims={2,3},
                                      rhs_contracting_dims={2,3},
                                      lhs_batch_dims={0},
                                      rhs_batch_dims={0},
                                      lhs_ragged_dims={3}
  })",
                        R"(
  // CHECK: ROOT [[dot:%[^ ]+]] = f32[6,2,11,7]{3,2,1,0}
  // CHECK-SAME: lhs_batch_dims={0,1}, lhs_contracting_dims={3,4},
  // CHECK-SAME: rhs_batch_dims={0,1}, rhs_contracting_dims={3,4}
  )");
}

TEST_F(RaggedDotRewriterTest, BatchContracting) {
  // A ragged batch dimension needs no masking: the ragged-dot becomes a plain
  // dot on the original operands.
  CheckRaggedDotRewrite(R"(
  HloModule module

  ENTRY main {
    p0 = bf16[3,64,9]{2,1,0} parameter(0)
    p1 = bf16[3,9,8]{2,1,0} parameter(1)
    p2 = s64[3]{0} parameter(2)
    ROOT ragged-dot = bf16[3,64,8]{2,1,0} ragged-dot(p0, p1, p2),
                      lhs_contracting_dims={2}, rhs_contracting_dims={1},
                      lhs_batch_dims={0}, rhs_batch_dims={0},
                      lhs_ragged_dims={0}
  })",
                        R"(
  // CHECK-NOT: select
  // CHECK: ROOT [[dot:%[^ ]+]] = bf16[3,64,8]{2,1,0} dot(
  // CHECK-SAME: p0,
  // CHECK-SAME: p1)
  // CHECK-SAME: lhs_batch_dims={0}, lhs_contracting_dims={2},
  // CHECK-SAME: rhs_batch_dims={0}, rhs_contracting_dims={1}
  )");
}

TEST_F(RaggedDotRewriterTest, NarrowIntegerGroupSizesMatchEvaluator) {
  struct TestCase {
    absl::string_view type_name;
    int64_t num_groups;
    int64_t ragged_size;
    absl::string_view groups;
    absl::string_view weights;
  };
  const TestCase cases[] = {
      {"u8", 3, 300, "100, 100, 100", "1, 2, 3"},
      {"s8", 3, 300, "100, 100, 100", "1, 2, 3"},
      {"s8", 4, 64, "50, 50, 50, 120", "1, 2, 3, 7"},
      {"s16", 2, 40000, "20000, 20000", "2, 5"},
      {"u16", 2, 80000, "40000, 40000", "2, 5"},
      {"s4", 2, 12, "6, 6", "2, 5"},
      {"u4", 2, 24, "12, 12", "2, 5"},
  };

  constexpr absl::string_view kNonContractingTemplate = R"hlo(
  HloModule non_contracting_$0_$2

  ENTRY main {
    one = f32[] constant(1)
    lhs = f32[$2,2]{1,0} broadcast(one), dimensions={}
    w = f32[$1]{0} constant({$4})
    rhs = f32[$1,2,2]{2,1,0} broadcast(w), dimensions={0}
    gs_s32 = s32[$1]{0} constant({$3})
    gs = $0[$1]{0} convert(gs_s32)
    ROOT out = f32[$2,2]{1,0} ragged-dot(lhs, rhs, gs),
        lhs_contracting_dims={1}, rhs_contracting_dims={1},
        lhs_ragged_dims={0}, rhs_group_dims={0}
  })hlo";

  constexpr absl::string_view kContractingTemplate = R"hlo(
  HloModule contracting_$0_$2

  ENTRY main {
    idx = s32[$2]{0} iota(), iota_dimension=0
    mid = s32[$2]{0} broadcast(s32[] constant($4)), dimensions={}
    hi = pred[$2]{0} compare(idx, mid), direction=GE
    v1 = f32[$2]{0} broadcast(f32[] constant(1)), dimensions={}
    v3 = f32[$2]{0} broadcast(f32[] constant(3)), dimensions={}
    col = f32[$2]{0} select(hi, v3, v1)
    lhs = f32[2,$2]{1,0} broadcast(col), dimensions={1}
    rhs = f32[$2,2]{1,0} broadcast(col), dimensions={0}
    gs_s32 = s32[$1]{0} constant({$3})
    gs = $0[$1]{0} convert(gs_s32)
    ROOT out = f32[$1,2,2]{2,1,0} ragged-dot(lhs, rhs, gs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0},
        lhs_ragged_dims={1}
  })hlo";

  for (const TestCase& tc : cases) {
    const std::string hlos[] = {
        absl::Substitute(kNonContractingTemplate, tc.type_name, tc.num_groups,
                         tc.ragged_size, tc.groups, tc.weights),
        absl::Substitute(kContractingTemplate, tc.type_name, tc.num_groups,
                         tc.ragged_size, tc.groups, tc.ragged_size / 2),
    };
    for (const std::string& hlo : hlos) {
      ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                           ParseAndReturnVerifiedModule(hlo));
      ASSERT_OK_AND_ASSIGN(Literal expected,
                           HloEvaluator().Evaluate(*module, {}));
      ASSERT_OK_AND_ASSIGN(bool changed,
                           RunHloPass(RaggedDotRewriter(), module.get()));
      EXPECT_TRUE(changed);
      EXPECT_THAT(HloEvaluator().Evaluate(*module, {}),
                  IsOkAndHolds(::testing::Eq(std::cref(expected))))
          << tc.type_name << " N=" << tc.ragged_size;
    }
  }
}

TEST_F(RaggedDotRewriterTest, U64GroupSizesAtOrAbove2To63PreserveRows) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule u64_large_group_size

  ENTRY main {
    one = f32[] constant(1)
    lhs = f32[20,2]{1,0} broadcast(one), dimensions={}
    w = f32[2]{0} constant({1, 2})
    rhs = f32[2,2,2]{2,1,0} broadcast(w), dimensions={0}
    gs = u64[2]{0} constant({10, 9223372036854775808})
    ROOT out = f32[20,2]{1,0} ragged-dot(lhs, rhs, gs),
        lhs_contracting_dims={1}, rhs_contracting_dims={1},
        lhs_ragged_dims={0}, rhs_group_dims={0}
  })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(RaggedDotRewriter(), module.get()));
  EXPECT_TRUE(changed);
  Literal expected = LiteralUtil::CreateR2<float>(
      {{2, 2}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {2, 2}, {2, 2},
       {2, 2}, {2, 2}, {2, 2}, {4, 4}, {4, 4}, {4, 4}, {4, 4},
       {4, 4}, {4, 4}, {4, 4}, {4, 4}, {4, 4}, {4, 4}});
  EXPECT_THAT(HloEvaluator().Evaluate(*module, {}),
              IsOkAndHolds(::testing::Eq(std::cref(expected))));
}

TEST_F(RaggedDotRewriterTest, WidensNarrowAndUnsignedGroupSizes) {
  struct RewriteCase {
    absl::string_view gs_type;
    int64_t num_groups;
    int64_t ragged_size;
    absl::string_view expected_type;
  };
  const RewriteCase cases[] = {
      {"u8", 3, 300, "s32"},
      {"u32", 2, 16, "s64"},
      {"s16", 40000, 16, "s64"},
      {"s32", 2, 2147483648LL, "s64"},
  };
  for (const RewriteCase& tc : cases) {
    CheckRaggedDotRewrite(
        absl::Substitute(R"hlo(
  HloModule widen_$0_$1_$2

  ENTRY main {
    p0 = f32[$2,4]{1,0} parameter(0)
    p1 = f32[$1,4,8]{2,1,0} parameter(1)
    p2 = $0[$1]{0} parameter(2)
    ROOT out = f32[$2,8]{1,0} ragged-dot(p0, p1, p2),
        lhs_contracting_dims={1}, rhs_contracting_dims={1},
        lhs_ragged_dims={0}, rhs_group_dims={0}
  })hlo",
                         tc.gs_type, tc.num_groups, tc.ragged_size),
        absl::Substitute(R"(
  // CHECK: $2[$0]{0} convert(%p2)
  // CHECK: $2[$1]{0} iota()
  )",
                         tc.num_groups, tc.ragged_size, tc.expected_type));
  }
}

}  // namespace
}  // namespace xla
