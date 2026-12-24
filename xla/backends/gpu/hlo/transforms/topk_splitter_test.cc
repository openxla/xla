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

#include "xla/backends/gpu/hlo/transforms/topk_splitter.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/backends/gpu/hlo/transforms/topk_rewriter_triton.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/topk_rewriter.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/tests/hlo_pjrt_interpreter_reference_mixin.h"
#include "xla/xla_data.pb.h"

namespace m = ::xla::match;

namespace xla {
namespace gpu {
namespace {

using TopkSplitterTest = HloInterpreterReferenceMixin<HloPjRtGpuTestBase>;
using HardwareIndependentTopkSplitterTest = HloHardwareIndependentTestBase;

constexpr absl::string_view kComparator = R"(
  %compare {
    %p.1.lhs.40628 = s32[] parameter(2)
    %p.1.rhs.40629 = s32[] parameter(3)
    %constant.40630 = pred[] constant(true)
    %broadcast.40631 = pred[] broadcast(pred[] %constant.40630), dimensions={}
    %p.0.lhs.40626 = f32[] parameter(0)
    %p.0.rhs.40627 = f32[] parameter(1)
    %compare.40632 = pred[] compare(f32[] %p.0.lhs.40626, f32[] %p.0.rhs.40627), direction=GT, order=TOTAL
    ROOT %select.40633 = pred[] select(pred[] %broadcast.40631, pred[] %compare.40632, pred[] %broadcast.40631)
  })";

TEST_F(HardwareIndependentTopkSplitterTest, SplitsTopK) {
  const std::string hlo_string = absl::Substitute(R"(
HloModule module
$0
ENTRY cluster {
  %arg.1 = f32[1,1073741824] parameter(0)
  ROOT %cc.2 = (f32[1,5], s32[1,5]) custom-call(%arg.1), custom_call_target="TopK", to_apply=%compare, backend_config="{is_stable = false, order = \"PARTIAL\"}"
})",
                                                  kComparator);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(RunHloPass(TopKSplitter(), module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* batch_topk = nullptr;
  auto first_topk = m::CustomCall(&batch_topk, m::Reshape(m::Parameter(0)));
  auto slice_result = [&](auto input, size_t i) {
    return m::Reshape(m::Slice(m::GetTupleElement(input, i)));
  };
  auto index_correction =
      m::Broadcast(m::Multiply(m::Iota(), m::Broadcast(m::Constant())));
  auto sorted = m::Sort(
      m::Reshape(m::GetTupleElement(first_topk, 0)),
      m::Reshape(m::Add(m::GetTupleElement(first_topk, 1), index_correction)));
  ASSERT_TRUE(
      Match(module->entry_computation()->root_instruction(),
            m::Tuple(slice_result(sorted, 0), slice_result(sorted, 1))));
  ASSERT_NE(batch_topk, nullptr);
  EXPECT_EQ(batch_topk->raw_backend_config_string(),
            "{is_stable = false, order = \"PARTIAL\"}");
}

TEST_F(HardwareIndependentTopkSplitterTest, SplitsTopKNoBatchDimension) {
  const std::string hlo_string = absl::Substitute(R"(
HloModule module
$0
ENTRY cluster {
  %arg.1 = f32[1073741824] parameter(0)
  ROOT %cc.2 = (f32[5], s32[5]) custom-call(%arg.1), custom_call_target= "TopK", to_apply=%compare
})",
                                                  kComparator);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(RunHloPass(TopKSplitter(), module.get()),
              absl_testing::IsOkAndHolds(true));
  auto first_topk = m::CustomCall(m::Reshape(m::Parameter(0)));
  auto slice_result = [&](auto input, size_t i) {
    return m::Reshape(m::Slice(m::GetTupleElement(input, i)));
  };
  auto index_correction =
      m::Broadcast(m::Multiply(m::Iota(), m::Broadcast(m::Constant())));
  auto sorted = m::Sort(
      m::Reshape(m::GetTupleElement(first_topk, 0)),
      m::Reshape(m::Add(m::GetTupleElement(first_topk, 1), index_correction)));
  EXPECT_TRUE(
      Match(module->entry_computation()->root_instruction(),
            m::Tuple(slice_result(sorted, 0), slice_result(sorted, 1))));
}

TEST_F(HardwareIndependentTopkSplitterTest, SplitFailsUnderThreshold) {
  const std::string hlo_string = absl::Substitute(R"(
HloModule module
$0
ENTRY cluster {
  %arg.1 = f32[1,524288] parameter(0)
  ROOT %cc.2 = (f32[1,5], s32[1,5]) custom-call(%arg.1), custom_call_target= "TopK", to_apply=%compare
})",
                                                  kComparator);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(
      RunHloPass(TopKSplitter(/*split_threshold=*/1048576), module.get()),
      absl_testing::IsOkAndHolds(false));
}

TEST_F(TopkSplitterTest, SplitFailsUnaligned) {
  const std::string hlo_string = absl::Substitute(R"(
HloModule module
$0
ENTRY cluster {
  %arg.1 = f32[1,524289] parameter(0)
  ROOT %cc.2 = (f32[1,5], s32[1,5]) custom-call(%arg.1), custom_call_target= "TopK", to_apply=%compare
})",
                                                  kComparator);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(RunHloPass(TopKSplitter(/*split_threshold=*/1024), module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(HardwareIndependentTopkSplitterTest, SplitFailsLargeK) {
  const std::string hlo_string = absl::Substitute(R"(
HloModule module
$0
ENTRY cluster {
  %arg.1 = f32[1,524288] parameter(0)
  ROOT %cc.2 = (f32[1,1024], s32[1,1024]) custom-call(%arg.1), custom_call_target= "TopK", to_apply=%compare
})",
                                                  kComparator);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(RunHloPass(TopKSplitter(/*split_threshold=*/1024), module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(TopkSplitterTest, Equivalent) {
  const std::string hlo_string = absl::Substitute(R"(
HloModule module
$0
ENTRY cluster {
  %arg.1 = f32[1,16384] parameter(0)
  ROOT %cc.2 = (f32[1,5], s32[1,5]) custom-call(%arg.1), custom_call_target= "TopK", to_apply=%compare
})",
                                                  kComparator);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(TopkDecomposer().Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  auto round_trip = [](HloModule* module) {
    EXPECT_THAT(TopkRewriter([](const HloSortInstruction*, int64_t) {
                  return true;
                }).Run(module),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(TopKSplitter(1024).Run(module),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(TopkDecomposer().Run(module), absl_testing::IsOkAndHolds(true));
    EXPECT_TRUE(HloDCE().Run(module).status().ok());
  };
  EXPECT_TRUE(RunAndCompare(std::move(module), std::nullopt, round_trip));
}

TEST_F(TopkSplitterTest, StableSorts) {
  const std::string hlo_string = absl::Substitute(R"(
HloModule module
$0
ENTRY cluster {
  %constant.1 = f32[] constant(42)
  %broadcast.2= f32[1,16384] broadcast(f32[] %constant.1), dimensions={}
  ROOT %cc.3 = (f32[1,5], s32[1,5]) custom-call(%broadcast.2), custom_call_target= "TopK", to_apply=%compare
})",
                                                  kComparator);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(TopkDecomposer().Run(module.get()),
              absl_testing::IsOkAndHolds(true));
  auto round_trip = [](HloModule* module) {
    EXPECT_THAT(TopkRewriter([](const HloSortInstruction*, int64_t) {
                  return true;
                }).Run(module),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(TopKSplitter(1024).Run(module),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(TopkDecomposer().Run(module), absl_testing::IsOkAndHolds(true));
    EXPECT_TRUE(HloDCE().Run(module).status().ok());
  };
  EXPECT_TRUE(RunAndCompare(std::move(module), std::nullopt, round_trip));
}

TEST_F(HardwareIndependentTopkSplitterTest,
       HandlesDimensionsEqualToThresholdCorrectly) {
  // This test was added since initially TopkSplitter was going into an
  // infinite loop when the split threshold was equal to the dimension of the
  // input.
  const std::string hlo_string = absl::Substitute(R"(
HloModule module
$0
ENTRY cluster {
  %arg.1 = f32[1,1024] parameter(0)
  ROOT %topk.1 = (f32[1,5], s32[1,5]) custom-call(%arg.1), custom_call_target= "TopK", to_apply=%compare
})",
                                                  kComparator);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  EXPECT_THAT(RunHloPass(TopKSplitter(1024), module.get()),
              absl_testing::IsOk());
  // We expect idempotency - No change on the second run.
  EXPECT_THAT(RunHloPass(TopKSplitter(1024), module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(HardwareIndependentTopkSplitterTest,
       SplitsValueOnlyTopKWithTwoParamComparator) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m

compare {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT gt = pred[] compare(a, b), direction=GT
}

ENTRY main {
  x = f32[2097152]{0} parameter(0)
  sorted = f32[2097152]{0} sort(x), dimensions={0}, is_stable=true, to_apply=compare
  ROOT first = f32[8]{0} slice(sorted), slice={[0:8]}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(TopkRewriter([](const HloSortInstruction*, int64_t) {
                           return true;
                         }),
                         module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(RunHloPass(TopKSplitter(), module.get()),
              absl_testing::IsOkAndHolds(true));
  ASSERT_OK(verifier().Run(module.get()).status());

  const HloInstruction* batch_topk = nullptr;
  const HloInstruction* aggregated_sort = nullptr;
  auto first_topk = m::CustomCall(&batch_topk, m::Reshape(m::Parameter(0)));
  auto sorted = m::Sort(
      &aggregated_sort, m::Reshape(m::GetTupleElement(first_topk, 0)),
      m::Reshape(m::Add(m::GetTupleElement(first_topk, 1), m::Broadcast())));
  ASSERT_TRUE(
      Match(module->entry_computation()->root_instruction(),
            m::GetTupleElement(
                m::Tuple(m::Reshape(m::Slice(m::GetTupleElement(sorted, 0))),
                         m::Reshape(m::Slice(m::GetTupleElement(sorted, 1)))),
                0)));
  ASSERT_NE(batch_topk, nullptr);
  ASSERT_NE(aggregated_sort, nullptr);
  const HloComputation* expanded = aggregated_sort->to_apply();
  EXPECT_EQ(batch_topk->to_apply(), expanded);
  EXPECT_EQ(expanded->num_parameters(), 4);
  EXPECT_EQ(expanded->parameter_instruction(2)->shape().element_type(), S32);
  EXPECT_EQ(expanded->parameter_instruction(3)->shape().element_type(), S32);
}

TEST_F(HardwareIndependentTopkSplitterTest,
       SplitsMultipleTopKsSharingTwoParamComparator) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m

compare {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT gt = pred[] compare(a, b), direction=GT
}

ENTRY main {
  x = f32[2097152]{0} parameter(0)
  y = f32[2097152]{0} parameter(1)
  cc0 = (f32[8]{0}, s32[8]{0}) custom-call(x), custom_call_target="TopK", to_apply=compare
  cc1 = (f32[8]{0}, s32[8]{0}) custom-call(y), custom_call_target="TopK", to_apply=compare
  v0 = f32[8]{0} get-tuple-element(cc0), index=0
  v1 = f32[8]{0} get-tuple-element(cc1), index=0
  ROOT sum = f32[8]{0} add(v0, v1)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunHloPass(TopKSplitter(), module.get()),
              absl_testing::IsOkAndHolds(true));
  ASSERT_OK(verifier().Run(module.get()).status());
  const HloComputation* shared_comparator = nullptr;
  int comparator_users = 0;
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    if (!inst->has_to_apply()) {
      continue;
    }
    ++comparator_users;
    if (shared_comparator == nullptr) {
      shared_comparator = inst->to_apply();
    } else {
      EXPECT_EQ(inst->to_apply(), shared_comparator);
    }
  }
  ASSERT_NE(shared_comparator, nullptr);
  EXPECT_EQ(comparator_users, 4);
  EXPECT_EQ(shared_comparator->num_parameters(), 4);
}

TEST_F(TopkSplitterTest, CompilesValueOnlyTopKFullGpuPipeline) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m

compare {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT gt = pred[] compare(a, b), direction=GT
}

ENTRY main {
  x = f32[2097152]{0} parameter(0)
  sorted = f32[2097152]{0} sort(x), dimensions={0}, is_stable=true, to_apply=compare
  ROOT first = f32[8]{0} slice(sorted), slice={[0:8]}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(test_runner().CreateExecutable(std::move(module),
                                             /*run_hlo_passes=*/true),
              absl_testing::IsOk());
}

class TritonTopkSplitterTest : public HloHardwareIndependentTestBase {
 protected:
  // A "TopK" custom call of `k` along the last dimension of `type[dims]`, with
  // the Triton TopK flag set to `enable`.
  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> ParseTopK(
      absl::string_view type, absl::string_view dims, absl::string_view k_dims,
      bool enable = true) {
    const std::string hlo = absl::Substitute(R"(
HloModule module

compare {
  p.0.lhs = $0[] parameter(0)
  p.0.rhs = $0[] parameter(1)
  p.1.lhs = s32[] parameter(2)
  p.1.rhs = s32[] parameter(3)
  ROOT gt = pred[] compare(p.0.lhs, p.0.rhs), direction=GT, order=TOTAL
}

ENTRY main {
  x = $0[$1] parameter(0)
  ROOT topk = ($0[$2], s32[$2]) custom-call(x), custom_call_target="TopK",
    to_apply=compare
})",
                                             type, dims, k_dims);
    ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnVerifiedModule(hlo));
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_gpu_experimental_enable_triton_topk(enable);
    return module;
  }

  std::vector<const HloInstruction*> TopKs(const HloModule& module) {
    std::vector<const HloInstruction*> topks;
    for (const HloInstruction* instr :
         module.entry_computation()->instructions()) {
      if (instr->IsCustomCall("TopK")) {
        topks.push_back(instr);
      }
    }
    return topks;
  }

  se::DeviceDescription device_info_{TestGpuDeviceInfo::AMDMI300DeviceInfo()};
};

TEST_F(TritonTopkSplitterTest, SkipsMalformedCallsBeforeEitherSplit) {
  // This aligned row would also trigger the original splitter.
  for (const char* call : {
           "(f32[8], s32[8]) custom-call()",
           "(f32[8], s32[8]) custom-call(x, x)",
           "f32[8] custom-call(x)",
           "(f32[8]) custom-call(x)",
           "((f32[8]), s32[8]) custom-call(x)",
           "(f32[], s32[]) custom-call(x)",
           "(f32[8], s32[7]) custom-call(x)",
           "(f32[8], f32[8]) custom-call(x)",
           "(f32[2097153], s32[2097153]) custom-call(x)",
       }) {
    SCOPED_TRACE(call);
    const std::string hlo = absl::Substitute(R"hlo(
HloModule module
compare {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT gt = pred[] compare(lhs, rhs), direction=GT, order=TOTAL
}
ENTRY main {
  x = f32[2097152] parameter(0)
  ROOT topk = $0, custom_call_target="TopK", to_apply=compare
})hlo",
                                             call);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    for (bool enable : {false, true}) {
      module->mutable_config()
          .mutable_debug_options()
          .set_xla_gpu_experimental_enable_triton_topk(enable);
      EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
                  absl_testing::IsOkAndHolds(false));
    }
  }
}

TEST_F(TritonTopkSplitterTest, KeepsLegacySplitWhenTritonIsDisabled) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseTopK("f32", "2097152", "8", /*enable=*/false));
  EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
              absl_testing::IsOkAndHolds(true));
  // The legacy path merges with a sort, leaving just the chunk TopK.
  EXPECT_EQ(TopKs(*module).size(), 1);
}

TEST_F(TritonTopkSplitterTest, CudaKeepsLegacyRoutingWithTheFlag) {
  const auto device = TestGpuDeviceInfo::RTXA6000DeviceInfo();
  // Only the ROCm path would split these batched rows.
  ASSERT_OK_AND_ASSIGN(auto batched, ParseTopK("f32", "8,8192", "8,16"));
  EXPECT_THAT(RunHloPass(TopKSplitter(device), batched.get()),
              absl_testing::IsOkAndHolds(false));
  // A large aligned single row still uses the original sort-based merge.
  ASSERT_OK_AND_ASSIGN(auto large, ParseTopK("f32", "2097152", "8"));
  EXPECT_THAT(RunHloPass(TopKSplitter(device), large.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_EQ(TopKs(*large).size(), 1);
}

TEST_F(TritonTopkSplitterTest, ChecksS32IndexRangeWithoutAllocatingInput) {
  // At exactly 2^31 columns the last index is still representable.
  ASSERT_OK_AND_ASSIGN(auto limit, ParseTopK("f32", "2147483648", "8"));
  EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), limit.get()),
              absl_testing::IsOkAndHolds(true));
  // Also check an aligned width that would otherwise take the legacy path.
  for (const char* width : {"2147483649", "2147484672"}) {
    ASSERT_OK_AND_ASSIGN(auto wide, ParseTopK("f32", width, "8"));
    EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), wide.get()),
                absl_testing::IsOkAndHolds(false));
  }
  ASSERT_OK_AND_ASSIGN(auto many_rows,
                       ParseTopK("bf16", "65536,32769,32768", "65536,32769,8"));
  EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), many_rows.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(TritonTopkSplitterTest, DeclinesOnlyTheSplitWhenOriginalRowsFit) {
  // The chunk stage needs 8 * 16 blocks. The original requires just eight.
  ASSERT_OK_AND_ASSIGN(auto module, ParseTopK("f32", "8,8192", "8,16"));
  device_info_.set_block_dim_limit_x(127);
  EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
              absl_testing::IsOkAndHolds(false));
  const auto* root = module->entry_computation()->root_instruction();
  EXPECT_TRUE(IsTritonTopKCandidate(*root, device_info_));
  device_info_.set_block_dim_limit_x(128);
  EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_EQ(TopKs(*module).size(), 2);
}

TEST_F(TritonTopkSplitterTest, ChecksRecursiveMergeBeforeChangingHlo) {
  // Two levels of 512-element chunks fit, but the final 1024-element
  // merge exceeds the register budget. The unsplit row also cannot tile.
  ASSERT_OK_AND_ASSIGN(auto module, ParseTopK("f32", "2,1048576", "2,16"));
  device_info_.set_registers_per_block_limit(2559);
  const std::string before = module->ToString();
  EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
              absl_testing::IsOkAndHolds(false));
  EXPECT_EQ(module->ToString(), before);
  TopkDecomposer decompose([this](const HloInstruction* instr) {
    return !IsTritonTopKCandidate(*instr, device_info_);
  });
  EXPECT_THAT(decompose.Run(module.get()), absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(TopKs(*module), ::testing::IsEmpty());
  EXPECT_OK(verifier().Run(module.get()).status());
}

TEST_F(TritonTopkSplitterTest, ValueOnlySplitCanBeDecomposed) {
  // The longer input also forces a recursive split of the candidates.
  for (int64_t n : {8192, 131072}) {
    SCOPED_TRACE(n);
    const std::string hlo = absl::Substitute(R"hlo(
HloModule module

compare {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT gt = pred[] compare(lhs, rhs), direction=GT, order=TOTAL
}

ENTRY main {
  x = f32[8,$0] parameter(0)
  topk = (f32[8,16], s32[8,16]) custom-call(x), custom_call_target="TopK", to_apply=compare
  ROOT values = f32[8,16] get-tuple-element(topk), index=0
}
)hlo",
                                             n);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_gpu_experimental_enable_triton_topk(true);
    ASSERT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
                absl_testing::IsOkAndHolds(true));
    const auto topks = TopKs(*module);
    ASSERT_EQ(topks.size(), n == 8192 ? 2 : 3);
    const HloComputation* comparator = topks.front()->to_apply();
    EXPECT_EQ(comparator->num_parameters(), 4);
    for (const HloInstruction* topk : topks) {
      EXPECT_EQ(topk->to_apply(), comparator);
      EXPECT_TRUE(IsTritonTopKCandidate(*topk, device_info_));
    }
    // Force the fallback even though the calls are eligible for Triton.
    ASSERT_THAT(RunHloPass(TopkDecomposer(), module.get()),
                absl_testing::IsOkAndHolds(true));
    EXPECT_THAT(TopKs(*module), ::testing::IsEmpty());
    EXPECT_OK(verifier().Run(module.get()).status());
  }
}

TEST_F(TritonTopkSplitterTest, SplitsLongRowsIntoTritonTopKs) {
  // 25 chunks of 4000 elements, so no padding.
  ASSERT_OK_AND_ASSIGN(auto module, ParseTopK("f32", "8,100000", "8,8"));
  const HloComputation* comparator =
      module->entry_computation()->root_instruction()->to_apply();
  EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
              absl_testing::IsOkAndHolds(true));
  std::vector<const HloInstruction*> topks = TopKs(*module);
  ASSERT_EQ(topks.size(), 2);
  for (const HloInstruction* topk : topks) {
    EXPECT_EQ(topk->to_apply(), comparator);
    EXPECT_TRUE(IsTritonTopKCandidate(*topk, device_info_));
  }
  const HloInstruction* chunk_topk =
      topks[0]->operand(0)->shape().dimensions().size() == 3 ? topks[0]
                                                             : topks[1];
  const HloInstruction* merge_topk =
      chunk_topk == topks[0] ? topks[1] : topks[0];
  EXPECT_TRUE(ShapeUtil::Equal(chunk_topk->operand(0)->shape(),
                               ShapeUtil::MakeShape(F32, {8, 25, 4000})));
  EXPECT_TRUE(ShapeUtil::Equal(merge_topk->operand(0)->shape(),
                               ShapeUtil::MakeShape(F32, {8, 200})));
  EXPECT_TRUE(Match(
      module->entry_computation()->root_instruction(),
      m::Tuple(
          m::Reshape(m::GetTupleElement(m::Op().Is(merge_topk), 0)),
          m::Reshape(m::Gather(m::Reshape(m::Add()),
                               m::Concatenate(m::Iota(), m::Reshape()))))));
}

TEST_F(TritonTopkSplitterTest, PadsTheLastChunkWithTheLowestValue) {
  // 25 chunks of 4001 elements.
  ASSERT_OK_AND_ASSIGN(auto module, ParseTopK("f32", "2,100003", "2,8"));
  EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* pad = nullptr;
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kPad) {
      pad = instr;
    }
  }
  ASSERT_NE(pad, nullptr);
  EXPECT_TRUE(ShapeUtil::Equal(pad->shape(),
                               ShapeUtil::MakeShape(F32, {2, 25 * 4001})));
  ASSERT_EQ(pad->operand(1)->opcode(), HloOpcode::kConstant);
  EXPECT_EQ(absl::bit_cast<uint32_t>(
                pad->operand(1)->literal().GetFirstElement<float>()),
            0xFFFFFFFF);
}

TEST_F(TritonTopkSplitterTest, SplitsTheCandidatesAgainIfTheyDoNotFitOneTile) {
  // 1024 chunks of 4096 elements give 1024 * 8 candidates per row, which fit.
  ASSERT_OK_AND_ASSIGN(auto rounds, ParseTopK("f32", "1,4194304", "1,8"));
  EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), rounds.get()),
              absl_testing::IsOkAndHolds(true));
  EXPECT_EQ(TopKs(*rounds).size(), 2);
  // For k = 128, every row longer than 4096 is split into chunks of 1024:
  // 4096 chunks, then 4096 * 128 candidates in 512 chunks, 512 * 128 in 64,
  // 64 * 128 in 8, and a merge of 8 * 128.
  ASSERT_OK_AND_ASSIGN(auto module, ParseTopK("f32", "1,4194304", "1,128"));
  EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
              absl_testing::IsOkAndHolds(true));
  std::vector<Shape> inputs;
  for (const HloInstruction* topk : TopKs(*module)) {
    EXPECT_TRUE(IsTritonTopKCandidate(*topk, device_info_));
    inputs.push_back(topk->operand(0)->shape());
  }
  EXPECT_THAT(inputs, ::testing::UnorderedElementsAre(
                          ShapeUtil::MakeShape(F32, {1, 4096, 1024}),
                          ShapeUtil::MakeShape(F32, {1, 512, 1024}),
                          ShapeUtil::MakeShape(F32, {1, 64, 1024}),
                          ShapeUtil::MakeShape(F32, {1, 8, 1024}),
                          ShapeUtil::MakeShape(F32, {1, 1024})));
}

TEST_F(TritonTopkSplitterTest, SplitsBitonicRowsThatFitOneTile) {
  // k = 16, 64 and 128 use the bitonic selection: chunks of 512 and 1024. Only
  // the 64 * 64 candidates of a row are more than 2048 and split again.
  for (const auto& [dims, k_dims, expected_inputs] :
       std::vector<std::tuple<const char*, const char*,
                              std::vector<std::vector<int64_t>>>>{
           {"64,16384", "64,128", {{64, 16, 1024}, {64, 2048}}},
           {"8,65536", "8,64", {{8, 64, 1024}, {8, 4, 1024}, {8, 256}}},
           {"2048,8192", "2048,16", {{2048, 16, 512}, {2048, 256}}}}) {
    SCOPED_TRACE(dims);
    ASSERT_OK_AND_ASSIGN(auto module, ParseTopK("f32", dims, k_dims));
    EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
                absl_testing::IsOkAndHolds(true));
    std::vector<Shape> inputs;
    for (const HloInstruction* topk : TopKs(*module)) {
      EXPECT_TRUE(IsTritonTopKCandidate(*topk, device_info_));
      inputs.push_back(topk->operand(0)->shape());
    }
    std::vector<Shape> expected;
    for (const std::vector<int64_t>& input_dims : expected_inputs) {
      expected.push_back(ShapeUtil::MakeShape(F32, input_dims));
    }
    EXPECT_THAT(inputs, ::testing::UnorderedElementsAreArray(expected));
  }
}

TEST_F(TritonTopkSplitterTest, UsesPaddedKForRocmChunkBounds) {
  // The MI350 policy is also the ROCm default. K = 9 rounds up to the first
  // bitonic tile (16), and K = 33 to the first large tile (64).
  for (const auto& device : {TestGpuDeviceInfo::AMDMI300DeviceInfo(),
                             TestGpuDeviceInfo::AMDMI350DeviceInfo()}) {
    SCOPED_TRACE(device.gpu_compute_capability().ToString());
    for (const auto& [k, chunk_size] : std::vector<std::pair<int64_t, int64_t>>{
             {8, 0}, {9, 512}, {32, 512}, {33, 1024}}) {
      SCOPED_TRACE(k);
      ASSERT_OK_AND_ASSIGN(
          auto module, ParseTopK("f32", "8,8192", absl::Substitute("8,$0", k)));
      ASSERT_OK_AND_ASSIGN(bool changed,
                           RunHloPass(TopKSplitter(device), module.get()));
      EXPECT_EQ(changed, chunk_size != 0);
      if (chunk_size == 0) {
        continue;
      }
      std::vector<Shape> inputs;
      for (const HloInstruction* topk : TopKs(*module)) {
        inputs.push_back(topk->operand(0)->shape());
      }
      const int64_t chunks = 8192 / chunk_size;
      EXPECT_THAT(inputs,
                  ::testing::UnorderedElementsAre(
                      ShapeUtil::MakeShape(F32, {8, chunks, chunk_size}),
                      ShapeUtil::MakeShape(F32, {8, chunks * k})));
    }
  }
}

TEST_F(TritonTopkSplitterTest, KeepsRowsThatFitOneTileForTheRounds) {
  // k = 8 selects in rounds; k = 32 on a row of 4096 is not split either.
  for (const auto& [dims, k_dims] :
       std::vector<std::pair<const char*, const char*>>{{"512,16384", "512,8"},
                                                        {"8,4096", "8,32"}}) {
    SCOPED_TRACE(dims);
    ASSERT_OK_AND_ASSIGN(auto module, ParseTopK("f32", dims, k_dims));
    EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
                absl_testing::IsOkAndHolds(false));
  }
}

TEST_F(TritonTopkSplitterTest, SplitsBf16IntoCandidates) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseTopK("bf16", "4,50000", "4,8"));
  EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
              absl_testing::IsOkAndHolds(true));
  std::vector<const HloInstruction*> topks = TopKs(*module);
  ASSERT_EQ(topks.size(), 2);
  for (const HloInstruction* topk : topks) {
    EXPECT_TRUE(IsTritonTopKCandidate(*topk, device_info_));
  }
}

TEST_F(TritonTopkSplitterTest, NotSplitForTritonWithoutTheFlag) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseTopK("f32", "8,100000", "8,8", /*enable=*/false));
  EXPECT_THAT(RunHloPass(TopKSplitter(device_info_), module.get()),
              absl_testing::IsOkAndHolds(false));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
