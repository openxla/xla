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

#include "xla/backends/gpu/hlo/transforms/topk_rewriter_triton.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>

#include "absl/status/status_matchers.h"  // IWYU pragma: keep
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"

namespace xla {
namespace gpu {
namespace {

class TopKRewriterTritonTest : public HloHardwareIndependentTestBase {
 protected:
  std::unique_ptr<HloModule> ParseCall(
      absl::string_view type, absl::string_view input, absl::string_view values,
      absl::string_view indices,
      absl::string_view comparison = "direction=GT, order=TOTAL",
      bool enable = true, absl::string_view layout = "",
      absl::string_view config = "") {
    std::string hlo = absl::Substitute(R"(
HloModule topk

compare {
  lhs = $0[] parameter(0)
  rhs = $0[] parameter(1)
  i = s32[] parameter(2)
  j = s32[] parameter(3)
  ROOT cmp = pred[] compare(lhs, rhs), $4
}

ENTRY main {
  x = $0[$1]$5 parameter(0)
  ROOT topk = ($0[$2], s32[$3]) custom-call(x),
    custom_call_target="TopK", to_apply=compare, backend_config="$6"
})",
                                       type, input, values, indices, comparison,
                                       layout, config);
    std::unique_ptr<VerifiedHloModule> module =
        ParseAndReturnVerifiedModule(hlo).value();
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_gpu_experimental_enable_triton_topk(enable);
    return module;
  }

  std::unique_ptr<HloModule> ParseTopK(int64_t rows, int64_t n, int64_t k,
                                       bool enable = true,
                                       absl::string_view input_layout = "{1,0}",
                                       absl::string_view config = "") {
    const std::string out = absl::StrCat(rows, ",", k);
    return ParseCall("f32", absl::StrCat(rows, ",", n), out, out,
                     "direction=GT, order=TOTAL", enable, input_layout, config);
  }

  se::DeviceDescription device_info_{TestGpuDeviceInfo::AMDMI300DeviceInfo()};
};

TEST_F(TopKRewriterTritonTest, ChecksCustomCallShapesAndComparator) {
  auto check = [&](absl::string_view input, absl::string_view values,
                   absl::string_view indices, absl::string_view comparison,
                   bool expected) {
    SCOPED_TRACE(
        absl::StrCat(input, " -> ", values, ", ", indices, " ", comparison));
    auto module = ParseCall("f32", input, values, indices, comparison);
    EXPECT_EQ(
        IsTritonTopKCandidate(*module->entry_computation()->root_instruction(),
                              device_info_),
        expected);
  };
  constexpr absl::string_view kGt = "direction=GT, order=TOTAL";
  check("4,<=1000", "4,4", "4,4", kGt, false);
  check("<=4,1000", "<=4,4", "<=4,4", kGt, false);
  check("4,1000", "4,<=4", "4,<=4", kGt, false);
  check("4,1000", "4,4", "4,8", kGt, false);
  check("4,1000", "2,4", "2,4", kGt, false);
  check("8,25,4000", "8,20,8", "8,20,8", kGt, false);
  check("8,25,4000", "8,25,8", "8,25,8", kGt, true);
  check("16,1024", "16,200", "16,200", kGt, false);  // k above 128
  check("4,1000", "4,4", "4,4", "direction=LT, order=TOTAL", false);
  check("4,1000", "4,4", "4,4", "direction=GT, order=PARTIAL", false);
}

TEST_F(TopKRewriterTritonTest, RejectsEmptyBatchesBeforeTiling) {
  auto check = [&](absl::string_view input, absl::string_view output) {
    SCOPED_TRACE(input);
    auto module = ParseCall("f32", input, output, output);
    const HloInstruction* topk =
        module->entry_computation()->root_instruction();
    EXPECT_FALSE(IsTritonTopKCandidate(*topk, device_info_));
  };
  check("0,8192", "0,16");
  check("4,0,8192", "4,0,16");

  auto nonempty = ParseTopK(1, 8192, 16);
  EXPECT_TRUE(IsTritonTopKCandidate(
      *nonempty->entry_computation()->root_instruction(), device_info_));
}

TEST_F(TopKRewriterTritonTest, RequiresOneBlockPerRowToFitTheGrid) {
  // A larger tile could fit the smaller grid, but we conservatively require
  // the one-row candidate to be feasible before skipping decomposition.
  for (int64_t limit : {127, 128}) {
    SCOPED_TRACE(limit);
    device_info_.set_block_dim_limit_x(limit);
    auto module = ParseCall("f32", "8,16,512", "8,16,16", "8,16,16");
    const auto* topk = module->entry_computation()->root_instruction();
    EXPECT_EQ(IsTritonTopKCandidate(*topk, device_info_), limit == 128);
  }
}

TEST_F(TopKRewriterTritonTest, ChecksPaddedRowAgainstRegisterBudget) {
  // The model charges one 32-bit register per BF16 element. The padded
  // width is 2048, exactly 40% of 5120.
  for (int64_t limit : {5119, 5120}) {
    SCOPED_TRACE(limit);
    device_info_.set_registers_per_block_limit(limit);
    auto module = ParseCall("bf16", "7,1025", "7,17", "7,17");
    const auto* topk = module->entry_computation()->root_instruction();
    EXPECT_EQ(IsTritonTopKCandidate(*topk, device_info_), limit == 5120);
  }
}

TEST_F(TopKRewriterTritonTest, RejectsMissingComparator) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule topk
ENTRY main {
  x = f32[4] parameter(0)
  ROOT topk = (f32[2], s32[2]) custom-call(x), custom_call_target="TopK"
})"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_triton_topk(true);
  EXPECT_FALSE(IsTritonTopKCandidate(
      *module->entry_computation()->root_instruction(), device_info_));
}

TEST_F(TopKRewriterTritonTest, OnlyRocmReservesCandidatesWithTheFlag) {
  for (const auto& device : {TestGpuDeviceInfo::AMDMI300DeviceInfo(),
                             TestGpuDeviceInfo::AMDMI350DeviceInfo(),
                             TestGpuDeviceInfo::RTXA6000DeviceInfo()}) {
    device_info_ = device;
    const bool rocm = device_info_.gpu_compute_capability().IsRocm();
    for (const char* type : {"f32", "bf16"}) {
      SCOPED_TRACE(type);
      SCOPED_TRACE(rocm);
      auto module = ParseCall(type, "7,1025", "7,17", "7,17");
      const auto* topk = module->entry_computation()->root_instruction();
      EXPECT_EQ(IsTritonTopKCandidate(*topk, device_info_), rocm);
    }
  }
}

TEST_F(TopKRewriterTritonTest, NotACandidateWithoutTheFlag) {
  std::unique_ptr<HloModule> module = ParseTopK(512, 1000, 8, /*enable=*/false);
  EXPECT_FALSE(IsTritonTopKCandidate(
      *module->entry_computation()->root_instruction(), device_info_));
}

TEST_F(TopKRewriterTritonTest, PartialOrderTopKIsNotACandidate) {
  std::unique_ptr<HloModule> module = ParseTopK(
      512, 1000, 8, /*enable=*/true, "{1,0}", R"({order = \"PARTIAL\"})");
  EXPECT_FALSE(IsTritonTopKCandidate(
      *module->entry_computation()->root_instruction(), device_info_));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
