/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ============================================================================
 */
#include "xla/backends/gpu/codegen/emitters/concatenate.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/codegen/emitters/concatenate_kernel_emitter.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

class ConcatenateFusionTest : public HloHardwareIndependentTestBase {
 protected:
  ConcatenateFusionTest()
      : device_info_(TestGpuDeviceInfo::B200SXMDeviceInfo()) {
    device_info_.set_compile_time_toolkit_version(
        se::SemanticVersion(12, 9, 0));
  }

  DebugOptions GetDebugOptionsForTest() const override {
    auto debug_options = GetDebugOptionsFromFlags();
    debug_options.set_xla_gpu_experimental_max_unroll_factor(32);
    return debug_options;
  }

  se::DeviceDescription device_info_;
};

TEST_F(ConcatenateFusionTest, PropagatesUnrollFactorToCompilationPipeline) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[1024000] parameter(0)
      p1 = bf16[1024000] parameter(1)
      ROOT result = bf16[2048000] concatenate(p0, p1), dimensions={0}
    })"));

  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  ConcatenateFusion concatenate_fusion(analysis);
  const MlirKernelEmitter& compilation_pipeline_emitter = concatenate_fusion;

  // Blackwell with CUDA 12.9 vectorizes up to 256 bits, or 16 BF16 elements.
  EXPECT_EQ(compilation_pipeline_emitter.unroll_factor(), 16);
}

TEST_F(ConcatenateFusionTest, UnrollsNonMinorConcatDimWithSizeOneOperand) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[384,1,66,32]{3,2,1,0} parameter(0)
      p1 = bf16[384,64,66,32]{3,2,1,0} parameter(1)
      p2 = bf16[384,1,66,32]{3,2,1,0} parameter(2)
      ROOT result = bf16[384,66,66,32]{3,2,1,0} concatenate(p0, p1, p2),
        dimensions={1}
    })"));

  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  ConcatenateFusion concatenate_fusion(analysis);

  // Innermost dim 32 is divisible by max_unroll (16).
  EXPECT_EQ(concatenate_fusion.unroll_factor(), 16);
}

TEST_F(ConcatenateFusionTest,
       CombinesMinorDimsAndConcatDimSizeWhenMinorDividesMaxUnroll) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[16384,4,2]{2,1,0} parameter(0)
      p1 = bf16[16384,12,2]{2,1,0} parameter(1)
      ROOT result = bf16[16384,16,2]{2,1,0} concatenate(p0, p1), dimensions={1}
    })"));

  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  ConcatenateFusion concatenate_fusion(analysis);

  // Minor dim 2 divides max_unroll (16), so slice sizes 4 * 2 = 8 and
  // 12 * 2 = 24 combine to gcd(16, 8, 24) = 8.
  EXPECT_EQ(concatenate_fusion.unroll_factor(), 8);
}

TEST_F(ConcatenateFusionTest,
       CapsUnrollAtMinorGcdWhenMinorDoesNotDivideMaxUnroll) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[16384,1,6]{2,1,0} parameter(0)
      p1 = bf16[16384,12,6]{2,1,0} parameter(1)
      ROOT result = bf16[16384,13,6]{2,1,0} concatenate(p0, p1), dimensions={1}
    })"));

  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  ConcatenateFusion concatenate_fusion(analysis);

  // Operand concat dims have gcd 1, and minor dim 6 does not divide
  // max_unroll (16), so unrolling caps at gcd(16, 6) = 2 to keep accesses
  // aligned to minor dim boundaries.
  EXPECT_EQ(concatenate_fusion.unroll_factor(), 2);
}

TEST_F(ConcatenateFusionTest, NeverReducesBelowOperandConcatDimGcd) {
  // Odd minor dim 3 has minor gcd 1, but operand concat dims (4, 64) have
  // gcd 4, so unrolling stays at 4 instead of regressing to 1.
  ASSERT_OK_AND_ASSIGN(auto rgb_module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[16384,4,3]{2,1,0} parameter(0)
      p1 = bf16[16384,64,3]{2,1,0} parameter(1)
      ROOT result = bf16[16384,68,3]{2,1,0} concatenate(p0, p1), dimensions={1}
    })"));
  HloFusionAnalysis rgb_analysis = HloFusionAnalysis::Create(
      *rgb_module->entry_computation()->root_instruction(), device_info_);
  EXPECT_EQ(ConcatenateFusion(rgb_analysis).unroll_factor(), 4);

  // Even non-dividing minor dim 6 has minor gcd 2, but operand concat dims
  // (4, 12) have gcd 4, so unrolling stays at 4 instead of regressing to 2.
  ASSERT_OK_AND_ASSIGN(auto minor6_module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[16384,4,6]{2,1,0} parameter(0)
      p1 = bf16[16384,12,6]{2,1,0} parameter(1)
      ROOT result = bf16[16384,16,6]{2,1,0} concatenate(p0, p1), dimensions={1}
    })"));
  HloFusionAnalysis minor6_analysis = HloFusionAnalysis::Create(
      *minor6_module->entry_computation()->root_instruction(), device_info_);
  EXPECT_EQ(ConcatenateFusion(minor6_analysis).unroll_factor(), 4);
}

TEST_F(ConcatenateFusionTest, CapsUnrollAtFirstNonDividingMinorDim) {
  // Innermost dim 66 does not divide 16, so unrolling caps at gcd(16, 66) = 2
  // instead of pulling factors from the next minor dim (32).
  ASSERT_OK_AND_ASSIGN(auto nchw_module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[384,1,32,66]{3,2,1,0} parameter(0)
      p1 = bf16[384,64,32,66]{3,2,1,0} parameter(1)
      ROOT result = bf16[384,65,32,66]{3,2,1,0} concatenate(p0, p1),
        dimensions={1}
    })"));
  HloFusionAnalysis nchw_analysis = HloFusionAnalysis::Create(
      *nchw_module->entry_computation()->root_instruction(), device_info_);
  EXPECT_EQ(ConcatenateFusion(nchw_analysis).unroll_factor(), 2);

  // Innermost dim 6 caps at gcd(16, 6) = 2, ignoring dim 2 (size 2).
  ASSERT_OK_AND_ASSIGN(auto partial_module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[16384,1,2,6]{3,2,1,0} parameter(0)
      p1 = bf16[16384,16,2,6]{3,2,1,0} parameter(1)
      ROOT result = bf16[16384,17,2,6]{3,2,1,0} concatenate(p0, p1),
        dimensions={1}
    })"));
  HloFusionAnalysis partial_analysis = HloFusionAnalysis::Create(
      *partial_module->entry_computation()->root_instruction(), device_info_);
  EXPECT_EQ(ConcatenateFusion(partial_analysis).unroll_factor(), 2);

  // Odd innermost dim 3 caps at gcd(16, 3) = 1, ignoring dim 2 (size 4).
  ASSERT_OK_AND_ASSIGN(auto odd_module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[16384,1,4,3]{3,2,1,0} parameter(0)
      p1 = bf16[16384,16,4,3]{3,2,1,0} parameter(1)
      ROOT result = bf16[16384,17,4,3]{3,2,1,0} concatenate(p0, p1),
        dimensions={1}
    })"));
  HloFusionAnalysis odd_analysis = HloFusionAnalysis::Create(
      *odd_module->entry_computation()->root_instruction(), device_info_);
  EXPECT_EQ(ConcatenateFusion(odd_analysis).unroll_factor(), 1);
}

TEST_F(ConcatenateFusionTest, CombinesDividingInnermostDimWithNextMinorDimGcd) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[16384,1,6,2]{3,2,1,0} parameter(0)
      p1 = bf16[16384,16,6,2]{3,2,1,0} parameter(1)
      ROOT result = bf16[16384,17,6,2]{3,2,1,0} concatenate(p0, p1),
        dimensions={1}
    })"));

  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  ConcatenateFusion concatenate_fusion(analysis);

  // Innermost dim 2 divides 16 (remaining 8); next dim 6 does not divide 8,
  // so unrolling caps at 2 * gcd(8, 6) = 4.
  EXPECT_EQ(concatenate_fusion.unroll_factor(), 4);
}

TEST_F(ConcatenateFusionTest, RespectsOddOperandOffsetsWithPartialMinorDim) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[65536,1,2]{2,1,0} parameter(0)
      p1 = bf16[65536,3,2]{2,1,0} parameter(1)
      ROOT result = bf16[65536,4,2]{2,1,0} concatenate(p0, p1), dimensions={1}
    })"));

  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  ConcatenateFusion concatenate_fusion(analysis);

  // Minor dim 2 divides 16, and operand sizes 1 and 3 along dim 1 give
  // slice sizes 2 and 6, so unrolling caps at gcd(16, 2, 6) = 2.
  EXPECT_EQ(concatenate_fusion.unroll_factor(), 2);
}

TEST_F(ConcatenateFusionTest, ClampsUnrollFactorOnMinorMostConcatDim) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[1024000,16]{1,0} parameter(0)
      p1 = bf16[1024000,1]{1,0} parameter(1)
      ROOT result = bf16[1024000,17]{1,0} concatenate(p0, p1), dimensions={1}
    })"));

  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  ConcatenateFusion concatenate_fusion(analysis);

  EXPECT_EQ(concatenate_fusion.unroll_factor(), 1);
}

TEST_F(ConcatenateFusionTest, UnrollsWithCustomMatchingMinorToMajorPrefix) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[32,16,1024]{0,1,2} parameter(0)
      p1 = bf16[32,1,1024]{0,1,2} parameter(1)
      ROOT result = bf16[32,17,1024]{0,1,2} concatenate(p0, p1), dimensions={1}
    })"));

  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  ConcatenateFusion concatenate_fusion(analysis);

  // Dimension 0 (size 32) is more minor than dim 1 in layout {0,1,2}.
  EXPECT_EQ(concatenate_fusion.unroll_factor(), 16);
}

TEST_F(ConcatenateFusionTest, UnrollsWhenMajorLayoutDiffersButPrefixMatches) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[16,64,16,32]{3,2,1,0} parameter(0)
      p1 = bf16[16,64,1,32]{3,2,1,0} parameter(1)
      ROOT result = bf16[16,64,17,32]{3,2,0,1} concatenate(p0, p1),
        dimensions={2}
    })"));

  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  ConcatenateFusion concatenate_fusion(analysis);

  // Prefix up to dim 2 ({3, 2}) matches even though major dims {1, 0} differ.
  EXPECT_EQ(concatenate_fusion.unroll_factor(), 16);
}

TEST_F(ConcatenateFusionTest, FallsBackWhenConcatAndLargestLayoutsDiffer) {
  ASSERT_OK_AND_ASSIGN(auto gcd_one_module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[1024,16,32]{2,1,0} parameter(0)
      p1 = bf16[1024,1,32]{2,1,0} parameter(1)
      ROOT result = bf16[1024,17,32]{1,2,0} concatenate(p0, p1), dimensions={1}
    })"));
  HloFusionAnalysis gcd_one_analysis = HloFusionAnalysis::Create(
      *gcd_one_module->entry_computation()->root_instruction(), device_info_);
  EXPECT_EQ(ConcatenateFusion(gcd_one_analysis).unroll_factor(), 1);

  // When layouts differ, fallback still uses gcd across operands' concat dim.
  ASSERT_OK_AND_ASSIGN(auto gcd_eight_module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[1024,16,32]{2,1,0} parameter(0)
      p1 = bf16[1024,8,32]{2,1,0} parameter(1)
      ROOT result = bf16[1024,24,32]{1,2,0} concatenate(p0, p1), dimensions={1}
    })"));
  HloFusionAnalysis gcd_eight_analysis = HloFusionAnalysis::Create(
      *gcd_eight_module->entry_computation()->root_instruction(), device_info_);
  EXPECT_EQ(ConcatenateFusion(gcd_eight_analysis).unroll_factor(), 8);
}

TEST_F(ConcatenateFusionTest, FallsBackWhenLaterMinorDimDiffers) {
  // Dim 3 matches first, but dim 2 vs dim 1 mismatches before reaching dim 1.
  ASSERT_OK_AND_ASSIGN(auto gcd_one_module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[32,16,64,32]{3,2,1,0} parameter(0)
      p1 = bf16[32,1,64,32]{3,2,1,0} parameter(1)
      ROOT result = bf16[32,17,64,32]{3,1,2,0} concatenate(p0, p1),
        dimensions={1}
    })"));
  HloFusionAnalysis gcd_one_analysis = HloFusionAnalysis::Create(
      *gcd_one_module->entry_computation()->root_instruction(), device_info_);
  EXPECT_EQ(ConcatenateFusion(gcd_one_analysis).unroll_factor(), 1);

  // Even when dim 3 (size 32) reaches inner_factor = 16 first, a mismatch at
  // dim 2 must fall back to operand_unroll = gcd(16, 16, 8) = 8 rather than 16.
  ASSERT_OK_AND_ASSIGN(auto gcd_eight_module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[32,16,64,32]{3,2,1,0} parameter(0)
      p1 = bf16[32,8,64,32]{3,2,1,0} parameter(1)
      ROOT result = bf16[32,24,64,32]{3,1,2,0} concatenate(p0, p1),
        dimensions={1}
    })"));
  HloFusionAnalysis gcd_eight_analysis = HloFusionAnalysis::Create(
      *gcd_eight_module->entry_computation()->root_instruction(), device_info_);
  EXPECT_EQ(ConcatenateFusion(gcd_eight_analysis).unroll_factor(), 8);
}

TEST_F(ConcatenateFusionTest, HandlesZeroSizedDimsAndSmallMaxUnroll) {
  // Dividing minor dim 2 < max_unroll (16) enters the operand loop with
  // dim_size == 0 on p0: gcd(8, 0) = 8, then p1 determines the result.
  ASSERT_OK_AND_ASSIGN(auto zero_concat_even_module,
                       ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[384,0,2]{2,1,0} parameter(0)
      p1 = bf16[384,8,2]{2,1,0} parameter(1)
      ROOT result = bf16[384,8,2]{2,1,0} concatenate(p0, p1), dimensions={1}
    })"));
  HloFusionAnalysis zero_concat_even_analysis = HloFusionAnalysis::Create(
      *zero_concat_even_module->entry_computation()->root_instruction(),
      device_info_);
  EXPECT_EQ(emitters::ConcatenateFusionKernelEmitter::GetValidUnrollFactor(
                zero_concat_even_analysis.fusion_spec(), 16),
            16);
  EXPECT_EQ(emitters::ConcatenateFusionKernelEmitter::GetValidUnrollFactor(
                zero_concat_even_analysis.fusion_spec(), 1),
            1);
  EXPECT_EQ(emitters::ConcatenateFusionKernelEmitter::GetValidUnrollFactor(
                zero_concat_even_analysis.fusion_spec(), 0),
            0);

  ASSERT_OK_AND_ASSIGN(auto zero_concat_odd_module,
                       ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[384,0,2]{2,1,0} parameter(0)
      p1 = bf16[384,3,2]{2,1,0} parameter(1)
      ROOT result = bf16[384,3,2]{2,1,0} concatenate(p0, p1), dimensions={1}
    })"));
  HloFusionAnalysis zero_concat_odd_analysis = HloFusionAnalysis::Create(
      *zero_concat_odd_module->entry_computation()->root_instruction(),
      device_info_);
  EXPECT_EQ(emitters::ConcatenateFusionKernelEmitter::GetValidUnrollFactor(
                zero_concat_odd_analysis.fusion_spec(), 16),
            2);

  ASSERT_OK_AND_ASSIGN(auto zero_minor_module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[384,2,0]{2,1,0} parameter(0)
      p1 = bf16[384,1,0]{2,1,0} parameter(1)
      ROOT result = bf16[384,3,0]{2,1,0} concatenate(p0, p1), dimensions={1}
    })"));
  HloFusionAnalysis zero_minor_analysis = HloFusionAnalysis::Create(
      *zero_minor_module->entry_computation()->root_instruction(),
      device_info_);
  EXPECT_EQ(emitters::ConcatenateFusionKernelEmitter::GetValidUnrollFactor(
                zero_minor_analysis.fusion_spec(), 16),
            1);
}

TEST_F(ConcatenateFusionTest, DoesNotOverflowOnHugeMinorDims) {
  // Product of minor dims (10^8 * 10^8 * 2 = 2 * 10^16) overflows 32-bit int
  // while staying within valid int64_t bit-size shape bounds.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = bf16[1,1,100000000,100000000,2]{4,3,2,1,0} parameter(0)
      p1 = bf16[1,3,100000000,100000000,2]{4,3,2,1,0} parameter(1)
      ROOT result = bf16[1,4,100000000,100000000,2]{4,3,2,1,0}
        concatenate(p0, p1), dimensions={1}
    })"));
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(
      *module->entry_computation()->root_instruction(), device_info_);
  // Innermost dim 2 divides 16 (remaining 8); next dim 10^8 is divisible by 8
  // (2 * gcd(8, 10^8) = 16) without integer overflow.
  EXPECT_EQ(emitters::ConcatenateFusionKernelEmitter::GetValidUnrollFactor(
                analysis.fusion_spec(), 16),
            16);
}

}  // namespace
}  // namespace xla::gpu
