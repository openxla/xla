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

#include "xla/backends/gpu/hlo/transforms/cublas_prologue_scale_hoister.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/service/pattern_matcher.h"

namespace xla {
namespace gpu {
namespace {

namespace m = ::xla::match;

class CublasPrologueScaleHoisterTest : public HloHardwareIndependentTestBase {};

TEST_F(CublasPrologueScaleHoisterTest,
       HoistsOProj1DScaleIntoS8ConvertPrologue) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,8192]{1,0} parameter(0)
  ROOT c = bf16[8192,8192]{1,0} convert(p0)
}

epilogue_scale {
  p0 = bf16[8192,4096]{0,1} parameter(0)
  bc = bf16[4096,8192]{1,0} bitcast(p0)
  p1 = bf16[8192]{0} parameter(1)
  bcast = bf16[4096,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = bf16[4096,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = s8[8192,8192]{1,0} parameter(0)
  act = bf16[4096,8192]{1,0} parameter(1)
  scale = bf16[8192]{0} parameter(2)
  w_bf16 = bf16[8192,8192]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (bf16[8192,4096]{0,1}, s8[1024]{0}) custom-call(w_bf16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[8192,4096]{0,1} get-tuple-element(gemm), index=0
  ROOT out = bf16[4096,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(true));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              GmockMatch(m::Bitcast(m::GetTupleElement(
                  m::CustomCall(m::Fusion(m::Parameter(0), m::Parameter(2)),
                                m::Parameter(1)),
                  0))));
  const HloInstruction* prologue = root->operand(0)->operand(0)->operand(0);
  const HloInstruction* bcast = nullptr;
  EXPECT_THAT(prologue->fused_expression_root(),
              GmockMatch(m::Multiply(m::Convert(m::Parameter(0)),
                                     m::Broadcast(&bcast, m::Parameter(1)))));
  ASSERT_NE(bcast, nullptr);
  EXPECT_THAT(bcast->dimensions(), ::testing::ElementsAre(1));
}

TEST_F(CublasPrologueScaleHoisterTest, HoistsQkv2DScaleThroughBitcastChain) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,12288]{1,0} parameter(0)
  ROOT c = bf16[8192,12288]{1,0} convert(p0)
}

epilogue_scale {
  p0 = bf16[4096,48,256]{2,1,0} parameter(0)
  p1 = bf16[48,256]{1,0} parameter(1)
  bcast = bf16[4096,48,256]{2,1,0} broadcast(p1), dimensions={1,2}
  ROOT mul = bf16[4096,48,256]{2,1,0} multiply(p0, bcast)
}

ENTRY main {
  w = s8[8192,12288]{1,0} parameter(0)
  act = bf16[4096,8192]{1,0} parameter(1)
  scale = bf16[48,256]{1,0} parameter(2)
  w_bf16 = bf16[8192,12288]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (bf16[12288,4096]{0,1}, s8[1024]{0}) custom-call(w_bf16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[12288,4096]{0,1} get-tuple-element(gemm), index=0
  bc0 = bf16[4096,12288]{1,0} bitcast(gte)
  bc1 = bf16[4096,48,256]{2,1,0} bitcast(bc0)
  ROOT out = bf16[4096,48,256]{2,1,0} fusion(bc1, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(true));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      root,
      GmockMatch(m::Bitcast(m::Bitcast(m::GetTupleElement(
          m::CustomCall(m::Fusion(m::Parameter(0), m::Bitcast(m::Parameter(2))),
                        m::Parameter(1)),
          0)))));
}

TEST_F(CublasPrologueScaleHoisterTest, DoesNotHoistWithNonDefaultEpilogue) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,8192]{1,0} parameter(0)
  ROOT c = bf16[8192,8192]{1,0} convert(p0)
}

epilogue_scale {
  p0 = bf16[8192,4096]{0,1} parameter(0)
  bc = bf16[4096,8192]{1,0} bitcast(p0)
  p1 = bf16[8192]{0} parameter(1)
  bcast = bf16[4096,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = bf16[4096,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = s8[8192,8192]{1,0} parameter(0)
  act = bf16[4096,8192]{1,0} parameter(1)
  scale = bf16[8192]{0} parameter(2)
  w_bf16 = bf16[8192,8192]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (bf16[8192,4096]{0,1}, s8[1024]{0}) custom-call(w_bf16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"RELU",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[8192,4096]{0,1} get-tuple-element(gemm), index=0
  ROOT out = bf16[4096,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasPrologueScaleHoisterTest, DoesNotHoistWhenTransposedScaleLayout) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,12288]{1,0} parameter(0)
  ROOT c = bf16[8192,12288]{1,0} convert(p0)
}

epilogue_scale {
  p0 = bf16[4096,48,256]{2,1,0} parameter(0)
  p1 = bf16[48,256]{0,1} parameter(1)
  bcast = bf16[4096,48,256]{2,1,0} broadcast(p1), dimensions={1,2}
  ROOT mul = bf16[4096,48,256]{2,1,0} multiply(p0, bcast)
}

ENTRY main {
  w = s8[8192,12288]{1,0} parameter(0)
  act = bf16[4096,8192]{1,0} parameter(1)
  scale = bf16[48,256]{0,1} parameter(2)
  w_bf16 = bf16[8192,12288]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (bf16[12288,4096]{0,1}, s8[1024]{0}) custom-call(w_bf16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[12288,4096]{0,1} get-tuple-element(gemm), index=0
  bc0 = bf16[4096,12288]{1,0} bitcast(gte)
  bc1 = bf16[4096,48,256]{2,1,0} bitcast(bc0)
  ROOT out = bf16[4096,48,256]{2,1,0} fusion(bc1, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasPrologueScaleHoisterTest, DoesNotHoistWithoutWideningPrologue) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

epilogue_scale {
  p0 = bf16[8192,4096]{0,1} parameter(0)
  bc = bf16[4096,8192]{1,0} bitcast(p0)
  p1 = bf16[8192]{0} parameter(1)
  bcast = bf16[4096,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = bf16[4096,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = bf16[8192,8192]{1,0} parameter(0)
  act = bf16[4096,8192]{1,0} parameter(1)
  scale = bf16[8192]{0} parameter(2)
  gemm = (bf16[8192,4096]{0,1}, s8[1024]{0}) custom-call(w, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[8192,4096]{0,1} get-tuple-element(gemm), index=0
  ROOT out = bf16[4096,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasPrologueScaleHoisterTest, DoesNotHoistWhenBetaNonZero) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,8192]{1,0} parameter(0)
  ROOT c = bf16[8192,8192]{1,0} convert(p0)
}

epilogue_scale {
  p0 = bf16[8192,4096]{0,1} parameter(0)
  bc = bf16[4096,8192]{1,0} bitcast(p0)
  p1 = bf16[8192]{0} parameter(1)
  bcast = bf16[4096,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = bf16[4096,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = s8[8192,8192]{1,0} parameter(0)
  act = bf16[4096,8192]{1,0} parameter(1)
  scale = bf16[8192]{0} parameter(2)
  w_bf16 = bf16[8192,8192]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (bf16[8192,4096]{0,1}, s8[1024]{0}) custom-call(w_bf16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":1,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[8192,4096]{0,1} get-tuple-element(gemm), index=0
  ROOT out = bf16[4096,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasPrologueScaleHoisterTest, DoesNotHoistWithHighestPrecision) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,8192]{1,0} parameter(0)
  ROOT c = bf16[8192,8192]{1,0} convert(p0)
}

epilogue_scale {
  p0 = bf16[8192,4096]{0,1} parameter(0)
  bc = bf16[4096,8192]{1,0} bitcast(p0)
  p1 = bf16[8192]{0} parameter(1)
  bcast = bf16[4096,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = bf16[4096,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = s8[8192,8192]{1,0} parameter(0)
  act = bf16[4096,8192]{1,0} parameter(1)
  scale = bf16[8192]{0} parameter(2)
  w_bf16 = bf16[8192,8192]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (bf16[8192,4096]{0,1}, s8[1024]{0}) custom-call(w_bf16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["HIGHEST","DEFAULT"]}
      }}
  gte = bf16[8192,4096]{0,1} get-tuple-element(gemm), index=0
  ROOT out = bf16[4096,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasPrologueScaleHoisterTest, DoesNotHoistF16) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,8192]{1,0} parameter(0)
  ROOT c = f16[8192,8192]{1,0} convert(p0)
}

epilogue_scale {
  p0 = f16[8192,4096]{0,1} parameter(0)
  bc = f16[4096,8192]{1,0} bitcast(p0)
  p1 = f16[8192]{0} parameter(1)
  bcast = f16[4096,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = f16[4096,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = s8[8192,8192]{1,0} parameter(0)
  act = f16[4096,8192]{1,0} parameter(1)
  scale = f16[8192]{0} parameter(2)
  w_f16 = f16[8192,8192]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (f16[8192,4096]{0,1}, s8[1024]{0}) custom-call(w_f16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = f16[8192,4096]{0,1} get-tuple-element(gemm), index=0
  ROOT out = f16[4096,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  module->mutable_config().mutable_debug_options().set_xla_enable_fast_math(
      true);
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasPrologueScaleHoisterTest, DoesNotHoistF32WithoutFastMath) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = bf16[8192,8192]{1,0} parameter(0)
  ROOT c = f32[8192,8192]{1,0} convert(p0)
}

epilogue_scale {
  p0 = f32[8192,4096]{0,1} parameter(0)
  bc = f32[4096,8192]{1,0} bitcast(p0)
  p1 = f32[8192]{0} parameter(1)
  bcast = f32[4096,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = f32[4096,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = bf16[8192,8192]{1,0} parameter(0)
  act = f32[4096,8192]{1,0} parameter(1)
  scale = f32[8192]{0} parameter(2)
  w_f32 = f32[8192,8192]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (f32[8192,4096]{0,1}, s8[1024]{0}) custom-call(w_f32, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = f32[8192,4096]{0,1} get-tuple-element(gemm), index=0
  ROOT out = f32[4096,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));

  module->mutable_config().mutable_debug_options().set_xla_enable_fast_math(
      true);
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CublasPrologueScaleHoisterTest, DoesNotHoistWhenLhsEqualsRhs) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,8192]{1,0} parameter(0)
  ROOT c = bf16[8192,8192]{1,0} convert(p0)
}

epilogue_scale {
  p0 = bf16[8192,8192]{0,1} parameter(0)
  bc = bf16[8192,8192]{1,0} bitcast(p0)
  p1 = bf16[8192]{0} parameter(1)
  bcast = bf16[8192,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = bf16[8192,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = s8[8192,8192]{1,0} parameter(0)
  scale = bf16[8192]{0} parameter(1)
  w_bf16 = bf16[8192,8192]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (bf16[8192,8192]{0,1}, s8[1024]{0}) custom-call(w_bf16, w_bf16),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[8192,8192]{0,1} get-tuple-element(gemm), index=0
  ROOT out = bf16[8192,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasPrologueScaleHoisterTest, DoesNotHoistWhenPrologueIsRoot) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,8192]{1,0} parameter(0)
  ROOT c = bf16[8192,8192]{1,0} convert(p0)
}

epilogue_scale {
  p0 = bf16[8192,4096]{0,1} parameter(0)
  bc = bf16[4096,8192]{1,0} bitcast(p0)
  p1 = bf16[8192]{0} parameter(1)
  bcast = bf16[4096,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = bf16[4096,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = s8[8192,8192]{1,0} parameter(0)
  act = bf16[4096,8192]{1,0} parameter(1)
  scale = bf16[8192]{0} parameter(2)
  ROOT w_bf16 = bf16[8192,8192]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (bf16[8192,4096]{0,1}, s8[1024]{0}) custom-call(w_bf16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[8192,4096]{0,1} get-tuple-element(gemm), index=0
  out = bf16[4096,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasPrologueScaleHoisterTest, HoistsScaleIntoBareS8ConvertPrologue) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

epilogue_scale {
  p0 = bf16[8192,4096]{0,1} parameter(0)
  bc = bf16[4096,8192]{1,0} bitcast(p0)
  p1 = bf16[8192]{0} parameter(1)
  bcast = bf16[4096,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = bf16[4096,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = s8[8192,8192]{1,0} parameter(0)
  act = bf16[4096,8192]{1,0} parameter(1)
  scale = bf16[8192]{0} parameter(2)
  w_bf16 = bf16[8192,8192]{1,0} convert(w)
  gemm = (bf16[8192,4096]{0,1}, s8[1024]{0}) custom-call(w_bf16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[8192,4096]{0,1} get-tuple-element(gemm), index=0
  ROOT out = bf16[4096,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  ASSERT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(true));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              GmockMatch(m::Bitcast(m::GetTupleElement(
                  m::CustomCall(m::Fusion(m::Parameter(0), m::Parameter(2)),
                                m::Parameter(1)),
                  0))));
}

TEST_F(CublasPrologueScaleHoisterTest,
       DoesNotHoistWithOutOfRangeContractingDimensions) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,8192]{1,0} parameter(0)
  ROOT c = bf16[8192,8192]{1,0} convert(p0)
}

epilogue_scale {
  p0 = bf16[8192,4096]{0,1} parameter(0)
  bc = bf16[4096,8192]{1,0} bitcast(p0)
  p1 = bf16[8192]{0} parameter(1)
  bcast = bf16[4096,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = bf16[4096,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = s8[8192,8192]{1,0} parameter(0)
  act = bf16[4096,8192]{1,0} parameter(1)
  scale = bf16[8192]{0} parameter(2)
  w_bf16 = bf16[8192,8192]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (bf16[8192,4096]{0,1}, s8[1024]{0}) custom-call(w_bf16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["2"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[8192,4096]{0,1} get-tuple-element(gemm), index=0
  ROOT out = bf16[4096,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasPrologueScaleHoisterTest,
       DoesNotHoistWithTiledEpilogueBitcastLayout) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,8192]{1,0} parameter(0)
  ROOT c = bf16[8192,8192]{1,0} convert(p0)
}

epilogue_scale {
  p0 = bf16[8192,4096]{0,1} parameter(0)
  bc = bf16[4096,8192]{1,0:T(8,128)} bitcast(p0)
  p1 = bf16[8192]{0} parameter(1)
  bcast = bf16[4096,8192]{1,0:T(8,128)} broadcast(p1), dimensions={1}
  ROOT mul = bf16[4096,8192]{1,0:T(8,128)} multiply(bc, bcast)
}

ENTRY main {
  w = s8[8192,8192]{1,0} parameter(0)
  act = bf16[4096,8192]{1,0} parameter(1)
  scale = bf16[8192]{0} parameter(2)
  w_bf16 = bf16[8192,8192]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (bf16[8192,4096]{0,1}, s8[1024]{0}) custom-call(w_bf16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[8192,4096]{0,1} get-tuple-element(gemm), index=0
  ROOT out = bf16[4096,8192]{1,0:T(8,128)} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasPrologueScaleHoisterTest, DoesNotHoistWithZeroSizedDimension) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,8192]{1,0} parameter(0)
  ROOT c = bf16[8192,8192]{1,0} convert(p0)
}

epilogue_scale {
  p0 = bf16[8192,0]{0,1} parameter(0)
  bc = bf16[0,8192]{1,0} bitcast(p0)
  p1 = bf16[8192]{0} parameter(1)
  bcast = bf16[0,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = bf16[0,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = s8[8192,8192]{1,0} parameter(0)
  act = bf16[0,8192]{1,0} parameter(1)
  scale = bf16[8192]{0} parameter(2)
  w_bf16 = bf16[8192,8192]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert
  gemm = (bf16[8192,0]{0,1}, s8[1024]{0}) custom-call(w_bf16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[8192,0]{0,1} get-tuple-element(gemm), index=0
  ROOT out = bf16[0,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasPrologueScaleHoisterTest,
       DoesNotHoistPrologueWithCustomFusionBackendConfig) {
  constexpr absl::string_view kModuleStr = R"(
HloModule test

wrapped_convert {
  p0 = s8[8192,8192]{1,0} parameter(0)
  ROOT c = bf16[8192,8192]{1,0} convert(p0)
}

epilogue_scale {
  p0 = bf16[8192,4096]{0,1} parameter(0)
  bc = bf16[4096,8192]{1,0} bitcast(p0)
  p1 = bf16[8192]{0} parameter(1)
  bcast = bf16[4096,8192]{1,0} broadcast(p1), dimensions={1}
  ROOT mul = bf16[4096,8192]{1,0} multiply(bc, bcast)
}

ENTRY main {
  w = s8[8192,8192]{1,0} parameter(0)
  act = bf16[4096,8192]{1,0} parameter(1)
  scale = bf16[8192]{0} parameter(2)
  w_bf16 = bf16[8192,8192]{1,0} fusion(w), kind=kLoop, calls=wrapped_convert,
      backend_config={"fusion_backend_config":{"kind":"__cudnn$fusion"}}
  gemm = (bf16[8192,4096]{0,1}, s8[1024]{0}) custom-call(w_bf16, act),
      custom_call_target="__cublas$lt$matmul",
      backend_config={"gemm_backend_config":{
        "alpha_real":1,"alpha_imag":0,"beta":0,"epilogue":"DEFAULT",
        "dot_dimension_numbers":{"lhs_contracting_dimensions":["0"],"rhs_contracting_dimensions":["1"]},
        "precision_config":{"algorithm":"ALG_UNSET","operand_precision":["DEFAULT","DEFAULT"]}
      }}
  gte = bf16[8192,4096]{0,1} get-tuple-element(gemm), index=0
  ROOT out = bf16[4096,8192]{1,0} fusion(gte, scale), kind=kLoop, calls=epilogue_scale
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  EXPECT_THAT(CublasPrologueScaleHoister().Run(module.get()),
              absl_testing::IsOkAndHolds(false));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
