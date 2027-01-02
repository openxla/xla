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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <utility>

#include "xla/error_spec.h"
#include "xla/literal_util.h"
#include "xla/tests/hlo_pjrt_interpreter_reference_mixin.h"
#include "xla/tests/hlo_pjrt_test_base.h"
#include "xla/tests/test_utils.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace gpu {
namespace {

using RegressionDotTest = HloInterpreterReferenceMixin<HloTestBase>;

TEST_F(RegressionDotTest, LargeBF16Gemm) {
  const char* hlo_text = R"(
HloModule test
sum {
  a = bf16[] parameter(0)
  b = bf16[] parameter(1)
  ROOT add = bf16[] add(a, b)
}
ENTRY main {
  X = bf16[24480,64] parameter(0)
  Y = bf16[64,3072] parameter(1)
  zero = bf16[] constant(0)
  prod = bf16[24480,3072] dot(X, Y), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT R = bf16[3072] reduce(prod, zero), dimensions={0}, to_apply=sum
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  ASSERT_OK_AND_ASSIGN(auto fake_arguments, MakeFakeArguments(module.get()));

  EXPECT_TRUE(RunAndCompare(std::move(module),
                            LiteralUtil::MakePointers(fake_arguments),
                            ErrorSpec{1e-3, 1e-2}));
}

TEST_F(RegressionDotTest, NarrowFloatToF64DotsAccumulateInF64) {
  // f32 (1e25) and bf16 (1e20) products overflow f32, and 16777215^2 loses
  // mantissa precision in f32. Accumulating in f64 avoids inf and precision
  // loss for both dot and ragged_dot. Parameters prevent constant folding.
  {
    const char* hlo_text = R"(
HloModule test
ENTRY main {
  a = f32[16,16] parameter(0)
  ROOT dot = f64[16,16] dot(a, a), lhs_contracting_dims={1}, rhs_contracting_dims={0}, operand_precision={highest,highest}
}
)";
    ASSERT_OK_AND_ASSIGN(auto m1, ParseAndReturnVerifiedModule(hlo_text));
    Literal a_ovf = LiteralUtil::CreateFull<float>({16, 16}, 1e25f);
    EXPECT_TRUE(
        RunAndCompare(std::move(m1), {&a_ovf}, ErrorSpec{1e-12, 1e-12}));

    ASSERT_OK_AND_ASSIGN(auto m2, ParseAndReturnVerifiedModule(hlo_text));
    Literal a_prec = LiteralUtil::CreateFull<float>({16, 16}, 16777215.0f);
    EXPECT_TRUE(
        RunAndCompare(std::move(m2), {&a_prec}, ErrorSpec{1e-12, 1e-12}));
  }
  {
    const char* hlo_text = R"(
HloModule test
ENTRY main {
  a = bf16[16,16] parameter(0)
  ROOT dot = f64[16,16] dot(a, a), lhs_contracting_dims={1}, rhs_contracting_dims={0}, operand_precision={highest,highest}
}
)";
    ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_text));
    ASSERT_OK_AND_ASSIGN(
        Literal a_bf16,
        LiteralUtil::CreateFull<float>({16, 16}, 1e20f).Convert(BF16));
    EXPECT_TRUE(
        RunAndCompare(std::move(m), {&a_bf16}, ErrorSpec{1e-12, 1e-12}));
  }
  {
    const char* hlo_text = R"(
HloModule test
ENTRY main {
  a = f16[16,16] parameter(0)
  ROOT dot = f64[16,16] dot(a, a), lhs_contracting_dims={1}, rhs_contracting_dims={0}, operand_precision={highest,highest}
}
)";
    ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_text));
    ASSERT_OK_AND_ASSIGN(
        Literal a_f16,
        LiteralUtil::CreateFull<float>({16, 16}, 65504.0f).Convert(F16));
    EXPECT_TRUE(RunAndCompare(std::move(m), {&a_f16}, ErrorSpec{1e-12, 1e-12}));
  }
  {
    const char* hlo_text = R"(
HloModule test
ENTRY main {
  lhs = f32[16,16] parameter(0)
  rhs = f32[2,16,16] parameter(1)
  gs = s32[2] parameter(2)
  ROOT rdot = f64[16,16] ragged-dot(lhs, rhs, gs),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    lhs_ragged_dims={0}, rhs_group_dims={0}
}
)";
    ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_text));
    Literal lhs = LiteralUtil::CreateFull<float>({16, 16}, 1e25f);
    Literal rhs = LiteralUtil::CreateFull<float>({2, 16, 16}, 1e25f);
    Literal gs = LiteralUtil::CreateR1<int32_t>({8, 8});
    EXPECT_TRUE(RunAndCompare(std::move(m), {&lhs, &rhs, &gs},
                              ErrorSpec{1e-12, 1e-12}));
  }
}

}  // namespace
}  // namespace gpu
}  // namespace xla
