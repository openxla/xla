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

TEST_F(RegressionDotTest, SmallMixedTypeDots) {
  for (const char* hlo_text : {
           R"(
HloModule test
ENTRY main {
  a = s32[2,2] parameter(0)
  b = s32[2,2] parameter(1)
  ROOT dot = f32[2,2] dot(a, b), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)",
           R"(
HloModule test
ENTRY main {
  a = s8[4,4] parameter(0)
  b = s8[4,4] parameter(1)
  ROOT dot = f32[4,4] dot(a, b), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)",
           R"(
HloModule test
ENTRY main {
  a = u8[4,4] parameter(0)
  b = u8[4,4] parameter(1)
  ROOT dot = f32[4,4] dot(a, b), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)",
           R"(
HloModule test
ENTRY main {
  a = pred[4,4] parameter(0)
  b = pred[4,4] parameter(1)
  ROOT dot = f32[4,4] dot(a, b), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)",
       }) {
    EXPECT_TRUE(RunAndCompare(hlo_text, ErrorSpec{1e-4, 1e-4})) << hlo_text;
  }

  // 300 * 300 = 90000 overflows f16; multiplying in the f32 accumulator avoids
  // producing inf when lowered through the loop emitter. Parameters prevent
  // constant folding.
  const char* f16_to_f32_hlo = R"(
HloModule test
ENTRY main {
  a = f16[4,4] parameter(0)
  ROOT dot = f32[4,4] dot(a, a), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)";
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options()
      .set_xla_gpu_experimental_disable_binary_libraries(true);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(f16_to_f32_hlo, config));
  ASSERT_OK_AND_ASSIGN(
      Literal a_f16,
      LiteralUtil::CreateFull<float>({4, 4}, 300.0f).Convert(F16));
  EXPECT_TRUE(
      RunAndCompare(std::move(module), {&a_f16}, ErrorSpec{1e-4, 1e-4}));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
