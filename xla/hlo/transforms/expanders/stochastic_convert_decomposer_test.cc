/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/hlo/transforms/expanders/stochastic_convert_decomposer.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/types.h"

namespace xla {
namespace {

namespace op = xla::testing::opcode_matchers;
using StochasticConvertDecomposerTest = HloHardwareIndependentTestBase;
using ::testing::HasSubstr;

TEST_F(StochasticConvertDecomposerTest, DecomposeStochasticConvertF32ToS32) {
  const std::string module_str = R"(
HloModule module

ENTRY entry {
  %arg_param.1 = f32[65536]{0} parameter(0)
  %random_param.2 = u32[65536]{0} parameter(1)
  ROOT %stochastic-convert.3 = s32[65536]{0} stochastic-convert(f32[65536]{0} %arg_param.1, u32[65536]{0} %random_param.2)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule((module_str)));
  StochasticConvertDecomposer decomposer;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, decomposer.Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Select(op::Compare(), op::Broadcast(),
                         op::Select(op::Compare(), op::Broadcast(),
                                    op::Select(op::Compare(), op::Negate(),
                                               op::Select()))));
}

TEST_F(StochasticConvertDecomposerTest, DecomposeStochasticConvertBF16ToS8) {
  const std::string module_str = R"(
HloModule module

ENTRY entry {
  %arg_param.1 = bf16[65536]{0} parameter(0)
  %random_param.2 = u16[65536]{0} parameter(1)
  ROOT %stochastic-convert.3 = s8[65536]{0} stochastic-convert(bf16[65536]{0} %arg_param.1, u16[65536]{0} %random_param.2)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule((module_str)));
  StochasticConvertDecomposer decomposer;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, decomposer.Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Select(op::Compare(), op::Broadcast(),
                         op::Select(op::Compare(), op::Broadcast(),
                                    op::Select(op::Compare(), op::Negate(),
                                               op::Select()))));
}

TEST_F(StochasticConvertDecomposerTest, WrongRandomBitWidth) {
  const std::string module_str = R"(
HloModule module

ENTRY entry {
  %arg_param.1 = bf16[65536]{0} parameter(0)
  %random_param.2 = u32[65536]{0} parameter(1)
  ROOT %stochastic-convert.3 = s32[65536]{0} stochastic-convert(bf16[65536]{0} %arg_param.1, u32[65536]{0} %random_param.2)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule((module_str)));
  StochasticConvertDecomposer decomposer;

  auto result = decomposer.Run(module.get());
  EXPECT_NE(absl::OkStatus(), result.status());
  EXPECT_THAT(result.status().message(), HasSubstr("have same bits"));
}

TEST_F(StochasticConvertDecomposerTest, WrongRandomType) {
  const std::string module_str = R"(
HloModule module

ENTRY entry {
  %arg_param.1 = f32[65536]{0} parameter(0)
  %random_param.2 = s32[65536]{0} parameter(1)
  ROOT %stochastic-convert.3 = s32[65536]{0} stochastic-convert(f32[65536]{0} %arg_param.1, s32[65536]{0} %random_param.2)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule((module_str)));
  StochasticConvertDecomposer decomposer;

  auto result = decomposer.Run(module.get());
  EXPECT_NE(absl::OkStatus(), result.status());
  EXPECT_THAT(result.status().message(),
              HasSubstr("must be unsigned integers"));
}

TEST_F(StochasticConvertDecomposerTest, NarrowFloatF4E2M1FNToS32) {
  const std::string module_str = R"(
HloModule module

ENTRY entry {
  x = f4e2m1fn[4]{0} parameter(0)
  r = u4[4]{0} parameter(1)
  ROOT sc = s32[4]{0} stochastic-convert(x, r)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(module_str));
  StochasticConvertDecomposer decomposer;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, decomposer.Run(module.get()));
  EXPECT_TRUE(changed);

  Literal x = LiteralUtil::CreateR1<tsl::float4_e2m1fn>(
      {tsl::float4_e2m1fn(6.0f), tsl::float4_e2m1fn(-6.0f),
       tsl::float4_e2m1fn(1.5f), tsl::float4_e2m1fn(0.5f)});
  Literal r = LiteralUtil::CreateR1<u4>({u4(4), u4(4), u4(4), u4(4)});
  HloEvaluator evaluator;
  TF_ASSERT_OK_AND_ASSIGN(Literal result,
                          evaluator.Evaluate(*module, {&x, &r}));
  EXPECT_EQ(result, LiteralUtil::CreateR1<int32_t>({6, -6, 2, 1}));
}

TEST_F(StochasticConvertDecomposerTest, NarrowFloatF8TypesToS8) {
  auto eval_f8 = [&](const std::string& fty, const Literal& x,
                     const Literal& r) -> Literal {
    const std::string module_str = absl::StrCat(R"(
HloModule module

ENTRY entry {
  x = )",
                                                fty, R"([4]{0} parameter(0)
  r = u8[4]{0} parameter(1)
  ROOT sc = s8[4]{0} stochastic-convert(x, r)
}
)");
    auto module = ParseAndReturnVerifiedModule(module_str).value();
    StochasticConvertDecomposer decomposer;
    EXPECT_TRUE(decomposer.Run(module.get()).value());
    HloEvaluator evaluator;
    return evaluator.Evaluate(*module, {&x, &r}).value();
  };

  Literal r0 = LiteralUtil::CreateR1<uint8_t>({0, 0, 0, 0});
  Literal r254 = LiteralUtil::CreateR1<uint8_t>({254, 254, 254, 254});

  EXPECT_EQ(
      eval_f8("f8e4m3fnuz",
              LiteralUtil::CreateR1<tsl::float8_e4m3fnuz>(
                  {tsl::float8_e4m3fnuz(1.25f), tsl::float8_e4m3fnuz(1.5f),
                   tsl::float8_e4m3fnuz(-1.5f), tsl::float8_e4m3fnuz(0.5f)}),
              r0),
      LiteralUtil::CreateR1<int8_t>({2, 2, -2, 1}));

  EXPECT_EQ(
      eval_f8(
          "f8e4m3b11fnuz",
          LiteralUtil::CreateR1<tsl::float8_e4m3b11fnuz>(
              {tsl::float8_e4m3b11fnuz(1.25f), tsl::float8_e4m3b11fnuz(1.5f),
               tsl::float8_e4m3b11fnuz(-1.5f), tsl::float8_e4m3b11fnuz(0.5f)}),
          r0),
      LiteralUtil::CreateR1<int8_t>({2, 2, -2, 1}));

  EXPECT_EQ(eval_f8("f8e3m4",
                    LiteralUtil::CreateR1<tsl::float8_e3m4>(
                        {tsl::float8_e3m4(1.25f), tsl::float8_e3m4(1.5f),
                         tsl::float8_e3m4(-1.5f), tsl::float8_e3m4(0.5f)}),
                    r254),
            LiteralUtil::CreateR1<int8_t>({1, 1, -1, 0}));
}

}  // namespace
}  // namespace xla
