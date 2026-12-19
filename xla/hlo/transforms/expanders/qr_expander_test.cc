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

#include "xla/hlo/transforms/expanders/qr_expander.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "xla/array2d.h"
#include "xla/error_spec.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/types.h"

namespace xla {
namespace {

class QrExpanderTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<Literal> ExpandAndEvaluateHouseholderProduct(
      const Literal& a, const Literal& taus) {
    std::string hlo_text = absl::StrFormat(
        R"(
HloModule HouseholderProductTest
ENTRY main {
  a = %s parameter(0)
  taus = %s parameter(1)
  ROOT out = %s custom-call(a, taus),
      custom_call_target="ProductOfElementaryHouseholderReflectors"
}
)",
        a.shape().ToString(), taus.shape().ToString(), a.shape().ToString());
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_text));
    QrExpander expander;
    ABSL_ASSIGN_OR_RETURN(bool changed, expander.Run(module.get()));
    if (!changed) {
      return absl::InternalError(
          "QrExpander did not expand ProductOfElementaryHouseholderReflectors");
    }
    HloEvaluator evaluator;
    return evaluator.Evaluate(*module, {&a, &taus});
  }

  void RunHouseholderProductAndExpectNear(const Literal& a, const Literal& taus,
                                          const Literal& expected,
                                          ErrorSpec error_spec) {
    ASSERT_OK_AND_ASSIGN(Literal actual,
                         ExpandAndEvaluateHouseholderProduct(a, taus));
    EXPECT_TRUE(LiteralTestUtil::Near(expected, actual, error_spec));
  }
};

TEST_F(QrExpanderTest, HouseholderProductF32ZeroTauMasksOverflow) {
  constexpr float kOneThird = 1.0f / 3.0f;
  constexpr float kNegTwoThirds = -2.0f / 3.0f;
  Literal a = LiteralUtil::CreateR2<float>({{1.0f, 0.0f, 0.0f},
                                            {1.0f, 1.0f, 0.0f},
                                            {1.0f, 1e25f, 1.0f},
                                            {0.0f, 1e25f, 1e25f}});
  Literal taus = LiteralUtil::CreateR1<float>({2.0f / 3.0f, 0.0f, 0.0f});
  Literal expected =
      LiteralUtil::CreateR2<float>({{kOneThird, kNegTwoThirds, kNegTwoThirds},
                                    {kNegTwoThirds, kOneThird, kNegTwoThirds},
                                    {kNegTwoThirds, kNegTwoThirds, kOneThird},
                                    {0.0f, 0.0f, 0.0f}});
  RunHouseholderProductAndExpectNear(a, taus, expected,
                                     ErrorSpec(1e-5f, 1e-5f));
}

TEST_F(QrExpanderTest, HouseholderProductF32ZeroTauMasksInfAndNaN) {
  constexpr float kOneThird = 1.0f / 3.0f;
  constexpr float kNegTwoThirds = -2.0f / 3.0f;
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  Literal a = LiteralUtil::CreateR2<float>({{1.0f, 0.0f, 0.0f},
                                            {1.0f, 1.0f, 0.0f},
                                            {1.0f, inf, 1.0f},
                                            {0.0f, nan, -inf}});
  Literal taus = LiteralUtil::CreateR1<float>({2.0f / 3.0f, 0.0f, 0.0f});
  Literal expected =
      LiteralUtil::CreateR2<float>({{kOneThird, kNegTwoThirds, kNegTwoThirds},
                                    {kNegTwoThirds, kOneThird, kNegTwoThirds},
                                    {kNegTwoThirds, kNegTwoThirds, kOneThird},
                                    {0.0f, 0.0f, 0.0f}});
  RunHouseholderProductAndExpectNear(a, taus, expected,
                                     ErrorSpec(1e-5f, 1e-5f));
}

TEST_F(QrExpanderTest, HouseholderProductBatchedZeroTau) {
  constexpr float kOneThird = 1.0f / 3.0f;
  constexpr float kNegTwoThirds = -2.0f / 3.0f;
  Literal a = LiteralUtil::CreateR3<float>({{{1.0f, 0.0f, 0.0f},
                                             {1.0f, 1.0f, 0.0f},
                                             {1.0f, 2e38f, 1.0f},
                                             {0.0f, 2e38f, 2.0f}},
                                            {{1.0f, 0.0f, 0.0f},
                                             {1e20f, 1.0f, 0.0f},
                                             {1e20f, 1e20f, 1.0f},
                                             {1e20f, 1e20f, 1e20f}}});
  Literal taus = LiteralUtil::CreateR2<float>(
      {{2.0f / 3.0f, 0.0f, 0.4f}, {0.0f, 0.0f, 0.0f}});
  Literal expected =
      LiteralUtil::CreateR3<float>({{{kOneThird, kNegTwoThirds, -0.4f},
                                     {kNegTwoThirds, kOneThird, -0.4f},
                                     {kNegTwoThirds, kNegTwoThirds, 0.2f},
                                     {0.0f, 0.0f, -0.8f}},
                                    {{1.0f, 0.0f, 0.0f},
                                     {0.0f, 1.0f, 0.0f},
                                     {0.0f, 0.0f, 1.0f},
                                     {0.0f, 0.0f, 0.0f}}});
  RunHouseholderProductAndExpectNear(a, taus, expected,
                                     ErrorSpec(1e-5f, 1e-5f));
}

TEST_F(QrExpanderTest, HouseholderProductC64ZeroTau) {
  using C = complex64;
  constexpr float kOneThird = 1.0f / 3.0f;
  constexpr float kTwoThirds = 2.0f / 3.0f;
  Array2D<C> a({{C(1, 0), C(0, 0), C(0, 0)},
                {C(0, 1), C(1, 0), C(0, 0)},
                {C(1, 0), C(1e20f, -1e20f), C(1, 0)},
                {C(0, 0), C(1e20f, 1e20f), C(1e20f, -1e20f)}});
  Array2D<C> expected({{C(kTwoThirds, -kOneThird), C(-kOneThird, kOneThird),
                        C(-kOneThird, -kOneThird)},
                       {C(kOneThird, -kOneThird), C(kTwoThirds, -kOneThird),
                        C(kOneThird, -kOneThird)},
                       {C(-kOneThird, -kOneThird), C(-kOneThird, kOneThird),
                        C(kTwoThirds, -kOneThird)},
                       {C(0, 0), C(0, 0), C(0, 0)}});
  RunHouseholderProductAndExpectNear(
      LiteralUtil::CreateFromArray(a),
      LiteralUtil::CreateR1<C>({C(kOneThird, kOneThird), C(0, 0), C(0, 0)}),
      LiteralUtil::CreateFromArray(expected), ErrorSpec(1e-5f, 1e-5f));
}

TEST_F(QrExpanderTest, HouseholderProductF16ZeroTau) {
  Literal a = LiteralUtil::CreateR2<Eigen::half>(
      {{Eigen::half(1.0f), Eigen::half(0.0f), Eigen::half(0.0f)},
       {Eigen::half(1.0f), Eigen::half(1.0f), Eigen::half(0.0f)},
       {Eigen::half(0.0f), Eigen::half(300.0f), Eigen::half(1.0f)},
       {Eigen::half(0.0f), Eigen::half(300.0f), Eigen::half(300.0f)}});
  Literal taus = LiteralUtil::CreateR1<Eigen::half>(
      {Eigen::half(1.0f), Eigen::half(0.0f), Eigen::half(0.0f)});
  Literal expected = LiteralUtil::CreateR2<Eigen::half>(
      {{Eigen::half(0.0f), Eigen::half(-1.0f), Eigen::half(0.0f)},
       {Eigen::half(-1.0f), Eigen::half(0.0f), Eigen::half(0.0f)},
       {Eigen::half(0.0f), Eigen::half(0.0f), Eigen::half(1.0f)},
       {Eigen::half(0.0f), Eigen::half(0.0f), Eigen::half(0.0f)}});
  RunHouseholderProductAndExpectNear(a, taus, expected,
                                     ErrorSpec(1e-3f, 1e-3f));
}

TEST_F(QrExpanderTest, HouseholderProductF64ZeroTau) {
  Literal a = LiteralUtil::CreateR2<double>({{1.0, 0.0, 0.0},
                                             {1.0, 1.0, 0.0},
                                             {0.0, 1e200, 1.0},
                                             {0.0, 1e200, 1e200}});
  Literal taus = LiteralUtil::CreateR1<double>({1.0, 0.0, 0.0});
  Literal expected = LiteralUtil::CreateR2<double>(
      {{0.0, -1.0, 0.0}, {-1.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}});
  RunHouseholderProductAndExpectNear(a, taus, expected,
                                     ErrorSpec(1e-12, 1e-12));
}

TEST_F(QrExpanderTest, HouseholderProductMultiBlockZeroTau) {
  constexpr int kDim = 130;
  Array2D<float> a(kDim, kDim, 0.0f);
  std::vector<float> taus(kDim, 0.0f);

  // Inactive reflector in block 0 with values that overflow `y^T @ q_panel`
  // against the trailing block if not masked out.
  a(128, 1) = 3e38f;
  a(129, 1) = -3e38f;

  // Active reflector in trailing block (i = 128).
  a(129, 128) = 2.0f;
  taus[128] = 0.4f;

  Array2D<float> expected(kDim, kDim, 0.0f);
  for (int i = 0; i < kDim; ++i) {
    expected(i, i) = 1.0f;
  }
  expected(128, 128) = 0.6f;
  expected(128, 129) = -0.8f;
  expected(129, 128) = -0.8f;
  expected(129, 129) = -0.6f;

  RunHouseholderProductAndExpectNear(
      LiteralUtil::CreateFromArray(a), LiteralUtil::CreateR1<float>(taus),
      LiteralUtil::CreateFromArray(expected), ErrorSpec(1e-5f, 1e-5f));
}

TEST_F(QrExpanderTest, HouseholderProductFewerTausThanColumns) {
  constexpr float kOneThird = 1.0f / 3.0f;
  constexpr float kNegTwoThirds = -2.0f / 3.0f;
  Literal a = LiteralUtil::CreateR2<float>({{1.0f, 0.0f, 0.0f, 0.0f},
                                            {1.0f, 1.0f, 0.0f, 0.0f},
                                            {1.0f, 1e25f, 1.0f, 0.0f},
                                            {0.0f, 1e25f, 0.0f, 1.0f}});
  Literal taus = LiteralUtil::CreateR1<float>({2.0f / 3.0f, 0.0f});
  Literal expected = LiteralUtil::CreateR2<float>(
      {{kOneThird, kNegTwoThirds, kNegTwoThirds, 0.0f},
       {kNegTwoThirds, kOneThird, kNegTwoThirds, 0.0f},
       {kNegTwoThirds, kNegTwoThirds, kOneThird, 0.0f},
       {0.0f, 0.0f, 0.0f, 1.0f}});
  RunHouseholderProductAndExpectNear(a, taus, expected,
                                     ErrorSpec(1e-5f, 1e-5f));
}

TEST_F(QrExpanderTest, HouseholderProductPurelyImaginaryTauNotMasked) {
  using C = complex64;
  Array2D<C> a({{C(1, 0), C(0, 0), C(0, 0)},
                {C(1, 0), C(1, 0), C(0, 0)},
                {C(0, 0), C(1e20f, -1e20f), C(1, 0)}});
  // Purely imaginary tau has real == 0 but imag != 0, so column 0 must remain
  // active while column 1 (tau == 0) is masked out.
  Array2D<C> expected({{C(1, -1), C(0, -1), C(0, 0)},
                       {C(0, -1), C(1, -1), C(0, 0)},
                       {C(0, 0), C(0, 0), C(1, 0)}});
  RunHouseholderProductAndExpectNear(
      LiteralUtil::CreateFromArray(a),
      LiteralUtil::CreateR1<C>({C(0, 1), C(0, 0), C(0, 0)}),
      LiteralUtil::CreateFromArray(expected), ErrorSpec(1e-5f, 1e-5f));
}

TEST_F(QrExpanderTest, HouseholderProductNaNTauPropagates) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  Literal a =
      LiteralUtil::CreateR2<float>({{1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 0.0f}});
  Literal taus = LiteralUtil::CreateR1<float>({nan, 0.0f});
  ASSERT_OK_AND_ASSIGN(Literal actual,
                       ExpandAndEvaluateHouseholderProduct(a, taus));
  EXPECT_TRUE(std::isnan(actual.Get<float>({0, 0})));
  EXPECT_TRUE(std::isnan(actual.Get<float>({1, 0})));
}

}  // namespace
}  // namespace xla
