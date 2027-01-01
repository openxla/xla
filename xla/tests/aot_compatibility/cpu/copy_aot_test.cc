/* Copyright 2027 The OpenXLA Authors.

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

// AOT compatibility of CopyThunk, on CPU.

#include <memory>
#include <utility>

#include "absl/strings/string_view.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/tests/aot_compatibility/cpu/cpu_aot_test_lib.h"
#include "xla/tests/aot_compatibility/test_lib.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/test.h"

namespace xla::aot_compatibility {
namespace {

using ::testing::ValuesIn;

constexpr absl::string_view kTargetBase = "copy_aot_test";

class CopyAotTest : public CpuAotCompatibilityTest,
                    public ::testing::WithParamInterface<AotTestParam> {
 public:
  CopyAotTest() : CpuAotCompatibilityTest(GetParam()) {}
};

TEST_P(CopyAotTest, Copy) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule test
    ENTRY main {
      p = f32[4]{0} parameter(0)
      ROOT c = f32[4]{0} copy(p)
    }
  )hlo";
  Literal p = LiteralUtil::CreateR1<float>({1, 2, 3, 4});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kHlo, GetModuleConfigForTest()));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&p}));
  LiteralTestUtil::ExpectR1Equal<float>({1, 2, 3, 4}, result);
}

INSTANTIATE_TEST_SUITE_P(BackwardsCompatibility, CopyAotTest,
                         ValuesIn(CpuBackwardsCompatibilityParams(kTargetBase)),
                         AotTestParamName);
INSTANTIATE_TEST_SUITE_P(GoldenFileVerification, CopyAotTest,
                         ValuesIn(CpuGoldenFileVerificationParams(kTargetBase)),
                         AotTestParamName);

}  // namespace
}  // namespace xla::aot_compatibility
