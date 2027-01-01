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

// AOT compatibility of SortThunk, on CPU.

#include <cstdint>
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

constexpr absl::string_view kTargetBase = "sort_aot_test";

class SortAotTest : public CpuAotCompatibilityTest,
                    public ::testing::WithParamInterface<AotTestParam> {
 public:
  SortAotTest() : CpuAotCompatibilityTest(GetParam()) {}
};

// Sorts a 2D input along dimension 1 with `is_stable=true` so every field of
// SortThunkProto is non-default.
TEST_P(SortAotTest, Sort) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule test
    compare {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      ROOT cmp = pred[] compare(p0, p1), direction=LT
    }
    ENTRY main {
      p = s32[2,4] parameter(0)
      ROOT s = s32[2,4] sort(p), dimensions={1}, is_stable=true,
          to_apply=compare
    }
  )hlo";
  Literal p = LiteralUtil::CreateR2<int32_t>({{3, 1, 4, 2}, {8, 5, 7, 6}});
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(kHlo, GetModuleConfigForTest()));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&p}));
  LiteralTestUtil::ExpectR2Equal<int32_t>({{1, 2, 3, 4}, {5, 6, 7, 8}}, result);
}

INSTANTIATE_TEST_SUITE_P(BackwardsCompatibility, SortAotTest,
                         ValuesIn(CpuBackwardsCompatibilityParams(kTargetBase)),
                         AotTestParamName);
INSTANTIATE_TEST_SUITE_P(GoldenFileVerification, SortAotTest,
                         ValuesIn(CpuGoldenFileVerificationParams(kTargetBase)),
                         AotTestParamName);

}  // namespace
}  // namespace xla::aot_compatibility
