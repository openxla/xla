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

#include "xla/backends/gpu/hlo/utils/hlo_utils.h"

#include <gtest/gtest.h>

#include <memory>

#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::gpu {
namespace {

class HloUtilsTest : public HloHardwareIndependentTestBase {};

TEST_F(HloUtilsTest, EmitsNoThunks) {
  const char* hlo = R"(
HloModule module

ENTRY entry {
  p0 = f32[4] parameter(0)
  c0 = f32[] constant(1)
  bitcast0 = f32[2,2] bitcast(p0)
  tuple0 = (f32[4], f32[]) tuple(p0, c0)
  gte0 = f32[4] get-tuple-element(tuple0), index=0
  token0 = token[] after-all()
  dep0 = f32[4] add-dependency(gte0, token0)
  alloc0 = f32[4] custom-call(), custom_call_target="AllocateBuffer"
  pid0 = u32[] partition-id()
  rid0 = u32[] replica-id()
  copy0 = f32[4] copy(dep0)
  neg0 = f32[4] negate(copy0)
  other0 = f32[4] custom-call(neg0), custom_call_target="other"
  ROOT root0 = (f32[2,2], f32[4], u32[], u32[], f32[4]) tuple(bitcast0, alloc0,
      pid0, rid0, other0)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  auto emits_no_thunks = [&](absl::string_view name) {
    return EmitsNoThunks(
        *module->entry_computation()->GetInstructionWithName(name));
  };
  EXPECT_TRUE(emits_no_thunks("p0"));
  EXPECT_TRUE(emits_no_thunks("c0"));
  EXPECT_TRUE(emits_no_thunks("bitcast0"));
  EXPECT_TRUE(emits_no_thunks("tuple0"));
  EXPECT_TRUE(emits_no_thunks("gte0"));
  EXPECT_TRUE(emits_no_thunks("token0"));
  EXPECT_TRUE(emits_no_thunks("dep0"));
  EXPECT_TRUE(emits_no_thunks("alloc0"));
  EXPECT_TRUE(emits_no_thunks("root0"));
  // partition-id and replica-id write their result with a memset.
  EXPECT_FALSE(emits_no_thunks("pid0"));
  EXPECT_FALSE(emits_no_thunks("rid0"));
  EXPECT_FALSE(emits_no_thunks("copy0"));
  EXPECT_FALSE(emits_no_thunks("neg0"));
  EXPECT_FALSE(emits_no_thunks("other0"));
}

TEST_F(HloUtilsTest, LaunchesWorkOnStream) {
  const char* hlo = R"hlo(
HloModule module

neg {
  x = f32[4] parameter(0)
  ROOT r = f32[4] negate(x)
}

cp {
  y = f32[4] parameter(0)
  ROOT c = f32[4] copy(y)
}

tr {
  z = f32[4,4]{1,0} parameter(0)
  ROOT t = f32[4,4]{0,1} copy(z)
}

lt {
  a = s32[] parameter(0)
  b = s32[] parameter(1)
  ROOT c = pred[] compare(a, b), direction=LT
}

ENTRY entry {
  p0 = f32[4] parameter(0)
  k4 = s32[4] parameter(1)
  k1 = s32[1] parameter(2)
  k0 = s32[0,4] parameter(3)
  m = f32[4,4]{1,0} parameter(4)
  fusion0 = f32[4] fusion(p0), kind=kLoop, calls=neg
  copy0 = f32[4] copy(p0)
  copyfusion0 = f32[4] fusion(fusion0), kind=kLoop, calls=cp
  transpose0 = f32[4,4]{0,1} fusion(m), kind=kLoop, calls=tr
  sort4 = s32[4] sort(k4), dimensions={0}, to_apply=lt
  sort1 = s32[1] sort(k1), dimensions={0}, to_apply=lt
  sort0 = s32[0,4] sort(k0), dimensions={1}, to_apply=lt
  token0 = token[] after-all()
  infeed0 = (f32[4], token[]) infeed(token0)
  other0 = f32[4] custom-call(p0), custom_call_target="other"
  ROOT root0 = (f32[4], f32[4], s32[4], s32[1], s32[0,4],
      (f32[4], token[]), f32[4], f32[4], f32[4,4]{0,1}) tuple(fusion0, copy0,
      sort4, sort1, sort0, infeed0, other0, copyfusion0, transpose0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));

  auto launches_work = [&](absl::string_view name) {
    return LaunchesWorkOnStream(
        *module->entry_computation()->GetInstructionWithName(name));
  };
  EXPECT_TRUE(launches_work("fusion0"));
  EXPECT_TRUE(launches_work("copy0"));
  EXPECT_TRUE(launches_work("sort4"));
  EXPECT_TRUE(launches_work("transpose0"));
  EXPECT_FALSE(launches_work("sort1"));
  EXPECT_FALSE(launches_work("sort0"));
  EXPECT_FALSE(launches_work("copyfusion0"));
  EXPECT_FALSE(launches_work("infeed0"));
  EXPECT_FALSE(launches_work("other0"));
  EXPECT_FALSE(launches_work("p0"));
}

}  // namespace
}  // namespace xla::gpu
