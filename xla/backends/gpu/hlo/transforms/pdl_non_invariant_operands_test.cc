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

#include "xla/backends/gpu/hlo/transforms/pdl_non_invariant_operands.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <optional>

#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/hlo_module_config.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using PdlNonInvariantOperandsTest = HloHardwareIndependentTestBase;

TEST_F(PdlNonInvariantOperandsTest, MarksOutputsOfThePrecedingOperation) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

a2 {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT r = f32[16] add(p0, p1)
}

a3 {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT r = f32[16] add(p0, p1)
}

ENTRY e {
  p = f32[16] parameter(0)
  // The first kernel may overlap a kernel of an earlier program that writes
  // the parameter.
  // CHECK: f1 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="0"
  f1 = f32[16] fusion(p), kind=kLoop, calls=n1
  // CHECK: f2 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="0"
  f2 = f32[16] fusion(f1, p), kind=kLoop, calls=a2
  // f1 has completed when f3 starts.
  // CHECK: f3 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="1"
  ROOT f3 = f32[16] fusion(f1, f2), kind=kLoop, calls=a3
})hlo",
                            PdlNonInvariantOperandsPass());
}

TEST_F(PdlNonInvariantOperandsTest, TracksValuesThroughTuplesAndBitcasts) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

a2 {
  p0 = f32[4,4] parameter(0)
  p1 = f32[4,4] parameter(1)
  ROOT r = f32[4,4] add(p0, p1)
}

ENTRY e {
  p = f32[16] parameter(0)
  q = f32[4,4] parameter(1)
  f1 = f32[16] fusion(p), kind=kLoop, calls=n1
  t = (f32[16]) tuple(f1)
  g = f32[16] get-tuple-element(t), index=0
  b = f32[4,4] bitcast(g)
  // CHECK: f2 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="1"
  ROOT f2 = f32[4,4] fusion(q, b), kind=kLoop, calls=a2
})hlo",
                            PdlNonInvariantOperandsPass());
}

TEST_F(PdlNonInvariantOperandsTest,
       DoesNotMarkParametersAfterTheFirstOperation) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

a2 {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT r = f32[16] add(p0, p1)
}

ENTRY e {
  p = f32[16] parameter(0)
  f1 = f32[16] fusion(p), kind=kLoop, calls=n1
  // f1 waits for the writes to q, wherever the schedule puts q.
  q = f32[16] parameter(1)
  // CHECK: f2 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="0"
  ROOT f2 = f32[16] fusion(f1, q), kind=kLoop, calls=a2
})hlo",
                            PdlNonInvariantOperandsPass());
}

TEST_F(PdlNonInvariantOperandsTest, DoesNotMarkConstants) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

a1 {
  p0 = f32[2] parameter(0)
  p1 = f32[2] parameter(1)
  ROOT r = f32[2] add(p0, p1)
}

ENTRY e {
  c = f32[2] constant({0,1})
  p = f32[2] parameter(0)
  // CHECK: f1 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="1"
  ROOT f1 = f32[2] fusion(c, p), kind=kLoop, calls=a1
})hlo",
                            PdlNonInvariantOperandsPass());
}

TEST_F(PdlNonInvariantOperandsTest, StopsAtLibraryCalls) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

a2 {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  p2 = f32[16] parameter(2)
  a = f32[16] add(p0, p1)
  ROOT r = f32[16] add(a, p2)
}

ENTRY e {
  p = f32[16] parameter(0)
  f1 = f32[16] fusion(p), kind=kLoop, calls=n1
  cc = f32[16] custom-call(p), custom_call_target="__cublas$gemm"
  // f1 has completed when the library call lets f2 start.
  // CHECK: f2 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="1"
  ROOT f2 = f32[16] fusion(f1, cc, p), kind=kLoop, calls=a2
})hlo",
                            PdlNonInvariantOperandsPass());
}

TEST_F(PdlNonInvariantOperandsTest, LooksPastUnknownCustomCalls) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

a2 {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  p2 = f32[16] parameter(2)
  a = f32[16] add(p0, p1)
  ROOT r = f32[16] add(a, p2)
}

ENTRY e {
  p = f32[16] parameter(0)
  f1 = f32[16] fusion(p), kind=kLoop, calls=n1
  cc = f32[16] custom-call(p), custom_call_target="host_callback"
  // An unknown custom call may run only on the host, so f1 may still run.
  // CHECK: f2 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="0,1"
  ROOT f2 = f32[16] fusion(f1, cc, p), kind=kLoop, calls=a2
})hlo",
                            PdlNonInvariantOperandsPass());
}

TEST_F(PdlNonInvariantOperandsTest, LooksPastEmptySorts) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

n2 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

lt {
  p0 = s32[] parameter(0)
  p1 = s32[] parameter(1)
  p2 = f32[] parameter(2)
  p3 = f32[] parameter(3)
  ROOT c = pred[] compare(p0, p1), direction=LT
}

ENTRY e {
  p = f32[16] parameter(0)
  k = s32[0] parameter(1)
  v = f32[0] parameter(2)
  f1 = f32[16] fusion(p), kind=kLoop, calls=n1
  s = (s32[0], f32[0]) sort(k, v), dimensions={0}, to_apply=lt
  // The empty sort launches nothing, so f1 may still run.
  // CHECK: f2 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="0"
  f2 = f32[16] fusion(f1), kind=kLoop, calls=n2
  ROOT t = (f32[16], (s32[0], f32[0])) tuple(f2, s)
})hlo",
                            PdlNonInvariantOperandsPass());
}

TEST_F(PdlNonInvariantOperandsTest, LooksPastOperationsWithTokens) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

n2 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

ENTRY e {
  p = f32[16] parameter(0)
  t0 = token[] after-all()
  f1 = f32[16] fusion(p), kind=kLoop, calls=n1
  i = (f32[16], token[]) infeed(t0)
  o = token[] outfeed(f1, t0), outfeed_shape=f32[16]
  // CHECK: f2 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="0"
  f2 = f32[16] fusion(f1), kind=kLoop, calls=n2
  ROOT t = (f32[16], (f32[16], token[]), token[]) tuple(f2, i, o)
})hlo",
                            PdlNonInvariantOperandsPass());
}

TEST_F(PdlNonInvariantOperandsTest,
       TracksValuesThroughOperationsWithoutThunks) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

n1 {
  x = s32[2] parameter(0)
  ROOT r = s32[2] negate(x)
}

a2 {
  y0 = s32[2] parameter(0)
  y1 = s32[2] parameter(1)
  ROOT r = s32[2] add(y0, y1)
}

ENTRY e {
  p = s32[2] parameter(0)
  f1 = s32[2] fusion(p), kind=kLoop, calls=n1
  t = token[] after-all()
  d = s32[2] add-dependency(f1, t)
  b = b(s32[2]) custom-call(f1), custom_call_target="Pin",
    output_to_operand_aliasing={{}: (0, {})}
  v = s32[2] custom-call(b), custom_call_target="Unpin",
    output_to_operand_aliasing={{}: (0, {})}
  // CHECK: f2 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="0,1"
  ROOT f2 = s32[2] fusion(d, v), kind=kLoop, calls=a2
})hlo",
                            PdlNonInvariantOperandsPass());
}

TEST_F(PdlNonInvariantOperandsTest, MarksOperandsOfCustomCalls) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

a2 {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  p2 = f32[16] parameter(2)
  a = f32[16] add(p0, p1)
  ROOT r = f32[16] add(a, p2)
}

ENTRY e {
  p = f32[16] parameter(0)
  f1 = f32[16] fusion(p), kind=kLoop, calls=n1
  // CHECK: s = {{.*}} custom-call(
  // CHECK-SAME: xla.no_invariant_operands="0"
  s = (f32[16], s32[]) custom-call(f1), custom_call_target="PadToStatic"
  ROOT d = f32[16] get-tuple-element(s), index=0
})hlo",
                            PdlNonInvariantOperandsPass());
}

// cuDNN finds the graph compiled for the custom call by the fingerprint of the
// instruction, which the annotation would change.
TEST_F(PdlNonInvariantOperandsTest, DoesNotMarkLibraryCalls) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16,16] parameter(0)
  ROOT r = f32[16,16] negate(p)
}

ENTRY e {
  p = f32[16,16] parameter(0)
  f1 = f32[16,16] fusion(p), kind=kLoop, calls=n1
  s = (f32[16,16], u8[0]) custom-call(f1, f1, f1),
    custom_call_target="__cudnn$fmhaSoftmax"
  g = (f32[16,16], s8[0]) custom-call(f1, f1),
    custom_call_target="__cublas$lt$matmul"
  c = (f32[1,16,16,16], u8[0]) custom-call(f1, f1),
    custom_call_target="__cudnn$convForward"
  ROOT t = ((f32[16,16], u8[0]), (f32[16,16], s8[0]),
            (f32[1,16,16,16], u8[0])) tuple(s, g, c)
})hlo"));
  ASSERT_OK(RunHloPass(PdlNonInvariantOperandsPass(), module.get()));
  for (absl::string_view name : {"s", "g", "c"}) {
    EXPECT_FALSE(FindInstruction(module.get(), name)
                     ->get_frontend_attribute("xla.no_invariant_operands")
                     .has_value())
        << name;
  }
}

TEST_F(PdlNonInvariantOperandsTest, MarksParametersOfLoopBody) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

a1 {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT r = f32[16] add(p0, p1)
}

a2 {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT r = f32[16] add(p0, p1)
}

body {
  t = (f32[16], f32[16], pred[]) parameter(0)
  x = f32[16] get-tuple-element(t), index=0
  w = f32[16] get-tuple-element(t), index=1
  c = pred[] get-tuple-element(t), index=2
  // The previous iteration's last kernel may still write x.
  // CHECK: f1 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="0,1"
  f1 = f32[16] fusion(x, w), kind=kLoop, calls=a1
  // CHECK: f2 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="0"
  f2 = f32[16] fusion(f1, w), kind=kLoop, calls=a2
  ROOT r = (f32[16], f32[16], pred[]) tuple(f2, w, c)
}

cond {
  t = (f32[16], f32[16], pred[]) parameter(0)
  ROOT c = pred[] get-tuple-element(t), index=2
}

ENTRY e {
  x = f32[16] parameter(0)
  w = f32[16] parameter(1)
  c = pred[] parameter(2)
  t = (f32[16], f32[16], pred[]) tuple(x, w, c)
  ROOT l = (f32[16], f32[16], pred[]) while(t), condition=cond, body=body
})hlo",
                            PdlNonInvariantOperandsPass());
}

TEST_F(PdlNonInvariantOperandsTest, KeepsExistingAnnotation) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

a2 {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT r = f32[16] add(p0, p1)
}

ENTRY e {
  p = f32[16] parameter(0)
  q = f32[16] parameter(1)
  f1 = f32[16] fusion(p), kind=kLoop, calls=n1
  // CHECK: f2 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="0,1"
  ROOT f2 = f32[16] fusion(f1, q), kind=kLoop, calls=a2,
    frontend_attributes={xla.no_invariant_operands="1"}
})hlo",
                            PdlNonInvariantOperandsPass());
}

TEST_F(PdlNonInvariantOperandsTest, MarksOutputsOfPrecedingLoop) {
  RunAndFilecheckHloRewrite(R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

n2 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

a3 {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT r = f32[16] add(p0, p1)
}

body {
  t = (f32[16], pred[]) parameter(0)
  x = f32[16] get-tuple-element(t), index=0
  c = pred[] get-tuple-element(t), index=1
  f = f32[16] fusion(x), kind=kLoop, calls=n1
  ROOT r = (f32[16], pred[]) tuple(f, c)
}

cond {
  t = (f32[16], pred[]) parameter(0)
  ROOT c = pred[] get-tuple-element(t), index=1
}

ENTRY e {
  x = f32[16] parameter(0)
  c = pred[] parameter(1)
  t = (f32[16], pred[]) tuple(x, c)
  l = (f32[16], pred[]) while(t), condition=cond, body=body
  g = f32[16] get-tuple-element(l), index=0
  // The last kernel of the loop may still write g.
  // CHECK: f2 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="0"
  f2 = f32[16] fusion(g), kind=kLoop, calls=n2
  // f2 waits for the loop to complete.
  // CHECK: f3 = {{.*}} fusion(
  // CHECK-SAME: xla.no_invariant_operands="1"
  ROOT f3 = f32[16] fusion(g, f2), kind=kLoop, calls=a3
})hlo",
                            PdlNonInvariantOperandsPass());
}

class PdlNonInvariantOperandsSchedulingModeTest
    : public PdlNonInvariantOperandsTest,
      public ::testing::WithParamInterface<
          DebugOptions::CommandBufferSchedulingMode> {};

TEST_P(PdlNonInvariantOperandsSchedulingModeTest,
       MarksAllOperandsInConcurrentCommandBuffers) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

n2 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

a3 {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT r = f32[16] add(p0, p1)
}

ENTRY e {
  p = f32[16] parameter(0)
  q = f32[16] parameter(1)
  f1 = f32[16] fusion(p), kind=kLoop, calls=n1
  f2 = f32[16] fusion(q), kind=kLoop, calls=n2
  ROOT f3 = f32[16] fusion(f1, q), kind=kLoop, calls=a3
})hlo";
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  debug_options.set_xla_gpu_command_buffer_scheduling_mode(GetParam());
  HloModuleConfig config;
  config.set_debug_options(debug_options);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo, config));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(PdlNonInvariantOperandsPass(), module.get()));
  // In schedule order f2 waits for f1 to complete before f3 starts. Concurrent
  // command buffers may run f3 right after f1, in parallel with f2.
  const bool concurrent = GetParam() == DebugOptions::CONCURRENT ||
                          GetParam() == DebugOptions::CONCURRENT_REGIONS;
  // f1 reads a parameter that may be in flight in all modes.
  EXPECT_TRUE(changed);
  EXPECT_EQ(module->entry_computation()
                ->root_instruction()
                ->get_frontend_attribute("xla.no_invariant_operands")
                .value_or(""),
            concurrent ? "0,1" : "");
}

// Kernels only run out of schedule order in command buffers that contain them.
TEST_F(PdlNonInvariantOperandsTest,
       FollowsScheduleInCommandBuffersWithoutKernels) {
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::CUBLAS);
  debug_options.set_xla_gpu_command_buffer_scheduling_mode(
      DebugOptions::CONCURRENT);
  HloModuleConfig config;
  config.set_debug_options(debug_options);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m, is_scheduled=true

n1 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

n2 {
  p = f32[16] parameter(0)
  ROOT r = f32[16] negate(p)
}

a3 {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT r = f32[16] add(p0, p1)
}

ENTRY e {
  p = f32[16] parameter(0)
  q = f32[16] parameter(1)
  f1 = f32[16] fusion(p), kind=kLoop, calls=n1
  f2 = f32[16] fusion(q), kind=kLoop, calls=n2
  ROOT f3 = f32[16] fusion(f1, q), kind=kLoop, calls=a3
})hlo",
                                                    config));
  ASSERT_OK(RunHloPass(PdlNonInvariantOperandsPass(), module.get()));
  EXPECT_FALSE(module->entry_computation()
                   ->root_instruction()
                   ->get_frontend_attribute("xla.no_invariant_operands")
                   .has_value());
}

INSTANTIATE_TEST_SUITE_P(
    SchedulingModes, PdlNonInvariantOperandsSchedulingModeTest,
    ::testing::Values(DebugOptions::SERIALIZE, DebugOptions::LHS,
                      DebugOptions::CONCURRENT,
                      DebugOptions::CONCURRENT_REGIONS),
    [](const ::testing::TestParamInfo<
        DebugOptions::CommandBufferSchedulingMode>& info) {
      return DebugOptions::CommandBufferSchedulingMode_Name(info.param);
    });

}  // namespace
}  // namespace gpu
}  // namespace xla
