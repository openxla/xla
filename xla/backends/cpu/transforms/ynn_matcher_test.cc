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

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/ynn_support.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/hlo_pjrt_test_base.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

class YnnE2eTest : public HloTestBase {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloTestBase::GetDebugOptionsForTest();
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_INDIVIDUAL_CONVOLUTION);
    debug_options.clear_xla_cpu_experimental_ynn_fusion_type();
    debug_options.set_xla_cpu_experimental_onednn_custom_call(false);
    return debug_options;
  }
};

TEST_F(YnnE2eTest, DoNotDegroupConvolutionFeatures) {
  const char* matmul_module_str = R"(
  HloModule convolution

  ENTRY %main {
    %lhs = f32[1,7,8,9] parameter(0)
    %rhs = f32[1,5,3,9] parameter(1)
    ROOT %conv = f32[1,4,8,9] convolution(%lhs, %rhs),
        window={size=1x5 stride=2x1 pad=0_0x2_2}, dim_labels=b01f_01io->b01f,
        feature_group_count=3
  })";

  // If the convolution feature group is de-grouped, the shape will change to:
  //   f32[1,4,8,3,3]{4,3,2,1,0}
  // This convolution is supported by YNNPACK, so the shape should not change.
  MatchOptimizedHlo(matmul_module_str,
                    "CHECK: f32[1,4,8,9]{3,2,1,0} convolution");
}

TEST_F(YnnE2eTest, DisabledYnnKeepsLargeM1DotUnfused) {
  constexpr absl::string_view kHloText = R"hlo(
  HloModule large_dot_m1_ynn_disabled

  ENTRY main {
    %lhs = f32[1,1024] parameter(0)
    %rhs = f32[1024,1024] parameter(1)
    %rhs_t = f32[1024,1024] transpose(%rhs), dimensions={1,0}
    ROOT %out = f32[1,1024] dot(%lhs, %rhs_t), lhs_contracting_dims={1},
                                               rhs_contracting_dims={0}
  }
  )hlo";
  // When YNNPACK is disabled, large M=1 dots are not fused by YNNPACK (and
  // fold the RHS transpose into the dot contracting dimension), though
  // FusionWrapper wraps the tiled GEMV dot into a kLoop fusion.
  MatchOptimizedHlo(kHloText, R"(
    CHECK-NOT: __ynn_fusion
    CHECK-NOT: transpose(
    CHECK: %[[DOT_COMP:.+]] ({{.+}}, [[RHS_PARAM:[^:]+]]: f32[1024,1024]) -> f32[1,1024] {
    CHECK: f32[1,1024]{1,0} dot({{.*}}, %[[RHS_PARAM]]), lhs_contracting_dims={0}, rhs_contracting_dims={1}
    CHECK: ENTRY
    CHECK: fusion({{.*}}, %rhs), kind=kLoop, calls=%[[DOT_COMP]]
  )");
}

class YnnReduceTest : public HloInterpreterReferenceMixin<HloTestBase> {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloTestBase::GetDebugOptionsForTest();
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_REDUCE);
    debug_options.set_xla_cpu_experimental_onednn_custom_call(false);
    return debug_options;
  }
};

TEST_F(YnnReduceTest, ReduceWindowFollowedByReduce) {
  const char* hlo_text = R"(
  HloModule reduce_window_reduce

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[512,512] parameter(0)
    init = f32[] constant(0)
    rw = f32[256,256] reduce-window(input, init), window={size=2x2 stride=2x2}, to_apply=add
    ROOT result = f32[] reduce(rw, init), dimensions={0,1}, to_apply=add
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: reduce-window
    CHECK: reduce
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_F(YnnReduceTest, ReduceWindowWithBaseDilationIsNotFused) {
  // Base dilation on a size-1, stride-1 window dimension inserts init values
  // between the input elements; the YNNPACK lowering does not implement it.
  const char* hlo_text = R"(
  HloModule reduce_window_base_dilation

  max {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT max = f32[] maximum(lhs, rhs)
  }

  ENTRY main {
    input = f32[64,128] parameter(0)
    init = f32[] constant(-inf)
    ROOT rw = f32[32,255] reduce-window(input, init), window={size=2x1 stride=2x1 lhs_dilate=1x2}, to_apply=max
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK-NOT: __ynn_fusion
  )");
  EXPECT_TRUE(RunAndCompare(hlo_text, ErrorSpec{/*aabs=*/0, /*arel=*/0}));
}

TEST_F(YnnReduceTest, ReduceReshape) {
  const char* hlo_text = R"(
  HloModule reduce_reshape

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[512,512] parameter(0)
    init = f32[] constant(0)
    reduced = f32[512] reduce(input, init), dimensions={1}, to_apply=add
    ROOT result = f32[1,512] reshape(reduced)
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: reduce
    CHECK: reshape
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_F(YnnReduceTest, ReshapeReduce) {
  const char* hlo_text = R"(
  HloModule reshape_reduce

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[512,512] parameter(0)
    init = f32[] constant(0)
    reshaped = f32[262144] reshape(input)
    ROOT result = f32[] reduce(reshaped, init), dimensions={0}, to_apply=add
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: reshape
    CHECK: reduce
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_F(YnnReduceTest, ReduceConvert) {
  const char* hlo_text = R"(
  HloModule reduce_convert

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[4096,512] parameter(0)
    init = f32[] constant(0)
    reduced = f32[4096] reduce(input, init), dimensions={1}, to_apply=add
    ROOT result = bf16[4096] convert(reduced)
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: %[[reduce:.+]] = {{.+}} reduce({{.+}})
    CHECK: ROOT {{.+}} = {{.+}} convert(%[[reduce]])
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_F(YnnReduceTest, ConvertReduce) {
  const char* hlo_text = R"(
  HloModule convert_reduce

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = bf16[512,512] parameter(0)
    init = f32[] constant(0)
    converted = f32[512,512] convert(input)
    ROOT result = f32[] reduce(converted, init), dimensions={0,1}, to_apply=add
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: %[[convert:.+]] = {{.+}} convert({{.+}})
    CHECK: ROOT {{.+}} = {{.+}} reduce(%[[convert]], {{.+}})
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_F(YnnReduceTest, CopyDegenerateLayout) {
  const char* hlo_text = R"(
  HloModule copy_degenerate_layout

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[128,64,1]{1,0,2} parameter(0)
    copied = f32[128,64,1]{2,1,0} copy(input)
    init = f32[] constant(0)
    ROOT result = f32[128] reduce(copied, init), dimensions={1,2}, to_apply=add
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: copy
    CHECK: reduce
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

struct DotTestConfig {
  absl::string_view lhs_dtype;
  absl::string_view rhs_dtype;
  absl::string_view out_dtype;
};

class YnnDotTest : public HloTestBase,
                   public ::testing::WithParamInterface<DotTestConfig> {
 public:
  static std::string Name(const ::testing::TestParamInfo<DotTestConfig>& info) {
    return absl::StrCat(info.param.lhs_dtype, "_", info.param.rhs_dtype, "_",
                        info.param.out_dtype);
  }

 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloTestBase::GetDebugOptionsForTest();
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_INDIVIDUAL_DOT);
    debug_options.set_xla_cpu_experimental_onednn_custom_call(false);
    return debug_options;
  }
};

TEST_P(YnnDotTest, SingleDot) {
  const char* hlo_template = R"(
  HloModule single_dot

  ENTRY main {
    %lhs = $lhs_dtype[256,128] parameter(0)
    %rhs = $rhs_dtype[128,512] parameter(1)
    ROOT %out = $out_dtype[256,512] dot(%lhs, %rhs), lhs_contracting_dims={1},
                                                     rhs_contracting_dims={0}
  }
  )";
  DotTestConfig config = GetParam();
  std::string hlo_text =
      absl::StrReplaceAll(hlo_template, {{"$lhs_dtype", config.lhs_dtype},
                                         {"$rhs_dtype", config.rhs_dtype},
                                         {"$out_dtype", config.out_dtype}});
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: dot
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_P(YnnDotTest, SingleDotM1) {
  constexpr absl::string_view kHloTemplate = R"hlo(
  HloModule single_dot_m1

  ENTRY main {
    %lhs = $lhs_dtype[1,1024] parameter(0)
    %rhs = $rhs_dtype[1024,1024] parameter(1)
    ROOT %out = $out_dtype[1,1024] dot(%lhs, %rhs), lhs_contracting_dims={1},
                                                    rhs_contracting_dims={0}
  }
  )hlo";
  DotTestConfig config = GetParam();
  std::string hlo_text =
      absl::StrReplaceAll(kHloTemplate, {{"$lhs_dtype", config.lhs_dtype},
                                         {"$rhs_dtype", config.rhs_dtype},
                                         {"$out_dtype", config.out_dtype}});
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: dot
    CHECK: ENTRY
    CHECK: kind=kCustom
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_P(YnnDotTest, SmallUniformDotM1NotFused) {
  DotTestConfig config = GetParam();
  if (config.lhs_dtype != config.out_dtype) {
    GTEST_SKIP() << "Mixed-precision dots do not use kTiledLlvmIrGemv.";
  }
  constexpr absl::string_view kHloTemplate = R"hlo(
  HloModule small_dot_m1

  ENTRY main {
    %lhs = $lhs_dtype[1,64] parameter(0)
    %rhs = $rhs_dtype[64,64] parameter(1)
    ROOT %out = $out_dtype[1,64] dot(%lhs, %rhs), lhs_contracting_dims={1},
                                                  rhs_contracting_dims={0}
  }
  )hlo";
  std::string hlo_text =
      absl::StrReplaceAll(kHloTemplate, {{"$lhs_dtype", config.lhs_dtype},
                                         {"$rhs_dtype", config.rhs_dtype},
                                         {"$out_dtype", config.out_dtype}});
  MatchOptimizedHlo(hlo_text, "CHECK-NOT: __ynn_fusion");
}

TEST_F(YnnReduceTest, ReduceSquared) {
  const char* hlo_text = R"(
  HloModule reduce_squared

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[512,512] parameter(0)
    init = f32[] constant(0)
    squared = f32[512,512] multiply(input, input)
    ROOT result = f32[] reduce(squared, init), dimensions={0,1}, to_apply=add
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: multiply
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
}

struct Int8EltwiseTestCase {
  absl::string_view dtype;
  PrimitiveType type;
  absl::string_view reducer;
  absl::string_view op;
  int init;
  int a;
  int b;
  int expected;
};

class YnnReduceInt8EltwiseTest
    : public YnnReduceTest,
      public ::testing::WithParamInterface<Int8EltwiseTestCase> {
 public:
  static std::string Name(
      const ::testing::TestParamInfo<Int8EltwiseTestCase>& info) {
    return absl::StrCat(info.param.dtype, "_", info.param.reducer, "_",
                        info.param.op);
  }
};

// YNNPACK's 8-bit integer arithmetic saturates and its integer division rounds,
// while XLA's integer arithmetic wraps and its division truncates, so these ops
// must not be fused into YNNPACK.
// https://github.com/openxla/xla/issues/51826
TEST_P(YnnReduceInt8EltwiseTest, EltwiseAfterReduceWraps) {
  constexpr absl::string_view kHloTemplate = R"(
  HloModule int8_eltwise_after_reduce

  reducer {
    lhs = $dtype[] parameter(0)
    rhs = $dtype[] parameter(1)
    ROOT result = $dtype[] $reducer(lhs, rhs)
  }

  ENTRY main {
    a = $dtype[1024,17] parameter(0)
    b = $dtype[1024,17] parameter(1)
    init = $dtype[] constant($init)
    reduced = $dtype[17] reduce(a, init), dimensions={0}, to_apply=reducer
    broadcast = $dtype[1024,17] broadcast(reduced), dimensions={1}
    ROOT result = $dtype[1024,17] $op(broadcast, b)
  }
  )";

  const Int8EltwiseTestCase& c = GetParam();
  std::string hlo_text =
      absl::StrReplaceAll(kHloTemplate, {{"$dtype", c.dtype},
                                         {"$reducer", c.reducer},
                                         {"$op", c.op},
                                         {"$init", absl::StrCat(c.init)}});

  // Only the reduce is offloaded to YNNPACK; the 8-bit op runs in a regular
  // XLA:CPU loop fusion.
  MatchOptimizedHlo(hlo_text, absl::StrReplaceAll(R"(
    CHECK: ENTRY
    CHECK-DAG: = $dtype[17]{0} fusion(%a), kind=kCustom, {{.+}}__ynn_fusion
    CHECK-DAG: = $dtype[1024,17]{1,0} fusion({{.+}}), kind=kLoop
  )",
                                                  {{"$dtype", c.dtype}}));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  ASSERT_OK_AND_ASSIGN(
      Literal a,
      LiteralUtil::CreateFull<int32_t>({1024, 17}, c.a).Convert(c.type));
  ASSERT_OK_AND_ASSIGN(
      Literal b,
      LiteralUtil::CreateFull<int32_t>({1024, 17}, c.b).Convert(c.type));
  ASSERT_OK_AND_ASSIGN(
      Literal expected,
      LiteralUtil::CreateFull<int32_t>({1024, 17}, c.expected).Convert(c.type));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&a, &b}));
  EXPECT_TRUE(result == expected) << result.GetAsString({0, 0});
}

INSTANTIATE_TEST_SUITE_P(
    YnnReduceInt8EltwiseTestSuite, YnnReduceInt8EltwiseTest,
    ::testing::ValuesIn({
        Int8EltwiseTestCase{"u8", U8, "maximum", "add", 0, 255, 103, 102},
        Int8EltwiseTestCase{"s8", S8, "maximum", "add", -128, 127, 1, -128},
        Int8EltwiseTestCase{"u8", U8, "minimum", "subtract", 255, 0, 1, 255},
        Int8EltwiseTestCase{"s8", S8, "maximum", "multiply", -128, 100, 2, -56},
        Int8EltwiseTestCase{"s8", S8, "maximum", "divide", -128, 7, 2, 3},
        Int8EltwiseTestCase{"s8", S8, "maximum", "power", -128, 2, 7, -128},
    }),
    YnnReduceInt8EltwiseTest::Name);

struct Int8UnaryTestCase {
  absl::string_view dtype;
  PrimitiveType type;
  absl::string_view op;
  int init;
  int a;
  int expected;
};

class YnnReduceInt8UnaryTest
    : public YnnReduceTest,
      public ::testing::WithParamInterface<Int8UnaryTestCase> {
 public:
  static std::string Name(
      const ::testing::TestParamInfo<Int8UnaryTestCase>& info) {
    return absl::StrCat(info.param.dtype, "_", info.param.op);
  }
};

// YNNPACK computes 8-bit integer unary ops in fp32 and saturates the result,
// while XLA wraps, so these ops must not be fused into YNNPACK.
TEST_P(YnnReduceInt8UnaryTest, UnaryBeforeReduceWraps) {
  constexpr absl::string_view kHloTemplate = R"(
  HloModule int8_unary_before_reduce

  max {
    lhs = $dtype[] parameter(0)
    rhs = $dtype[] parameter(1)
    ROOT max = $dtype[] maximum(lhs, rhs)
  }

  ENTRY main {
    a = $dtype[1024,17] parameter(0)
    unary = $dtype[1024,17] $op(a)
    init = $dtype[] constant($init)
    ROOT reduced = $dtype[17] reduce(unary, init), dimensions={0}, to_apply=max
  }
  )";

  const Int8UnaryTestCase& c = GetParam();
  std::string hlo_text = absl::StrReplaceAll(
      kHloTemplate,
      {{"$dtype", c.dtype}, {"$op", c.op}, {"$init", absl::StrCat(c.init)}});

  // Only the reduce is offloaded to YNNPACK; the 8-bit op runs in a regular
  // XLA:CPU loop fusion.
  MatchOptimizedHlo(hlo_text, absl::StrReplaceAll(R"(
    CHECK: ENTRY
    CHECK: = $dtype[1024,17]{1,0} fusion(%a), kind=kLoop
    CHECK: = $dtype[17]{0} fusion({{.+}}), kind=kCustom, {{.+}}__ynn_fusion
  )",
                                                  {{"$dtype", c.dtype}}));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  ASSERT_OK_AND_ASSIGN(
      Literal a,
      LiteralUtil::CreateFull<int32_t>({1024, 17}, c.a).Convert(c.type));
  ASSERT_OK_AND_ASSIGN(
      Literal expected,
      LiteralUtil::CreateFull<int32_t>({17}, c.expected).Convert(c.type));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&a}));
  EXPECT_TRUE(result == expected) << result.GetAsString({0});
}

INSTANTIATE_TEST_SUITE_P(
    YnnReduceInt8UnaryTestSuite, YnnReduceInt8UnaryTest,
    ::testing::ValuesIn({
        Int8UnaryTestCase{"u8", U8, "negate", 0, 1, 255},
        Int8UnaryTestCase{"s8", S8, "negate", -128, -128, -128},
        Int8UnaryTestCase{"s8", S8, "abs", -128, -128, -128},
    }),
    YnnReduceInt8UnaryTest::Name);

// Integer max/min are exact in YNNPACK, so they are still fused.
TEST_F(YnnReduceTest, Int8MaximumAfterReduceIsFused) {
  const char* hlo_text = R"(
  HloModule int8_maximum_after_reduce

  max {
    lhs = s8[] parameter(0)
    rhs = s8[] parameter(1)
    ROOT max = s8[] maximum(lhs, rhs)
  }

  ENTRY main {
    a = s8[1024,17] parameter(0)
    b = s8[1024,17] parameter(1)
    init = s8[] constant(-128)
    reduced = s8[17] reduce(a, init), dimensions={0}, to_apply=max
    broadcast = s8[1024,17] broadcast(reduced), dimensions={1}
    ROOT result = s8[1024,17] maximum(broadcast, b)
  }
  )";

  MatchOptimizedHlo(hlo_text, R"(
    CHECK: s8[17]{0} reduce(
    CHECK: s8[1024,17]{1,0} maximum(
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
  EXPECT_TRUE(RunAndCompare(hlo_text, ErrorSpec{/*aabs=*/0, /*arel=*/0}));
}

class YnnReduceEltwiseTest : public HloTestBase {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloTestBase::GetDebugOptionsForTest();
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_REDUCE);
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_ELTWISE);
    debug_options.set_xla_cpu_experimental_onednn_custom_call(false);
    return debug_options;
  }
};

TEST_F(YnnReduceEltwiseTest, FuseReduceMultiplyXY) {
  const char* hlo_text = R"(
  HloModule reduce_multiply_xy

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[512,512] parameter(0)
    input2 = f32[512,512] parameter(1)
    init = f32[] constant(0)
    multiplied = f32[512,512] multiply(input, input2)
    ROOT result = f32[] reduce(multiplied, init), dimensions={0,1}, to_apply=add
  }
  )";

  // Expect fusion for multiply(x, y) when both reduce and eltwise are enabled.
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: multiply
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
}

TEST_F(YnnReduceEltwiseTest, FuseReduceBroadcast) {
  const char* hlo_text = R"(
  HloModule reduce_broadcast

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    input = f32[512,512] parameter(0)
    init = f32[] constant(0)
    reduced = f32[512] reduce(input, init), dimensions={1}, to_apply=add
    broadcasted = f32[512,512] broadcast(reduced), dimensions={0}
    ROOT result = f32[512,512] add(input, broadcasted)
  }
  )";

  // Expect a single fusion for the whole graph.
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: fused_computation
    CHECK: f32[512,512]{1,0} broadcast({{.*}})
    CHECK-LABEL: ENTRY
    CHECK: %[[INPUT:.*]] = f32[512,512]{{.*}} parameter(0)
    CHECK: %[[FUSION:.*]] = {{.*}} fusion(%[[INPUT]]),
    CHECK: "kind":"__ynn_fusion"
  )");
}

TEST_F(YnnReduceEltwiseTest, FuseIota) {
  const char* hlo_text = R"(
  HloModule iota_test

  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT add = f32[] add(lhs, rhs)
  }

  ENTRY main {
    iota = f32[512,512] iota(), iota_dimension=1
    init = f32[] constant(0)
    ROOT result = f32[512] reduce(iota, init), dimensions={1}, to_apply=add
  }
  )";

  // Expect fusion for iota and reduce.
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: iota
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
}

TEST_F(YnnReduceEltwiseTest, FusePad) {
  const char* hlo_text = R"(
  HloModule pad_test

  ENTRY main {
    input = f32[512,512] parameter(0)
    init = f32[] constant(0)
    padded = f32[514,514] pad(input, init), padding=1_1_0x1_1_0
    ROOT result = f32[514,514] add(padded, padded)
  }
  )";

  // Expect fusion for pad and add.
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: pad
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
}

TEST_F(YnnReduceEltwiseTest, FuseRmsNorm) {
  const char* hlo_text = R"(
  HloModule rms_norm

  add {
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    ROOT add = f32[] add(p0, p1)
  }

  ENTRY main {
    input = bf16[128,32,512] parameter(0)
    input_f32 = f32[128,32,512] convert(input)
    input_squared = f32[128,32,512] multiply(input_f32, input_f32)
    zero = f32[] constant(0)
    sum_squared = f32[128,32] reduce(input_squared, zero), dimensions={2},
        to_apply=add

    count = f32[] constant(512)
    count_br = f32[128,32] broadcast(count), dimensions={}
    mean_squared = f32[128,32] divide(sum_squared, count_br)

    eps = f32[] constant(1e-6)
    eps_br = f32[128,32] broadcast(eps), dimensions={}
    mean_squared_eps = f32[128,32] add(mean_squared, eps_br)
    rsqrt = f32[128,32] rsqrt(mean_squared_eps)

    rsqrt_br = f32[128,32,512] broadcast(rsqrt), dimensions={0,1}
    output_f32 = f32[128,32,512] multiply(input_f32, rsqrt_br)
    ROOT result = bf16[128,32,512] convert(output_f32)
  }
  )";

  // Expect a single fusion for the whole graph, with only one operand (the
  // input). Constants should be fused inside.
  MatchOptimizedHlo(hlo_text, R"(
    CHECK: fused_computation
    CHECK: f32[] constant({{.*}})
    CHECK: f32[] constant({{.*}})
    CHECK-LABEL: ENTRY
    CHECK: %[[INPUT:.*]] = bf16[128,32,512]{{.*}} parameter(0)
    CHECK: %[[FUSION:.*]] = {{.*}} fusion(%[[INPUT]]),
    CHECK: "kind":"__ynn_fusion"
  )");
}

INSTANTIATE_TEST_SUITE_P(
    YnnDotTestSuite, YnnDotTest,
    ::testing::ValuesIn({DotTestConfig{"f32", "f32", "f32"},
                         DotTestConfig{"bf16", "bf16", "bf16"},
                         DotTestConfig{"bf16", "bf16", "f32"}}),
    YnnDotTest::Name);

class YnnIndividualDotExecutionTest
    : public HloInterpreterReferenceMixin<HloTestBase> {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloTestBase::GetDebugOptionsForTest();
    debug_options.clear_xla_cpu_experimental_ynn_fusion_type();
    debug_options.add_xla_cpu_experimental_ynn_fusion_type(
        DebugOptions::LIBRARY_FUSION_TYPE_INDIVIDUAL_DOT);
    debug_options.set_xla_cpu_experimental_onednn_custom_call(false);
    return debug_options;
  }
};

TEST_F(YnnIndividualDotExecutionTest, ConstantRhsOperandIsMarkedConstant) {
  constexpr absl::string_view kHloText = R"hlo(
    HloModule dot_constant_rhs

    ENTRY main {
      lhs = f32[8,4] parameter(0)
      rhs = f32[4,2] constant({{1, 2}, {3, 4}, {5, 6}, {7, 8}})
      ROOT out = f32[8,2] dot(lhs, rhs), lhs_contracting_dims={1},
                                         rhs_contracting_dims={0}
    }
  )hlo";

  MatchOptimizedHlo(kHloText, R"(
    CHECK-LABEL: ENTRY
    CHECK: %[[RHS:.*]] = f32[4,2]{1,0} constant({{.*}})
    CHECK-SAME: frontend_attributes={is_constant="true"}
    CHECK: fusion({{.*}}, %[[RHS]]), kind=kCustom
    CHECK-SAME: "__ynn_fusion"
  )");
  EXPECT_TRUE(RunAndCompare(kHloText, ErrorSpec{/*aabs=*/1e-5, /*arel=*/1e-5}));
}

TEST_F(YnnIndividualDotExecutionTest,
       BitcastOfConstantParameterOperandIsMarkedConstant) {
  constexpr absl::string_view kHloText = R"hlo(
    HloModule dot_bitcast_constant_param

    ENTRY main {
      lhs = f32[8,4] parameter(0)
      rhs_flat = f32[8] parameter(1), frontend_attributes={is_constant="true"}
      rhs = f32[4,2] reshape(rhs_flat)
      ROOT out = f32[8,2] dot(lhs, rhs), lhs_contracting_dims={1},
                                         rhs_contracting_dims={0}
    }
  )hlo";

  MatchOptimizedHlo(kHloText, R"(
    CHECK-LABEL: ENTRY
    CHECK: %[[BITCAST:.*]] = f32[4,2]{1,0} bitcast({{.*}})
    CHECK-SAME: frontend_attributes={is_constant="true"}
    CHECK: fusion({{.*}}, %[[BITCAST]]), kind=kCustom
    CHECK-SAME: "__ynn_fusion"
  )");
  EXPECT_TRUE(RunAndCompare(kHloText, ErrorSpec{/*aabs=*/1e-5, /*arel=*/1e-5}));
}

// Short-axis reductions (reduced elements <= 16) fed by a layout-normalizing
// copy from a non-YNN layout (such as batched triangular_solve output in
// https://github.com/openxla/xla/issues/52091) must stay unfused by YNNPACK so
// CpuInstructionFusion can fuse the layout conversion and reduction.
TEST_F(YnnReduceTest, ShortReduceAfterLayoutCopyNotFused) {
  constexpr absl::string_view kTrsmLikeShort = R"hlo(
    HloModule short_reduce_after_layout_copy

    add {
      lhs = f64[] parameter(0)
      rhs = f64[] parameter(1)
      ROOT sum = f64[] add(lhs, rhs)
    }

    ENTRY main {
      y = f64[8,256,2]{1,2,0} parameter(0)
      sq = f64[8,256,2]{2,1,0} multiply(y, y)
      zero = f64[] constant(0)
      ROOT out = f64[8,256]{1,0} reduce(sq, zero), dimensions={2}, to_apply=add
    }
  )hlo";
  MatchOptimizedHlo(kTrsmLikeShort, R"(
    CHECK: ENTRY
    CHECK-NOT: __ynn_fusion
    CHECK: ROOT {{.+}} = f64[8,256]{1,0} fusion(%y), kind=kLoop
  )");
  EXPECT_TRUE(RunAndCompare(kTrsmLikeShort, ErrorSpec{1e-15, 1e-15}));

  // Boundary reduced_elements == 16 and layout copy behind a degenerate copy +
  // reshape + elementwise chain are also skipped.
  constexpr absl::string_view kBoundary16 = R"hlo(
    HloModule boundary16_layout_copy

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }

    ENTRY main {
      p0 = f32[256,16,1]{0,1,2} parameter(0)
      c_norm = f32[256,16,1]{2,1,0} copy(p0)
      c_deg = f32[256,16,1]{1,0,2} copy(c_norm)
      flat = f32[256,16]{1,0} reshape(c_deg)
      sq = f32[256,16]{1,0} multiply(flat, flat)
      zero = f32[] constant(0)
      ROOT out = f32[256]{0} reduce(sq, zero), dimensions={1}, to_apply=add
    }
  )hlo";
  MatchOptimizedHlo(kBoundary16, "CHECK-NOT: __ynn_fusion");
  EXPECT_TRUE(RunAndCompare(kBoundary16, ErrorSpec{1e-5, 1e-5}));
}

// Long-axis layout-copy reductions (reduced elements > 16), row-major short
// reductions, and short degenerate-layout copy reductions still fuse into YNN.
TEST_F(YnnReduceTest, LongLayoutCopyRowMajorAndDegenerateCopyStillFused) {
  constexpr absl::string_view kLongAfterCopy = R"hlo(
    HloModule long_reduce_after_layout_copy

    add {
      lhs = f64[] parameter(0)
      rhs = f64[] parameter(1)
      ROOT sum = f64[] add(lhs, rhs)
    }

    ENTRY main {
      y = f64[8,256,17]{1,2,0} parameter(0)
      sq = f64[8,256,17]{2,1,0} multiply(y, y)
      zero = f64[] constant(0)
      ROOT out = f64[8,256]{1,0} reduce(sq, zero), dimensions={2}, to_apply=add
    }
  )hlo";
  MatchOptimizedHlo(kLongAfterCopy, R"(
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");

  constexpr absl::string_view kShortRowMajor = R"hlo(
    HloModule short_row_major_reduce

    add {
      lhs = f64[] parameter(0)
      rhs = f64[] parameter(1)
      ROOT sum = f64[] add(lhs, rhs)
    }

    ENTRY main {
      y = f64[8,256,2]{2,1,0} parameter(0)
      sq = f64[8,256,2]{2,1,0} multiply(y, y)
      zero = f64[] constant(0)
      ROOT out = f64[8,256]{1,0} reduce(sq, zero), dimensions={2}, to_apply=add
    }
  )hlo";
  MatchOptimizedHlo(kShortRowMajor, R"(
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");

  constexpr absl::string_view kShortDegenerate = R"hlo(
    HloModule short_degenerate_copy_reduce

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }

    ENTRY main {
      p0 = f32[256,16,1]{1,0,2} parameter(0)
      copied = f32[256,16,1]{2,1,0} copy(p0)
      zero = f32[] constant(0)
      ROOT out = f32[256]{0} reduce(copied, zero), dimensions={1,2},
          to_apply=add
    }
  )hlo";
  MatchOptimizedHlo(kShortDegenerate, R"(
    CHECK: copy
    CHECK: reduce
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
}

// Non-identity 8-bit integer kConvert must not run in YNNPACK (which rounds
// float->s8/u8 to nearest-even with UB on f64 NaN and saturates s8<->u8), while
// widening s8/u8->float, identity s8/u8 convert, and s8 sign remain fused.
TEST_F(YnnReduceTest,
       Int8ConversionsTruncateWrapAndHandleNanWhileWideningFuses) {
  // Issue #52419 reproducer: sum(f32(s8(full(4096, 3.7)))) == 12288, not 16384.
  constexpr absl::string_view kRoundTrip = R"hlo(
    HloModule f32_s8_f32_sum

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }

    ENTRY main {
      p0 = f32[4096] parameter(0)
      q = s8[4096] convert(p0)
      dq = f32[4096] convert(q)
      zero = f32[] constant(0)
      ROOT out = f32[] reduce(dq, zero), dimensions={0}, to_apply=add
    }
  )hlo";
  // The s8->f32 widening cast remains fused with the YNNPACK reduce, while the
  // f32->s8 truncating cast stays outside.
  MatchOptimizedHlo(kRoundTrip, R"(
    CHECK: f32[4096]{0} convert(
    CHECK: f32[] reduce(
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> rt_mod,
                       ParseAndReturnVerifiedModule(kRoundTrip));
  Literal in_3p7 = LiteralUtil::CreateFull<float>({4096}, 3.7f);
  ASSERT_OK_AND_ASSIGN(Literal rt_out, Execute(std::move(rt_mod), {&in_3p7}));
  EXPECT_EQ(rt_out.GetFirstElement<float>(), 12288.0f);

  // All 8 non-identity {f32, f64, bf16, s8, u8} -> {s8, u8} conversions:
  // float->u8(0.75)->0, bf16->s8(3.75)->3, bf16->u8(0.75)->0, f64(NaN)->s8/u8
  // == 0 (no UBSan float-cast-overflow), s8(-1)->u8(255), u8(200)->s8(-56).
  struct CastCase {
    absl::string_view name;
    absl::string_view src_dtype;
    PrimitiveType src_type;
    absl::string_view dst_dtype;
    PrimitiveType dst_type;
    double input_val;
    int32_t expected_elem;
  };
  const double kNan = std::numeric_limits<double>::quiet_NaN();
  const CastCase kCases[] = {
      {"f32_to_s8", "f32", F32, "s8", S8, 3.7, 3},
      {"f32_to_u8", "f32", F32, "u8", U8, 0.75, 0},
      {"f64_nan_to_s8", "f64", F64, "s8", S8, kNan, 0},
      {"f64_neg_nan_to_u8", "f64", F64, "u8", U8, -kNan, 0},
      {"f64_frac_to_s8", "f64", F64, "s8", S8, -2.7, -2},
      {"bf16_to_s8", "bf16", BF16, "s8", S8, 3.75, 3},
      {"bf16_to_u8", "bf16", BF16, "u8", U8, 0.75, 0},
      {"s8_to_u8_wrap", "s8", S8, "u8", U8, -1.0, 255},
      {"u8_to_s8_wrap", "u8", U8, "s8", S8, 200.0, -56},
  };
  constexpr absl::string_view kCastBeforeReduce = R"hlo(
    HloModule cast_before_reduce

    max_op {
      lhs = $dst[] parameter(0)
      rhs = $dst[] parameter(1)
      ROOT m = $dst[] maximum(lhs, rhs)
    }

    ENTRY main {
      p0 = $src[256,17] parameter(0)
      casted = $dst[256,17] convert(p0)
      init = $dst[] constant($init)
      ROOT out = $dst[17] reduce(casted, init), dimensions={0}, to_apply=max_op
    }
  )hlo";
  for (const CastCase& tc : kCases) {
    SCOPED_TRACE(tc.name);
    const std::string hlo = absl::StrReplaceAll(
        kCastBeforeReduce, {{"$src", tc.src_dtype},
                            {"$dst", tc.dst_dtype},
                            {"$init", tc.dst_type == S8 ? "-128" : "0"}});
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> mod,
                         ParseAndReturnVerifiedModule(hlo));
    Literal arg = (tc.src_type == S8 || tc.src_type == U8)
                      ? LiteralUtil::CreateFull<int32_t>(
                            {256, 17}, static_cast<int32_t>(tc.input_val))
                            .Convert(tc.src_type)
                            .value()
                      : LiteralUtil::CreateFull<double>({256, 17}, tc.input_val)
                            .Convert(tc.src_type)
                            .value();
    ASSERT_OK_AND_ASSIGN(Literal expected, LiteralUtil::CreateFull<int32_t>(
                                               {17}, tc.expected_elem)
                                               .Convert(tc.dst_type));
    ASSERT_OK_AND_ASSIGN(Literal got, Execute(std::move(mod), {&arg}));
    EXPECT_TRUE(got == expected) << tc.name << " got=" << got.GetAsString({0});
  }

  // s8 sign remains exact and fused into YNNPACK.
  constexpr absl::string_view kS8Sign = R"hlo(
    HloModule s8_sign_fused

    max_op {
      lhs = s8[] parameter(0)
      rhs = s8[] parameter(1)
      ROOT m = s8[] maximum(lhs, rhs)
    }

    ENTRY main {
      p0 = s8[256,17] parameter(0)
      sg = s8[256,17] sign(p0)
      init = s8[] constant(-128)
      ROOT out = s8[17] reduce(sg, init), dimensions={0}, to_apply=max_op
    }
  )hlo";
  MatchOptimizedHlo(kS8Sign, R"(
    CHECK: s8[256,17]{1,0} sign(
    CHECK: ENTRY
    CHECK: __ynn_fusion
  )");
  EXPECT_TRUE(RunAndCompare(kS8Sign, ErrorSpec{0, 0}));
}

// Floating-point kAdd kReduce and kReduceWindow with constant -0.0 or runtime
// parameter init must preserve IEEE-754 -0.0, while +0.0 and non-zero constant
// inits remain fused into YNNPACK.
TEST_F(YnnReduceTest, FloatingPointAddPreservesNegativeZeroSignBit) {
  constexpr absl::string_view kPaddedRwNegZero = R"hlo(
    HloModule padded_rw_neg_zero

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }

    ENTRY main {
      p0 = f32[4096] parameter(0)
      neg_zero = f32[] constant(-0.0)
      ROOT rw = f32[2050] reduce-window(p0, neg_zero),
          window={size=2 stride=2 pad=2_2}, to_apply=add
    }
  )hlo";
  MatchOptimizedHlo(kPaddedRwNegZero, "CHECK-NOT: __ynn_fusion");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> rw_mod,
                       ParseAndReturnVerifiedModule(kPaddedRwNegZero));
  Literal all_neg_zero = LiteralUtil::CreateFull<float>({4096}, -0.0f);
  ASSERT_OK_AND_ASSIGN(Literal rw_out,
                       Execute(std::move(rw_mod), {&all_neg_zero}));
  for (int64_t idx : {int64_t{0}, int64_t{1}, int64_t{2049}}) {
    const float v = rw_out.Get<float>({idx});
    EXPECT_EQ(v, 0.0f);
    EXPECT_TRUE(std::signbit(v)) << "index=" << idx;
  }

  // Unpadded kReduce with -0.0 constant and with runtime parameter init = -0.0.
  constexpr absl::string_view kReduceNegZeroAndParam = R"hlo(
    HloModule reduce_neg_zero_and_param

    add {
      lhs = f64[] parameter(0)
      rhs = f64[] parameter(1)
      ROOT sum = f64[] add(lhs, rhs)
    }

    ENTRY main {
      p0 = f64[64,64] parameter(0)
      p_init = f64[] parameter(1)
      c_neg_zero = f64[] constant(-0.0)
      r0 = f64[64] reduce(p0, c_neg_zero), dimensions={1}, to_apply=add
      r1 = f64[64] reduce(p0, p_init), dimensions={1}, to_apply=add
      ROOT out = (f64[64], f64[64]) tuple(r0, r1)
    }
  )hlo";
  MatchOptimizedHlo(kReduceNegZeroAndParam, "CHECK-NOT: __ynn_fusion");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> r_mod,
                       ParseAndReturnVerifiedModule(kReduceNegZeroAndParam));
  Literal f64_neg_zero = LiteralUtil::CreateFull<double>({64, 64}, -0.0);
  Literal init_neg_zero = LiteralUtil::CreateR0<double>(-0.0);
  ASSERT_OK_AND_ASSIGN(Literal r_out, Execute(std::move(r_mod),
                                              {&f64_neg_zero, &init_neg_zero}));
  std::vector<Literal> parts = r_out.DecomposeTuple();
  ASSERT_EQ(parts.size(), 2);
  EXPECT_TRUE(std::signbit(parts[0].Get<double>({0})));
  EXPECT_TRUE(std::signbit(parts[1].Get<double>({0})));

  // Padded kReduceWindow with constant +0.0 and +1.0 stays fused into YNNPACK.
  for (absl::string_view init_str : {"0", "1"}) {
    const std::string fused_rw = absl::StrReplaceAll(
        R"hlo(
          HloModule padded_rw_pos_init
          add {
            lhs = f32[] parameter(0)
            rhs = f32[] parameter(1)
            ROOT sum = f32[] add(lhs, rhs)
          }
          ENTRY main {
            p0 = f32[4096] parameter(0)
            init = f32[] constant($init)
            ROOT rw = f32[2050] reduce-window(p0, init),
                window={size=2 stride=2 pad=2_2}, to_apply=add
          }
        )hlo",
        {{"$init", init_str}});
    MatchOptimizedHlo(fused_rw, R"(
      CHECK: ENTRY
      CHECK: __ynn_fusion
    )");
    // Also execute end-to-end so ynn_emitter sees the fused parameter init and
    // unwraps it back to the caller's non -0.0 constant without error.
    EXPECT_TRUE(RunAndCompare(fused_rw, ErrorSpec{1e-5, 1e-5}));
  }
}

// Dynamic shapes, non-row-major/rank-9 elementwise and constant ops, tiled or
// padded or non-default-memory-space or custom-bitwidth layouts, and invalid
// pad/reduce/elementwise invariants must be rejected cleanly by ynn_support.
TEST_F(YnnReduceEltwiseTest,
       RejectsDynamicUnsupportedLayoutsAndMalformedOpInvariants) {
  // With dynamic-padder disabled, bounded dynamic reduce stays out of YNNPACK.
  constexpr absl::string_view kDynamicReduce = R"hlo(
    HloModule dynamic_reduce
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT sum = f32[] add(lhs, rhs)
    }
    ENTRY main {
      p0 = f32[<=64,128] parameter(0)
      zero = f32[] constant(0)
      ROOT out = f32[128] reduce(p0, zero), dimensions={0}, to_apply=add
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> raw_dyn,
                       ParseAndReturnVerifiedModule(kDynamicReduce));
  EXPECT_FALSE(IsReduceLikeOpSupportedByYnn(
      raw_dyn->entry_computation()->root_instruction()));
  EXPECT_FALSE(IsInstructionPreferredByYnn(
      raw_dyn->entry_computation()->root_instruction()));
  HloModuleConfig dyn_cfg = GetModuleConfigForTest();
  dyn_cfg.mutable_debug_options().add_xla_disable_hlo_passes("dynamic_padder");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> opt_dyn,
                       GetOptimizedModule(kDynamicReduce, dyn_cfg));
  EXPECT_EQ(opt_dyn->ToString().find("__ynn_fusion"), std::string::npos);

  // Rank-9 elementwise stays out of YNNPACK and executes without error.
  constexpr absl::string_view kRank9Eltwise = R"hlo(
    HloModule rank9_eltwise
    ENTRY main {
      p0 = f32[1,1,1,1,1,1,1,1,4096] parameter(0)
      ROOT out = f32[1,1,1,1,1,1,1,1,4096] add(p0, p0)
    }
  )hlo";
  MatchOptimizedHlo(kRank9Eltwise, "CHECK-NOT: __ynn_fusion");

  // Direct unit checks on IsLayoutSupportedByYnn (including unbounded dynamic,
  // buffer, tuple, rank-0 with invalid layout attributes, tiled, split, tail
  // padding, metadata prefix, memory space, element_size_in_bits, column-major,
  // and wrong minor_to_major length/duplicates).
  EXPECT_TRUE(IsLayoutSupportedByYnn(ShapeUtil::MakeShape(F32, {})));
  EXPECT_TRUE(IsLayoutSupportedByYnn(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 16}, {1, 0})));
  EXPECT_TRUE(IsLayoutSupportedByYnn(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 16, 1}, {1, 0, 2})));
  EXPECT_FALSE(IsLayoutSupportedByYnn(ShapeUtil::MakeNil()));
  EXPECT_FALSE(IsLayoutSupportedByYnn(ShapeUtil::MakeTokenShape()));
  ASSERT_OK_AND_ASSIGN(Shape buf_shape,
                       ShapeUtil::MakeValidatedBufferShape(F32, {4096}));
  EXPECT_FALSE(IsLayoutSupportedByYnn(buf_shape));
  EXPECT_FALSE(IsLayoutSupportedByYnn(
      ShapeUtil::MakeShape(F32, {64, 128}, {true, false})));
  Shape unbounded =
      ShapeUtil::MakeShape(F32, {Shape::kUnboundedSize, 4096}, {true, false});
  EXPECT_FALSE(IsLayoutSupportedByYnn(unbounded));
  EXPECT_FALSE(IsLayoutSupportedByYnn(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 64}, {0, 1})));
  EXPECT_FALSE(IsLayoutSupportedByYnn(
      ShapeUtil::MakeShape(F32, {1, 1, 1, 1, 1, 1, 1, 1, 8})));

  Shape tiled = ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 64}, {1, 0});
  tiled.mutable_layout()->add_tiles()->add_dimensions(8);
  EXPECT_FALSE(IsLayoutSupportedByYnn(tiled));

  Shape split = ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 64}, {1, 0});
  split.mutable_layout()->add_split_configs(SplitConfig(0, {32}));
  EXPECT_FALSE(IsLayoutSupportedByYnn(split));

  Shape phys = ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 64}, {1, 0});
  *phys.mutable_layout()->mutable_physical_shape() =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 64}, {1, 0});
  EXPECT_FALSE(IsLayoutSupportedByYnn(phys));

  Shape tail_pad = ShapeUtil::MakeShapeWithDenseLayout(F32, {64}, {0});
  tail_pad.mutable_layout()->set_tail_padding_alignment_in_elements(4);
  EXPECT_FALSE(IsLayoutSupportedByYnn(tail_pad));

  Shape meta_prefix = ShapeUtil::MakeShape(F32, {});
  meta_prefix.mutable_layout()->set_dynamic_shape_metadata_prefix_bytes(8);
  EXPECT_FALSE(IsLayoutSupportedByYnn(meta_prefix));

  Shape scalar_host = ShapeUtil::MakeShape(F32, {});
  scalar_host.mutable_layout()->set_memory_space(5);
  EXPECT_FALSE(IsLayoutSupportedByYnn(scalar_host));

  Shape bad_bits = ShapeUtil::MakeShapeWithDenseLayout(F32, {64}, {0});
  bad_bits.mutable_layout()->set_element_size_in_bits(16);
  EXPECT_FALSE(IsLayoutSupportedByYnn(bad_bits));

  Shape good_bits = ShapeUtil::MakeShapeWithDenseLayout(F32, {64}, {0});
  good_bits.mutable_layout()->set_element_size_in_bits(32);
  EXPECT_TRUE(IsLayoutSupportedByYnn(good_bits));

  Shape bad_m2m = ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 64}, {1, 0});
  bad_m2m.mutable_layout()->clear_minor_to_major();
  bad_m2m.mutable_layout()->add_minor_to_major(0);
  EXPECT_FALSE(IsLayoutSupportedByYnn(bad_m2m));

  // Direct op-predicate checks: unbounded dynamic in
  // IsInstructionPreferredByYnn (no DCHECK), column-major constant/elementwise,
  // mismatched binary dtype, non-scalar/rank-mismatched pad and reduce-window.
  HloModule m("predicates", HloModuleConfig());
  HloComputation::Builder add_b("add");
  HloInstruction* a0 = add_b.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "a0"));
  HloInstruction* a1 = add_b.AddInstruction(
      HloInstruction::CreateParameter(1, ShapeUtil::MakeShape(F32, {}), "a1"));
  add_b.AddInstruction(HloInstruction::CreateBinary(
      ShapeUtil::MakeShape(F32, {}), HloOpcode::kAdd, a0, a1));
  HloComputation* add_comp = m.AddEmbeddedComputation(add_b.Build());

  HloComputation::Builder b("entry");
  HloInstruction* p_unb =
      b.AddInstruction(HloInstruction::CreateParameter(0, unbounded, "p_unb"));
  HloInstruction* exp_unb = b.AddInstruction(
      HloInstruction::CreateUnary(unbounded, HloOpcode::kExp, p_unb));
  Shape col_major = ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 64}, {0, 1});
  HloInstruction* p_col =
      b.AddInstruction(HloInstruction::CreateParameter(1, col_major, "p_col"));
  HloInstruction* add_col = b.AddInstruction(
      HloInstruction::CreateBinary(col_major, HloOpcode::kAdd, p_col, p_col));
  Literal c_lit = LiteralUtil::CreateR2<float>({{1.0f, 2.0f}, {3.0f, 4.0f}});
  *c_lit.mutable_shape_do_not_use()->mutable_layout() =
      LayoutUtil::MakeLayout({0, 1});
  HloInstruction* c_col =
      b.AddInstruction(HloInstruction::CreateConstant(std::move(c_lit)));
  Shape row_f32 = ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 64}, {1, 0});
  Shape row_bf16 = ShapeUtil::MakeShapeWithDenseLayout(BF16, {64, 64}, {1, 0});
  HloInstruction* p_row =
      b.AddInstruction(HloInstruction::CreateParameter(2, row_f32, "p_row"));
  HloInstruction* p_bf16 =
      b.AddInstruction(HloInstruction::CreateParameter(3, row_bf16, "p_bf16"));
  HloInstruction* mixed_bin = b.AddInstruction(
      HloInstruction::CreateBinary(row_f32, HloOpcode::kAdd, p_row, p_bf16));
  HloInstruction* vec_init = b.AddInstruction(HloInstruction::CreateParameter(
      4, ShapeUtil::MakeShape(F32, {2}), "vec_init"));
  HloInstruction* scalar_zero =
      b.AddInstruction(HloInstruction::CreateConstant(LiteralUtil::Zero(F32)));
  PaddingConfig pad_cfg_2d = MakeNoPaddingConfig(2);
  HloInstruction* bad_pad_val = b.AddInstruction(
      HloInstruction::CreatePad(row_f32, p_row, vec_init, pad_cfg_2d));
  PaddingConfig pad_cfg_1d = MakeNoPaddingConfig(1);
  HloInstruction* bad_pad_rank = b.AddInstruction(
      HloInstruction::CreatePad(row_f32, p_row, scalar_zero, pad_cfg_1d));
  HloInstruction* bad_red_init = b.AddInstruction(HloInstruction::CreateReduce(
      ShapeUtil::MakeShape(F32, {64}), p_row, vec_init, {1}, add_comp));
  HloInstruction* bad_red_dim = b.AddInstruction(HloInstruction::CreateReduce(
      ShapeUtil::MakeShape(F32, {64}), p_row, scalar_zero, {5}, add_comp));
  Window win_1d;
  WindowDimension* wd = win_1d.add_dimensions();
  wd->set_size(2);
  wd->set_stride(2);
  wd->set_window_dilation(1);
  wd->set_base_dilation(1);
  HloInstruction* bad_rw_rank =
      b.AddInstruction(HloInstruction::CreateReduceWindow(
          row_f32, p_row, scalar_zero, win_1d, add_comp));
  b.AddInstruction(HloInstruction::CreateTuple(
      {exp_unb, add_col, c_col, mixed_bin, bad_pad_val, bad_pad_rank,
       bad_red_init, bad_red_dim, bad_rw_rank}));
  m.AddEntryComputation(b.Build());

  EXPECT_FALSE(IsInstructionPreferredByYnn(exp_unb));
  EXPECT_FALSE(IsElementwiseOpSupportedByYnn(exp_unb));
  EXPECT_FALSE(IsElementwiseOpSupportedByYnn(add_col));
  EXPECT_FALSE(IsConstantSupportedByYnn(c_col));
  EXPECT_FALSE(IsElementwiseOpSupportedByYnn(mixed_bin));
  EXPECT_FALSE(IsPadOpSupportedByYnn(bad_pad_val));
  EXPECT_FALSE(IsPadOpSupportedByYnn(bad_pad_rank));
  EXPECT_FALSE(IsReduceLikeOpSupportedByYnn(bad_red_init));
  EXPECT_FALSE(IsReduceLikeOpSupportedByYnn(bad_red_dim));
  EXPECT_FALSE(IsInstructionPreferredByYnn(bad_red_dim));
  EXPECT_FALSE(IsReduceLikeOpSupportedByYnn(bad_rw_rank));
}

}  // namespace
}  // namespace xla::cpu
