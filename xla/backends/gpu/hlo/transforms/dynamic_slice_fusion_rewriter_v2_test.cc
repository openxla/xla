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

#include "xla/backends/gpu/hlo/transforms/dynamic_slice_fusion_rewriter_v2.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/match.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/transforms/dynamic_slice_annotator.h"
#include "xla/backends/gpu/hlo/transforms/dynamic_slice_fusion.h"
#include "xla/comparison_util.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/copy_insertion.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/platform_util.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/platform_id.h"  // IWYU pragma: keep
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

using Offset = DynamicSliceFusion::Offset;
using Param = DynamicSliceFusion::Parameter;
using Result = DynamicSliceFusion::Result;

static constexpr absl::string_view kFakeTarget = "fake_target";

DynamicSliceConfig MakeConfig(int64_t loop_index, int64_t offset,
                              int64_t stride) {
  DynamicSliceConfig config;
  config.set_loop_index(loop_index);
  config.mutable_linear()->set_byte_offset(offset);
  config.mutable_linear()->set_byte_stride(stride);
  return config;
}

DynamicSliceConfig MakeStaticConfig(int64_t offset) {
  DynamicSliceConfig config;
  config.mutable_linear()->set_byte_offset(offset);
  config.mutable_linear()->set_byte_stride(0);
  return config;
}

const HloComputation* FindDsfBody(HloModule* module) {
  for (HloComputation* comp : module->computations()) {
    if (absl::StrContains(comp->name(), "dynamic-slice-fusion")) {
      return comp;
    }
  }
  return nullptr;
}

int64_t CountInstructionsWithOpcode(const HloComputation* computation,
                                    HloOpcode opcode) {
  return absl::c_count_if(computation->instructions(),
                          [opcode](const HloInstruction* instr) {
                            return instr->opcode() == opcode;
                          });
}

class DynamicSliceFusionRewriterV2Test : public HloHardwareIndependentTestBase {
  void SetUp() override {
    auto maybe_name = PlatformUtil::CanonicalPlatformName("gpu");
    CHECK_OK(maybe_name);
    auto maybe_platform_id =
        PlatformUtil::GetPlatformIdFromCanonicalName(maybe_name.value());
    CHECK_OK(maybe_platform_id);
    platform_id_ = maybe_platform_id.value();
  }

 protected:
  stream_executor::PlatformId platform_id() const { return platform_id_; }

  using Options = DynamicSliceFusionRewriterV2::Options;
  using OptLevel = DynamicSliceFusionRewriterV2::OptLevel;

  static Options DefaultOptions(OptLevel opt_level = OptLevel::kO1) {
    Options options;
    options.predicate = [](const HloInstruction* instr) {
      auto* custom_call = DynCast<HloCustomCallInstruction>(instr);
      return custom_call != nullptr &&
             custom_call->custom_call_target() == kFakeTarget;
    };
    options.opt_level = opt_level;
    return options;
  }

  HloPassPipeline MakePipeline(OptLevel opt_level = OptLevel::kO1) {
    return MakePipeline(DefaultOptions(opt_level));
  }

  HloPassPipeline MakePipeline(Options options) {
    HloPassPipeline pipeline("test-pipeline");
    pipeline.AddPass<DynamicSliceAnnotator>();
    pipeline.AddPass<DynamicSliceFusionRewriterV2>(platform_id(),
                                                   std::move(options));
    return pipeline;
  }

 private:
  stream_executor::PlatformId platform_id_;
};

//===----------------------------------------------------------------------===//
// Sliced operand tests
//===----------------------------------------------------------------------===//

TEST_F(DynamicSliceFusionRewriterV2Test, SlicedOperands) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %p1 = f32[2,8,8]{2,1,0} parameter(1)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      %slice1 = f32[1,8,8]{2,1,0} slice(%p1), slice={[1:2], [0:8], [0:8]}
      %bitcast1 = f32[8,8]{1,0} bitcast(%slice1)
      ROOT %hero = f32[8,8]{1,0} custom-call(%bitcast0, %bitcast1),
        custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK-DAG:   {{.*}} f32[2,8,8]{2,1,0} parameter(0)
    ; CHECK-DAG:   {{.*}} f32[2,8,8]{2,1,0} parameter(1)
    ; CHECK-DAG:   {{.*}} f32[1,8,8]{2,1,0} slice(
    ; CHECK-DAG:   {{.*}} f32[8,8]{1,0} bitcast(
    ; CHECK-DAG:   {{.*}} f32[1,8,8]{2,1,0} slice(
    ; CHECK-DAG:   {{.*}} f32[8,8]{1,0} bitcast(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%p0, %p1),
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_288 = ShapeUtil::MakeShape(F32, {2, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(
        params,
        ElementsAre(
            Param{0, f32_288, f32_188, MakeStaticConfig(256), std::nullopt},
            Param{1, f32_288, f32_188, MakeStaticConfig(256), std::nullopt}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, SlicedOperandsDuplicateSlice) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      %slice1 = f32[1,8,8]{2,1,0} slice(%p0), slice={[0:1], [0:8], [0:8]}
      %bitcast1 = f32[8,8]{1,0} bitcast(%slice1)
      ROOT %hero = f32[8,8]{1,0} custom-call(%bitcast0, %bitcast1),
        custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       [[P0:%[^ ]+]] = f32[2,8,8]{2,1,0} parameter(0)
    ; CHECK:       {{.*}} = f32[1,8,8]{2,1,0} slice([[P0]])
    ; CHECK-SAME:    slice={[1:2], [0:8], [0:8]}
    ; CHECK:       {{.*}} = f32[8,8]{1,0} bitcast(
    ; CHECK:       {{.*}} = f32[1,8,8]{2,1,0} slice([[P0]])
    ; CHECK-SAME:    slice={[0:1], [0:8], [0:8]}
    ; CHECK:       {{.*}} = f32[8,8]{1,0} bitcast(
    ; CHECK:       ROOT {{.*}} = f32[8,8]{1,0} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} = f32[8,8]{1,0} fusion(%p0),
    ; CHECK:              kind=kCustom
    ; CHECK:     }
  )";

  auto f32_288 = ShapeUtil::MakeShape(F32, {2, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(
        params,
        ElementsAre(
            Param{0, f32_288, f32_188, MakeStaticConfig(256), std::nullopt},
            Param{0, f32_288, f32_188, MakeStaticConfig(0), std::nullopt}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, NotContiguousSliceNotFused) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[8,8]{1,0} parameter(0)
      %slice0 = f32[4,4]{1,0} slice(%p0), slice={[0:4], [0:4]}
      ROOT %hero = f32[4,4]{1,0} custom-call(%slice0),
        custom_call_target="fake_target"
    }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), std::nullopt);
}

TEST_F(DynamicSliceFusionRewriterV2Test, NonNoOpInSliceChainNotFused) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %negate = f32[1,8,8]{2,1,0} negate(%slice0)
      %bitcast0 = f32[8,8]{1,0} bitcast(%negate)
      ROOT %hero = f32[8,8]{1,0} custom-call(%bitcast0),
        custom_call_target="fake_target"
    }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), std::nullopt);
}

TEST_F(DynamicSliceFusionRewriterV2Test, TokenOperandNotFused) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %token0 = token[] after-all()
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      ROOT %hero = f32[8,8]{1,0} custom-call(%bitcast0, %token0),
        custom_call_target="fake_target", custom_call_has_side_effect=true
    }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), std::nullopt);
}

TEST_F(DynamicSliceFusionRewriterV2Test, TokenResultNotFused) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      ROOT %hero = token[] custom-call(%bitcast0),
        custom_call_target="fake_target", custom_call_has_side_effect=true
    }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), std::nullopt);
}

TEST_F(DynamicSliceFusionRewriterV2Test, TokenTupleResultNotFused) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      %hero = (f32[8,8]{1,0}, token[]) custom-call(%bitcast0),
        custom_call_target="fake_target", custom_call_has_side_effect=true
      ROOT %gte0 = f32[8,8]{1,0} get-tuple-element(%hero), index=0
    }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), std::nullopt);
}

TEST_F(DynamicSliceFusionRewriterV2Test, DSWithConstantOffset) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[4,8,8]{2,1,0} parameter(0)
      %c0 = s32[] constant(0)
      %c1 = s32[] constant(1)
      %ds = f32[1,8,8]{2,1,0} dynamic-slice(%p0, %c1, %c0, %c0),
        dynamic_slice_sizes={1,8,8}
      %bitcast = f32[8,8]{1,0} bitcast(%ds)
      ROOT %hero = f32[8,8]{1,0} custom-call(%bitcast),
        custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%p0),
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    std::vector<Offset> offsets = {{0, Offset::Constant(1)},
                                   {1, Offset::Constant(0)},
                                   {2, Offset::Constant(0)}};
    EXPECT_THAT(params, ElementsAre(Param{0, f32_488, f32_188,
                                          MakeStaticConfig(256), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, SlicedOperandWithTupleResult) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %p1 = f32[8,8]{1,0} parameter(1)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      ROOT %hero = (f32[8,8]{1,0}, f32[8,8]{1,0}) custom-call(%bitcast0, %p1),
        custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} = f32[2,8,8]{2,1,0} parameter({{.*}})
    ; CHECK:       {{.*}} = f32[1,8,8]{2,1,0} slice({{.*}})
    ; CHECK-SAME:    slice={[1:2], [0:8], [0:8]}
    ; CHECK:       {{.*}} = f32[8,8]{1,0} bitcast(
    ; CHECK:       {{.*}} = f32[8,8]{1,0} parameter({{.*}})
    ; CHECK:       {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:       {{.*}} get-tuple-element(
    ; CHECK:       {{.*}} get-tuple-element(
    ; CHECK:       ROOT {{.*}} tuple(
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%p0, %p1),
    ; CHECK:              kind=kCustom
    ; CHECK:     }
  )";

  auto f32_288 = ShapeUtil::MakeShape(F32, {2, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(
        params,
        ElementsAre(
            Param{0, f32_288, f32_188, MakeStaticConfig(256), std::nullopt},
            Param{1, f32_88, f32_88, std::nullopt, std::nullopt}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88,
                                            std::nullopt, std::nullopt},
                                     Result{std::nullopt, 1, f32_88, f32_88,
                                            std::nullopt, std::nullopt}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

//===----------------------------------------------------------------------===//
// Dynamic slice operand tests
//===----------------------------------------------------------------------===//

TEST_F(DynamicSliceFusionRewriterV2Test, DynamicSlicedOperands) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[4,8,8] get-tuple-element(p0), index=1
      accum = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      ds = f32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bitcast = f32[8,8] bitcast(ds)
      hero = f32[8,8] custom-call(bitcast, accum),
          custom_call_target="fake_target"
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, input, hero)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[4,8,8] parameter(0)
      accum = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, input, accum)
      ROOT while = (s32[], f32[4,8,8], f32[8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  // Captures: input(p0), ivar(p1), accum(p2). Constants sunk into fusion.
  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(
        params,
        ElementsAre(Param{0, f32_488, f32_188, MakeConfig(0, 0, 256), offsets},
                    Param{2, f32_88, f32_88, std::nullopt, std::nullopt}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

//===----------------------------------------------------------------------===//
// Dynamic update slice result tests
//===----------------------------------------------------------------------===//

TEST_F(DynamicSliceFusionRewriterV2Test, DynamicUpdateSliceResult) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[4,8,8] get-tuple-element(p0), index=1
      output = f32[4,8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      ds = f32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bitcast_in = f32[8,8] bitcast(ds)
      hero = f32[8,8] custom-call(bitcast_in),
          custom_call_target="fake_target"
      bitcast_out = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(output, bitcast_out, ivar, c0, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[4,8,8]) tuple(next_ivar, input, dus)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[4,8,8] parameter(0)
      output = f32[4,8,8] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8], f32[4,8,8]) tuple(c0, input, output)
      ROOT while = (s32[], f32[4,8,8], f32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  // Captures: input(p0), ivar(p1), output(p2). Constants sunk into fusion.
  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_488, f32_188,
                                          MakeConfig(0, 0, 256), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{2, 0, f32_488, f32_188,
                                            MakeConfig(0, 0, 256), offsets}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, DUSOnlyNoSlicedInput) {
  // Hero takes an unsliced input and writes output via bitcast → DUS into a
  // stacked buffer. This mirrors the real-world pattern where a transpose
  // fusion produces a gradient slice that is DUS-ed into a stacked buffer.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[8,8], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[8,8] get-tuple-element(p0), index=1
      output = f32[4,8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      hero = f32[8,8] custom-call(input),
          custom_call_target="fake_target"
      bitcast_out = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(output, bitcast_out, ivar, c0, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[8,8], f32[4,8,8]) tuple(next_ivar, input, dus)
    }

    condition {
      p0 = (s32[], f32[8,8], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[8,8] parameter(0)
      output = f32[4,8,8] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[8,8], f32[4,8,8]) tuple(c0, input, output)
      ROOT while = (s32[], f32[8,8], f32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  // Captures: input(p0), output(p1), ivar(p2). Constants sunk into fusion.
  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(2)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_88, f32_88, std::nullopt,
                                          std::nullopt}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{1, 0, f32_488, f32_188,
                                            MakeConfig(0, 0, 256), offsets}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, DUSWithConstantOffset) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[8,8]{1,0} parameter(0)
      %p1 = f32[4,8,8]{2,1,0} parameter(1)
      %hero = f32[8,8]{1,0} custom-call(%p0),
        custom_call_target="fake_target"
      %bitcast = f32[1,8,8]{2,1,0} bitcast(%hero)
      %c0 = s32[] constant(0)
      ROOT %dus = f32[4,8,8]{2,1,0} dynamic-update-slice(
        %p1, %bitcast, %c0, %c0, %c0)
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%p0, %p1),
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_88, f32_88, std::nullopt,
                                          std::nullopt}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    std::vector<Offset> offsets = {{0, Offset::Constant(0)},
                                   {1, Offset::Constant(0)},
                                   {2, Offset::Constant(0)}};
    EXPECT_THAT(results, ElementsAre(Result{1, 0, f32_488, f32_188,
                                            MakeStaticConfig(0), offsets}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, DUSWithConstantHeroOperand) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[4,8,8]{2,1,0} parameter(0)
      %input = f32[8,8]{1,0} constant({
        {1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1},
        {1, 1, 1, 1, 1, 1, 1, 1}})
      %hero = f32[8,8]{1,0} custom-call(%input),
        custom_call_target="fake_target"
      %bitcast = f32[1,8,8]{2,1,0} bitcast(%hero)
      %c0 = s32[] constant(0)
      ROOT %dus = f32[4,8,8]{2,1,0} dynamic-update-slice(
        %p0, %bitcast, %c0, %c0, %c0)
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%input, %p0),
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_88, f32_88, std::nullopt,
                                          std::nullopt}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    std::vector<Offset> offsets = {{0, Offset::Constant(0)},
                                   {1, Offset::Constant(0)},
                                   {2, Offset::Constant(0)}};
    EXPECT_THAT(results, ElementsAre(Result{1, 0, f32_488, f32_188,
                                            MakeStaticConfig(0), offsets}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, DUSNotRootNotFused) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[4,8,8] get-tuple-element(p0), index=1
      output = f32[4,8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      ds = f32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bitcast_in = f32[8,8] bitcast(ds)
      hero = f32[8,8] custom-call(bitcast_in),
          custom_call_target="fake_target"
      bitcast_out = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(output, bitcast_out, ivar, c0, c0)
      negate = f32[4,8,8] negate(dus)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[4,8,8]) tuple(
        next_ivar, input, negate)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[4,8,8] parameter(0)
      output = f32[4,8,8] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8], f32[4,8,8]) tuple(c0, input, output)
      ROOT while = (s32[], f32[4,8,8], f32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  // Only DS fused (DUS not root). Captures: input(p0), ivar(p1).
  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_488, f32_188,
                                          MakeConfig(0, 0, 256), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, MixedSlicedAndUnslicedOperands) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %p1 = f32[8,8]{1,0} parameter(1)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      ROOT %hero = f32[8,8]{1,0} custom-call(%bitcast0, %p1),
        custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} = f32[2,8,8]{2,1,0} parameter({{.*}})
    ; CHECK:       {{.*}} = f32[1,8,8]{2,1,0} slice({{.*}})
    ; CHECK-SAME:    slice={[1:2], [0:8], [0:8]}
    ; CHECK:       {{.*}} = f32[8,8]{1,0} bitcast(
    ; CHECK:       {{.*}} = f32[8,8]{1,0} parameter({{.*}})
    ; CHECK:       ROOT {{.*}} = f32[8,8]{1,0} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%p0, %p1),
    ; CHECK:              kind=kCustom
    ; CHECK:     }
  )";

  auto f32_288 = ShapeUtil::MakeShape(F32, {2, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(
        params,
        ElementsAre(
            Param{0, f32_288, f32_188, MakeStaticConfig(256), std::nullopt},
            Param{1, f32_88, f32_88, std::nullopt, std::nullopt}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

//===----------------------------------------------------------------------===//
// Memory-space annotations
//===----------------------------------------------------------------------===//

TEST_F(DynamicSliceFusionRewriterV2Test, RemapsAndMergesOperandMemorySpaces) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      weights = f32[2,8,8]{2,1,0:S(1)} parameter(0)
      input = f32[8,8]{1,0} parameter(1)
      slice = f32[1,8,8]{2,1,0} slice(weights), slice={[1:2],[0:8],[0:8]}
      view = f32[8,8]{1,0} bitcast(slice)
      ROOT call = f32[8,8]{1,0} custom-call(input, view, view),
        custom_call_target="fake_target",
        frontend_attributes={operands_memory_spaces="{0:1,1:7,2:7}", test_attribute="call"}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, MakePipeline().Run(module.get()));
  ASSERT_TRUE(changed);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(fusion->operand_count(), 2);
  EXPECT_EQ(fusion->operand(0)->name(), "weights");
  EXPECT_EQ(fusion->operand(1)->name(), "input");
  EXPECT_EQ(fusion->get_frontend_attribute("operands_memory_spaces"),
            "{0:7,1:7}");
  EXPECT_EQ(fusion->get_frontend_attribute("test_attribute"), "call");
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       PreservesFrontendAttributesWithDefaultMemorySpaces) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[2,8,8]{2,1,0} parameter(0)
      slice = f32[1,8,8]{2,1,0} slice(input), slice={[1:2],[0:8],[0:8]}
      ROOT call = f32[1,8,8]{2,1,0} custom-call(slice),
        custom_call_target="fake_target",
        frontend_attributes={operands_memory_spaces="{0:0}", results_memory_spaces="{0:0}", test_attribute="call"}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, MakePipeline().Run(module.get()));
  ASSERT_TRUE(changed);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(fusion->get_frontend_attribute("test_attribute"), "call");
  EXPECT_FALSE(
      fusion->get_frontend_attribute("operands_memory_spaces").has_value());
  EXPECT_FALSE(
      fusion->get_frontend_attribute("results_memory_spaces").has_value());
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       PreservesUpdateSliceFrontendAttributes) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[1,8,8]{2,1,0} parameter(0)
      destination = f32[4,8,8]{2,1,0} parameter(1)
      zero = s32[] constant(0)
      call = f32[1,8,8]{2,1,0} custom-call(input),
        custom_call_target="fake_target",
        frontend_attributes={results_memory_spaces="{0:7}", test_attribute="call"}
      ROOT update = f32[4,8,8]{2,1,0} dynamic-update-slice(destination, call, zero, zero, zero),
        frontend_attributes={test_attribute="update"}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, MakePipeline().Run(module.get()));
  ASSERT_TRUE(changed);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(fusion->operand(1)->name(), "destination");
  EXPECT_EQ(fusion->get_frontend_attribute("test_attribute"), "update");
  EXPECT_EQ(fusion->get_frontend_attribute("operands_memory_spaces"), "{1:7}");
  EXPECT_EQ(fusion->get_frontend_attribute("results_memory_spaces"), "{0:7}");
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       UpdateSliceWithControlDependenciesNotFused) {
  constexpr absl::string_view kHlo = R"(
    HloModule test

    callee {
      ROOT input = f32[1,8,8]{2,1,0} parameter(0)
    }

    ENTRY main {
      input = f32[2,8,8]{2,1,0} parameter(0)
      destination = f32[4,8,8]{2,1,0} parameter(1)
      zero = s32[] constant(0)
      slice = f32[1,8,8]{2,1,0} slice(input), slice={[0:1],[0:8],[0:8]}
      tuple = (f32[1,8,8]{2,1,0}) tuple(slice)
      barrier = (f32[1,8,8]{2,1,0}) opt-barrier(tuple)
      operand = f32[1,8,8]{2,1,0} get-tuple-element(barrier), index=0
      call = f32[1,8,8]{2,1,0} custom-call(operand),
        custom_call_target="fake_target", called_computations={callee}
      ROOT update = f32[4,8,8]{2,1,0} dynamic-update-slice(destination, call, zero, zero, zero)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloComputation* entry = module->entry_computation();
  ASSERT_OK(entry->parameter_instruction(0)->AddControlDependencyTo(
      entry->root_instruction()));
  ASSERT_OK(DynamicSliceAnnotator().Run(module.get()).status());
  const std::string original = module->ToString();

  DynamicSliceFusionRewriterV2 rewriter(platform_id(),
                                        DefaultOptions(OptLevel::kO2));
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(module->ToString(), original);
}

TEST_F(DynamicSliceFusionRewriterV2Test, PropagatesTupleResultMemorySpaces) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[8,8]{1,0} parameter(0)
      destination = f32[4,8,8]{2,1,0} parameter(1)
      zero = s32[] constant(0)
      call = (f32[8,8]{1,0}, f32[8,8]{1,0}) custom-call(input),
        custom_call_target="fake_target",
        frontend_attributes={results_memory_spaces="{0:2,1:7}"}
      first = f32[8,8]{1,0} get-tuple-element(call), index=0,
        frontend_attributes={test_attribute="first"}
      second = f32[8,8]{1,0} get-tuple-element(call), index=1
      view = f32[1,8,8]{2,1,0} bitcast(second)
      update = f32[4,8,8]{2,1,0} dynamic-update-slice(destination, view, zero, zero, zero),
        frontend_attributes={test_attribute="update"}
      ROOT result = (f32[8,8]{1,0}, f32[4,8,8]{2,1,0}) tuple(first, update)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, MakePipeline().Run(module.get()));
  ASSERT_TRUE(changed);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(fusion->operand(1)->name(), "destination");
  EXPECT_EQ(fusion->get_frontend_attribute("operands_memory_spaces"), "{1:7}");
  EXPECT_EQ(fusion->get_frontend_attribute("results_memory_spaces"),
            "{0:2,1:7}");
  EXPECT_FALSE(fusion->get_frontend_attribute("test_attribute").has_value());
  const HloInstruction* result =
      module->entry_computation()->root_instruction();
  EXPECT_EQ(result->operand(0)->get_frontend_attribute("test_attribute"),
            "first");
  EXPECT_EQ(result->operand(1)->get_frontend_attribute("test_attribute"),
            "update");
}

TEST_F(DynamicSliceFusionRewriterV2Test, AliasedSlicedOperandMemorySpaces) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[2,8,8]{2,1,0} parameter(0)
      slice = f32[1,8,8]{2,1,0} slice(input), slice={[1:2],[0:8],[0:8]}
      tuple = (f32[1,8,8]{2,1,0}) tuple(slice)
      barrier = (f32[1,8,8]{2,1,0}) opt-barrier(tuple)
      view = f32[1,8,8]{2,1,0} get-tuple-element(barrier), index=0
      ROOT call = f32[1,8,8]{2,1,0} custom-call(view),
        custom_call_target="fake_target", output_to_operand_aliasing={{}: (0, {})},
        frontend_attributes={$attribute="{0:7}"}
    }
  )";
  for (absl::string_view attribute :
       {"operands_memory_spaces", "results_memory_spaces"}) {
    SCOPED_TRACE(attribute);
    std::string hlo = absl::StrReplaceAll(kHlo, {{"$attribute", attribute}});
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    DynamicSliceFusionRewriterV2 rewriter(platform_id(),
                                          DefaultOptions(OptLevel::kO2));
    ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
    ASSERT_TRUE(changed);
    const HloInstruction* fusion =
        module->entry_computation()->root_instruction();
    ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
    ASSERT_EQ(fusion->operand_count(), 1);
    EXPECT_EQ(fusion->operand(0)->name(), "input");
    EXPECT_EQ(fusion->get_frontend_attribute("results_memory_spaces"), "{0:7}");
    if (attribute == "operands_memory_spaces") {
      EXPECT_EQ(fusion->get_frontend_attribute("operands_memory_spaces"),
                "{0:7}");
    } else {
      EXPECT_FALSE(
          fusion->get_frontend_attribute("operands_memory_spaces").has_value());
    }
  }
}

TEST_F(DynamicSliceFusionRewriterV2Test, AliasedTupleResultUpdateMemorySpaces) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[8,8]{1,0} parameter(0)
      destination = f32[4,8,8]{2,1,0} parameter(1)
      zero = s32[] constant(0)
      call = (f32[8,8]{1,0}, f32[8,8]{1,0}) custom-call(input),
        custom_call_target="fake_target", output_to_operand_aliasing={{1}: (0, {})},
        frontend_attributes={$attribute="{$index:7}"}
      first = f32[8,8]{1,0} get-tuple-element(call), index=0
      second = f32[8,8]{1,0} get-tuple-element(call), index=1
      view = f32[1,8,8]{2,1,0} bitcast(second)
      update = f32[4,8,8]{2,1,0} dynamic-update-slice(destination, view, zero, zero, zero),
        backend_config={"dynamic_slice_config":{"linear":{"byte_offset":"0","byte_stride":"0"}}}
      ROOT result = (f32[8,8]{1,0}, f32[4,8,8]{2,1,0}) tuple(first, update)
    }
  )";
  for (absl::string_view attribute :
       {"operands_memory_spaces", "results_memory_spaces"}) {
    SCOPED_TRACE(attribute);
    const bool operand_annotation = attribute == "operands_memory_spaces";
    std::string hlo =
        absl::StrReplaceAll(kHlo, {{"$attribute", attribute},
                                   {"$index", operand_annotation ? "0" : "1"}});
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    DynamicSliceFusionRewriterV2 rewriter(platform_id(), DefaultOptions());
    ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
    ASSERT_TRUE(changed);
    const HloInstruction* fusion =
        module->entry_computation()->root_instruction()->operand(0)->operand(0);
    ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
    ASSERT_EQ(fusion->operand_count(), 2);
    EXPECT_EQ(fusion->operand(0)->name(), "input");
    EXPECT_EQ(fusion->operand(1)->name(), "destination");
    EXPECT_EQ(fusion->get_frontend_attribute("operands_memory_spaces"),
              operand_annotation ? "{0:7,1:7}" : "{1:7}");
    EXPECT_EQ(fusion->get_frontend_attribute("results_memory_spaces"), "{1:7}");
  }
}

TEST_F(DynamicSliceFusionRewriterV2Test, AliasedSliceUpdateMemorySpaces) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[4,8,8]{2,1,0} parameter(0)
      other = f32[4,8,8]{2,1,0} parameter(1)
      zero = s32[] constant(0)
      offset = s32[] constant($offset)
      slice = f32[1,8,8]{2,1,0} slice(input), slice={[1:2],[0:8],[0:8]}
      view = f32[8,8]{1,0} bitcast(slice)
      call = (f32[8,8]{1,0}, f32[8,8]{1,0}) custom-call(view),
        custom_call_target="fake_target", output_to_operand_aliasing={{1}: (0, {})},
        frontend_attributes={results_memory_spaces="{1:7}"}
      first = f32[8,8]{1,0} get-tuple-element(call), index=0
      second = f32[8,8]{1,0} get-tuple-element(call), index=1
      update_view = f32[1,8,8]{2,1,0} bitcast(second)
      update = f32[4,8,8]{2,1,0} dynamic-update-slice($destination, update_view, offset, zero, zero)
      ROOT result = (f32[8,8]{1,0}, f32[4,8,8]{2,1,0}) tuple(first, update)
    }
  )";
  for (absl::string_view destination : {"input", "other"}) {
    for (absl::string_view offset : {"1", "2"}) {
      SCOPED_TRACE(destination);
      SCOPED_TRACE(offset);
      std::string hlo = absl::StrReplaceAll(
          kHlo, {{"$destination", destination}, {"$offset", offset}});
      ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
      ASSERT_OK(DynamicSliceAnnotator().Run(module.get()).status());
      DynamicSliceFusionRewriterV2 rewriter(platform_id(), DefaultOptions());
      ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
      ASSERT_TRUE(changed);
      const HloInstruction* fusion =
          module->entry_computation()->root_instruction()->operand(0)->operand(
              0);
      ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
      const bool captures_update = destination != "input" || offset == "1";
      EXPECT_EQ(
          CountInstructionsWithOpcode(fusion->fused_instructions_computation(),
                                      HloOpcode::kDynamicUpdateSlice),
          captures_update ? 1 : 0);
      EXPECT_EQ(fusion->operand_count(), destination == "input" ? 1 : 2);
      if (captures_update) {
        EXPECT_EQ(fusion->get_frontend_attribute("operands_memory_spaces"),
                  destination == "input" ? "{0:7}" : "{1:7}");
      } else {
        EXPECT_FALSE(fusion->get_frontend_attribute("operands_memory_spaces")
                         .has_value());
        EXPECT_EQ(module->entry_computation()
                      ->root_instruction()
                      ->operand(1)
                      ->opcode(),
                  HloOpcode::kDynamicUpdateSlice);
      }
      EXPECT_EQ(fusion->get_frontend_attribute("results_memory_spaces"),
                "{1:7}");
    }
  }
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       AliasedSliceUpdateWithOtherReadLeavesUpdateOutside) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[256]{0} parameter(0)
      offset = s32[] constant(64)
      slice = f32[128]{0} slice(input), slice={[64:192]}
      other = f32[128]{0} slice(input), slice={[0:128]}
      call = f32[128]{0} custom-call(slice, other),
        custom_call_target="fake_target", output_to_operand_aliasing={{}: (0, {})}
      ROOT update = f32[256]{0} dynamic-update-slice(input, call, offset)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, MakePipeline().Run(module.get()));
  ASSERT_TRUE(changed);
  const HloInstruction* update =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(update->opcode(), HloOpcode::kDynamicUpdateSlice);
  const HloInstruction* fusion = update->operand(1);
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  const HloComputation* body = fusion->fused_instructions_computation();
  EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kSlice), 2);
  EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kDynamicUpdateSlice),
            0);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       AliasedSliceUpdateSeparatesExternalBitcastRead) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      p = f32[256]{0} parameter(0)
      input = f32[256]{0} negate(p)
      view = $view_shape bitcast(input)
      offset = s32[] constant(64)
      slice = f32[128]{0} slice(input), slice={[64:192]}
      call = f32[128]{0} custom-call(slice, view),
        custom_call_target="fake_target", output_to_operand_aliasing={{}: (0, {})}
      ROOT update = f32[256]{0} dynamic-update-slice(input, call, offset)
    }
  )";
  GpuAliasInfo alias_info(se::DeviceDescription{});
  for (absl::string_view view_shape : {"f32[256]{0}", "f32[2,128]{1,0}"}) {
    SCOPED_TRACE(view_shape);
    std::string hlo = absl::StrReplaceAll(kHlo, {{"$view_shape", view_shape}});
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    auto pipeline = MakePipeline();
    ASSERT_OK_AND_ASSIGN(bool changed, pipeline.Run(module.get()));
    ASSERT_TRUE(changed);
    HloInstruction* fusion = module->entry_computation()->root_instruction();
    ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
    ASSERT_EQ(fusion->operand_count(), 2);
    ASSERT_EQ(fusion->operand(0)->opcode(), HloOpcode::kNegate);
    ASSERT_EQ(fusion->operand(1)->opcode(), HloOpcode::kBitcast);
    {
      ASSERT_OK_AND_ASSIGN(auto aliases,
                           HloAliasAnalysis::Run(module.get(), &alias_info));
      ASSERT_EQ(&aliases->GetUniqueBufferAt(fusion->operand(0)),
                &aliases->GetUniqueBufferAt(fusion->operand(1)));
    }

    CopyInsertion copy_insertion(&alias_info);
    ASSERT_OK(copy_insertion.Run(module.get()).status());

    ASSERT_OK_AND_ASSIGN(auto aliases,
                         HloAliasAnalysis::Run(module.get(), &alias_info));
    EXPECT_EQ(&aliases->GetUniqueBufferAt(fusion),
              &aliases->GetUniqueBufferAt(fusion->operand(0)));
    EXPECT_NE(&aliases->GetUniqueBufferAt(fusion),
              &aliases->GetUniqueBufferAt(fusion->operand(1)))
        << module->ToString();
  }
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       AliasedSliceUpdateWithOtherWriteLeavesAliasedUpdateOutside) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[256]{0} parameter(0)
      destination = f32[256]{0} parameter(1)
      zero = s32[] constant(0)
      offset = s32[] constant(64)
      slice = f32[128]{0} slice(input), slice={[64:192]}
      call = (f32[128]{0}, f32[128]{0}) custom-call(slice),
        custom_call_target="fake_target", output_to_operand_aliasing={{0}: (0, {})},
        frontend_attributes={results_memory_spaces="{0:7,1:2}"}
      first = f32[128]{0} get-tuple-element(call), index=0
      second = f32[128]{0} get-tuple-element(call), index=1
      update = f32[256]{0} dynamic-update-slice($destination, first, offset)
      other = f32[256]{0} dynamic-update-slice($destination, second, zero)
      ROOT result = (f32[256]{0}, f32[256]{0}) tuple(update, other)
    }
  )";
  for (absl::string_view destination : {"input", "destination"}) {
    SCOPED_TRACE(destination);
    std::string hlo =
        absl::StrReplaceAll(kHlo, {{"$destination", destination}});
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(bool changed, MakePipeline().Run(module.get()));
    ASSERT_TRUE(changed);
    const HloInstruction* root =
        module->entry_computation()->root_instruction();
    EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kDynamicUpdateSlice);
    ASSERT_EQ(root->operand(1)->opcode(), HloOpcode::kGetTupleElement);
    const HloInstruction* fusion = root->operand(1)->operand(0);
    ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
    const HloComputation* body = fusion->fused_instructions_computation();
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kSlice), 1);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kDynamicUpdateSlice),
              1);
    EXPECT_EQ(fusion->get_frontend_attribute("operands_memory_spaces"),
              destination == "input" ? "{0:2}" : "{1:2}");
    EXPECT_EQ(fusion->get_frontend_attribute("results_memory_spaces"),
              "{0:7,1:2}");
  }
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       AliasedSliceUpdateWithOtherReadAndWriteLeavesUpdatesOutside) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[256]{0} parameter(0)
      zero = s32[] constant(0)
      offset = s32[] constant(64)
      slice = f32[128]{0} slice(input), slice={[64:192]}
      other_slice = f32[128]{0} slice(input), slice={[0:128]}
      call = (f32[128]{0}, f32[128]{0}) custom-call(slice, other_slice),
        custom_call_target="fake_target", output_to_operand_aliasing={{0}: (0, {})}
      first = f32[128]{0} get-tuple-element(call), index=0
      second = f32[128]{0} get-tuple-element(call), index=1
      update = f32[256]{0} dynamic-update-slice(input, first, offset)
      other_update = f32[256]{0} dynamic-update-slice(input, second, zero)
      ROOT result = (f32[256]{0}, f32[256]{0}) tuple(update, other_update)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, MakePipeline().Run(module.get()));
  ASSERT_TRUE(changed);
  const HloComputation* body = FindDsfBody(module.get());
  ASSERT_NE(body, nullptr);
  EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kSlice), 2);
  EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kDynamicUpdateSlice),
            0);
  for (const HloInstruction* update :
       module->entry_computation()->root_instruction()->operands()) {
    ASSERT_EQ(update->opcode(), HloOpcode::kDynamicUpdateSlice);
    ASSERT_EQ(update->operand(1)->opcode(), HloOpcode::kGetTupleElement);
    ASSERT_EQ(update->operand(1)->operand(0)->opcode(), HloOpcode::kFusion);
    EXPECT_EQ(update->operand(1)->operand(0)->fused_instructions_computation(),
              body);
  }
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       AliasedDirectResultWithOtherWriteLeavesUpdateOutside) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[256]{0} parameter(0)
      weights = f32[256]{0} parameter(1)
      zero = s32[] constant(0)
      slice = f32[128]{0} slice(weights), slice={[0:128]}
      call = (f32[256]{0}, f32[128]{0}) custom-call(input, slice),
        custom_call_target="fake_target", output_to_operand_aliasing={{0}: (0, {})}
      first = f32[256]{0} get-tuple-element(call), index=0
      second = f32[128]{0} get-tuple-element(call), index=1
      update = f32[256]{0} dynamic-update-slice(input, second, zero)
      ROOT result = (f32[256]{0}, f32[256]{0}) tuple(first, update)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, MakePipeline().Run(module.get()));
  ASSERT_TRUE(changed);
  const HloComputation* body = FindDsfBody(module.get());
  ASSERT_NE(body, nullptr);
  EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kSlice), 1);
  EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kDynamicUpdateSlice),
            0);
  EXPECT_EQ(
      module->entry_computation()->root_instruction()->operand(1)->opcode(),
      HloOpcode::kDynamicUpdateSlice);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       ConflictingAliasedOperandAndResultMemorySpacesNotFused) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[256]{0} parameter(0)
      destination = f32[256]{0} parameter(1)
      offset = s32[] constant(64)
      slice = f32[128]{0} slice(input), slice={[64:192]}
      call = f32[128]{0} custom-call(slice),
        custom_call_target="fake_target", output_to_operand_aliasing={{}: (0, {})},
        frontend_attributes={operands_memory_spaces="{0:7}", results_memory_spaces="{0:2}"}
      ROOT update = f32[256]{0} dynamic-update-slice(destination, call, offset)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK(DynamicSliceAnnotator().Run(module.get()).status());
  const std::string original = module->ToString();
  DynamicSliceFusionRewriterV2 rewriter(platform_id(), DefaultOptions());
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(module->ToString(), original);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       ConflictingMemorySpacesPreserveOperands) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[2,8,8]{2,1,0} parameter(0)
      first = f32[1,8,8]{2,1,0} slice(input), slice={[0:1],[0:8],[0:8]}
      second = f32[1,8,8]{2,1,0} slice(input), slice={[1:2],[0:8],[0:8]}
      tuple = (f32[1,8,8]{2,1,0}, f32[1,8,8]{2,1,0}) tuple(first, second)
      barrier = (f32[1,8,8]{2,1,0}, f32[1,8,8]{2,1,0}) opt-barrier(tuple)
      left = f32[1,8,8]{2,1,0} get-tuple-element(barrier), index=0
      right = f32[1,8,8]{2,1,0} get-tuple-element(barrier), index=1
      ROOT call = f32[8,8]{1,0} custom-call(left, right),
        custom_call_target="fake_target",
        frontend_attributes={operands_memory_spaces="{0:7,1:2}"}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const std::string original = module->ToString();
  DynamicSliceFusionRewriterV2 rewriter(platform_id(),
                                        DefaultOptions(OptLevel::kO2));
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(module->ToString(), original);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       ConflictingBackingMemorySpaceNotFused) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[2,8,8]{2,1,0:S(2)} parameter(0)
      slice = f32[1,8,8]{2,1,0} slice(input), slice={[0:1],[0:8],[0:8]}
      ROOT call = f32[8,8]{1,0} custom-call(slice),
        custom_call_target="fake_target",
        frontend_attributes={operands_memory_spaces="{0:7}"}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  DynamicSliceFusionRewriterV2 rewriter(platform_id(), DefaultOptions());
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kCustomCall);
}

TEST_F(DynamicSliceFusionRewriterV2Test, ResultLayoutMemorySpaces) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[2,8,8]{2,1,0} parameter(0)
      slice = f32[1,8,8]{2,1,0} slice(input), slice={[0:1],[0:8],[0:8]}
      ROOT call = $result_shape custom-call(slice),
        custom_call_target="fake_target",
        frontend_attributes={results_memory_spaces="{$index:7}"}
    }
  )";
  set_verifier_layout_sensitive(true);
  for (bool tuple_result : {false, true}) {
    for (absl::string_view memory_space : {"0", "1", "2", "7"}) {
      SCOPED_TRACE(tuple_result);
      SCOPED_TRACE(memory_space);
      std::string hlo = absl::StrReplaceAll(
          kHlo, {{"$result_shape",
                  tuple_result ? "(f32[8,8]{1,0:S(2)}, f32[8,8]{1,0:S($space)})"
                               : "f32[8,8]{1,0:S($space)}"},
                 {"$index", tuple_result ? "1" : "0"}});
      hlo = absl::StrReplaceAll(hlo, {{"$space", memory_space}});
      ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
      const std::string original = module->ToString();
      DynamicSliceFusionRewriterV2 rewriter(platform_id(), DefaultOptions());
      ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
      if (memory_space == "2") {
        EXPECT_FALSE(changed);
        EXPECT_EQ(module->ToString(), original);
        continue;
      }
      ASSERT_TRUE(changed);
      const HloInstruction* fusion =
          module->entry_computation()->root_instruction();
      ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
      EXPECT_EQ(fusion->get_frontend_attribute("results_memory_spaces"),
                tuple_result ? "{1:7}" : "{0:7}");
    }
  }
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       OutOfBoundsMemorySpaceIndicesAreRejected) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[2,8,8]{2,1,0} parameter(0)
      slice = f32[1,8,8]{2,1,0} slice(input), slice={[0:1],[0:8],[0:8]}
      tuple = (f32[1,8,8]{2,1,0}) tuple(slice)
      barrier = (f32[1,8,8]{2,1,0}) opt-barrier(tuple)
      view = f32[1,8,8]{2,1,0} get-tuple-element(barrier), index=0
      ROOT call = f32[1,8,8]{2,1,0} custom-call(view),
        custom_call_target="fake_target",
        frontend_attributes={$attribute="{0:7,$index:7}"}
    }
  )";
  for (absl::string_view attribute :
       {"operands_memory_spaces", "results_memory_spaces"}) {
    for (absl::string_view index : {"-1", "1"}) {
      SCOPED_TRACE(attribute);
      SCOPED_TRACE(index);
      std::string hlo = absl::StrReplaceAll(
          kHlo, {{"$attribute", attribute}, {"$index", index}});
      ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
      DynamicSliceFusionRewriterV2 rewriter(platform_id(),
                                            DefaultOptions(OptLevel::kO2));
      EXPECT_THAT(rewriter.Run(module.get()).status(),
                  StatusIs(absl::StatusCode::kInvalidArgument));
    }
  }
}

TEST_F(DynamicSliceFusionRewriterV2Test, MemorySpacesWithExtendedOffsets) {
  constexpr absl::string_view kHlo = R"(
    HloModule test
    ENTRY main {
      input = f32[4,8,8]{2,1,0} parameter(0)
      destination = f32[4,8,8]{2,1,0} parameter(1)
      zero = s32[] constant(0)
      one = s32[] constant(1)
      offset = s32[] minimum(zero, one)
      slice = f32[1,8,8]{2,1,0} dynamic-slice(input, offset, zero, zero),
        dynamic_slice_sizes={1,8,8},
        backend_config={"dynamic_slice_config":{"linear":{"byte_offset":"0","byte_stride":"0"}}}
      call = f32[1,8,8]{2,1,0} custom-call(slice),
        custom_call_target="fake_target",
        frontend_attributes={operands_memory_spaces="{0:7}", results_memory_spaces="{0:7}"}
      ROOT update = f32[4,8,8]{2,1,0} dynamic-update-slice(destination, call, offset, zero, zero),
        backend_config={"dynamic_slice_config":{"linear":{"byte_offset":"0","byte_stride":"0"}}}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_dynamic_slice_extended_offsets(true);
  DynamicSliceFusionRewriterV2 rewriter(platform_id(), DefaultOptions());
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  ASSERT_TRUE(changed);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(fusion->get_frontend_attribute("operands_memory_spaces"),
            "{0:7,1:7}");
  EXPECT_EQ(fusion->get_frontend_attribute("results_memory_spaces"), "{0:7}");
  const HloInstruction* hero =
      DynamicSliceFusion::FindHero(fusion->fused_instructions_computation());
  EXPECT_OK(DynamicSliceFusion::ResolveParameters(hero).status());
  EXPECT_OK(DynamicSliceFusion::ResolveResults(hero).status());
}

//===----------------------------------------------------------------------===//
// Predicate tests
//===----------------------------------------------------------------------===//

// The next four tests use this HLO as input.
constexpr char kSlicedInputAndDusOutputHlo[] = R"(
  HloModule test

  body {
    p0 = (s32[], f32[4,8,8], f32[4,8,8]) parameter(0)
    ivar = s32[] get-tuple-element(p0), index=0
    input = f32[4,8,8] get-tuple-element(p0), index=1
    output = f32[4,8,8] get-tuple-element(p0), index=2
    c0 = s32[] constant(0)
    ds = f32[1,8,8] dynamic-slice(input, ivar, c0, c0),
        dynamic_slice_sizes={1,8,8}
    bitcast_in = f32[8,8] bitcast(ds)
    hero = f32[8,8] custom-call(bitcast_in),
        custom_call_target="fake_target"
    bitcast_out = f32[1,8,8] bitcast(hero)
    dus = f32[4,8,8] dynamic-update-slice(output, bitcast_out, ivar, c0, c0)
    c1 = s32[] constant(1)
    next_ivar = s32[] add(ivar, c1)
    ROOT result = (s32[], f32[4,8,8], f32[4,8,8]) tuple(next_ivar, input, dus)
  }

  condition {
    p0 = (s32[], f32[4,8,8], f32[4,8,8]) parameter(0)
    ivar = s32[] get-tuple-element(p0), index=0
    c4 = s32[] constant(4)
    ROOT cmp = pred[] compare(ivar, c4), direction=LT
  }

  ENTRY main {
    input = f32[4,8,8] parameter(0)
    output = f32[4,8,8] parameter(1)
    c0 = s32[] constant(0)
    tuple = (s32[], f32[4,8,8], f32[4,8,8]) tuple(c0, input, output)
    ROOT while = (s32[], f32[4,8,8], f32[4,8,8]) while(tuple),
        condition=condition, body=body,
        backend_config={"known_trip_count":{"n":"4"},
                        "known_init_step":{"init":"0","step":"1"},
                        "known_induction_variable":{"tuple_index":"0"}}
  }
)";

TEST_F(DynamicSliceFusionRewriterV2Test, PredicateMismatchNotFused) {
  Options options = DefaultOptions();
  options.predicate = [](const HloInstruction*) { return false; };

  const char* expected = R"(
    ; CHECK: HloModule
    ; CHECK-NOT: dynamic_slice_fusion
  )";

  RunAndFilecheckHloRewrite(kSlicedInputAndDusOutputHlo,
                            MakePipeline(std::move(options)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       InputAndOutputPredicatesRejectAllSkipsHero) {
  Options options = DefaultOptions();
  options.capture_slice = [](const HloInstruction*, int64_t,
                             const HloInstruction*) { return false; };
  options.capture_update_slice = [](const HloInstruction*,
                                    std::optional<int64_t>,
                                    const HloInstruction*) { return false; };

  const char* expected = R"(
    ; CHECK: HloModule
    ; CHECK-NOT: dynamic_slice_fusion
  )";

  RunAndFilecheckHloRewrite(kSlicedInputAndDusOutputHlo,
                            MakePipeline(std::move(options)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test, CanCaptureSlicedInputsOnly) {
  Options options = DefaultOptions();
  options.capture_update_slice = [](const HloInstruction*,
                                    std::optional<int64_t>,
                                    const HloInstruction*) { return false; };

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK-SAME:         custom_call_target="fake_target"
    ; CHECK-NOT:   dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       {{.*}} dynamic-update-slice(
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_488, f32_188,
                                          MakeConfig(0, 0, 256), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88}));
  };

  RunAndFilecheckHloRewrite(kSlicedInputAndDusOutputHlo,
                            MakePipeline(std::move(options)), expected,
                            fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, CanCaptureSlicedOutputsOnly) {
  Options options = DefaultOptions();
  options.capture_slice = [](const HloInstruction*, int64_t,
                             const HloInstruction*) { return false; };

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK-NOT:   dynamic-slice(
    ; CHECK:       {{.*}} custom-call(
    ; CHECK-SAME:         custom_call_target="fake_target"
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(2)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_88, f32_88}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{1, 0, f32_488, f32_188,
                                            MakeConfig(0, 0, 256), offsets}));
  };

  RunAndFilecheckHloRewrite(kSlicedInputAndDusOutputHlo,
                            MakePipeline(std::move(options)), expected,
                            fusion_checks);
}

//===----------------------------------------------------------------------===//
// Induction variable offset tests
//===----------------------------------------------------------------------===//

TEST_F(DynamicSliceFusionRewriterV2Test, OffsetAsLinearFunctionOfInductionVar) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[8,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[8,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c2 = s32[] constant(2)
      offset = s32[] multiply(ivar, c2)
      ds = f32[1,8,8] dynamic-slice(input, offset, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bitcast = f32[8,8] bitcast(ds)
      hero = f32[8,8] custom-call(bitcast),
          custom_call_target="fake_target"
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[8,8,8]) tuple(next_ivar, input)
    }

    condition {
      p0 = (s32[], f32[8,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[8,8,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[8,8,8]) tuple(c0, input)
      ROOT while = (s32[], f32[8,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       [[OFFSET:%[^ ]+]] = s32[] multiply(
    ; CHECK:       {{.*}} dynamic-slice({{.*}}, [[OFFSET]],
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  // offset = ivar*2, byte stride dim0 = 256. stride = 2*256 = 512.
  // Captures: input(p0), ivar(p1). Constants sunk into fusion.
  auto f32_888 = ShapeUtil::MakeShape(F32, {8, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {
      {0, Offset::Multiply(Offset::Parameter(1), Offset::Constant(2))},
      {1, Offset::Constant(0)},
      {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_888, f32_188,
                                          MakeConfig(0, 0, 512), offsets}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       DynamicSliceCapturesSelectOffsetExpression) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      input = f32[8,8,8] parameter(0)
      ivar = s32[] parameter(1)
      c0_s32 = s32[] constant(0)
      c1_s32 = s32[] constant(1)
      c2_s32 = s32[] constant(2)
      c7_s32 = s32[] constant(7)
      inc = s32[] add(ivar, c1_s32)
      is_lt = pred[] compare(inc, c2_s32), direction=LT
      dec = s32[] subtract(c7_s32, ivar)
      selected = s32[] select(is_lt, inc, dec)
      ds = f32[1,8,8] dynamic-slice(input, selected, c0_s32, c0_s32),
          dynamic_slice_sizes={1,8,8},
          backend_config={"dynamic_slice_config":{
            "linear":{"byte_offset":0,"byte_stride":0}}}
      bitcast = f32[8,8] bitcast(ds)
      ROOT hero = f32[8,8] custom-call(bitcast),
          custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       [[INC:%[^ ]+]] = s32[] add(
    ; CHECK:       [[PRED:%[^ ]+]] = pred[] compare([[INC]],
    ; CHECK-SAME:    direction=LT
    ; CHECK:       [[DEC:%[^ ]+]] = s32[] subtract(
    ; CHECK:       [[SELECT:%[^ ]+]] = s32[] select([[PRED]], [[INC]], [[DEC]])
    ; CHECK:       {{.*}} dynamic-slice({{.*}}, [[SELECT]],
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%input, %ivar),
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_888 = ShapeUtil::MakeShape(F32, {8, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  auto inc = [] {
    return Offset::Add(Offset::Parameter(1), Offset::Constant(1));
  };
  std::vector<Offset> offsets = {
      {0,
       Offset::Select(
           Offset::Compare(ComparisonDirection::kLt, inc(),
                           Offset::Constant(2)),
           inc(), Offset::Subtract(Offset::Constant(7), Offset::Parameter(1)))},
      {1, Offset::Constant(0)},
      {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    const HloComputation* body = FindDsfBody(module);
    ASSERT_NE(body, nullptr);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kAdd), 1);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kCompare), 1);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kSubtract), 1);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kSelect), 1);

    auto* hero = DynamicSliceFusion::FindHero(body);

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_888, f32_188,
                                          MakeStaticConfig(0), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RepeatedOffsetExpressionOperandClonedOnce) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      input = f32[8,8,8] parameter(0)
      ivar = s32[] parameter(1)
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      offset_base = s32[] add(ivar, c1)
      offset = s32[] subtract(offset_base, offset_base)
      ds = f32[1,8,8] dynamic-slice(input, offset, c0, c0),
          dynamic_slice_sizes={1,8,8},
          backend_config={"dynamic_slice_config":{
            "linear":{"byte_offset":0,"byte_stride":0}}}
      bitcast = f32[8,8] bitcast(ds)
      ROOT hero = f32[8,8] custom-call(bitcast),
          custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       [[OFFSET_BASE:%[^ ]+]] = s32[] add(
    ; CHECK:       [[OFFSET:%[^ ]+]] = s32[] subtract([[OFFSET_BASE]], [[OFFSET_BASE]])
    ; CHECK:       {{.*}} dynamic-slice({{.*}}, [[OFFSET]],
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%input, %ivar),
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_888 = ShapeUtil::MakeShape(F32, {8, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  auto offset_base = [] {
    return Offset::Add(Offset::Parameter(1), Offset::Constant(1));
  };
  std::vector<Offset> offsets = {
      {0, Offset::Subtract(offset_base(), offset_base())},
      {1, Offset::Constant(0)},
      {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    const HloComputation* body = FindDsfBody(module);
    ASSERT_NE(body, nullptr);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kAdd), 1);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kSubtract), 1);

    auto* hero = DynamicSliceFusion::FindHero(body);

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_888, f32_188,
                                          MakeStaticConfig(0), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       DynamicUpdateSliceCapturesOffsetExpression) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      input = f32[8,8] parameter(0)
      output = f32[8,8,8] parameter(1)
      ivar = s32[] parameter(2)
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      hero = f32[8,8] custom-call(input),
          custom_call_target="fake_target"
      bitcast = f32[1,8,8] bitcast(hero)
      offset = s32[] add(ivar, c1)
      ROOT dus = f32[8,8,8] dynamic-update-slice(
          output, bitcast, offset, c0, c0),
          backend_config={"dynamic_slice_config":{
            "linear":{"byte_offset":0,"byte_stride":0}}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       [[OFFSET:%[^ ]+]] = s32[] add(
    ; CHECK:       ROOT {{.*}} dynamic-update-slice({{.*}}, {{.*}}, [[OFFSET]],
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%input, %output, %ivar),
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_888 = ShapeUtil::MakeShape(F32, {8, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {
      {0, Offset::Add(Offset::Parameter(2), Offset::Constant(1))},
      {1, Offset::Constant(0)},
      {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    const HloComputation* body = FindDsfBody(module);
    ASSERT_NE(body, nullptr);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kAdd), 1);

    auto* hero = DynamicSliceFusion::FindHero(body);

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_88, f32_88, std::nullopt,
                                          std::nullopt}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{1, 0, f32_888, f32_188,
                                            MakeStaticConfig(0), offsets}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       SharedOffsetExpressionClonedOnceForDSAndDUS) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[8,8,8], f32[8,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[8,8,8] get-tuple-element(p0), index=1
      output = f32[8,8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      offset = s32[] add(ivar, c1)
      ds = f32[1,8,8] dynamic-slice(input, offset, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bitcast_in = f32[8,8] bitcast(ds)
      hero = f32[8,8] custom-call(bitcast_in),
          custom_call_target="fake_target"
      bitcast_out = f32[1,8,8] bitcast(hero)
      dus = f32[8,8,8] dynamic-update-slice(output, bitcast_out, offset, c0, c0)
      ROOT result = (s32[], f32[8,8,8], f32[8,8,8]) tuple(offset, input, dus)
    }

    condition {
      p0 = (s32[], f32[8,8,8], f32[8,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[8,8,8] parameter(0)
      output = f32[8,8,8] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[8,8,8], f32[8,8,8]) tuple(c0, input, output)
      ROOT while = (s32[], f32[8,8,8], f32[8,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       [[OFFSET:%[^ ]+]] = s32[] add(
    ; CHECK:       {{.*}} dynamic-slice({{.*}}, [[OFFSET]],
    ; CHECK:       {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:       ROOT {{.*}} dynamic-update-slice({{.*}}, {{.*}}, [[OFFSET]],
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_888 = ShapeUtil::MakeShape(F32, {8, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  std::vector<Offset> offsets = {
      {0, Offset::Add(Offset::Parameter(1), Offset::Constant(1))},
      {1, Offset::Constant(0)},
      {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    const HloComputation* body = FindDsfBody(module);
    ASSERT_NE(body, nullptr);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kAdd), 1);

    auto* hero = DynamicSliceFusion::FindHero(body);

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_888, f32_188,
                                          MakeConfig(0, 256, 256), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{2, 0, f32_888, f32_188,
                                            MakeConfig(0, 256, 256), offsets}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       OffsetExpressionStopsAtNestedDynamicSlice) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      input = f32[8,8,8] parameter(0)
      indices = s32[4] parameter(1)
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      index_slice = s32[1] dynamic-slice(indices, c0), dynamic_slice_sizes={1}
      index_scalar = s32[] reshape(index_slice)
      offset = s32[] add(index_scalar, c1)
      ds = f32[1,8,8] dynamic-slice(input, offset, c0, c0),
          dynamic_slice_sizes={1,8,8},
          backend_config={"dynamic_slice_config":{
            "linear":{"byte_offset":0,"byte_stride":0}}}
      bitcast = f32[8,8] bitcast(ds)
      ROOT hero = f32[8,8] custom-call(bitcast),
          custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} = s32[] reshape(
    ; CHECK:       [[OFFSET:%[^ ]+]] = s32[] add(
    ; CHECK:       {{.*}} dynamic-slice({{.*}}, [[OFFSET]],
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%input, %index_slice),
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_888 = ShapeUtil::MakeShape(F32, {8, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {
      {0, Offset::Add(Offset::Parameter(1), Offset::Constant(1))},
      {1, Offset::Constant(0)},
      {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    const HloComputation* body = FindDsfBody(module);
    ASSERT_NE(body, nullptr);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kDynamicSlice), 1);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kReshape), 1);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kAdd), 1);

    auto* hero = DynamicSliceFusion::FindHero(body);

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_888, f32_188,
                                          MakeStaticConfig(0), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       UnsupportedOffsetRootIsCapturedAsParameter) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      input = f32[8,8,8] parameter(0)
      ivar = s32[] parameter(1)
      c0 = s32[] constant(0)
      c7 = s32[] constant(7)
      offset = s32[] and(ivar, c7)
      ds = f32[1,8,8] dynamic-slice(input, offset, c0, c0),
          dynamic_slice_sizes={1,8,8},
          backend_config={"dynamic_slice_config":{
            "linear":{"byte_offset":0,"byte_stride":0}}}
      bitcast = f32[8,8] bitcast(ds)
      ROOT hero = f32[8,8] custom-call(bitcast),
          custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%input, %offset),
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_888 = ShapeUtil::MakeShape(F32, {8, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    const HloComputation* body = FindDsfBody(module);
    ASSERT_NE(body, nullptr);
    EXPECT_EQ(CountInstructionsWithOpcode(body, HloOpcode::kAnd), 0);

    auto* hero = DynamicSliceFusion::FindHero(body);

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_888, f32_188,
                                          MakeStaticConfig(0), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

// HLO bitcasts can change the element type. A bitcast from a float is not an
// offset expression, and its result is captured as a fusion parameter.
TEST_F(DynamicSliceFusionRewriterV2Test,
       TypeChangingBitcastOffsetIsCapturedAsParameter) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      input = f32[8,8,8] parameter(0)
      ivar = f32[] parameter(1)
      c0 = s32[] constant(0)
      offset = s32[] bitcast(ivar)
      ds = f32[1,8,8] dynamic-slice(input, offset, c0, c0),
          dynamic_slice_sizes={1,8,8},
          backend_config={"dynamic_slice_config":{
            "linear":{"byte_offset":0,"byte_stride":0}}}
      bitcast = f32[8,8] bitcast(ds)
      ROOT hero = f32[8,8] custom-call(bitcast),
          custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK-NOT:   bitcast(
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%input, %offset),
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected);
}

// Offset verification reads offset parameters as 32- or 64-bit integers, so a
// convert from a narrower type is captured as a fusion parameter.
TEST_F(DynamicSliceFusionRewriterV2Test,
       NarrowConvertOffsetIsCapturedAsParameter) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      input = f32[8,8,8] parameter(0)
      ivar = s8[] parameter(1)
      c0 = s32[] constant(0)
      offset = s32[] convert(ivar)
      ds = f32[1,8,8] dynamic-slice(input, offset, c0, c0),
          dynamic_slice_sizes={1,8,8},
          backend_config={"dynamic_slice_config":{
            "linear":{"byte_offset":0,"byte_stride":0}}}
      bitcast = f32[8,8] bitcast(ds)
      ROOT hero = f32[8,8] custom-call(bitcast),
          custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK-NOT:   convert(
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%input, %offset),
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected);
}

//===----------------------------------------------------------------------===//
// Non-parameter source tests
//===----------------------------------------------------------------------===//

TEST_F(DynamicSliceFusionRewriterV2Test, SliceFromNonParameterSource) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %negate = f32[2,8,8]{2,1,0} negate(%p0)
      %slice0 = f32[1,8,8]{2,1,0} slice(%negate), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      ROOT %hero = f32[8,8]{1,0} custom-call(%bitcast0),
        custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       [[P0:%[^ ]+]] = f32[2,8,8]{2,1,0} parameter(0)
    ; CHECK:       [[S0:%[^ ]+]] = f32[1,8,8]{2,1,0} slice([[P0]])
    ; CHECK-SAME:    slice={[1:2], [0:8], [0:8]}
    ; CHECK:       [[B0:%[^ ]+]] = f32[8,8]{1,0} bitcast([[S0]])
    ; CHECK:       ROOT {{.*}} custom-call([[B0]]),
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       %negate = f32[2,8,8]{2,1,0} negate(
    ; CHECK:       ROOT {{.*}} = f32[8,8]{1,0} fusion(%negate),
    ; CHECK:              kind=kCustom
    ; CHECK:     }
  )";

  auto f32_288 = ShapeUtil::MakeShape(F32, {2, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params,
                ElementsAre(Param{0, f32_288, f32_188, MakeStaticConfig(256),
                                  std::nullopt}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

//===----------------------------------------------------------------------===//
// Multiple heroes tests
//===----------------------------------------------------------------------===//

TEST_F(DynamicSliceFusionRewriterV2Test, TwoHeroesSameComputation) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %p1 = f32[8,8]{1,0} parameter(1)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[0:1], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      %hero0 = f32[8,8]{1,0} custom-call(%bitcast0),
        custom_call_target="fake_target"
      %slice1 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast1 = f32[8,8]{1,0} bitcast(%slice1)
      %hero1 = f32[8,8]{1,0} custom-call(%bitcast1, %p1),
        custom_call_target="fake_target"
      ROOT %tuple = (f32[8,8]{1,0}, f32[8,8]{1,0}) tuple(%hero0, %hero1)
    }
  )";

  const char* expected = R"(
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK-DAG:   {{.*}} fusion(%p0), kind=kCustom
    ; CHECK-DAG:   {{.*}} fusion(%p0, %p1), kind=kCustom
    ; CHECK:     }
  )";

  // Two separate fusions; verify both can be analyzed.
  auto fusion_checks = [](HloModule* module) {
    int dsf_count = 0;
    for (HloComputation* comp : module->computations()) {
      if (!absl::StrContains(comp->name(), "dynamic-slice-fusion")) {
        continue;
      }
      dsf_count++;
      auto* hero = DynamicSliceFusion::FindHero(comp);
      ASSERT_OK_AND_ASSIGN(auto params,
                           DynamicSliceFusion::ResolveParameters(hero));
      EXPECT_FALSE(params.empty());
    }
    EXPECT_EQ(dsf_count, 2);
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, NestedTupleResultNotFused) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      ROOT %hero = ((f32[8,8]{1,0}, f32[8,8]{1,0}), f32[8,8]{1,0})
          custom-call(%bitcast0), custom_call_target="fake_target"
    }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), std::nullopt);
}

//===----------------------------------------------------------------------===//
// Non-standard layout tests
//===----------------------------------------------------------------------===//

TEST_F(DynamicSliceFusionRewriterV2Test, SlicedOperandColumnMajorLayout) {
  // Layout {0,1,2}: column-major, dim0 most minor, dim2 most major.
  // Byte strides for f32[8,8,2]{0,1,2}: dim0=4, dim1=32, dim2=256.
  // Slice along most-major dim2: [0:8,0:8,1:2] → byte offset = 1*256 = 256.
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[8,8,2]{0,1,2} parameter(0)
      %slice0 = f32[8,8,1]{0,1,2} slice(%p0), slice={[0:8], [0:8], [1:2]}
      %bitcast0 = f32[8,8]{0,1} bitcast(%slice0)
      ROOT %hero = f32[8,8]{0,1} custom-call(%bitcast0),
        custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       [[P0:%[^ ]+]] = f32[8,8,2]{0,1,2} parameter(0)
    ; CHECK:       [[S0:%[^ ]+]] = f32[8,8,1]{0,1,2} slice([[P0]])
    ; CHECK-SAME:    slice={[0:8], [0:8], [1:2]}
    ; CHECK:       [[B0:%[^ ]+]] = f32[8,8]{0,1} bitcast([[S0]])
    ; CHECK:       ROOT {{.*}} = f32[8,8]{0,1} custom-call([[B0]]),
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} = f32[8,8]{0,1} fusion(%p0),
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_882 = ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 8, 2}, {0, 1, 2});
  auto f32_881 = ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 8, 1}, {0, 1, 2});
  auto f32_88 = ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 8}, {0, 1});

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params,
                ElementsAre(Param{0, f32_882, f32_881, MakeStaticConfig(256),
                                  std::nullopt}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, DynamicSliceNonStandardLayoutWithDUS) {
  // Layout {1,2,0}: minor_to_major=[1,2,0], so dim1 most minor, dim2 next,
  // dim0 most major. Byte strides for f32[4,8,8]{1,2,0}: dim1=4, dim2=32,
  // dim0=256. Slicing dim0 is contiguous because dim0 is most major.
  // DS/DUS along dim0 → config stride = 256.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8]{1,2,0}, f32[4,8,8]{1,2,0}) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[4,8,8]{1,2,0} get-tuple-element(p0), index=1
      output = f32[4,8,8]{1,2,0} get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      ds = f32[1,8,8]{1,2,0} dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bitcast_in = f32[8,8]{0,1} bitcast(ds)
      hero = f32[8,8]{0,1} custom-call(bitcast_in),
          custom_call_target="fake_target"
      bitcast_out = f32[1,8,8]{1,2,0} bitcast(hero)
      dus = f32[4,8,8]{1,2,0} dynamic-update-slice(
          output, bitcast_out, ivar, c0, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8]{1,2,0}, f32[4,8,8]{1,2,0})
          tuple(next_ivar, input, dus)
    }

    condition {
      p0 = (s32[], f32[4,8,8]{1,2,0}, f32[4,8,8]{1,2,0}) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[4,8,8]{1,2,0} parameter(0)
      output = f32[4,8,8]{1,2,0} parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8]{1,2,0}, f32[4,8,8]{1,2,0})
          tuple(c0, input, output)
      ROOT while = (s32[], f32[4,8,8]{1,2,0}, f32[4,8,8]{1,2,0})
          while(tuple), condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 8, 8}, {1, 2, 0});
  auto f32_188 = ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 8, 8}, {1, 2, 0});
  auto f32_88 = ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 8}, {0, 1});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_488, f32_188,
                                          MakeConfig(0, 0, 256), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{2, 0, f32_488, f32_188,
                                            MakeConfig(0, 0, 256), offsets}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       NonContiguousSliceNonStandardLayoutNotFused) {
  // Layout {1,0,2}: dim1 most minor, dim0 next, dim2 most major.
  // Slicing dim0 [1:2,0:8,0:8] is non-contiguous because dim2 (more major
  // than sliced dim0) has extent 8 != 1.
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{1,0,2} parameter(0)
      %slice0 = f32[1,8,8]{1,0,2} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{0,1} bitcast(%slice0)
      ROOT %hero = f32[8,8]{0,1} custom-call(%bitcast0),
        custom_call_target="fake_target"
    }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), std::nullopt);
}

//===----------------------------------------------------------------------===//
// Mixed DUS/passthrough tuple output tests
//===----------------------------------------------------------------------===//

TEST_F(DynamicSliceFusionRewriterV2Test, TupleOutputOneDUS) {
  // Hero produces (f32[8,8], f32[8,8]). Only the first output flows through
  // DUS; the second is returned directly (passthrough). The fusion output
  // must be a tuple containing both the DUS result and the passthrough GTE.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      prev = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      hero = (f32[8,8], f32[8,8]) custom-call(),
          custom_call_target="fake_target"
      gte0 = f32[8,8] get-tuple-element(hero), index=0
      gte1 = f32[8,8] get-tuple-element(hero), index=1
      bc0 = f32[1,8,8] bitcast(gte0)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc0, ivar, c0, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus, gte1)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      prev = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, buf, prev)
      ROOT while = (s32[], f32[4,8,8], f32[8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} custom-call(
    ; CHECK-SAME:         custom_call_target="fake_target"
    ; CHECK:       {{.*}} get-tuple-element(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       {{.*}} dynamic-update-slice(
    ; CHECK:       {{.*}} get-tuple-element(
    ; CHECK:       ROOT {{.*}} tuple(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* body = FindDsfBody(module);
    ASSERT_NE(body, nullptr);
    auto* hero = DynamicSliceFusion::FindHero(body);
    ASSERT_NE(hero, nullptr);

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, IsEmpty());

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{0, 0, f32_488, f32_188,
                                            MakeConfig(0, 0, 256), offsets},
                                     Result{std::nullopt, 1, f32_88, f32_88,
                                            std::nullopt, std::nullopt}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, TupleOutputNoDUS) {
  // Hero produces (f32[8,8], f32[8,8]). Neither output has DUS — both are
  // passthrough. With a sliced input, the rewriter should still fuse.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[4,8,8] get-tuple-element(p0), index=1
      prev0 = f32[8,8] get-tuple-element(p0), index=2
      prev1 = f32[8,8] get-tuple-element(p0), index=3
      c0 = s32[] constant(0)
      ds = f32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bc = f32[8,8] bitcast(ds)
      hero = (f32[8,8], f32[8,8]) custom-call(bc),
          custom_call_target="fake_target"
      gte0 = f32[8,8] get-tuple-element(hero), index=0
      gte1 = f32[8,8] get-tuple-element(hero), index=1
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8], f32[8,8])
          tuple(next_ivar, input, gte0, gte1)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[4,8,8] parameter(0)
      prev0 = f32[8,8] parameter(1)
      prev1 = f32[8,8] parameter(2)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8], f32[8,8], f32[8,8])
          tuple(c0, input, prev0, prev1)
      ROOT while = (s32[], f32[4,8,8], f32[8,8], f32[8,8])
          while(tuple), condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       {{.*}} custom-call(
    ; CHECK-SAME:         custom_call_target="fake_target"
    ; CHECK:       {{.*}} get-tuple-element(
    ; CHECK:       {{.*}} get-tuple-element(
    ; CHECK:       ROOT {{.*}} tuple(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* body = FindDsfBody(module);
    ASSERT_NE(body, nullptr);
    auto* hero = DynamicSliceFusion::FindHero(body);
    ASSERT_NE(hero, nullptr);

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_488, f32_188,
                                          MakeConfig(0, 0, 256), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88,
                                            std::nullopt, std::nullopt},
                                     Result{std::nullopt, 1, f32_88, f32_88,
                                            std::nullopt, std::nullopt}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, TupleOutputOneDUSOneDeadOutput) {
  // Hero produces (f32[8,8], f32[8,8]). Only the first output is used (via
  // DUS). The second output has no GTE users — it is dead. The fusion must
  // still include both in its output tuple so that buffer allocation has a
  // slot for the second output.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      hero = (f32[8,8], f32[8,8]) custom-call(),
          custom_call_target="fake_target"
      gte0 = f32[8,8] get-tuple-element(hero), index=0
      bc0 = f32[1,8,8] bitcast(gte0)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc0, ivar, c0, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8]) tuple(next_ivar, dus)
    }

    condition {
      p0 = (s32[], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8]) tuple(c0, buf)
      ROOT while = (s32[], f32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} custom-call(
    ; CHECK-SAME:         custom_call_target="fake_target"
    ; CHECK:       {{.*}} get-tuple-element(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       {{.*}} dynamic-update-slice(
    ; CHECK:       {{.*}} get-tuple-element(
    ; CHECK:       ROOT {{.*}} tuple(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* body = FindDsfBody(module);
    ASSERT_NE(body, nullptr);
    auto* hero = DynamicSliceFusion::FindHero(body);
    ASSERT_NE(hero, nullptr);

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{0, 0, f32_488, f32_188,
                                            MakeConfig(0, 0, 256), offsets},
                                     Result{std::nullopt, 1, f32_88, f32_88,
                                            std::nullopt, std::nullopt}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, ZeroSizedDeadOutput) {
  // A tuple-producing hero may have a zero-sized leaf that is not used by the
  // surrounding while body. DSF must still preserve that leaf in the fusion
  // output tuple, while the nonzero DUS leaf gets normal dynamic-slice offset
  // metadata.
  const char* hlo = R"(
    HloModule zero_sized_tuple_test

    body {
      loop_tuple = (s32[], f32[16,64], f32[64]) parameter(0)
      iter = s32[] get-tuple-element(loop_tuple), index=0
      buffer = f32[16,64] get-tuple-element(loop_tuple), index=1
      p0 = f32[64] get-tuple-element(loop_tuple), index=2
      c_f32_0 = f32[0] constant({})
      custom_call = (f32[0], f32[64]) custom-call(p0, c_f32_0),
          custom_call_target="fake_target"
      elem1 = f32[64] get-tuple-element(custom_call), index=1
      bitcast_res = f32[1,64] bitcast(elem1)
      c0 = s32[] constant(0)
      updated_buffer = f32[16,64] dynamic-update-slice(buffer, bitcast_res,
          iter, c0)
      c1 = s32[] constant(1)
      next_iter = s32[] add(iter, c1)
      ROOT out_tuple = (s32[], f32[16,64], f32[64]) tuple(
          next_iter, updated_buffer, p0)
    }

    cond {
      loop_tuple = (s32[], f32[16,64], f32[64]) parameter(0)
      iter = s32[] get-tuple-element(loop_tuple), index=0
      limit = s32[] constant(2)
      ROOT cond = pred[] compare(iter, limit), direction=LT
    }

    ENTRY main {
      p0 = f32[64] parameter(0)
      c_init = s32[] constant(0)
      c_zero = f32[] constant(0)
      buf_init = f32[16,64] broadcast(c_zero), dimensions={}
      init_tuple = (s32[], f32[16,64], f32[64]) tuple(c_init, buf_init, p0)
      while_loop = (s32[], f32[16,64], f32[64]) while(init_tuple),
          condition=cond, body=body,
          backend_config={"known_trip_count":{"n":"2"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
      ROOT res = f32[16,64] get-tuple-element(while_loop), index=1
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} = (f32[0]{0}, f32[64]{0}) custom-call(
    ; CHECK-SAME:         custom_call_target="fake_target"
    ; CHECK:       {{.*}} = f32[0]{0} get-tuple-element(
    ; CHECK-SAME:         index=0
    ; CHECK:       {{.*}} = f32[64]{0} get-tuple-element(
    ; CHECK-SAME:         index=1
    ; CHECK:       {{.*}} = f32[1,64]{1,0} bitcast(
    ; CHECK:       {{.*}} = f32[16,64]{1,0} dynamic-update-slice(
    ; CHECK:       ROOT {{.*}} = (f32[0]{0}, f32[16,64]{1,0}) tuple(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_0 = ShapeUtil::MakeShape(F32, {0});
  auto f32_64 = ShapeUtil::MakeShape(F32, {64});
  auto f32_164 = ShapeUtil::MakeShape(F32, {1, 64});
  auto f32_1664 = ShapeUtil::MakeShape(F32, {16, 64});
  std::vector<Offset> offsets = {{0, Offset::Parameter(3)},
                                 {1, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* body = FindDsfBody(module);
    ASSERT_NE(body, nullptr);
    auto* hero = DynamicSliceFusion::FindHero(body);
    ASSERT_NE(hero, nullptr);

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params,
                ElementsAre(Param{0, f32_64, f32_64}, Param{1, f32_0, f32_0}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_0, f32_0},
                                     Result{2, 1, f32_1664, f32_164,
                                            MakeConfig(0, 0, 256), offsets}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, DynamicSliceOnlyNoResult) {
  const char* hlo = R"(
    HloModule test

    %body {
      %p = (s32[], f32[4,8,8]{2,1,0}) parameter(0)
      %ivar = s32[] get-tuple-element(%p), index=0
      %input = f32[4,8,8]{2,1,0} get-tuple-element(%p), index=1
      %zero = s32[] constant(0)
      %ds = f32[1,8,8]{2,1,0} dynamic-slice(%input, %ivar, %zero, %zero),
        dynamic_slice_sizes={1,8,8}
      %bc = f32[8,8]{1,0} bitcast(%ds)
      %hero = f32[8,8]{1,0} custom-call(%bc),
        custom_call_target="fake_target"
      %one = s32[] constant(1)
      %next = s32[] add(%ivar, %one)
      ROOT %tuple = (s32[], f32[4,8,8]{2,1,0}) tuple(%next, %input)
    }

    %cond {
      %p = (s32[], f32[4,8,8]{2,1,0}) parameter(0)
      %i = s32[] get-tuple-element(%p), index=0
      %limit = s32[] constant(4)
      ROOT %cmp = pred[] compare(%i, %limit), direction=LT
    }

    ENTRY main {
      %zero = s32[] constant(0)
      %buf = f32[4,8,8]{2,1,0} parameter(0)
      %init = (s32[], f32[4,8,8]{2,1,0}) tuple(%zero, %buf)
      ROOT %while = (s32[], f32[4,8,8]{2,1,0}) while(%init),
        body=%body, condition=%cond,
        backend_config={"known_trip_count":{"n":"4"},
                        "known_init_step":{"init":"0","step":"1"},
                        "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK-DAG:   [[P0:%[^ ]+]] = f32[4,8,8]{2,1,0} parameter(0)
    ; CHECK:       [[DS:%[^ ]+]] = f32[1,8,8]{2,1,0} dynamic-slice([[P0]]
    ; CHECK:       [[BC:%[^ ]+]] = f32[8,8]{1,0} bitcast([[DS]])
    ; CHECK:       ROOT {{.*}} = f32[8,8]{1,0} custom-call([[BC]]),
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     %body{{.*}} {
    ; CHECK:       {{.*}} = f32[8,8]{1,0} fusion(
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_488, f32_188,
                                          MakeConfig(0, 0, 256), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{std::nullopt, 0, f32_88, f32_88}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

//===----------------------------------------------------------------------===//
// O2 mode tests — looking through tuples
//===----------------------------------------------------------------------===//

TEST_F(DynamicSliceFusionRewriterV2Test, O2LooksThroughTupleGte) {
  // Pattern: Slice → bitcast → tuple → GTE → hero. In O2 mode the rewriter
  // should look through the tuple/GTE barrier and fuse the Slice. The tuple
  // and GTE are NOT captured into the fusion.
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %p1 = f32[8,8]{1,0} parameter(1)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      %tuple = (f32[8,8]{1,0}, f32[8,8]{1,0}) tuple(%bitcast0, %p1)
      %gte0 = f32[8,8]{1,0} get-tuple-element(%tuple), index=0
      %gte1 = f32[8,8]{1,0} get-tuple-element(%tuple), index=1
      ROOT %hero = f32[8,8]{1,0} custom-call(%gte0, %gte1),
        custom_call_target="fake_target"
    }
  )";

  // In O1 mode: GTE→tuple blocks the search, no fusion (only Slice has no
  // DynamicSliceConfig, so the annotator doesn't change the module either).
  RunAndFilecheckHloRewrite(hlo, MakePipeline(OptLevel::kO1), std::nullopt);

  // In O2 mode: look through tuple→GTE, find slice, fuse it.
  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK-DAG:   [[P0:%[^ ]+]] = f32[2,8,8]{2,1,0} parameter({{.*}})
    ; CHECK:       [[S0:%[^ ]+]] = f32[1,8,8]{2,1,0} slice([[P0]])
    ; CHECK-SAME:    slice={[1:2], [0:8], [0:8]}
    ; CHECK:       [[B0:%[^ ]+]] = f32[8,8]{1,0} bitcast([[S0]])
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_288 = ShapeUtil::MakeShape(F32, {2, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(
        params,
        ElementsAre(
            Param{0, f32_288, f32_188, MakeStaticConfig(256), std::nullopt},
            Param{1, f32_88, f32_88, std::nullopt, std::nullopt}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(OptLevel::kO2), expected,
                            fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, O2DynamicSliceThroughTupleGte) {
  // Pattern in while body: DS → bitcast → tuple → GTE → hero, with dynamic
  // offsets. O2 mode looks through the tuple barrier and fuses the DS.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[4,8,8] get-tuple-element(p0), index=1
      accum = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      ds = f32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bitcast = f32[8,8] bitcast(ds)
      barrier = (f32[8,8], f32[8,8]) tuple(bitcast, accum)
      gte_sliced = f32[8,8] get-tuple-element(barrier), index=0
      gte_accum = f32[8,8] get-tuple-element(barrier), index=1
      hero = f32[8,8] custom-call(gte_sliced, gte_accum),
          custom_call_target="fake_target"
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, input, hero)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[4,8,8] parameter(0)
      accum = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, input, accum)
      ROOT while = (s32[], f32[4,8,8], f32[8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  // O1 mode: blocked by tuple barrier — annotator still runs and annotates
  // the DS, but no fusion is created.
  const char* o1_expected = R"(
    ; CHECK:     body
    ; CHECK-NOT:   fusion(
    ; CHECK:     ENTRY
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(OptLevel::kO1), o1_expected);

  // O2 mode: looks through tuple, fuses DS.
  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(
        params,
        ElementsAre(Param{0, f32_488, f32_188, MakeConfig(0, 0, 256), offsets},
                    Param{2, f32_88, f32_88, std::nullopt, std::nullopt}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(OptLevel::kO2), expected,
                            fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, O2NestedTupleGteLookthrough) {
  // Nested tuple barrier: DS → bitcast → tuple → tuple → GTE → GTE → hero.
  // O2 should look through both levels.
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      %inner = (f32[8,8]{1,0}) tuple(%bitcast0)
      %outer = ((f32[8,8]{1,0})) tuple(%inner)
      %gte_outer = (f32[8,8]{1,0}) get-tuple-element(%outer), index=0
      %gte_inner = f32[8,8]{1,0} get-tuple-element(%gte_outer), index=0
      ROOT %hero = f32[8,8]{1,0} custom-call(%gte_inner),
        custom_call_target="fake_target"
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       [[P0:%[^ ]+]] = f32[2,8,8]{2,1,0} parameter(0)
    ; CHECK:       [[S0:%[^ ]+]] = f32[1,8,8]{2,1,0} slice([[P0]])
    ; CHECK-SAME:    slice={[1:2], [0:8], [0:8]}
    ; CHECK:       [[B0:%[^ ]+]] = f32[8,8]{1,0} bitcast([[S0]])
    ; CHECK:       ROOT {{.*}} custom-call([[B0]]),
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(%p0),
    ; CHECK:              kind=kCustom
    ; CHECK:     }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(OptLevel::kO2), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test, O2LooksThroughOptBarrier) {
  // Pattern: Slice → bitcast → tuple → opt-barrier → GTE → hero.
  // O2 should look through the optimization barrier and tuple together.
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %p1 = f32[8,8]{1,0} parameter(1)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      %tuple = (f32[8,8]{1,0}, f32[8,8]{1,0}) tuple(%bitcast0, %p1)
      %barrier = (f32[8,8]{1,0}, f32[8,8]{1,0}) opt-barrier(%tuple)
      %gte0 = f32[8,8]{1,0} get-tuple-element(%barrier), index=0
      %gte1 = f32[8,8]{1,0} get-tuple-element(%barrier), index=1
      ROOT %hero = f32[8,8]{1,0} custom-call(%gte0, %gte1),
        custom_call_target="fake_target"
    }
  )";

  // O1 mode: blocked by opt-barrier + tuple.
  RunAndFilecheckHloRewrite(hlo, MakePipeline(OptLevel::kO1), std::nullopt);

  // O2 mode: looks through opt-barrier and tuple, finds the slice.
  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK-DAG:   [[P0:%[^ ]+]] = f32[2,8,8]{2,1,0} parameter({{.*}})
    ; CHECK:       [[S0:%[^ ]+]] = f32[1,8,8]{2,1,0} slice([[P0]])
    ; CHECK-SAME:    slice={[1:2], [0:8], [0:8]}
    ; CHECK:       [[B0:%[^ ]+]] = f32[8,8]{1,0} bitcast([[S0]])
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:              custom_call_target="fake_target"
    ; CHECK:     }
    ; CHECK:     ENTRY %main{{.*}} {
    ; CHECK:       ROOT {{.*}} fusion(
    ; CHECK:              kind=kCustom
    ; CHECK:              "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_288 = ShapeUtil::MakeShape(F32, {2, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  auto f32_88 = ShapeUtil::MakeShape(F32, {8, 8});

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(
        params,
        ElementsAre(
            Param{0, f32_288, f32_188, MakeStaticConfig(256), std::nullopt},
            Param{1, f32_88, f32_88, std::nullopt, std::nullopt}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(OptLevel::kO2), expected,
                            fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test, SideEffectingTupleHeroRemoved) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[4,8,8] get-tuple-element(p0), index=1
      prev0 = f32[8,8] get-tuple-element(p0), index=2
      prev1 = f32[8,8] get-tuple-element(p0), index=3
      c0 = s32[] constant(0)
      ds = f32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bc = f32[8,8] bitcast(ds)
      hero = (f32[8,8], f32[8,8]) custom-call(bc),
          custom_call_target="fake_target",
          custom_call_has_side_effect=true
      gte0 = f32[8,8] get-tuple-element(hero), index=0
      gte1 = f32[8,8] get-tuple-element(hero), index=1
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8], f32[8,8])
          tuple(next_ivar, input, gte0, gte1)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[4,8,8] parameter(0)
      prev0 = f32[8,8] parameter(1)
      prev1 = f32[8,8] parameter(2)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8], f32[8,8], f32[8,8])
          tuple(c0, input, prev0, prev1)
      ROOT while = (s32[], f32[4,8,8], f32[8,8], f32[8,8])
          while(tuple), condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       {{.*}} custom-call(
    ; CHECK-SAME:         custom_call_target="fake_target"
    ; CHECK-SAME:         custom_call_has_side_effect=true
    ; CHECK:       {{.*}} get-tuple-element(
    ; CHECK:       {{.*}} get-tuple-element(
    ; CHECK:       ROOT {{.*}} tuple(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK-NOT:   dynamic-slice(
    ; CHECK-NOT:   custom-call(
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK-NOT:   custom-call(
    ; CHECK:     }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       SideEffectingSingleOutputDusHeroRemoved) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      in = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      hero = f32[8,8] custom-call(in),
          custom_call_target="fake_target",
          custom_call_has_side_effect=true
      bc = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc, ivar, c0, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus, in)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      in = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, buf, in)
      ROOT while = (s32[], f32[4,8,8], f32[8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} custom-call(
    ; CHECK-SAME:         custom_call_target="fake_target"
    ; CHECK-SAME:         custom_call_has_side_effect=true
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK-NOT:   custom-call(
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK-NOT:   custom-call(
    ; CHECK:     }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       HeroWithDusAndExternalUserNotDuplicated) {
  // When a non-tuple hero with no sliced inputs feeds both a DUS and an
  // external user, it must not absorb the DUS and leave a duplicate hero.
  const char* hlo = R"(
    HloModule test

    body {
      param = (s32[], f32[64], f32[4,64]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      res = f32[64] get-tuple-element(param), index=1
      buf = f32[4,64] get-tuple-element(param), index=2
      hero = f32[64] custom-call(res), custom_call_target="fake_target"
      hero_2d = f32[1,64] bitcast(hero)
      zero = s32[] constant(0)
      updated = f32[4,64] dynamic-update-slice(buf, hero_2d, i, zero)
      new_res = f32[64] add(res, hero)
      one = s32[] constant(1)
      next_i = s32[] add(i, one)
      ROOT tuple = (s32[], f32[64], f32[4,64]) tuple(next_i, new_res, updated)
    }

    cond {
      param = (s32[], f32[64], f32[4,64]) parameter(0)
      i = s32[] get-tuple-element(param), index=0
      limit = s32[] constant(4)
      ROOT cmp = pred[] compare(i, limit), direction=LT
    }

    ENTRY main {
      res = f32[64] parameter(0)
      buf = f32[4,64] parameter(1)
      zero = s32[] constant(0)
      init = (s32[], f32[64], f32[4,64]) tuple(zero, res, buf)
      ROOT while = (s32[], f32[64], f32[4,64]) while(init),
          condition=cond, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK-NOT: dynamic-slice-fusion
    ; CHECK:     body
    ; CHECK:       {{.*}} custom-call(
    ; CHECK-NOT:   custom-call(
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       TupleOutputDusLeafWithExternalUserBecomesPassthrough) {
  // Hero produces (f32[8,8], f32[8,8]) from a sliced input. Output 0 feeds
  // both a DUS and an external user (`add`), while output 1 feeds only a DUS.
  // Output 0 must become a passthrough output (replacing all uses of `gte0`)
  // and output 1's DUS is fused, leaving no duplicate hero in `body`.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[4,8,8], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      in = f32[4,8,8] get-tuple-element(p0), index=1
      buf0 = f32[4,8,8] get-tuple-element(p0), index=2
      buf1 = f32[4,8,8] get-tuple-element(p0), index=3
      accum = f32[8,8] get-tuple-element(p0), index=4
      c0 = s32[] constant(0)
      ds = f32[1,8,8] dynamic-slice(in, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bc_in = f32[8,8] bitcast(ds)
      hero = (f32[8,8], f32[8,8]) custom-call(bc_in),
          custom_call_target="fake_target"
      gte0 = f32[8,8] get-tuple-element(hero), index=0
      gte1 = f32[8,8] get-tuple-element(hero), index=1
      bc0 = f32[1,8,8] bitcast(gte0)
      dus0 = f32[4,8,8] dynamic-update-slice(buf0, bc0, ivar, c0, c0)
      new_accum = f32[8,8] add(accum, gte0)
      bc1 = f32[1,8,8] bitcast(gte1)
      dus1 = f32[4,8,8] dynamic-update-slice(buf1, bc1, ivar, c0, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[4,8,8], f32[4,8,8], f32[8,8])
          tuple(next_ivar, in, dus0, dus1, new_accum)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[4,8,8], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      in = f32[4,8,8] parameter(0)
      buf0 = f32[4,8,8] parameter(1)
      buf1 = f32[4,8,8] parameter(2)
      accum = f32[8,8] parameter(3)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8], f32[4,8,8], f32[4,8,8], f32[8,8])
          tuple(c0, in, buf0, buf1, accum)
      ROOT while = (s32[], f32[4,8,8], f32[4,8,8], f32[4,8,8], f32[8,8])
          while(tuple), condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} custom-call(
    ; CHECK:       {{.*}} dynamic-update-slice(
    ; CHECK:       ROOT {{.*}} = (f32[8,8]{1,0}, f32[4,8,8]{2,1,0}) tuple(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK-NOT:   custom-call(
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK-NOT:   custom-call(
    ; CHECK:     }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected);
}

//===----------------------------------------------------------------------===//
// Output-to-operand aliasing tests
//===----------------------------------------------------------------------===//

TEST_F(DynamicSliceFusionRewriterV2Test,
       OutputToOperandAliasingScanPatternFused) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[4,8,8] get-tuple-element(p0), index=1
      output = f32[4,8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      ds = f32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bitcast_in = f32[8,8] bitcast(ds)
      hero = f32[8,8] custom-call(bitcast_in),
          custom_call_target="fake_target",
          output_to_operand_aliasing={{}: (0, {})}
      bitcast_out = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(output, bitcast_out, ivar, c0, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[4,8,8]) tuple(next_ivar, input, dus)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[4,8,8] parameter(0)
      output = f32[4,8,8] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8], f32[4,8,8]) tuple(c0, input, output)
      ROOT while = (s32[], f32[4,8,8], f32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       {{.*}} custom-call(
    ; CHECK-SAME:         custom_call_target="fake_target"
    ; CHECK-SAME:         output_to_operand_aliasing={{[{][{][}]: [(]0, [{][}][)][}]}}
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK-NOT:   dynamic-slice(
    ; CHECK-NOT:   dynamic-update-slice(
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_488, f32_188,
                                          MakeConfig(0, 0, 256), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{2, 0, f32_488, f32_188,
                                            MakeConfig(0, 0, 256), offsets}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       OutputToOperandAliasingInPlaceSameSliceFused) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      ds = f32[1,8,8] dynamic-slice(buf, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bitcast_in = f32[8,8] bitcast(ds)
      hero = f32[8,8] custom-call(bitcast_in),
          custom_call_target="fake_target",
          output_to_operand_aliasing={{}: (0, {})}
      bitcast_out = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(buf, bitcast_out, ivar, c0, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8]) tuple(next_ivar, dus)
    }

    condition {
      p0 = (s32[], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8]) tuple(c0, buf)
      ROOT while = (s32[], f32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       {{.*}} custom-call(
    ; CHECK-SAME:         custom_call_target="fake_target"
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK-NOT:   dynamic-slice(
    ; CHECK-NOT:   dynamic-update-slice(
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK:     }
  )";

  auto f32_488 = ShapeUtil::MakeShape(F32, {4, 8, 8});
  auto f32_188 = ShapeUtil::MakeShape(F32, {1, 8, 8});
  std::vector<Offset> offsets = {{0, Offset::Parameter(1)},
                                 {1, Offset::Constant(0)},
                                 {2, Offset::Constant(0)}};

  auto fusion_checks = [&](HloModule* module) {
    auto* hero = DynamicSliceFusion::FindHero(FindDsfBody(module));

    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    EXPECT_THAT(params, ElementsAre(Param{0, f32_488, f32_188,
                                          MakeConfig(0, 0, 256), offsets}));

    ASSERT_OK_AND_ASSIGN(auto results,
                         DynamicSliceFusion::ResolveResults(hero));
    EXPECT_THAT(results, ElementsAre(Result{0, 0, f32_488, f32_188,
                                            MakeConfig(0, 0, 256), offsets}));
  };

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected, fusion_checks);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       OutputToOperandAliasingSameBufferDifferentOffsetsDropsDus) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      ds = f32[1,8,8] dynamic-slice(buf, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bitcast_in = f32[8,8] bitcast(ds)
      hero = f32[8,8] custom-call(bitcast_in),
          custom_call_target="fake_target",
          output_to_operand_aliasing={{}: (0, {})}
      bitcast_out = f32[1,8,8] bitcast(hero)
      next_ivar = s32[] add(ivar, c1)
      dus = f32[4,8,8] dynamic-update-slice(buf, bitcast_out, next_ivar, c0, c0)
      ROOT result = (s32[], f32[4,8,8]) tuple(next_ivar, dus)
    }

    condition {
      p0 = (s32[], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c3 = s32[] constant(3)
      ROOT cmp = pred[] compare(ivar, c3), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8]) tuple(c0, buf)
      ROOT while = (s32[], f32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"3"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} bitcast(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK-SAME:         custom_call_target="fake_target"
    ; CHECK-NOT:   dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK:       {{.*}} dynamic-update-slice(
    ; CHECK:     }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       OutputToOperandAliasingDusTargetSharedWithNonAliasedOperandDropsDus) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      input = f32[4,8,8] get-tuple-element(p0), index=1
      output = f32[4,8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      ds0 = f32[1,8,8] dynamic-slice(input, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bc0 = f32[8,8] bitcast(ds0)
      ds1 = f32[1,8,8] dynamic-slice(output, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bc1 = f32[8,8] bitcast(ds1)
      hero = f32[8,8] custom-call(bc0, bc1),
          custom_call_target="fake_target",
          output_to_operand_aliasing={{}: (0, {})}
      bitcast_out = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(output, bitcast_out, ivar, c0, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[4,8,8]) tuple(next_ivar, input, dus)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      input = f32[4,8,8] parameter(0)
      output = f32[4,8,8] parameter(1)
      c0 = s32[] constant(0)
      tuple = (s32[], f32[4,8,8], f32[4,8,8]) tuple(c0, input, output)
      ROOT while = (s32[], f32[4,8,8], f32[4,8,8]) while(tuple),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK-SAME:         custom_call_target="fake_target"
    ; CHECK-NOT:   dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       {{.*}} fusion(
    ; CHECK-SAME:         kind=kCustom
    ; CHECK-SAME:         "name":"dynamic_slice_fusion"
    ; CHECK:       {{.*}} dynamic-update-slice(
    ; CHECK:     }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       OutputToOperandAliasingDuplicateAliasedOperandSkipped) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      %p0 = f32[2,8,8]{2,1,0} parameter(0)
      %slice0 = f32[1,8,8]{2,1,0} slice(%p0), slice={[1:2], [0:8], [0:8]}
      %bitcast0 = f32[8,8]{1,0} bitcast(%slice0)
      ROOT %hero = f32[8,8]{1,0} custom-call(%bitcast0, %bitcast0),
        custom_call_target="fake_target",
        output_to_operand_aliasing={{}: (0, {})}
    }
  )";

  RunAndFilecheckHloRewrite(hlo, MakePipeline(), std::nullopt);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectMultiUserDusElementwiseAndSharedBitcast) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      accum = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      hero = (f32[8,8], s8[128]) custom-call(accum),
          custom_call_target="fake_target"
      gte0 = f32[8,8] get-tuple-element(hero), index=0
      shared_bc = f32[8,8] bitcast(gte0)
      bc_dus = f32[1,8,8] bitcast(shared_bc)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc_dus, ivar, c0, c0)
      new_accum = f32[8,8] add(accum, shared_bc)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus, new_accum)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      accum = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, buf, accum)
      ROOT while = (s32[], f32[4,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} custom-call(
    ; CHECK:       {{.*}} dynamic-update-slice(
    ; CHECK:     }
    ; CHECK:     body
    ; CHECK:       [[FUSION:[^ ]+]] = {{.*}} fusion(
    ; CHECK-SAME:    "name":"dynamic_slice_fusion"
    ; CHECK:       [[GTE:[^ ]+]] = f32[4,8,8]{2,1,0} get-tuple-element([[FUSION]]), index=0
    ; CHECK:       [[DS:[^ ]+]] = f32[1,8,8]{2,1,0} dynamic-slice([[GTE]],
    ; CHECK-SAME:    dynamic_slice_config
    ; CHECK:       [[BC:[^ ]+]] = f32[8,8]{1,0} bitcast([[DS]])
    ; CHECK:       {{.*}} add({{.*}}, [[BC]])
    ; CHECK-NOT:   dynamic-update-slice(
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectMultiUserDusChainedHeroesFusesBoth) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf0 = f32[4,8,8] get-tuple-element(p0), index=1
      buf1 = f32[4,8,8] get-tuple-element(p0), index=2
      x = f32[8,8] get-tuple-element(p0), index=3
      c0 = s32[] constant(0)
      h1 = (f32[8,8], s8[128]) custom-call(x),
          custom_call_target="fake_target"
      g1 = f32[8,8] get-tuple-element(h1), index=0
      bc1 = f32[1,8,8] bitcast(g1)
      dus0 = f32[4,8,8] dynamic-update-slice(buf0, bc1, ivar, c0, c0)
      h2 = (f32[8,8], s8[128]) custom-call(g1),
          custom_call_target="fake_target"
      g2 = f32[8,8] get-tuple-element(h2), index=0
      bc2 = f32[1,8,8] bitcast(g2)
      dus1 = f32[4,8,8] dynamic-update-slice(buf1, bc2, ivar, c0, c0)
      y = f32[8,8] add(x, g2)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[4,8,8], f32[8,8])
          tuple(next_ivar, dus0, dus1, y)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf0 = f32[4,8,8] parameter(0)
      buf1 = f32[4,8,8] parameter(1)
      x = f32[8,8] parameter(2)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[4,8,8], f32[8,8]) tuple(c0, buf0, buf1, x)
      ROOT while = (s32[], f32[4,8,8], f32[4,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  const char* expected = R"(
    ; CHECK:     body
    ; CHECK:       [[F1:[^ ]+]] = {{.*}} fusion(
    ; CHECK-SAME:    "name":"dynamic_slice_fusion"
    ; CHECK:       [[G1:[^ ]+]] = f32[4,8,8]{2,1,0} get-tuple-element([[F1]]), index=0
    ; CHECK:       [[F2:[^ ]+]] = {{.*}} fusion([[G1]],
    ; CHECK-SAME:    "name":"dynamic_slice_fusion"
    ; CHECK-NOT:   dynamic-update-slice(
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectMultiUserDusSkipsAliasedHeroConsumer) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      x = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      h1 = (f32[8,8], s8[128]) custom-call(x),
          custom_call_target="fake_target"
      g1 = f32[8,8] get-tuple-element(h1), index=0
      bc1 = f32[1,8,8] bitcast(g1)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc1, ivar, c0, c0)
      h2 = f32[8,8] custom-call(g1),
          custom_call_target="fake_target",
          output_to_operand_aliasing={{}: (0, {})}
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus, h2)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      x = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, buf, x)
      ROOT while = (s32[], f32[4,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  const char* expected = R"(
    ; CHECK-NOT: dynamic_slice_fusion
    ; CHECK:     body
    ; CHECK:       dynamic-update-slice(
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectMultiUserDusSkipsRootTupleUser) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      x = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      h1 = (f32[8,8], s8[128]) custom-call(x),
          custom_call_target="fake_target"
      g1 = f32[8,8] get-tuple-element(h1), index=0
      bc1 = f32[1,8,8] bitcast(g1)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc1, ivar, c0, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus, g1)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      x = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, buf, x)
      ROOT while = (s32[], f32[4,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  const char* expected = R"(
    ; CHECK-NOT: dynamic_slice_fusion
    ; CHECK:     body
    ; CHECK:       dynamic-update-slice(
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectMultiUserDusDefaultOffLeavesUnfused) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      accum = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      hero = (f32[8,8], s8[128]) custom-call(accum),
          custom_call_target="fake_target"
      gte0 = f32[8,8] get-tuple-element(hero), index=0
      bc_dus = f32[1,8,8] bitcast(gte0)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc_dus, ivar, c0, c0)
      new_accum = f32[8,8] add(accum, gte0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus, new_accum)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      accum = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, buf, accum)
      ROOT while = (s32[], f32[4,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = false;
  const char* expected = R"(
    ; CHECK-NOT: dynamic_slice_fusion
    ; CHECK:     body
    ; CHECK:       dynamic-update-slice(
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectMultiUserDusNonTupleHeroFusesAndRedirects) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      accum = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      hero = f32[8,8] custom-call(accum), custom_call_target="fake_target"
      bc_dus = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc_dus, ivar, c0, c0)
      new_accum = f32[8,8] add(accum, hero)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus, new_accum)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      accum = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, buf, accum)
      ROOT while = (s32[], f32[4,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  const char* expected = R"(
    ; CHECK:     body
    ; CHECK:       [[FUSION:[^ ]+]] = f32[4,8,8]{2,1,0} fusion(
    ; CHECK-SAME:    "name":"dynamic_slice_fusion"
    ; CHECK:       [[DS:[^ ]+]] = f32[1,8,8]{2,1,0} dynamic-slice([[FUSION]],
    ; CHECK:       [[BC:[^ ]+]] = f32[8,8]{1,0} bitcast([[DS]])
    ; CHECK:       {{.*}} add({{.*}}, [[BC]])
    ; CHECK-NOT:   dynamic-update-slice(
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectMultiUserDusSkipsNonGteCarryTupleUserAndReshapeToRoot) {
  const char* hlo_non_gte_tuple_user = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      barrier = (s32[], f32[4,8,8], f32[8,8]) opt-barrier(p0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      accum = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      hero = f32[8,8] custom-call(accum), custom_call_target="fake_target"
      bc_dus = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc_dus, ivar, c0, c0)
      new_accum = f32[8,8] add(accum, hero)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus, new_accum)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      accum = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, buf, accum)
      ROOT while = (s32[], f32[4,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  const char* expected = R"(
    ; CHECK-NOT: dynamic_slice_fusion
    ; CHECK:     body
    ; CHECK:       dynamic-update-slice(
  )";
  RunAndFilecheckHloRewrite(hlo_non_gte_tuple_user,
                            MakePipeline(std::move(opts)), expected);

  const char* hlo_reshape_to_root = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[64]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      accum = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      hero = f32[8,8] custom-call(accum), custom_call_target="fake_target"
      bc_dus = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc_dus, ivar, c0, c0)
      reshaped = f32[64] reshape(hero)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8], f32[64]) tuple(next_ivar, dus, accum, reshaped)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[64]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      accum = f32[8,8] parameter(1)
      flat = f32[64] parameter(2)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8], f32[64]) tuple(c0, buf, accum, flat)
      ROOT while = (s32[], f32[4,8,8], f32[8,8], f32[64]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";
  Options opts_reshape = DefaultOptions();
  opts_reshape.redirect_multi_user_dus = true;
  RunAndFilecheckHloRewrite(hlo_reshape_to_root,
                            MakePipeline(std::move(opts_reshape)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectMultiUserDusSkipsCycleDuplicateAndInPlaceFusionConsumers) {
  const char* expected = R"(
    ; CHECK-NOT: dynamic_slice_fusion
    ; CHECK:     body
    ; CHECK:       dynamic-update-slice(
  )";

  // Case 1: Cycle guard (other user feeds a start index of DUS).
  const char* hlo_cycle = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      accum = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      hero = f32[8,8] custom-call(accum), custom_call_target="fake_target"
      sl = f32[1,1] slice(hero), slice={[0:1], [0:1]}
      sl_s = f32[] reshape(sl)
      idx = s32[] convert(sl_s)
      bc_dus = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc_dus, ivar, idx, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus, accum)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      accum = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, buf, accum)
      ROOT while = (s32[], f32[4,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";
  Options opts1 = DefaultOptions();
  opts1.redirect_multi_user_dus = true;
  RunAndFilecheckHloRewrite(hlo_cycle, MakePipeline(std::move(opts1)),
                            expected);

  // Case 2: In-place kLoop fusion consumer mutating via DUS.
  const char* hlo_inplace_dus_fusion = R"(
    HloModule test

    inplace_dus {
      target = f32[8,8] parameter(0)
      upd = f32[1,8] parameter(1)
      c0 = s32[] constant(0)
      ROOT out = f32[8,8] dynamic-update-slice(target, upd, c0, c0)
    }

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[1,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      accum = f32[8,8] get-tuple-element(p0), index=2
      upd = f32[1,8] get-tuple-element(p0), index=3
      c0 = s32[] constant(0)
      hero = f32[8,8] custom-call(accum), custom_call_target="fake_target"
      bc_dus = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc_dus, ivar, c0, c0)
      mut = f32[8,8] fusion(hero, upd), kind=kLoop, calls=inplace_dus
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8], f32[1,8]) tuple(next_ivar, dus, mut, upd)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[1,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      accum = f32[8,8] parameter(1)
      upd = f32[1,8] parameter(2)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8], f32[1,8]) tuple(c0, buf, accum, upd)
      ROOT while = (s32[], f32[4,8,8], f32[8,8], f32[1,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";
  Options opts2 = DefaultOptions();
  opts2.redirect_multi_user_dus = true;
  RunAndFilecheckHloRewrite(hlo_inplace_dus_fusion,
                            MakePipeline(std::move(opts2)), expected);

  // Case 3: In-place kLoop fusion consumer mutating second operand of variadic
  // scatter.
  const char* hlo_variadic_scatter_fusion = R"(
    HloModule test

    scatter_add {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      c = f32[] parameter(2)
      d = f32[] parameter(3)
      sum0 = f32[] add(a, c)
      sum1 = f32[] add(b, d)
      ROOT r = (f32[], f32[]) tuple(sum0, sum1)
    }

    inplace_scatter {
      t0 = f32[8,8] parameter(0)
      t1 = f32[8,8] parameter(1)
      idx = s32[1,1] parameter(2)
      upd0 = f32[1,8] parameter(3)
      upd1 = f32[1,8] parameter(4)
      ROOT s = (f32[8,8], f32[8,8]) scatter(t0, t1, idx, upd0, upd1),
          update_window_dims={1}, inserted_window_dims={0},
          scatter_dims_to_operand_dims={0}, index_vector_dim=1,
          to_apply=scatter_add
    }

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8], s32[1,1], f32[1,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf = f32[4,8,8] get-tuple-element(p0), index=1
      accum = f32[8,8] get-tuple-element(p0), index=2
      idx = s32[1,1] get-tuple-element(p0), index=3
      upd = f32[1,8] get-tuple-element(p0), index=4
      c0 = s32[] constant(0)
      hero = f32[8,8] custom-call(accum), custom_call_target="fake_target"
      bc_dus = f32[1,8,8] bitcast(hero)
      dus = f32[4,8,8] dynamic-update-slice(buf, bc_dus, ivar, c0, c0)
      mut_t = (f32[8,8], f32[8,8]) fusion(accum, hero, idx, upd, upd),
          kind=kLoop, calls=inplace_scatter
      mut = f32[8,8] get-tuple-element(mut_t), index=1
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8], s32[1,1], f32[1,8]) tuple(next_ivar, dus, mut, idx, upd)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8], s32[1,1], f32[1,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf = f32[4,8,8] parameter(0)
      accum = f32[8,8] parameter(1)
      idx = s32[1,1] parameter(2)
      upd = f32[1,8] parameter(3)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8], s32[1,1], f32[1,8]) tuple(c0, buf, accum, idx, upd)
      ROOT while = (s32[], f32[4,8,8], f32[8,8], s32[1,1], f32[1,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";
  Options opts3 = DefaultOptions();
  opts3.redirect_multi_user_dus = true;
  RunAndFilecheckHloRewrite(hlo_variadic_scatter_fusion,
                            MakePipeline(std::move(opts3)), expected);

  // Case 4: Duplicate DUS consumer (two DUS ops referencing the same hero).
  const char* hlo_duplicate_dus = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      buf0 = f32[4,8,8] get-tuple-element(p0), index=1
      buf1 = f32[4,8,8] get-tuple-element(p0), index=2
      accum = f32[8,8] get-tuple-element(p0), index=3
      c0 = s32[] constant(0)
      hero = f32[8,8] custom-call(accum), custom_call_target="fake_target"
      bc_dus = f32[1,8,8] bitcast(hero)
      dus0 = f32[4,8,8] dynamic-update-slice(buf0, bc_dus, ivar, c0, c0)
      dus1 = f32[4,8,8] dynamic-update-slice(buf1, bc_dus, ivar, c0, c0)
      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus0, dus1, accum)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      buf0 = f32[4,8,8] parameter(0)
      buf1 = f32[4,8,8] parameter(1)
      accum = f32[8,8] parameter(2)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[4,8,8], f32[8,8]) tuple(c0, buf0, buf1, accum)
      ROOT while = (s32[], f32[4,8,8], f32[4,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";
  Options opts4 = DefaultOptions();
  opts4.redirect_multi_user_dus = true;
  RunAndFilecheckHloRewrite(hlo_duplicate_dus, MakePipeline(std::move(opts4)),
                            expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       LookThroughSingleArrayOptBarrierFusesChainAndPreservesMultiTupleFence) {
  // Two chained array `opt-barrier`s separated by bitcasts (exact `zero2`
  // `fsdp_utils` + `attn_sub_block` pattern): must fuse cleanly while a
  // multi-element tuple `opt-barrier` stays blocked.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      w_zero2 = f32[4,8,8] get-tuple-element(p0), index=1
      x = f32[8,8] get-tuple-element(p0), index=2
      w_fenced = f32[4,8,8] get-tuple-element(p0), index=3
      c0 = s32[] constant(0)
      ds_z = f32[1,8,8] dynamic-slice(w_zero2, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bc0 = f32[8,8] bitcast(ds_z)
      bar0 = f32[8,8] opt-barrier(bc0)
      bc1 = f32[1,8,8] bitcast(bar0)
      tup1 = (f32[1,8,8]) tuple(bc1)
      tbar1 = (f32[1,8,8]) opt-barrier(tup1)
      gte1 = f32[1,8,8] get-tuple-element(tbar1), index=0
      bc2 = f32[8,8] bitcast(gte1)
      h1 = f32[8,8] custom-call(x, bc2), custom_call_target="fake_target"

      ds_f = f32[1,8,8] dynamic-slice(w_fenced, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bcf = f32[8,8] bitcast(ds_f)
      tup2 = (f32[8,8], f32[8,8]) tuple(bcf, h1)
      tbar2 = (f32[8,8], f32[8,8]) opt-barrier(tup2)
      gte_f = f32[8,8] get-tuple-element(tbar2), index=0
      gte_h = f32[8,8] get-tuple-element(tbar2), index=1
      h2 = f32[8,8] custom-call(gte_h, gte_f), custom_call_target="fake_target"

      c1 = s32[] constant(1)
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8], f32[4,8,8])
          tuple(next_ivar, w_zero2, h2, w_fenced)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[4,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      w0 = f32[4,8,8] parameter(0)
      x = f32[8,8] parameter(1)
      w1 = f32[4,8,8] parameter(2)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8], f32[4,8,8]) tuple(c0, w0, x, w1)
      ROOT while = (s32[], f32[4,8,8], f32[8,8], f32[4,8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.look_through_single_array_opt_barrier = true;
  const char* expected = R"(
    ; CHECK:     %dynamic-slice-fusion{{.*}} {
    ; CHECK:       {{.*}} dynamic-slice(
    ; CHECK:       ROOT {{.*}} custom-call(
    ; CHECK:     }
    ; CHECK:     %body
    ; CHECK:       [[F1:%[^ ]+]] = f32[8,8]{1,0} fusion(
    ; CHECK-SAME:    "name":"dynamic_slice_fusion"
    ; CHECK:       %tup2 = (f32[8,8]{1,0}, f32[8,8]{1,0}) tuple(%bcf, [[F1]])
    ; CHECK:       %tbar2 = (f32[8,8]{1,0}, f32[8,8]{1,0}) opt-barrier(%tup2)
    ; CHECK:       %h2 = f32[8,8]{1,0} custom-call(
  )";
  auto check_params = [&](HloModule* module) {
    auto* body = FindDsfBody(module);
    ASSERT_NE(body, nullptr);
    auto* hero = DynamicSliceFusion::FindHero(body);
    ASSERT_NE(hero, nullptr);
    ASSERT_OK_AND_ASSIGN(auto params,
                         DynamicSliceFusion::ResolveParameters(hero));
    ASSERT_EQ(params.size(), 2);
    EXPECT_FALSE(params[0].slice_config.has_value());
    EXPECT_TRUE(params[1].slice_config.has_value());
  };
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected,
                            check_params);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       AllowAncestorCarryUsersFusesRegion8ResidualTapeDus) {
  // Mirrors `region_8` `x_f32`: early hero (`h_read`) reads slot `i` of `tape`
  // via `dynamic-slice`, late hero (`h_write`) computes new slice, writes
  // slot `i+1` into `tape` via `dynamic-update-slice` AND forwards it to
  // read-only `h_me`. Also verifies CopyInsertion keeps `tape` in-place.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[5,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      tape = f32[5,8,8] get-tuple-element(p0), index=1
      me_cap = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      rd_slice = f32[1,8,8] dynamic-slice(tape, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      rd_bc = f32[8,8] bitcast(rd_slice)
      h_read = f32[8,8] custom-call(rd_bc), custom_call_target="fake_target"
      h_write = (f32[8,8], s8[128]) custom-call(h_read),
          custom_call_target="fake_target"
      out0 = f32[8,8] get-tuple-element(h_write), index=0
      bc_upd = f32[1,8,8] bitcast(out0)
      next_ivar = s32[] add(ivar, c1)
      dus = f32[5,8,8] dynamic-update-slice(tape, bc_upd, next_ivar, c0, c0)
      h_me = f32[8,8] custom-call(out0, me_cap),
          custom_call_target="fake_target",
          output_to_operand_aliasing={{}: (1, {})}
      ROOT result = (s32[], f32[5,8,8], f32[8,8]) tuple(next_ivar, dus, h_me)
    }

    condition {
      p0 = (s32[], f32[5,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      tape = f32[5,8,8] parameter(0)
      me_cap = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      init = (s32[], f32[5,8,8], f32[8,8]) tuple(c0, tape, me_cap)
      ROOT while = (s32[], f32[5,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  opts.allow_ancestor_carry_users = true;
  const char* expected = R"(
    ; CHECK:     %body
    ; CHECK:       [[F_RD:%[^ ]+]] = f32[8,8]{1,0} fusion(%tape,
    ; CHECK-SAME:    "name":"dynamic_slice_fusion"
    ; CHECK:       [[F_WR:%[^ ]+]] = (f32[5,8,8]{2,1,0}, s8[128]{0}) fusion([[F_RD]], %tape,
    ; CHECK-SAME:    "name":"dynamic_slice_fusion"
    ; CHECK:       [[G_WR:%[^ ]+]] = f32[5,8,8]{2,1,0} get-tuple-element([[F_WR]]), index=0
    ; CHECK:       [[F_ME:%[^ ]+]] = f32[8,8]{1,0} fusion([[G_WR]],
    ; CHECK-SAME:    "name":"dynamic_slice_fusion"
    ; CHECK-NOT:   dynamic-update-slice(
  )";
  auto check_no_tape_copy = [&](HloModule* module) {
    GpuAliasInfo alias_info(se::DeviceDescription{});
    CopyInsertion copy_insertion(&alias_info);
    ASSERT_OK(copy_insertion.Run(module).status());
    const HloComputation* body_comp = module->GetComputationWithName("body");
    ASSERT_NE(body_comp, nullptr);
    for (const HloInstruction* instr : body_comp->instructions()) {
      if (instr->opcode() == HloOpcode::kCopy) {
        EXPECT_NE(instr->shape().dimensions().size(), 3)
            << "Unexpected copy of full 3D tape: " << instr->ToString();
      }
    }
  };
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected,
                            check_no_tape_copy);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       AllowAncestorCarryUsersRejectsNonAncestorUser) {
  // Independent slice of `tape` NOT preceding `hero` must NOT be bypassed.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[5,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      tape = f32[5,8,8] get-tuple-element(p0), index=1
      x = f32[8,8] get-tuple-element(p0), index=2
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      hero = f32[8,8] custom-call(x), custom_call_target="fake_target"
      bc_upd = f32[1,8,8] bitcast(hero)
      next_ivar = s32[] add(ivar, c1)
      dus = f32[5,8,8] dynamic-update-slice(tape, bc_upd, next_ivar, c0, c0)
      other_rd = f32[1,8,8] dynamic-slice(tape, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      other_bc = f32[8,8] bitcast(other_rd)
      y = f32[8,8] add(hero, other_bc)
      ROOT result = (s32[], f32[5,8,8], f32[8,8]) tuple(next_ivar, dus, y)
    }

    condition {
      p0 = (s32[], f32[5,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      tape = f32[5,8,8] parameter(0)
      x = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      init = (s32[], f32[5,8,8], f32[8,8]) tuple(c0, tape, x)
      ROOT while = (s32[], f32[5,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  opts.allow_ancestor_carry_users = true;
  const char* expected = R"(
    ; CHECK-NOT: dynamic_slice_fusion
    ; CHECK:     body
    ; CHECK:       dynamic-update-slice(
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectWhileLastSliceOutputsFusesKvCarryDus) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      kv_tape = f32[4,8,8] get-tuple-element(p0), index=1
      x = f32[8,8] get-tuple-element(p0), index=3
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      prod = (f32[8,8], s8[128]) custom-call(x),
          custom_call_target="fake_target"
      k = f32[8,8] get-tuple-element(prod), index=0
      k_bc_tape = f32[1,8,8] bitcast(k)
      dus = f32[4,8,8] dynamic-update-slice(kv_tape, k_bc_tape, ivar, c0, c0)
      k_bc_out = f32[8,8] bitcast(k)
      next_x = f32[8,8] custom-call(k), custom_call_target="fake_target"
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8], f32[8,8])
          tuple(next_ivar, dus, k_bc_out, next_x)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      kv_tape = f32[4,8,8] parameter(0)
      kv_init = f32[8,8] parameter(1)
      x = f32[8,8] parameter(2)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8], f32[8,8])
          tuple(c0, kv_tape, kv_init, x)
      w = (s32[], f32[4,8,8], f32[8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
      out_tape = f32[4,8,8] get-tuple-element(w), index=1
      out_last_k = f32[8,8] get-tuple-element(w), index=2
      ROOT res = (f32[4,8,8], f32[8,8]) tuple(out_tape, out_last_k)
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  opts.redirect_while_last_slice_outputs = true;
  const char* expected = R"(
    ; CHECK:     %body.clone (p0{{[^:]*}}: (s32[], f32[4,8,8], f32[8,8]))
    ; CHECK:       fusion(
    ; CHECK-SAME:    "name":"dynamic_slice_fusion"
    ; CHECK-NOT:   dynamic-update-slice(
    ; CHECK:     ENTRY %main
    ; CHECK:       [[W:%[^ ]+]] = (s32[], f32[4,8,8]{2,1,0}, f32[8,8]{1,0}) while(
    ; CHECK:       "known_induction_variable":{"tuple_index":"0"}
    ; CHECK:       %out_tape = f32[4,8,8]{2,1,0} get-tuple-element(%tuple.{{[0-9]+}}), index=1
    ; CHECK:       [[SL:%[^ ]+]] = f32[1,8,8]{2,1,0} slice(%out_tape), slice={[3:4], [0:8], [0:8]}
    ; CHECK:       [[BC:%[^ ]+]] = f32[8,8]{1,0} bitcast([[SL]])
    ; CHECK:       ROOT {{.*}} tuple(%out_tape, [[BC]])
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectWhileLastSliceOutputsSkipsReadCarrySlot) {
  // When the loop body reads carry slot 2 (`prev_k`), it MUST NOT be
  // redirected to post-loop slicing of the DUS tape.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      kv_tape = f32[4,8,8] get-tuple-element(p0), index=1
      prev_k = f32[8,8] get-tuple-element(p0), index=2
      x = f32[8,8] get-tuple-element(p0), index=3
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      prod = (f32[8,8], s8[128]) custom-call(x, prev_k),
          custom_call_target="fake_target"
      k = f32[8,8] get-tuple-element(prod), index=0
      k_bc_tape = f32[1,8,8] bitcast(k)
      dus = f32[4,8,8] dynamic-update-slice(kv_tape, k_bc_tape, ivar, c0, c0)
      k_bc_out = f32[8,8] bitcast(k)
      next_x = f32[8,8] custom-call(k), custom_call_target="fake_target"
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,8], f32[8,8], f32[8,8])
          tuple(next_ivar, dus, k_bc_out, next_x)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      kv_tape = f32[4,8,8] parameter(0)
      kv_init = f32[8,8] parameter(1)
      x = f32[8,8] parameter(2)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8], f32[8,8])
          tuple(c0, kv_tape, kv_init, x)
      w = (s32[], f32[4,8,8], f32[8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
      out_tape = f32[4,8,8] get-tuple-element(w), index=1
      out_last_k = f32[8,8] get-tuple-element(w), index=2
      ROOT res = (f32[4,8,8], f32[8,8]) tuple(out_tape, out_last_k)
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  opts.redirect_while_last_slice_outputs = true;
  const char* expected = R"(
    ; CHECK:     %body
    ; CHECK:       dynamic-update-slice(
    ; CHECK:     ENTRY %main
    ; CHECK:       %out_tape = f32[4,8,8]{2,1,0} get-tuple-element(%w), index=1
    ; CHECK:       %out_last_k = f32[8,8]{1,0} get-tuple-element(%w), index=2
    ; CHECK:       ROOT %res = {{.*}} tuple(%out_tape, %out_last_k)
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectWhileLastSliceOutputsRejectsTransposedUpdateLayout) {
  // When `upd` has a different physical layout than `tape[last_iv:last_iv+1]`,
  // `dynamic-update-slice` performs a physical transpose. Redirecting to a
  // post-loop `slice` + `bitcast` would silently return transposed bytes and
  // MUST be rejected. Use a 512-byte (256-byte-aligned) slice with explicit
  // `dynamic_slice_config` so the test reaches the physical layout check
  // rather than exiting early in alignment/annotation checks.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,16]{2,1,0}, f32[16,8]{1,0}, f32[16,8]{1,0}) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      kv_tape = f32[4,8,16]{2,1,0} get-tuple-element(p0), index=1
      x = f32[16,8]{1,0} get-tuple-element(p0), index=3
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      k = f32[16,8]{1,0} custom-call(x), custom_call_target="fake_target"
      k_bc_trans = f32[1,8,16]{1,2,0} bitcast(k)
      dus = f32[4,8,16]{2,1,0} dynamic-update-slice(kv_tape, k_bc_trans, ivar, c0, c0)
      next_x = f32[16,8]{1,0} custom-call(k), custom_call_target="fake_target"
      next_ivar = s32[] add(ivar, c1)
      ROOT result = (s32[], f32[4,8,16]{2,1,0}, f32[16,8]{1,0}, f32[16,8]{1,0})
          tuple(next_ivar, dus, k, next_x)
    }

    condition {
      p0 = (s32[], f32[4,8,16]{2,1,0}, f32[16,8]{1,0}, f32[16,8]{1,0}) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      kv_tape = f32[4,8,16]{2,1,0} parameter(0)
      kv_init = f32[16,8]{1,0} parameter(1)
      x = f32[16,8]{1,0} parameter(2)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,16]{2,1,0}, f32[16,8]{1,0}, f32[16,8]{1,0})
          tuple(c0, kv_tape, kv_init, x)
      w = (s32[], f32[4,8,16]{2,1,0}, f32[16,8]{1,0}, f32[16,8]{1,0}) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
      out_tape = f32[4,8,16]{2,1,0} get-tuple-element(w), index=1
      out_last_k = f32[16,8]{1,0} get-tuple-element(w), index=2
      ROOT res = (f32[4,8,16]{2,1,0}, f32[16,8]{1,0}) tuple(out_tape, out_last_k)
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  opts.redirect_while_last_slice_outputs = true;
  const char* expected = R"(
    ; CHECK:     %body
    ; CHECK:       dynamic-update-slice({{.*}}dynamic_slice_config
    ; CHECK:     ENTRY %main
    ; CHECK-NOT:   while_last_slice
    ; CHECK:       %out_last_k = f32[16,8]{1,0} get-tuple-element(%w), index=2
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       AllowAncestorCarryUsersRejectsSharedBitcastWithLateUser) {
  // A bitcast of an earlier slice of `tape` that feeds BOTH `hero` AND a late
  // non-ancestor user must NOT be accepted as a safe read-only carry user.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[5,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      tape = f32[5,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      sl = f32[1,8,8] dynamic-slice(tape, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bc = f32[8,8] bitcast(sl)
      prod = f32[8,8] custom-call(bc), custom_call_target="fake_target"
      prod_bc = f32[1,8,8] bitcast(prod)
      next_ivar = s32[] add(ivar, c1)
      dus = f32[5,8,8] dynamic-update-slice(tape, prod_bc, next_ivar, c0, c0)
      late_read = f32[8,8] add(bc, prod)
      ROOT res = (s32[], f32[5,8,8], f32[8,8]) tuple(next_ivar, dus, late_read)
    }

    condition {
      p0 = (s32[], f32[5,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      tape = f32[5,8,8] parameter(0)
      x = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      init = (s32[], f32[5,8,8], f32[8,8]) tuple(c0, tape, x)
      ROOT while = (s32[], f32[5,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  opts.allow_ancestor_carry_users = true;
  const char* expected = R"(
    ; CHECK:     %body
    ; CHECK:       dynamic-update-slice(
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       AllowAncestorCarryUsersDropsSelfAliasingDusOnNonAliasedHero) {
  // Non-aliased hero directly reading `sl = dynamic-slice(tape)` and writing
  // `dus = dynamic-update-slice(tape, hero)`:
  // `FilterAliasedParametersAndResults` must drop `dus` so the hero never reads
  // and writes `tape` concurrently inside the same `dynamic_slice_fusion`.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[5,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      tape = f32[5,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      sl = f32[1,8,8] dynamic-slice(tape, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bc = f32[8,8] bitcast(sl)
      hero = f32[8,8] custom-call(bc), custom_call_target="fake_target"
      hero_bc = f32[1,8,8] bitcast(hero)
      next_ivar = s32[] add(ivar, c1)
      dus = f32[5,8,8] dynamic-update-slice(tape, hero_bc, next_ivar, c0, c0)
      ROOT res = (s32[], f32[5,8,8]) tuple(next_ivar, dus)
    }

    condition {
      p0 = (s32[], f32[5,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      tape = f32[5,8,8] parameter(0)
      c0 = s32[] constant(0)
      init = (s32[], f32[5,8,8]) tuple(c0, tape)
      ROOT while = (s32[], f32[5,8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  opts.allow_ancestor_carry_users = true;
  const char* expected = R"(
    ; CHECK:     %body
    ; CHECK:       dynamic-update-slice(
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectWhileLastSliceOutputsSkipsS8Wraparound) {
  // An `s8` induction variable with `trip_count=129` overflows past 127 and
  // wraps negative (`-128`), so static `slice` at `128` must NOT replace it.
  // Use a 256-byte-aligned `f32[1,64]` slice and explicit
  // `dynamic_slice_config` running `DynamicSliceFusionRewriterV2` directly so
  // the rejection is strictly exercised by `MaxRepresentableNonNegativeIv` (not
  // alignment or `DynamicSliceAnnotator`). Also verify `trip_count=128`
  // (`last_iv == 127`) redirects positively on the identical module.
  auto make_hlo = [](absl::string_view trip_count) {
    return absl::StrReplaceAll(
        R"(
    HloModule test

    body {
      p0 = (s8[], f32[200,64], f32[64]) parameter(0)
      ivar = s8[] get-tuple-element(p0), index=0
      tape = f32[200,64] get-tuple-element(p0), index=1
      c0 = s8[] constant(0)
      c1 = s8[] constant(1)
      u = f32[64] custom-call(), custom_call_target="fake_target"
      ub = f32[1,64] bitcast(u)
      dus = f32[200,64] dynamic-update-slice(tape, ub, ivar, c0),
          backend_config={"dynamic_slice_config":{
              "loop_index":"0",
              "linear":{"byte_offset":"0","byte_stride":"256"}}}
      next_ivar = s8[] add(ivar, c1)
      ROOT res = (s8[], f32[200,64], f32[64]) tuple(next_ivar, dus, u)
    }

    condition {
      p0 = (s8[], f32[200,64], f32[64]) parameter(0)
      ivar = s8[] get-tuple-element(p0), index=0
      lim = s8[] constant(127)
      ROOT cmp = pred[] compare(ivar, lim), direction=LT
    }

    ENTRY main {
      tape = f32[200,64] parameter(0)
      carry = f32[64] parameter(1)
      c0 = s8[] constant(0)
      init = (s8[], f32[200,64], f32[64]) tuple(c0, tape, carry)
      w = (s8[], f32[200,64], f32[64]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"$N"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
      out_t = f32[200,64] get-tuple-element(w), index=1
      out_last = f32[64] get-tuple-element(w), index=2
      ROOT r = (f32[200,64], f32[64]) tuple(out_t, out_last)
    }
  )",
        {{"$N", trip_count}});
  };

  Options opts_wrap = DefaultOptions();
  opts_wrap.redirect_multi_user_dus = true;
  opts_wrap.redirect_while_last_slice_outputs = true;
  RunAndFilecheckHloRewrite(
      make_hlo("129"),
      DynamicSliceFusionRewriterV2(platform_id(), std::move(opts_wrap)),
      std::nullopt);

  Options opts_ok = DefaultOptions();
  opts_ok.redirect_multi_user_dus = true;
  opts_ok.redirect_while_last_slice_outputs = true;
  const char* expected_ok = R"(
    ; CHECK:     ENTRY %main
    ; CHECK:       %while_last_slice = f32[1,64]{1,0} slice({{.*}}), slice={[127:128], [0:64]}
  )";
  RunAndFilecheckHloRewrite(
      make_hlo("128"),
      DynamicSliceFusionRewriterV2(platform_id(), std::move(opts_ok)),
      expected_ok);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectWhileLastSliceOutputsAvoidsControlDependentTapeGteCycle) {
  // `out_t` has a control-predecessor on `use_c`, which reads `out_c`.
  // Reusing `out_t` directly for `slice(out_t)` would create the illegal cycle
  // `use_c -> bitcast -> slice -> out_t -(ctrl)-> use_c`. The pass must create
  // a fresh dependency-free `get-tuple-element(w), index=1` instead.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      tape = f32[4,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      u = f32[8,8] custom-call(), custom_call_target="fake_target"
      ub = f32[1,8,8] bitcast(u)
      dus = f32[4,8,8] dynamic-update-slice(tape, ub, ivar, c0, c0)
      next_ivar = s32[] add(ivar, c1)
      ROOT res = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus, u)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      tape = f32[4,8,8] parameter(0)
      carry = f32[8,8] parameter(1)
      x = f32[8,8] parameter(2)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, tape, carry)
      w = (s32[], f32[4,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
      out_c = f32[8,8] get-tuple-element(w), index=2
      use_c = f32[8,8] add(out_c, x)
      out_t = f32[4,8,8] get-tuple-element(w), index=1, control-predecessors={use_c}
      ROOT r = (f32[4,8,8], f32[8,8]) tuple(out_t, use_c)
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  opts.redirect_while_last_slice_outputs = true;
  const char* expected = R"(
    ; CHECK:     ENTRY %main
    ; CHECK:       %while_last_slice = f32[1,8,8]{2,1,0} slice({{.*}}), slice={[3:4], [0:8], [0:8]}
    ; CHECK:       %bitcast = f32[8,8]{1,0} bitcast(%while_last_slice)
    ; CHECK:       %use_c = f32[8,8]{1,0} add(%bitcast, %x)
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectWhileLastSliceOutputsChecksTiledDim0AcrossControlDepTapeGte) {
  // Even when an existing `slot_t` GTE is skipped for reuse due to a control
  // predecessor, its dim-0 tiled sharding must still block the rewrite.
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      tape = f32[4,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      u = f32[8,8] custom-call(), custom_call_target="fake_target"
      ub = f32[1,8,8] bitcast(u)
      dus = f32[4,8,8] dynamic-update-slice(tape, ub, ivar, c0, c0)
      next_ivar = s32[] add(ivar, c1)
      ROOT res = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus, u)
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      tape = f32[4,8,8] parameter(0)
      carry = f32[8,8] parameter(1)
      x = f32[8,8] parameter(2)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, tape, carry)
      w = (s32[], f32[4,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
      out_c = f32[8,8] get-tuple-element(w), index=2
      use_c = f32[8,8] add(out_c, x)
      out_t = f32[4,8,8] get-tuple-element(w), index=1,
          sharding={devices=[2,1,1]<=[2]}, control-predecessors={use_c}
      ROOT r = (f32[4,8,8], f32[8,8]) tuple(out_t, use_c)
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  opts.redirect_while_last_slice_outputs = true;
  const char* expected = R"(
    ; CHECK:     ENTRY %main
    ; CHECK-NOT:   while_last_slice
    ; CHECK:       %out_c = f32[8,8]{1,0} get-tuple-element(%w), index=2
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       AllowAncestorCarryUsersDropsSelfAliasingDusOnTupleHero) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[5,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      tape = f32[5,8,8] get-tuple-element(p0), index=1
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      sl = f32[1,8,8] dynamic-slice(tape, ivar, c0, c0),
          dynamic_slice_sizes={1,8,8}
      bc = f32[8,8] bitcast(sl)
      hero = (f32[8,8], s8[128]) custom-call(bc),
          custom_call_target="fake_target"
      out0 = f32[8,8] get-tuple-element(hero), index=0
      out0_bc = f32[1,8,8] bitcast(out0)
      next_ivar = s32[] add(ivar, c1)
      dus = f32[5,8,8] dynamic-update-slice(tape, out0_bc, next_ivar, c0, c0)
      ROOT res = (s32[], f32[5,8,8]) tuple(next_ivar, dus)
    }

    condition {
      p0 = (s32[], f32[5,8,8]) parameter(0)
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      tape = f32[5,8,8] parameter(0)
      c0 = s32[] constant(0)
      init = (s32[], f32[5,8,8]) tuple(c0, tape)
      ROOT while = (s32[], f32[5,8,8]) while(init),
          condition=condition, body=body,
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  opts.allow_ancestor_carry_users = true;
  const char* expected = R"(
    ; CHECK:     %body
    ; CHECK:       dynamic-update-slice(
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       LookThroughSingleArrayOptBarrierRespectsTupleControlDep) {
  const char* hlo = R"(
    HloModule test

    ENTRY main {
      p = f32[4,8,8] parameter(0)
      c0 = s32[] constant(0)
      sl = f32[1,8,8] dynamic-slice(p, c0, c0, c0),
          dynamic_slice_sizes={1,8,8}
      side = f32[8,8] custom-call(), custom_call_target="side_effect",
          custom_call_has_side_effect=true
      t = (f32[1,8,8]) tuple(sl), control-predecessors={side}
      bar = (f32[1,8,8]) opt-barrier(t)
      g = f32[1,8,8] get-tuple-element(bar), index=0
      bc = f32[8,8] bitcast(g)
      ROOT hero = f32[8,8] custom-call(bc), custom_call_target="fake_target"
    }
  )";

  Options opts = DefaultOptions();
  opts.look_through_single_array_opt_barrier = true;
  const char* expected = R"(
    ; CHECK-NOT: dynamic_slice_fusion
    ; CHECK:     opt-barrier(
  )";
  RunAndFilecheckHloRewrite(hlo, MakePipeline(std::move(opts)), expected);
}

TEST_F(DynamicSliceFusionRewriterV2Test,
       RedirectWhileLastSliceOutputsPreservesShardingWithoutPruning) {
  const char* hlo = R"(
    HloModule test

    body {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0),
          sharding={{replicated}, {replicated}, {replicated}}
      ivar = s32[] get-tuple-element(p0), index=0, sharding={replicated}
      tape = f32[4,8,8] get-tuple-element(p0), index=1, sharding={replicated}
      c0 = s32[] constant(0)
      c1 = s32[] constant(1)
      cf0 = f32[] constant(0.0)
      next_ivar = s32[] add(ivar, c1)
      val = f32[8,8] broadcast(cf0), dimensions={}
      val_3d = f32[1,8,8] bitcast(val)
      dus = f32[4,8,8] dynamic-update-slice(tape, val_3d, ivar, c0, c0),
          backend_config={"dynamic_slice_config":{"loop_index":"0",
              "linear":{"byte_offset":"0","byte_stride":"256"}}}
      ROOT out = (s32[], f32[4,8,8], f32[8,8]) tuple(next_ivar, dus, val),
          sharding={{replicated}, {replicated}, {replicated}}
    }

    condition {
      p0 = (s32[], f32[4,8,8], f32[8,8]) parameter(0),
          sharding={{replicated}, {replicated}, {replicated}}
      ivar = s32[] get-tuple-element(p0), index=0
      c4 = s32[] constant(4)
      ROOT cmp = pred[] compare(ivar, c4), direction=LT
    }

    ENTRY main {
      tape = f32[4,8,8] parameter(0)
      last = f32[8,8] parameter(1)
      c0 = s32[] constant(0)
      init = (s32[], f32[4,8,8], f32[8,8]) tuple(c0, tape, last),
          sharding={{replicated}, {replicated}, {replicated}}
      w = (s32[], f32[4,8,8], f32[8,8]) while(init),
          condition=condition, body=body,
          sharding={{replicated}, {replicated}, {replicated}},
          backend_config={"known_trip_count":{"n":"4"},
                          "known_init_step":{"init":"0","step":"1"},
                          "known_induction_variable":{"tuple_index":"0"}}
      out_t = f32[4,8,8] get-tuple-element(w), index=1, sharding={replicated}
      out_last = f32[8,8] get-tuple-element(w), index=2, sharding={replicated}
      ROOT r = (f32[4,8,8], f32[8,8]) tuple(out_t, out_last)
    }
  )";

  Options opts = DefaultOptions();
  opts.redirect_multi_user_dus = true;
  opts.redirect_while_last_slice_outputs = true;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       MakePipeline(std::move(opts)).Run(module.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* while_op =
      module->entry_computation()->GetInstructionWithName("w");
  ASSERT_NE(while_op, nullptr);
  EXPECT_TRUE(while_op->has_sharding()) << module->ToString();
  EXPECT_EQ(while_op->shape().tuple_shapes().size(), 3);
}

}  // namespace
}  // namespace xla::gpu
