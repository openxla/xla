/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/hlo/transforms/simplifiers/dynamic_dimension_simplifier.h"

#include <cstdint>
#include <ctime>
#include <iostream>
#include <limits>
#include <memory>

#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/service/pattern_matcher.h"
#include "xla/service/shape_inference.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/types.h"
#include "xla/window_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
namespace m = match;

class DynamicDimensionSimplifierTest : public HloHardwareIndependentTestBase {};

TEST_F(DynamicDimensionSimplifierTest, ForwardConcat) {
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[1] parameter(0)
      p1 = s32[1] parameter(1)
      p2 = s32[1] parameter(2)
      concat1 = s32[2] concatenate(p0, p1), dimensions={0}
      ROOT concat2 = s32[3] concatenate(concat1, p2), dimensions={0}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Concatenate(m::Parameter(0), m::Parameter(1),
                                        m::Parameter(2))));
}

TEST_F(DynamicDimensionSimplifierTest, DoNotForwardConcatMultipleDims) {
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[1, 1] parameter(0)
      p1 = s32[1, 1] parameter(1)
      p2 = s32[2, 1] parameter(2)
      concat1 = s32[2, 1] concatenate(p0, p1), dimensions={0}
      ROOT concat2 = s32[2, 2] concatenate(concat1, p2), dimensions={1}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(DynamicDimensionSimplifierTest, ForwardConcatSlice) {
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[1] parameter(0)
      p1 = s32[1] parameter(1)
      p2 = s32[1] parameter(2)
      concat = s32[3] concatenate(p0, p1, p2), dimensions={0}
      ROOT slice = s32[1] slice(concat), slice={[1:2]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(1)));
}

TEST_F(DynamicDimensionSimplifierTest, DoNotForwardConcatSliceSizeMismatch) {
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[1] parameter(0)
      p1 = s32[1] parameter(1)
      p2 = s32[1] parameter(2)
      concat = s32[3] concatenate(p0, p1, p2), dimensions={0}
      ROOT slice = s32[2] slice(concat), slice={[1:3]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(DynamicDimensionSimplifierTest, DoNotForwardConcatSliceStrided) {
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[1] parameter(0)
      p1 = s32[1] parameter(1)
      p2 = s32[1] parameter(2)
      concat = s32[3] concatenate(p0, p1, p2), dimensions={0}
      ROOT slice = s32[1] slice(concat), slice={[1:2:2]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(DynamicDimensionSimplifierTest, BroadcastReshapeForwarding) {
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[] parameter(0)
      broadcast = s32[1] broadcast(p0), dimensions={}
      ROOT reshape = s32[] reshape(broadcast)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(DynamicDimensionSimplifierTest, ReshapeReshapeForwarding) {
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[] parameter(0)
      reshape = s32[1] reshape(p0)
      ROOT reshape2 = s32[] reshape(reshape)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(DynamicDimensionSimplifierTest,
       DoNotReshapeReshapeForwardingShapeMismatch) {
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[1, 1] parameter(0)
      reshape = s32[1] reshape(p0)
      ROOT reshape2 = s32[] reshape(reshape)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  ASSERT_FALSE(simplifier.Run(m.get()).value());
}

TEST_F(DynamicDimensionSimplifierTest, IdConvertRemoving) {
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[1] parameter(0)
      ROOT reshape2 = s32[1] convert(p0)
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  ASSERT_TRUE(simplifier.Run(m.get()).value());
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(DynamicDimensionSimplifierTest, DoNotForwardConcatSliceDynamicOperand) {
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[<=2] parameter(0)
      p1 = s32[1] parameter(1)
      p2 = s32[1] parameter(2)
      concat = s32[<=4] concatenate(p0, p1, p2), dimensions={0}
      ROOT slice = s32[1] slice(concat), slice={[2:3]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(m.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DynamicDimensionSimplifierTest,
       ForwardConcatSliceStaticPrefixBeforeDynamicOperand) {
  const char* kModuleStr = R"(
    HloModule m
    test {
      p0 = s32[1] parameter(0)
      p1 = s32[<=2] parameter(1)
      concat = s32[<=3] concatenate(p0, p1), dimensions={0}
      ROOT slice = s32[1] slice(concat), slice={[0:1]}
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(m.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Parameter(0)));
}

TEST_F(DynamicDimensionSimplifierTest, IdentityReshapeRemovingIgnoresLayout) {
  constexpr absl::string_view kModuleStr = R"hlo(
    HloModule m
    ENTRY test {
      p0 = s32[<=8]{0:M(1024)} parameter(0)
      r = s32[<=8]{0} reshape(p0)
      ROOT t = (s32[<=8]{0}) tuple(r)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  EXPECT_THAT(simplifier.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Parameter(0))));
}

TEST_F(DynamicDimensionSimplifierTest, DoNotRemoveReshapeDynamicMismatch) {
  constexpr absl::string_view kModuleStr = R"hlo(
    HloModule m
    ENTRY test {
      p0 = s32[<=8]{0} parameter(0)
      ROOT r = s32[8]{0} reshape(p0)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  EXPECT_THAT(simplifier.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(DynamicDimensionSimplifierTest, IdentityConvertRemovingIgnoresLayout) {
  constexpr absl::string_view kModuleStr = R"hlo(
    HloModule m
    ENTRY test {
      p0 = s32[<=8]{0:M(1024)} parameter(0)
      c = s32[<=8]{0} convert(p0)
      ROOT t = (s32[<=8]{0}) tuple(c)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  EXPECT_THAT(simplifier.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Parameter(0))));
}

TEST_F(DynamicDimensionSimplifierTest, ReshapeReshapeForwardingIgnoresLayout) {
  constexpr absl::string_view kModuleStr = R"hlo(
    HloModule m
    ENTRY test {
      p0 = s32[<=8]{0:M(1024)} parameter(0)
      r1 = s32[1,<=8]{1,0} reshape(p0)
      r2 = s32[<=8]{0} reshape(r1)
      ROOT t = (s32[<=8]{0}) tuple(r2)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  DynamicDimensionSimplifier simplifier;
  EXPECT_THAT(simplifier.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Parameter(0))));
}

TEST_F(DynamicDimensionSimplifierTest,
       IdempotentDeadRemovalAndFixedPointConvergenceAcrossAllRules) {
  constexpr absl::string_view kLiveModule = R"hlo(
    HloModule m
    ENTRY test {
      p0 = s32[1] parameter(0)
      p1 = s32[1] parameter(1)
      p2 = s32[1] parameter(2)
      ps = s32[] parameter(3)
      c_inner = s32[2] concatenate(p0, p1), dimensions={0}
      c_outer = s32[3] concatenate(c_inner, p2), dimensions={0},
          frontend_attributes={_xla_compute_type="host"},
          backend_config="keep_cfg",
          metadata={op_name="outer_concat" source_file="f.py" source_line=42}
      c_for_slice = s32[2] concatenate(p0, p1), dimensions={0}
      sl = s32[1] slice(c_for_slice), slice={[1:2]}
      bcast = s32[1] broadcast(ps), dimensions={}
      rb = s32[] reshape(bcast)
      rr1 = s32[1] reshape(ps)
      rr2 = s32[] reshape(rr1)
      cv = s32[1] convert(p0)
      ir = s32[1] reshape(p1)
      ROOT t = (s32[3], s32[1], s32[], s32[], s32[1], s32[1])
          tuple(c_outer, sl, rb, rr2, cv, ir)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kLiveModule));
  HloInstruction* orig_outer =
      module->entry_computation()->GetInstructionWithName("c_outer");
  ASSERT_NE(orig_outer, nullptr);
  const int64_t orig_outer_id = orig_outer->unique_id();
  StatisticsViz stats;
  stats.set_stat_index_to_visualize(0);
  Statistic* st = stats.add_statistics();
  st->set_stat_name("dyn_stat");
  st->set_stat_val(7.5);
  orig_outer->set_statistics_viz(stats);

  DynamicDimensionSimplifier simplifier;
  int iters = 0;
  for (; iters < 25; ++iters) {
    ASSERT_OK_AND_ASSIGN(bool changed, simplifier.Run(module.get()));
    if (!changed) {
      break;
    }
  }
  // 1st iteration rewrites all 6 candidates and removes replaced dead ops;
  // 2nd iteration returns false (converging immediately instead of spinning).
  EXPECT_EQ(iters, 1);
  EXPECT_THAT(simplifier.Run(module.get()), IsOkAndHolds(false));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      root,
      GmockMatch(m::Tuple(
          m::Concatenate(m::Parameter(0), m::Parameter(1), m::Parameter(2)),
          m::Parameter(1), m::Parameter(3), m::Parameter(3), m::Parameter(0),
          m::Parameter(1))));
  const HloInstruction* flat_concat = root->operand(0);
  EXPECT_EQ(flat_concat->metadata().op_name(), "outer_concat");
  EXPECT_EQ(flat_concat->metadata().source_file(), "f.py");
  EXPECT_EQ(flat_concat->metadata().source_line(), 42);
  EXPECT_EQ(flat_concat->raw_backend_config_string(), "keep_cfg");
  ASSERT_EQ(flat_concat->statistics_viz().statistics_size(), 1);
  EXPECT_EQ(flat_concat->statistics_viz().statistics(0).stat_name(),
            "dyn_stat");
  ASSERT_TRUE(
      flat_concat->frontend_attributes().map().contains("_xla_compute_type"));
  EXPECT_EQ(flat_concat->frontend_attributes().map().at("_xla_compute_type"),
            "host");
  // All replaced instructions and the single-user inner concat were removed.
  for (const HloInstruction* inst :
       module->entry_computation()->instructions()) {
    EXPECT_NE(inst->opcode(), HloOpcode::kSlice);
    EXPECT_NE(inst->opcode(), HloOpcode::kConvert);
    EXPECT_NE(inst->unique_id(), orig_outer_id);
  }
  EXPECT_EQ(module->entry_computation()->GetInstructionWithName("c_inner"),
            nullptr);
  EXPECT_EQ(module->entry_computation()->GetInstructionWithName("rb"), nullptr);
  EXPECT_EQ(module->entry_computation()->GetInstructionWithName("rr2"),
            nullptr);
  EXPECT_EQ(module->entry_computation()->GetInstructionWithName("ir"), nullptr);

  // Pre-existing dead instructions for all 6 rules must report changed=false.
  constexpr absl::string_view kDeadModule = R"hlo(
    HloModule dead_m
    ENTRY test {
      p0 = s32[1] parameter(0)
      p1 = s32[1] parameter(1)
      ps = s32[] parameter(2)
      d_ci = s32[2] concatenate(p0, p1), dimensions={0}
      d_co = s32[3] concatenate(d_ci, p0), dimensions={0}
      d_sl = s32[1] slice(d_ci), slice={[0:1]}
      d_bc = s32[1] broadcast(ps), dimensions={}
      d_rb = s32[] reshape(d_bc)
      d_r1 = s32[1] reshape(ps)
      d_r2 = s32[] reshape(d_r1)
      d_cv = s32[1] convert(p0)
      d_ir = s32[1] reshape(p1)
      ROOT out = s32[1] add(p0, p1)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> dead_mod,
                       ParseAndReturnVerifiedModule(kDeadModule));
  const int64_t before_count =
      dead_mod->entry_computation()->instruction_count();
  EXPECT_THAT(simplifier.Run(dead_mod.get()), IsOkAndHolds(false));
  EXPECT_EQ(dead_mod->entry_computation()->instruction_count(), before_count);
}

TEST_F(DynamicDimensionSimplifierTest,
       RelaysAndPreservesControlDependenciesAcrossAllRules) {
  // ConcatForwarding relays pred/succ on outer concat and skips inner concat
  // carrying control dependencies.
  constexpr absl::string_view kConcatCtrl = R"hlo(
    HloModule concat_ctrl
    ENTRY test {
      p0 = s32[1] parameter(0)
      p1 = s32[1] parameter(1)
      p2 = s32[1] parameter(2)
      ctrl_pred = token[] after-all()
      ctrl_succ = token[] after-all()
      guarded_inner = s32[2] concatenate(p0, p1), dimensions={0},
          control-predecessors={ctrl_pred}
      free_inner = s32[2] concatenate(p1, p2), dimensions={0}
      outer = s32[4] concatenate(guarded_inner, free_inner), dimensions={0},
          control-predecessors={ctrl_pred}
      done = token[] after-all(), control-predecessors={outer, ctrl_succ}
      ROOT t = (s32[4], token[]) tuple(outer, done)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> cmod,
                       ParseAndReturnVerifiedModule(kConcatCtrl));
  DynamicDimensionSimplifier simplifier;
  EXPECT_THAT(simplifier.Run(cmod.get()), IsOkAndHolds(true));
  EXPECT_THAT(simplifier.Run(cmod.get()), IsOkAndHolds(false));
  const HloInstruction* new_outer =
      cmod->entry_computation()->root_instruction()->operand(0);
  EXPECT_THAT(new_outer, GmockMatch(m::Concatenate(
                             m::Concatenate(m::Parameter(0), m::Parameter(1)),
                             m::Parameter(1), m::Parameter(2))));
  ASSERT_EQ(new_outer->control_predecessors().size(), 1);
  EXPECT_EQ(new_outer->control_predecessors()[0]->name(), "ctrl_pred");
  ASSERT_EQ(new_outer->control_successors().size(), 1);
  EXPECT_EQ(new_outer->control_successors()[0]->name(), "done");
  EXPECT_EQ(cmod->entry_computation()->GetInstructionWithName("free_inner"),
            nullptr);

  // Forwarded instructions with control deps and 2-hop intermediates with
  // control predecessors must not be bypassed.
  constexpr absl::string_view kBlockedCtrl = R"hlo(
    HloModule blocked_ctrl
    ENTRY test {
      p0 = s32[1] parameter(0)
      p1 = s32[1] parameter(1)
      ps = s32[] parameter(2)
      ctrl_pred = token[] after-all()
      c_ok = s32[2] concatenate(p0, p1), dimensions={0}
      sl_pred = s32[1] slice(c_ok), slice={[0:1]},
          control-predecessors={ctrl_pred}
      c_pred = s32[2] concatenate(p0, p1), dimensions={0},
          control-predecessors={ctrl_pred}
      sl_mid = s32[1] slice(c_pred), slice={[0:1]}
      bc_pred = s32[1] broadcast(ps), dimensions={},
          control-predecessors={ctrl_pred}
      rb_mid = s32[] reshape(bc_pred)
      rr_pred = s32[1] reshape(ps), control-predecessors={ctrl_pred}
      rr_mid = s32[] reshape(rr_pred)
      cv_succ = s32[1] convert(p0)
      ir_pred = s32[1] reshape(p1), control-predecessors={ctrl_pred}
      sink = token[] after-all(), control-predecessors={cv_succ}
      ROOT t = (s32[1], s32[1], s32[], s32[], s32[1], s32[1], token[])
          tuple(sl_pred, sl_mid, rb_mid, rr_mid, cv_succ, ir_pred, sink)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> bmod,
                       ParseAndReturnVerifiedModule(kBlockedCtrl));
  EXPECT_THAT(simplifier.Run(bmod.get()), IsOkAndHolds(false));

  // Two-hop intermediates with only control successors forward cleanly while
  // staying alive to preserve their outgoing control edges.
  constexpr absl::string_view kSuccOnlyMid = R"hlo(
    HloModule succ_only_mid
    ENTRY test {
      p0 = s32[1] parameter(0)
      p1 = s32[1] parameter(1)
      ps = s32[] parameter(2)
      c_mid = s32[2] concatenate(p0, p1), dimensions={0}
      sl = s32[1] slice(c_mid), slice={[1:2]}
      bc_mid = s32[1] broadcast(ps), dimensions={}
      rb = s32[] reshape(bc_mid)
      rr_mid = s32[1] reshape(ps)
      rr = s32[] reshape(rr_mid)
      sink = token[] after-all(), control-predecessors={c_mid, bc_mid, rr_mid}
      ROOT t = (s32[1], s32[], s32[], token[]) tuple(sl, rb, rr, sink)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> smod,
                       ParseAndReturnVerifiedModule(kSuccOnlyMid));
  EXPECT_THAT(simplifier.Run(smod.get()), IsOkAndHolds(true));
  EXPECT_THAT(simplifier.Run(smod.get()), IsOkAndHolds(false));
  EXPECT_THAT(smod->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Parameter(1), m::Parameter(2),
                                  m::Parameter(2), m::AfterAll())));
  const HloInstruction* sink =
      smod->entry_computation()->GetInstructionWithName("sink");
  ASSERT_NE(sink, nullptr);
  EXPECT_EQ(sink->control_predecessors().size(), 3);
}

TEST_F(DynamicDimensionSimplifierTest,
       RespectsMemorySpaceAndElementSizeInBitsAcrossAllRules) {
  constexpr absl::string_view kMismatch = R"hlo(
    HloModule layout_mismatch
    ENTRY test {
      p_host = s32[1]{0:S(5)} parameter(0)
      p_alt = s32[1]{0:S(1)} parameter(1)
      p_dev = s32[1]{0} parameter(2)
      ps_host = s32[]{:S(5)} parameter(3)
      p_s4_packed = s4[2]{0:E(4)} parameter(4)
      p_s4_unpacked = s4[2]{0} parameter(5)
      p_host_nolayout_src = s32[1]{0:S(5)} parameter(6)
      p_e4_nolayout_src = s4[2]{0:E(4)} parameter(7)
      ir_ms = s32[1]{0} reshape(p_host)
      cv_ms = s32[1]{0} convert(p_alt)
      rr1_ms = s32[]{:S(5)} reshape(p_host)
      rr2_ms = s32[1]{0} reshape(rr1_ms)
      bc_ms = s32[1]{0:S(5)} broadcast(ps_host), dimensions={}
      rb_ms = s32[]{:S(0)} reshape(bc_ms)
      c_ms = s32[2]{0} concatenate(p_host, p_dev), dimensions={0}
      sl_ms = s32[1]{0} slice(c_ms), slice={[0:1]}
      c_in_bad = s32[2]{0:S(5)} concatenate(p_host, p_dev), dimensions={0}
      c_out1 = s32[3]{0} concatenate(c_in_bad, p_dev), dimensions={0}
      c_in_nested_bad = s32[2]{0} concatenate(p_host, p_dev), dimensions={0}
      c_out2 = s32[3]{0} concatenate(c_in_nested_bad, p_dev), dimensions={0}
      cv_e4 = s4[2]{0} convert(p_s4_packed)
      ir_e4 = s4[2]{0:E(4)} reshape(p_s4_unpacked)
      c_e4_in = s4[4]{0:E(4)} concatenate(p_s4_packed, p_s4_unpacked),
          dimensions={0}
      c_e4_out = s4[6]{0:E(4)} concatenate(c_e4_in, p_s4_packed),
          dimensions={0}
      ir_nolayout = s32[1]{0} reshape(p_host_nolayout_src)
      cv_nolayout = s4[2]{0} convert(p_e4_nolayout_src)
      ROOT t = (s32[1]{0}, s32[1]{0}, s32[1]{0}, s32[]{:S(0)}, s32[1]{0},
                s32[3]{0}, s32[3]{0}, s4[2]{0}, s4[2]{0:E(4)}, s4[6]{0:E(4)},
                s32[1]{0}, s4[2]{0})
          tuple(ir_ms, cv_ms, rr2_ms, rb_ms, sl_ms, c_out1, c_out2, cv_e4,
                ir_e4, c_e4_out, ir_nolayout, cv_nolayout)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> mod,
                       ParseAndReturnVerifiedModule(kMismatch));
  // Also cover layoutless shapes against S(5) and E(4) (default 0 vs non-zero).
  mod->entry_computation()
      ->GetInstructionWithName("ir_nolayout")
      ->mutable_shape()
      ->clear_layout();
  mod->entry_computation()
      ->GetInstructionWithName("cv_nolayout")
      ->mutable_shape()
      ->clear_layout();
  DynamicDimensionSimplifier simplifier;
  EXPECT_THAT(simplifier.Run(mod.get()), IsOkAndHolds(false));

  // Matching non-default memory space, matching E(4), and differing
  // minor_to_major / tiling / max_elements still forward.
  constexpr absl::string_view kCompatible = R"hlo(
    HloModule layout_ok
    ENTRY test {
      p_2d = s32[2,4]{0,1:T(2,128)} parameter(0)
      p_s1 = s32[2]{0:S(1)} parameter(1)
      p_e4 = s4[2]{0:E(4)} parameter(2)
      ir_2d = s32[2,4]{1,0} reshape(p_2d)
      cv_s1 = s32[2]{0:S(1)} convert(p_s1)
      cv_e4 = s4[2]{0:E(4)} convert(p_e4)
      ROOT t = (s32[2,4]{1,0}, s32[2]{0:S(1)}, s4[2]{0:E(4)})
          tuple(ir_2d, cv_s1, cv_e4)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> ok_mod,
                       ParseAndReturnVerifiedModule(kCompatible));
  EXPECT_THAT(simplifier.Run(ok_mod.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      ok_mod->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(m::Parameter(0), m::Parameter(1), m::Parameter(2))));
}

TEST_F(DynamicDimensionSimplifierTest,
       PreservesDynamismBarriersGuardsSliceBoundsAndChainsInOnePass) {
  // Dynamic-to-static-to-dynamic and same-dims partial dynamism barriers are
  // preserved; dynamic s32[<=1] broadcast is not folded.
  constexpr absl::string_view kBarriers = R"hlo(
    HloModule dyn_barriers
    ENTRY test {
      p0 = s32[<=8] parameter(0)
      r_static = s32[8] reshape(p0)
      r_back = s32[<=8] reshape(r_static)
      p1 = s32[<=4,<=8] parameter(1)
      r_partial = s32[<=4,8] reshape(p1)
      r_partial_back = s32[<=4,<=8] reshape(r_partial)
      ps = s32[] parameter(2)
      ROOT t = (s32[<=8], s32[<=4,<=8], s32[]) tuple(r_back, r_partial_back, ps)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> bmod,
                       ParseAndReturnVerifiedModule(kBarriers));
  // Add an unverified dynamic s32[<=1] broadcast -> s32[] reshape candidate
  // too.
  HloComputation* entry = bmod->entry_computation();
  Shape dyn_bcast_shape = ShapeUtil::MakeShape(S32, {1}, {true});
  HloInstruction* dyn_bcast =
      entry->AddInstruction(HloInstruction::CreateBroadcast(
          dyn_bcast_shape, entry->parameter_instruction(2), {}));
  HloInstruction* dyn_rb = entry->AddInstruction(
      HloInstruction::CreateReshape(ShapeUtil::MakeShape(S32, {}), dyn_bcast));
  ASSERT_THAT(entry->root_instruction()->ReplaceOperandWith(2, dyn_rb), IsOk());

  DynamicDimensionSimplifier simplifier;
  EXPECT_THAT(simplifier.Run(bmod.get()), IsOkAndHolds(false));

  // Unverified INT64_MAX-adjacent slice/concat bounds (using S8 with dimension
  // kMax/2 + 1 so ShapeUtil::ValidateShape passes while summing two operands
  // would overflow int64_t) and non-zero concat_dim return false without UB.
  HloModule overflow_mod("overflow_mod", HloModuleConfig());
  HloComputation::Builder builder("entry");
  const int64_t kMax = std::numeric_limits<int64_t>::max();
  const int64_t kHalfPlusOne = (kMax / 2) + 1;
  HloInstruction* op0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(S8, {1}), "p0"));
  HloInstruction* op_huge =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(S8, {kHalfPlusOne}), "ph"));
  HloInstruction* bad_concat =
      builder.AddInstruction(HloInstruction::CreateConcatenate(
          ShapeUtil::MakeShape(S8, {4}), {op_huge, op_huge, op0}, 0));
  HloInstruction* sl_neg_start =
      builder.AddInstruction(HloInstruction::CreateSlice(
          ShapeUtil::MakeShape(S8, {1}), bad_concat, {-8}, {kMax}, {1}));
  HloInstruction* sl_past_huge =
      builder.AddInstruction(HloInstruction::CreateSlice(
          ShapeUtil::MakeShape(S8, {1}), bad_concat, {2}, {3}, {1}));
  HloInstruction* sl_near_max =
      builder.AddInstruction(HloInstruction::CreateSlice(
          ShapeUtil::MakeShape(S8, {1}), bad_concat, {kMax - 1}, {kMax}, {1}));
  HloInstruction* bad_dim_concat =
      builder.AddInstruction(HloInstruction::CreateConcatenate(
          ShapeUtil::MakeShape(S8, {2}), {op0, op0}, 1));
  HloInstruction* sl_bad_dim =
      builder.AddInstruction(HloInstruction::CreateSlice(
          ShapeUtil::MakeShape(S8, {1}), bad_dim_concat, {0}, {1}, {1}));
  builder.AddInstruction(HloInstruction::CreateTuple(
      {sl_neg_start, sl_past_huge, sl_near_max, sl_bad_dim}));
  overflow_mod.AddEntryComputation(builder.Build());
  EXPECT_THAT(simplifier.Run(&overflow_mod), IsOkAndHolds(false));

  // Zero-sized prefix operands (both non-empty and empty slice), dynamic rank
  // change s32[<=2,<=4]->s32[<=8]->s32[<=2,<=4], and single-pass chaining of
  // slice(concat(concat(a,b),c)), reshape(convert(broadcast(a))), and a 4-deep
  // reshape palindrome all simplify in a single Run().
  constexpr absl::string_view kChainAndZero = R"hlo(
    HloModule chain_and_zero
    ENTRY test {
      p0 = s32[1] parameter(0)
      p_empty = s32[0] parameter(1)
      p1 = s32[1] parameter(2)
      ps = s32[] parameter(3)
      p_mat = s32[2,3] parameter(4)
      p_dyn = s32[<=2,<=4] parameter(5)
      cz = s32[2] concatenate(p0, p_empty, p1), dimensions={0}
      sl_after_empty = s32[1] slice(cz), slice={[1:2]}
      sl_empty = s32[0] slice(cz), slice={[1:1]}
      cc_in = s32[2] concatenate(p0, p1), dimensions={0}
      cc_out = s32[3] concatenate(cc_in, p0), dimensions={0}
      sl_chain = s32[1] slice(cc_out), slice={[1:2]}
      bc = s32[1] broadcast(ps), dimensions={}
      cv = s32[1] convert(bc)
      rb_chain = s32[] reshape(cv)
      rp1 = s32[6] reshape(p_mat)
      rp2 = s32[3,2] reshape(rp1)
      rp3 = s32[6] reshape(rp2)
      rp4 = s32[2,3] reshape(rp3)
      rd1 = s32[<=8] reshape(p_dyn)
      rd2 = s32[<=2,<=4] reshape(rd1)
      ROOT t = (s32[1], s32[0], s32[1], s32[], s32[2,3], s32[<=2,<=4])
          tuple(sl_after_empty, sl_empty, sl_chain, rb_chain, rp4, rd2)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> zmod,
                       ParseAndReturnVerifiedModule(kChainAndZero));
  EXPECT_THAT(simplifier.Run(zmod.get()), IsOkAndHolds(true));
  EXPECT_THAT(simplifier.Run(zmod.get()), IsOkAndHolds(false));
  EXPECT_THAT(
      zmod->entry_computation()->root_instruction(),
      GmockMatch(m::Tuple(m::Parameter(2), m::Parameter(1), m::Parameter(2),
                          m::Parameter(3), m::Parameter(4), m::Parameter(5))));
}

TEST_F(DynamicDimensionSimplifierTest,
       PreservesValidHloScheduleAcrossAllRulesAndRootOrDuplicateInnerConcats) {
  constexpr absl::string_view kScheduled = R"hlo(
    HloModule scheduled_mod, is_scheduled=true
    root_inner_comp {
      rp0 = s32[1] parameter(0)
      rp1 = s32[1] parameter(1)
      ROOT inner_root = s32[2] concatenate(rp0, rp1), dimensions={0}
      outer_live = s32[3] concatenate(inner_root, rp0), dimensions={0}
      sink = token[] custom-call(outer_live), custom_call_target="Sink",
          custom_call_has_side_effect=true
    }
    ENTRY test {
      p0 = s32[1] parameter(0)
      p1 = s32[1] parameter(1)
      ps = s32[] parameter(2)
      dup_in = s32[2] concatenate(p0, p1), dimensions={0}
      dup_out = s32[4] concatenate(dup_in, dup_in), dimensions={0}
      shared_in = s32[2] concatenate(p1, p0), dimensions={0}
      shared_out = s32[3] concatenate(shared_in, p1), dimensions={0}
      sl = s32[1] slice(shared_in), slice={[0:1]}
      bc = s32[1] broadcast(ps), dimensions={}
      rb = s32[] reshape(bc)
      rr1 = s32[1] reshape(ps)
      rr2 = s32[] reshape(rr1)
      cv = s32[1] convert(p0)
      ir = s32[1] reshape(p1)
      called = s32[2] call(p0, p1), to_apply=root_inner_comp
      ROOT t = (s32[4], s32[2], s32[3], s32[1], s32[], s32[], s32[1], s32[1],
                s32[2])
          tuple(dup_out, shared_in, shared_out, sl, rb, rr2, cv, ir, called)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> mod,
                       ParseAndReturnVerifiedModule(kScheduled));
  ASSERT_THAT(mod->schedule().Verify(), IsOk());
  DynamicDimensionSimplifier simplifier;
  EXPECT_THAT(simplifier.Run(mod.get()), IsOkAndHolds(true));
  ASSERT_THAT(mod->schedule().Verify(), IsOk());
  EXPECT_THAT(simplifier.Run(mod.get()), IsOkAndHolds(false));
  ASSERT_THAT(mod->schedule().Verify(), IsOk());

  EXPECT_EQ(mod->entry_computation()->GetInstructionWithName("dup_in"),
            nullptr);
  EXPECT_THAT(mod->entry_computation()->root_instruction()->operand(0),
              GmockMatch(m::Concatenate(m::Parameter(0), m::Parameter(1),
                                        m::Parameter(0), m::Parameter(1))));
  HloComputation* sub = mod->GetComputationWithName("root_inner_comp");
  ASSERT_NE(sub, nullptr);
  EXPECT_NE(sub->GetInstructionWithName("inner_root"), nullptr);
  const HloInstruction* sink = sub->GetInstructionWithName("sink");
  ASSERT_NE(sink, nullptr);
  EXPECT_THAT(sink->operand(0),
              GmockMatch(m::Concatenate(m::Parameter(0), m::Parameter(1),
                                        m::Parameter(0))));
}

TEST_F(DynamicDimensionSimplifierTest,
       SinglePassOpcodePrescreenHandlesLargeNonCandidateAndMixedModules) {
  HloModule mod("large_prescreen_mod", HloModuleConfig());
  const Shape s = ShapeUtil::MakeShape(S32, {4});

  // Subcomputation with a single concatenate and no slice (must skip).
  HloComputation::Builder single_concat_b("single_concat");
  HloInstruction* sc_p = single_concat_b.AddInstruction(
      HloInstruction::CreateParameter(0, s, "p"));
  single_concat_b.AddInstruction(HloInstruction::CreateConcatenate(
      ShapeUtil::MakeShape(S32, {8}), {sc_p, sc_p}, 0));
  HloComputation* single_concat_comp =
      mod.AddEmbeddedComputation(single_concat_b.Build());

  // Entry with 50,000 elementwise and slice-only instructions (no concat).
  HloComputation::Builder entry_b("entry");
  HloInstruction* cur =
      entry_b.AddInstruction(HloInstruction::CreateParameter(0, s, "p0"));
  HloInstruction* slice_only = entry_b.AddInstruction(
      HloInstruction::CreateSlice(s, cur, {0}, {4}, {1}));
  cur = entry_b.AddInstruction(
      HloInstruction::CreateBinary(s, HloOpcode::kAdd, cur, slice_only));
  for (int i = 0; i < 49995; ++i) {
    cur = entry_b.AddInstruction(
        HloInstruction::CreateBinary(s, HloOpcode::kAdd, cur, cur));
  }
  HloInstruction* called = entry_b.AddInstruction(HloInstruction::CreateCall(
      ShapeUtil::MakeShape(S32, {8}), {cur}, single_concat_comp));
  entry_b.AddInstruction(HloInstruction::CreateTuple({cur, called}));
  mod.AddEntryComputation(entry_b.Build());

  auto monotonic_us = []() -> double {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1e6 +
           static_cast<double>(ts.tv_nsec) * 1e-3;
  };

  DynamicDimensionSimplifier simplifier;
  // Warm up once, then measure 10 runs for compile-time comparison.
  EXPECT_THAT(simplifier.Run(&mod), IsOkAndHolds(false));
  const double t0 = monotonic_us();
  for (int i = 0; i < 10; ++i) {
    ASSERT_THAT(simplifier.Run(&mod), IsOkAndHolds(false));
  }
  const double avg_us = (monotonic_us() - t0) / 10.0;
  std::cerr << "DDS_50K_NONCAND_AVG_US=" << avg_us << "\n";

  // Also time a 50,000-op computation containing a candidate opcode (6->1 DFS).
  HloInstruction* non_id_conv =
      mod.entry_computation()->AddInstruction(HloInstruction::CreateConvert(
          ShapeUtil::MakeShape(F32, {4}),
          mod.entry_computation()->parameter_instruction(0)));
  EXPECT_THAT(simplifier.Run(&mod), IsOkAndHolds(false));
  const double tc0 = monotonic_us();
  for (int i = 0; i < 10; ++i) {
    ASSERT_THAT(simplifier.Run(&mod), IsOkAndHolds(false));
  }
  const double cand_avg_us = (monotonic_us() - tc0) / 10.0;
  std::cerr << "DDS_50K_CAND_AVG_US=" << cand_avg_us << "\n";
  EXPECT_NE(non_id_conv, nullptr);

  // Adding a single slice before and after a single concatenate still forwards.
  HloComputation::Builder slice_then_concat_b("slice_concat");
  HloInstruction* p0 = slice_then_concat_b.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(S32, {1}), "a"));
  HloInstruction* p1 = slice_then_concat_b.AddInstruction(
      HloInstruction::CreateParameter(1, ShapeUtil::MakeShape(S32, {1}), "b"));
  HloInstruction* pre_slice =
      slice_then_concat_b.AddInstruction(HloInstruction::CreateSlice(
          ShapeUtil::MakeShape(S32, {1}), p0, {0}, {1}, {1}));
  HloInstruction* c =
      slice_then_concat_b.AddInstruction(HloInstruction::CreateConcatenate(
          ShapeUtil::MakeShape(S32, {2}), {pre_slice, p1}, 0));
  slice_then_concat_b.AddInstruction(HloInstruction::CreateSlice(
      ShapeUtil::MakeShape(S32, {1}), c, {1}, {2}, {1}));
  HloComputation* sc2 = mod.AddEmbeddedComputation(slice_then_concat_b.Build());
  EXPECT_THAT(simplifier.Run(&mod), IsOkAndHolds(true));
  EXPECT_EQ(sc2->root_instruction(), p1);
  EXPECT_THAT(simplifier.Run(&mod), IsOkAndHolds(false));
}

}  // namespace
}  // namespace xla
