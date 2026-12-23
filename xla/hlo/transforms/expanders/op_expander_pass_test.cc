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

#include "xla/hlo/transforms/expanders/op_expander_pass.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/transforms/expanders/cholesky_expander.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_verifier.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;

// Expands kNegate into a multi-op chain with internal and incoming control
// edges plus a two-level nested embedded computation (outer -> inner).
class NestedChainNegateExpander : public OpExpanderPass {
 public:
  explicit NestedChainNegateExpander(HloPredicate extra_filter = nullptr,
                                     bool preserve_sharding = false,
                                     bool relay_control_dependency = false)
      : OpExpanderPass(std::move(extra_filter), preserve_sharding,
                       relay_control_dependency) {}
  absl::string_view name() const override { return "nested-negate-expander"; }

 protected:
  bool InstructionMatchesPattern(HloInstruction* inst) override {
    return inst->opcode() == HloOpcode::kNegate;
  }

  absl::StatusOr<HloInstruction*> ExpandInstruction(
      HloInstruction* inst) override {
    HloModule* module = inst->GetModule();
    HloComputation* parent = inst->parent();
    const Shape& shape = inst->shape();

    HloComputation::Builder inner_b("expanded_inner");
    HloInstruction* ip =
        inner_b.AddInstruction(HloInstruction::CreateParameter(0, shape, "ip"));
    HloInstruction* zero = inner_b.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
    inner_b.AddInstruction(
        HloInstruction::CreateBinary(shape, HloOpcode::kSubtract, zero, ip));
    HloComputation* inner = module->AddEmbeddedComputation(inner_b.Build());

    HloComputation::Builder outer_b("expanded_outer");
    HloInstruction* op =
        outer_b.AddInstruction(HloInstruction::CreateParameter(0, shape, "op"));
    outer_b.AddInstruction(HloInstruction::CreateCall(shape, {op}, inner));
    HloComputation* outer = module->AddEmbeddedComputation(outer_b.Build());

    HloInstruction* copy = parent->AddInstruction(HloInstruction::CreateUnary(
        shape, HloOpcode::kCopy, inst->mutable_operand(0)));
    HloInstruction* call = parent->AddInstruction(
        HloInstruction::CreateCall(shape, {copy}, outer));
    ABSL_RETURN_IF_ERROR(
        inst->mutable_operand(0)->AddControlDependencyTo(copy));
    ABSL_RETURN_IF_ERROR(copy->AddControlDependencyTo(call));
    return call;
  }
};

using OpExpanderPassTest = HloHardwareIndependentTestBase;

TEST_F(OpExpanderPassTest,
       RollsBackControlDependentRejectionWhilePreservingPreexistingDeadIr) {
  const absl::string_view kHlo = R"(
    HloModule rejected_ctrl
    preexisting_dead_comp {
      ROOT c = f32[] constant(42.0)
    }
    ENTRY main {
      p = f32[] parameter(0)
      preexisting_dead_inst = f32[] sine(p)
      tok = token[] after-all()
      neg = f32[] negate(p), control-predecessors={tok}
      succ = token[] after-all(), control-predecessors={neg}
      ROOT out = (f32[], token[]) tuple(neg, succ)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_unsupported_crash_on_hlo_pass_noop_change(true);
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_unsupported_crash_on_hlo_pass_silent_hlo_change(true);
  const int64_t orig_insts = module->entry_computation()->instruction_count();
  const int64_t orig_comps = module->computation_count();

  HloPassPipeline pipeline("test-pipeline");
  pipeline.AddPass<HloPassFix<NestedChainNegateExpander>>();
  EXPECT_THAT(pipeline.Run(module.get()), IsOkAndHolds(false));
  EXPECT_EQ(module->entry_computation()->instruction_count(), orig_insts);
  EXPECT_EQ(module->computation_count(), orig_comps);
  EXPECT_NE(module->GetComputationWithName("preexisting_dead_comp"), nullptr);
  EXPECT_NE(module->entry_computation()->GetInstructionWithName(
                "preexisting_dead_inst"),
            nullptr);
  EXPECT_TRUE(module->entry_computation()
                  ->parameter_instruction(0)
                  ->control_successors()
                  .empty());
  EXPECT_THAT(HloVerifier(/*layout_sensitive=*/false,
                          /*allow_mixed_precision=*/false)
                  .Run(module.get()),
              IsOkAndHolds(false));

  // With relay_control_dependency=true, control edges are relayed and changed.
  EXPECT_THAT(NestedChainNegateExpander(/*extra_filter=*/nullptr,
                                        /*preserve_sharding=*/false,
                                        /*relay_control_dependency=*/true)
                  .Run(module.get()),
              IsOkAndHolds(true));
  const HloInstruction* replaced =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* tok =
      module->entry_computation()->GetInstructionWithName("tok");
  const HloInstruction* succ =
      module->entry_computation()->GetInstructionWithName("succ");
  EXPECT_EQ(replaced->opcode(), HloOpcode::kCall);
  EXPECT_THAT(replaced->control_predecessors(),
              ElementsAre(replaced->operand(0), tok));
  EXPECT_THAT(succ->control_predecessors(), ElementsAre(replaced));
}

TEST_F(OpExpanderPassTest,
       RollsBackSideEffectingAndCollectiveClonesAndReportsSurvivingMutations) {
  // Rejected expansion that created a duplicate channel_id all-to-all and a
  // side-effecting custom-call rolls both back without duplicate-channel error.
  class SideEffectRejectExpander : public OpExpanderPass {
   public:
    absl::string_view name() const override { return "side-effect-reject"; }

   protected:
    bool InstructionMatchesPattern(HloInstruction* inst) override {
      return inst->opcode() == HloOpcode::kAllToAll;
    }
    absl::StatusOr<HloInstruction*> ExpandInstruction(
        HloInstruction* inst) override {
      HloComputation* parent = inst->parent();
      HloInstruction* dup_a2a = parent->AddInstruction(inst->Clone());
      HloInstruction* se = parent->AddInstruction(
          HloInstruction::CreateCustomCall(inst->shape(), {dup_a2a}, "SideFx"));
      Cast<HloCustomCallInstruction>(se)->set_custom_call_has_side_effect(true);
      return se;
    }
  };

  const absl::string_view kA2aHlo = R"(
    HloModule rejected_a2a
    ENTRY main {
      p = f32[4] parameter(0)
      tok = token[] after-all()
      ROOT a2a = f32[4] all-to-all(p), channel_id=7, replica_groups={{0,1}},
          dimensions={0}, control-predecessors={tok}
    })";
  ASSERT_OK_AND_ASSIGN(auto a2a_mod, ParseAndReturnVerifiedModule(kA2aHlo));
  EXPECT_THAT(SideEffectRejectExpander().Run(a2a_mod.get()),
              IsOkAndHolds(false));
  EXPECT_EQ(a2a_mod->entry_computation()->instruction_count(), 3);
  EXPECT_THAT(HloVerifier(false, false).Run(a2a_mod.get()),
              IsOkAndHolds(false));

  // Rejected expansion that leaves a newly added op wired into an existing
  // control successor keeps that op and truthfully reports changed=true.
  class SurvivingMutationExpander : public OpExpanderPass {
   public:
    absl::string_view name() const override { return "surviving-mutation"; }

   protected:
    bool InstructionMatchesPattern(HloInstruction* inst) override {
      return inst->opcode() == HloOpcode::kNegate;
    }
    absl::StatusOr<HloInstruction*> ExpandInstruction(
        HloInstruction* inst) override {
      HloComputation* parent = inst->parent();
      HloInstruction* kept = parent->AddInstruction(HloInstruction::CreateUnary(
          inst->shape(), HloOpcode::kCopy, inst->mutable_operand(0)));
      HloInstruction* dead = parent->AddInstruction(HloInstruction::CreateUnary(
          inst->shape(), HloOpcode::kCos, inst->mutable_operand(0)));
      ABSL_RETURN_IF_ERROR(
          kept->AddControlDependencyTo(parent->root_instruction()));
      return dead;
    }
  };

  const absl::string_view kSurvHlo = R"(
    HloModule surviving
    ENTRY main {
      p = f32[] parameter(0)
      tok = token[] after-all()
      neg = f32[] negate(p), control-predecessors={tok}
      ROOT out = f32[] add(neg, p)
    })";
  ASSERT_OK_AND_ASSIGN(auto surv_mod, ParseAndReturnVerifiedModule(kSurvHlo));
  surv_mod->mutable_config()
      .mutable_debug_options()
      .set_xla_unsupported_crash_on_hlo_pass_silent_hlo_change(true);
  HloPassPipeline pipeline("surviving-pipeline");
  pipeline.AddPass<SurvivingMutationExpander>();
  EXPECT_THAT(pipeline.Run(surv_mod.get()), IsOkAndHolds(true));
  EXPECT_EQ(surv_mod->entry_computation()->instruction_count(), 5);
}

TEST_F(OpExpanderPassTest,
       DefersComputationCleanupSoCachedCalleeSurvivesLaterAcceptedMatch) {
  // Real CholeskyExpander caches its helper computation per shape: rejecting
  // the first control-dependent cholesky must not delete the cached callee used
  // by the second accepted cholesky of the same shape in the same RunImpl.
  const absl::string_view kHlo = R"(
    HloModule cached_cholesky
    ENTRY main {
      a = f32[4,4] parameter(0)
      b = f32[4,4] parameter(1)
      tok = token[] after-all()
      c_rej = f32[4,4] cholesky(a), lower=true, control-predecessors={tok}
      c_ok = f32[4,4] cholesky(b), lower=true
      ROOT out = (f32[4,4], f32[4,4]) tuple(c_rej, c_ok)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(CholeskyExpander().Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kCholesky);
  EXPECT_NE(root->operand(1)->opcode(), HloOpcode::kCholesky);
  EXPECT_THAT(HloVerifier(false, false).Run(module.get()), IsOkAndHolds(false));
}

TEST_F(OpExpanderPassTest,
       PreserveShardingAndMixedRejectedAcceptedBehaveCleanly) {
  class ShardedExpander : public OpExpanderPass {
   public:
    explicit ShardedExpander(HloSharding replacement_sharding)
        : OpExpanderPass(/*extra_filter=*/nullptr, /*preserve_sharding=*/true,
                         /*relay_control_dependency=*/false),
          replacement_sharding_(std::move(replacement_sharding)) {}
    absl::string_view name() const override { return "sharded-expander"; }

   protected:
    bool InstructionMatchesPattern(HloInstruction* inst) override {
      return inst->opcode() == HloOpcode::kNegate;
    }
    absl::StatusOr<HloInstruction*> ExpandInstruction(
        HloInstruction* inst) override {
      HloInstruction* copy =
          inst->parent()->AddInstruction(HloInstruction::CreateUnary(
              inst->shape(), HloOpcode::kCopy, inst->mutable_operand(0)));
      copy->set_sharding(replacement_sharding_);
      return copy;
    }

   private:
    HloSharding replacement_sharding_;
  };

  const absl::string_view kShardedHlo = R"(
    HloModule sharded
    ENTRY main {
      p = f32[4] parameter(0), sharding={devices=[2]0,1}
      ROOT neg = f32[4] negate(p), sharding={devices=[2]0,1}
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kShardedHlo));
  // Incompatible replicated sharding is rejected cleanly with 0 leaked ops.
  EXPECT_THAT(ShardedExpander(HloSharding::Replicate()).Run(module.get()),
              IsOkAndHolds(false));
  EXPECT_EQ(module->entry_computation()->instruction_count(), 2);
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kNegate);
  // Compatible sharding succeeds and replaces neg.
  const HloSharding orig_sharding =
      module->entry_computation()->root_instruction()->sharding();
  EXPECT_THAT(ShardedExpander(orig_sharding).Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kCopy);

  // Mixed computation: 1 rejected + 1 accepted returns true and rolls back only
  // the rejected subgraph.
  const absl::string_view kMixedHlo = R"(
    HloModule mixed
    ENTRY main {
      p = f32[] parameter(0)
      tok = token[] after-all()
      rej = f32[] negate(p), control-predecessors={tok}
      ok = f32[] negate(p)
      ROOT out = f32[] add(rej, ok)
    })";
  ASSERT_OK_AND_ASSIGN(auto mixed, ParseAndReturnVerifiedModule(kMixedHlo));
  EXPECT_THAT(NestedChainNegateExpander().Run(mixed.get()), IsOkAndHolds(true));
  const HloInstruction* mroot = mixed->entry_computation()->root_instruction();
  EXPECT_EQ(mroot->operand(0)->opcode(), HloOpcode::kNegate);
  EXPECT_EQ(mroot->operand(1)->opcode(), HloOpcode::kCall);
  EXPECT_EQ(mixed->computation_count(), 3);
}

TEST_F(OpExpanderPassTest,
       HandlesNullptrInPlaceSelfReturnAndCrossExpansionSiblingDeletion) {
  // In-place nullptr return marks changed=true.
  class InPlaceExpander : public OpExpanderPass {
   public:
    absl::string_view name() const override { return "in-place"; }

   protected:
    bool InstructionMatchesPattern(HloInstruction* inst) override {
      return inst->opcode() == HloOpcode::kNegate;
    }
    absl::StatusOr<HloInstruction*> ExpandInstruction(
        HloInstruction* inst) override {
      inst->set_sharding(HloSharding::Replicate());
      return nullptr;
    }
  };
  ASSERT_OK_AND_ASSIGN(auto inplace, ParseAndReturnVerifiedModule(R"(
    HloModule inplace
    ENTRY main {
      p = f32[] parameter(0)
      ROOT n = f32[] negate(p)
    })"));
  EXPECT_THAT(InPlaceExpander().Run(inplace.get()), IsOkAndHolds(true));
  EXPECT_TRUE(inplace->entry_computation()->root_instruction()->has_sharding());

  // No-op self-return expanded_root == inst on both non-root (with live user
  // and sole-use operand) and root preserves instructions, rolls back scratch
  // dead ops, returns false, and passes HloVerifier.
  class SelfReturnExpander : public OpExpanderPass {
   public:
    absl::string_view name() const override { return "self-return"; }

   protected:
    bool InstructionMatchesPattern(HloInstruction* inst) override {
      return inst->opcode() == HloOpcode::kNegate;
    }
    absl::StatusOr<HloInstruction*> ExpandInstruction(
        HloInstruction* inst) override {
      inst->parent()->AddInstruction(HloInstruction::CreateUnary(
          inst->shape(), HloOpcode::kCopy, inst->mutable_operand(0)));
      return inst;
    }
  };
  ASSERT_OK_AND_ASSIGN(auto self_mod, ParseAndReturnVerifiedModule(R"(
    HloModule self_ret
    ENTRY main {
      p = f32[] parameter(0)
      sole = f32[] cosine(p)
      nonroot = f32[] negate(sole)
      user = f32[] exponential(nonroot)
      ROOT root_neg = f32[] negate(user)
    })"));
  EXPECT_THAT(SelfReturnExpander().Run(self_mod.get()), IsOkAndHolds(false));
  EXPECT_EQ(self_mod->entry_computation()->instruction_count(), 5);
  EXPECT_THAT(HloVerifier(false, false).Run(self_mod.get()),
              IsOkAndHolds(false));

  // Cross-expansion deletion: expanding the first queued match deletes a later
  // queued sibling match; the dead sibling is skipped without null-parent SEGV.
  class DeletingSiblingExpander : public OpExpanderPass {
   public:
    absl::string_view name() const override { return "delete-sibling"; }

   protected:
    bool InstructionMatchesPattern(HloInstruction* inst) override {
      return inst->opcode() == HloOpcode::kNegate;
    }
    absl::StatusOr<HloInstruction*> ExpandInstruction(
        HloInstruction* inst) override {
      // Expanding outer `neg2(neg1(p))` ignores `neg1` (already expanded) or,
      // when `neg1` is dead, deletes a queued dead sibling `dead_neg`.
      if (HloInstruction* sib =
              inst->parent()->GetInstructionWithName("dead_neg")) {
        if (sib != inst && sib->IsDead()) {
          ABSL_RETURN_IF_ERROR(inst->parent()->RemoveInstruction(sib));
        }
      }
      return inst->parent()->AddInstruction(HloInstruction::CreateUnary(
          inst->shape(), HloOpcode::kCopy, inst->mutable_operand(0)));
    }
  };
  ASSERT_OK_AND_ASSIGN(auto del_mod, ParseAndReturnVerifiedModule(R"(
    HloModule del_sibling
    ENTRY main {
      p = f32[] parameter(0)
      live_neg = f32[] negate(p)
      dead_neg = f32[] negate(p)
      ROOT out = f32[] exponential(live_neg)
    })"));
  EXPECT_THAT(DeletingSiblingExpander().Run(del_mod.get()), IsOkAndHolds(true));
  EXPECT_EQ(del_mod->entry_computation()->GetInstructionWithName("dead_neg"),
            nullptr);
  EXPECT_THAT(HloVerifier(false, false).Run(del_mod.get()),
              IsOkAndHolds(false));
}

TEST_F(OpExpanderPassTest,
       PreservesExactOrderSingleFilterCallThreadAndFusionGuardsAndZeroMatchCt) {
  std::vector<std::string> expanded_order;
  absl::flat_hash_map<std::string, int> pattern_calls;
  absl::flat_hash_map<std::string, int> filter_calls;

  class RecordingExpander : public OpExpanderPass {
   public:
    RecordingExpander(std::vector<std::string>* order,
                      absl::flat_hash_map<std::string, int>* pattern_calls,
                      HloPredicate extra_filter)
        : OpExpanderPass(std::move(extra_filter)),
          order_(order),
          pattern_calls_(pattern_calls) {}
    absl::string_view name() const override { return "recording"; }

   protected:
    bool InstructionMatchesPattern(HloInstruction* inst) override {
      std::string key = std::string(inst->parent()->name());
      key.append("::");
      key.append(inst->name());
      ++(*pattern_calls_)[key];
      return inst->opcode() == HloOpcode::kNegate;
    }
    absl::StatusOr<HloInstruction*> ExpandInstruction(
        HloInstruction* inst) override {
      order_->emplace_back(inst->name());
      return inst->parent()->AddInstruction(HloInstruction::CreateUnary(
          inst->shape(), HloOpcode::kCopy, inst->mutable_operand(0)));
    }

   private:
    std::vector<std::string>* order_;
    absl::flat_hash_map<std::string, int>* pattern_calls_;
  };

  const absl::string_view kHlo = R"(
    HloModule ordering
    nomatch_comp {
      ROOT p = f32[] parameter(0)
    }
    single_callee {
      p = f32[] parameter(0)
      ROOT c_single = f32[] negate(p)
    }
    fused_body {
      p = f32[] parameter(0)
      ROOT f_neg = f32[] negate(p)
    }
    aux_worker {
      p = f32[] parameter(0)
      ROOT aux_neg = f32[] negate(p)
    }, execution_thread="aux"
    ENTRY main {
      p = f32[] parameter(0)
      nm = f32[] call(p), to_apply=nomatch_comp
      sc = f32[] call(nm), to_apply=single_callee
      fu = f32[] fusion(sc), kind=kLoop, calls=fused_body
      st = ((f32[]), f32[], f32[]) async-start(fu), async_execution_thread="aux",
          calls=aux_worker
      dn = f32[] async-done(st)
      m_inner = f32[] negate(dn)
      m_skip = f32[] negate(m_inner)
      ROOT m_outer = f32[] negate(m_skip)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  RecordingExpander pass(&expanded_order, &pattern_calls,
                         [&](const HloInstruction* inst) {
                           ++filter_calls[std::string(inst->name())];
                           return inst->name() != "m_skip";
                         });
  EXPECT_THAT(pass.Run(module.get(), {HloInstruction::kMainExecutionThread}),
              IsOkAndHolds(true));
  // Callee before caller; within ENTRY, operand m_inner before user m_outer;
  // fused_body and aux_worker skipped.
  EXPECT_THAT(expanded_order, ElementsAre("c_single", "m_inner", "m_outer"));
  for (const auto& [key, count] : pattern_calls) {
    EXPECT_EQ(count, 1) << key;
    EXPECT_FALSE(absl::string_view(key).starts_with("fused_body::")) << key;
    EXPECT_FALSE(absl::string_view(key).starts_with("aux_worker::")) << key;
  }
  for (const auto& [name, count] : filter_calls) {
    EXPECT_EQ(count, 1) << name;
  }
  // Single-computation single-match on {"aux"} also succeeds and leaves 0-match
  // re-run returning false.
  expanded_order.clear();
  pattern_calls.clear();
  filter_calls.clear();
  EXPECT_THAT(pass.Run(module.get(), {"aux"}), IsOkAndHolds(true));
  EXPECT_THAT(expanded_order, ElementsAre("aux_neg"));
  EXPECT_THAT(pass.Run(module.get(), {"aux"}), IsOkAndHolds(false));

  // Large 20,000-op 0-match computation skips MakeInstructionPostOrder DFS.
  class NeverMatchExpander : public OpExpanderPass {
   public:
    absl::string_view name() const override { return "never-match"; }

   protected:
    bool InstructionMatchesPattern(HloInstruction* inst) override {
      return inst->opcode() == HloOpcode::kCholesky;
    }
    absl::StatusOr<HloInstruction*> ExpandInstruction(
        HloInstruction* inst) override {
      return inst;
    }
  };
  auto big = CreateNewVerifiedModule();
  Shape s = ShapeUtil::MakeShape(F32, {});
  HloComputation::Builder b("entry");
  HloInstruction* p =
      b.AddInstruction(HloInstruction::CreateParameter(0, s, "p"));
  std::vector<HloInstruction*> leaves;
  leaves.reserve(20000);
  for (int i = 0; i < 20000; ++i) {
    leaves.push_back(b.AddInstruction(
        HloInstruction::CreateBinary(s, HloOpcode::kAdd, p, p)));
  }
  b.AddInstruction(HloInstruction::CreateTuple(leaves));
  big->AddEntryComputation(b.Build());

  NeverMatchExpander noop;
  const absl::Time t0 = absl::Now();
  for (int r = 0; r < 20; ++r) {
    EXPECT_THAT(noop.Run(big.get()), IsOkAndHolds(false));
  }
  EXPECT_LT(absl::Now() - t0, absl::Seconds(5));
}

}  // namespace
}  // namespace xla
