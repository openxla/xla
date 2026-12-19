/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/hlo/transforms/expanders/dot_decomposer.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/transforms/dynamic_padder.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_verifier.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

namespace m = ::xla::match;
namespace op = ::xla::testing::opcode_matchers;

using DotDecomposerTest = HloHardwareIndependentTestBase;

TEST_F(DotDecomposerTest, CanonicalizeMultipleNonContractingDims) {
  absl::string_view module_string = R"(
  HloModule module

  ENTRY main {
    p0 = f32[64,63,512]{2,1,0} parameter(0)
    p1 = f32[512,512]{1,0} parameter(1)
    ROOT dot = f32[64,63,512]{2,1,0} dot(p0, p1), lhs_contracting_dims={2},
                                                  rhs_contracting_dims={0}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool canonicalized, DotDecomposer().Run(module.get()));
  EXPECT_TRUE(canonicalized);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Reshape(AllOf(op::Dot(op::Reshape(), op::Reshape(),
                                        /*lhs_contracting_dim=*/1,
                                        /*rhs_contracting_dim=*/0),
                                op::Shape("f32[4032,512]"))));
}

TEST_F(DotDecomposerTest,
       DontCanonicalizeLhsContractingDim0AndRhsContractingDim1) {
  absl::string_view module_string = R"(
  HloModule module

  ENTRY main {
    p0 = f32[512,64]{1,0} parameter(0)
    p1 = f32[1024,512]{1,0} parameter(1)
    ROOT dot = f32[64,1024]{1,0} dot(p0, p1), lhs_contracting_dims={0},
                                              rhs_contracting_dims={1}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool canonicalized, DotDecomposer().Run(module.get()));
  EXPECT_FALSE(canonicalized) << module->ToString();
}

TEST_F(DotDecomposerTest, TransposeContractingDimsUponCanonicalization) {
  absl::string_view module_string = R"(
  HloModule module

  ENTRY main {
    p0 = f32[512,32,32]{2,1,0} parameter(0)
    p1 = f32[1024,512]{1,0} parameter(1)
    // This dot is considered non-canonical because the LHS has two
    // non-contracting dimensions. Both, LHS and RHS operands are canonicalized,
    // which involves transposing the contracting dimensions to be 1 and 0 on
    // the LHS and RHS, respectively.
    // TODO(tjoerg): Consider leaving the RHS alone, since it is canonical.
    ROOT dot = f32[32,32,1024]{2,1,0} dot(p0, p1), lhs_contracting_dims={0},
                                                   rhs_contracting_dims={1}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool canonicalized, DotDecomposer().Run(module.get()));
  EXPECT_TRUE(canonicalized) << module->ToString();
  const HloInstruction* dot = nullptr;
  const HloInstruction* lhs_transpose = nullptr;
  const HloInstruction* rhs_transpose = nullptr;
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Reshape(
          m::Op(&dot)
              .WithOperand(0, m::Reshape(m::Transpose(&lhs_transpose)))
              .WithOperand(1, m::Reshape(m::Transpose(&rhs_transpose))))));
  EXPECT_THAT(dot, AllOf(op::Dot(op::Reshape(), op::Reshape(),
                                 /*lhs_contracting_dim=*/1,
                                 /*rhs_contracting_dim=*/0),
                         op::Shape("f32[1024,1024]")));
  EXPECT_THAT(lhs_transpose, op::ShapeWithLayout("f32[32,32,512]"));
  EXPECT_THAT(rhs_transpose, op::ShapeWithLayout("f32[512,1024]"));
}

TEST_F(DotDecomposerTest, DontCanonicalizeIfNoNoncontractingDims) {
  absl::string_view module_string = R"(
  HloModule module

  ENTRY main {
    p0 = f32[64,4]{1,0} parameter(0)
    p1 = f32[64,4]{1,0} parameter(1)
    ROOT dot = f32[64]{0} dot(p0, p1), lhs_batch_dims={0},
                                       lhs_contracting_dims={1},
                                       rhs_batch_dims={0},
                                       rhs_contracting_dims={1}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool canonicalized, DotDecomposer().Run(module.get()));
  EXPECT_FALSE(canonicalized);
}

TEST_F(DotDecomposerTest, DontAddLhsNonContractingDimIfOne) {
  absl::string_view module_string = R"(
  HloModule module

  ENTRY main {
    p0 = f32[64,4]{1,0} parameter(0)
    p1 = f32[64,4,2,1]{3,2,1,0} parameter(1)
    ROOT dot = f32[64,2,1]{2,1,0} dot(p0, p1), lhs_batch_dims={0},
                                               lhs_contracting_dims={1},
                                               rhs_batch_dims={0},
                                               rhs_contracting_dims={1}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool canonicalized, DotDecomposer().Run(module.get()));
  EXPECT_TRUE(canonicalized);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Reshape(AllOf(op::Dot(op::Reshape(), op::Reshape(),
                                        /*lhs_contracting_dim=*/1,
                                        /*rhs_contracting_dim=*/1),
                                op::Shape("f32[64,2]"))));
}

TEST_F(DotDecomposerTest, DontAddRhsNonContractingDimIfOne) {
  absl::string_view module_string = R"(
  HloModule module

  ENTRY main {
    p0 = f32[64,4,2,1]{3,2,1,0} parameter(0)
    p1 = f32[64,4]{1,0} parameter(1)
    ROOT dot = f32[64,2,1]{2,1,0} dot(p0, p1), lhs_batch_dims={0},
                                               lhs_contracting_dims={1},
                                               rhs_batch_dims={0},
                                               rhs_contracting_dims={1}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool canonicalized, DotDecomposer().Run(module.get()));
  EXPECT_TRUE(canonicalized);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Reshape(AllOf(op::Dot(op::Reshape(), op::Reshape(),
                                        /*lhs_contracting_dim=*/2,
                                        /*rhs_contracting_dim=*/1),
                                op::Shape("f32[64,2]"))));
}

TEST_F(DotDecomposerTest, AddLhsNonContractingDimIfZero) {
  absl::string_view module_string = R"(
  HloModule module

  ENTRY main {
    p0 = f32[64,4,2,0]{3,2,1,0} parameter(0)
    p1 = f32[64,4]{1,0} parameter(1)
    ROOT dot = f32[64,2,0]{2,1,0} dot(p0, p1), lhs_batch_dims={0},
                                               lhs_contracting_dims={1},
                                               rhs_batch_dims={0},
                                               rhs_contracting_dims={1}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool canonicalized, DotDecomposer().Run(module.get()));
  EXPECT_TRUE(canonicalized);

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Reshape(AllOf(op::Dot(op::Reshape(), op::Reshape(),
                                        /*lhs_contracting_dim=*/2,
                                        /*rhs_contracting_dim=*/1),
                                op::Shape("f32[64,0]"))));
}

TEST_F(DotDecomposerTest, AddRhsNonContractingDimIfZero) {
  absl::string_view module_string = R"(
  HloModule module

  ENTRY main {
    p0 = f32[64,4]{1,0} parameter(0)
    p1 = f32[64,4,2,0]{3,2,1,0} parameter(1)
    ROOT dot = f32[64,2,0]{2,1,0} dot(p0, p1), lhs_batch_dims={0},
                                                 lhs_contracting_dims={1},
                                                 rhs_batch_dims={0},
                                                 rhs_contracting_dims={1}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool canonicalized, DotDecomposer().Run(module.get()));
  EXPECT_TRUE(canonicalized);

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Reshape(AllOf(op::Dot(op::Reshape(), op::Reshape(),
                                        /*lhs_contracting_dim=*/1,
                                        /*rhs_contracting_dim=*/1),
                                op::Shape("f32[64,0]"))));
}

TEST_F(DotDecomposerTest, CanonicalizeBatchDims) {
  absl::string_view module_string = R"(
  ENTRY main {
    p0 = f32[64,4,32,8] parameter(0)
    p1 = f32[128,4,8,32] parameter(1)
    ROOT dot = f32[32,8,64,128] dot(p0, p1), lhs_batch_dims={2,3},
                                             lhs_contracting_dims={1},
                                             rhs_batch_dims={3,2},
                                             rhs_contracting_dims={1}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool canonicalized, DotDecomposer().Run(module.get()));
  EXPECT_TRUE(canonicalized);

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Reshape(AllOf(op::Dot(op::Reshape(), op::Reshape(),
                                        /*lhs_contracting_dim=*/3,
                                        /*rhs_contracting_dim=*/2),
                                op::Shape("f32[32,8,64,128]"))));
}

// The lhs batch dimension is dynamic and the rhs one is static. The canonical
// rhs must stay static (https://github.com/openxla/xla/issues/49340).
TEST_F(DotDecomposerTest, CanonicalizeKeepsBatchDimDynamismOfEachOperand) {
  absl::string_view module_string = R"(
  ENTRY main {
    p0 = f32[<=16,<=16,8] parameter(0)
    p1 = f32[4,16,8,1] parameter(1)
    ROOT dot = f32[<=16,<=16,4,1] dot(p0, p1), lhs_batch_dims={0},
                                               lhs_contracting_dims={2},
                                               rhs_batch_dims={1},
                                               rhs_contracting_dims={2}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool canonicalized, DotDecomposer().Run(module.get()));
  EXPECT_TRUE(canonicalized);

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              op::Reshape(AllOf(
                  op::Dot(AllOf(op::Reshape(), op::Shape("f32[<=16,<=16,8]")),
                          AllOf(op::Reshape(), op::Shape("f32[16,8,4]")),
                          /*lhs_contracting_dim=*/2,
                          /*rhs_contracting_dim=*/1),
                  op::Shape("f32[<=16,<=16,4]"))));
  // op::Shape ignores dynamism, so check it explicitly.
  const HloInstruction* dot = root->operand(0);
  EXPECT_TRUE(dot->operand(0)->shape().is_dynamic_dimension(0));
  EXPECT_TRUE(dot->operand(1)->shape().is_static());
  EXPECT_TRUE(dot->shape().is_dynamic_dimension(0));
}

TEST_F(DotDecomposerTest, CanonicalizeKeepsOrderOfDynamicBatchDims) {
  absl::string_view module_string = R"(
  ENTRY main {
    p0 = f32[<=2,3,5,7] parameter(0)
    p1 = f32[3,<=2,7,11] parameter(1)
    ROOT dot = f32[3,<=2,5,11] dot(p0, p1), lhs_batch_dims={1,0},
                                            lhs_contracting_dims={3},
                                            rhs_batch_dims={0,1},
                                            rhs_contracting_dims={2}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool canonicalized, DotDecomposer().Run(module.get()));
  EXPECT_TRUE(canonicalized);

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Reshape(AllOf(op::Dot(op::Reshape(), op::Reshape(),
                                              /*lhs_contracting_dim=*/3,
                                              /*rhs_contracting_dim=*/2),
                                      op::Shape("f32[3,<=2,5,11]"))));
  // The batch dimensions are not reshaped, so the dynamic one stays in place.
  const HloInstruction* dot = root->operand(0);
  for (const HloInstruction* instr : {dot, dot->operand(0), dot->operand(1)}) {
    EXPECT_FALSE(instr->shape().is_dynamic_dimension(0)) << instr->ToString();
    EXPECT_TRUE(instr->shape().is_dynamic_dimension(1)) << instr->ToString();
  }
}

TEST_F(DotDecomposerTest, RunOnComputation) {
  absl::string_view module_string = R"(
  HloModule module

  ENTRY main {
    p0 = f32[64,63,512]{2,1,0} parameter(0)
    p1 = f32[512,512]{1,0} parameter(1)
    ROOT dot = f32[64,63,512]{2,1,0} dot(p0, p1), lhs_contracting_dims={2},
                                                  rhs_contracting_dims={0}
  })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  HloComputation* comp = module->entry_computation();
  ASSERT_OK_AND_ASSIGN(bool canonicalized,
                       DotDecomposer::RunOnComputation(comp));
  EXPECT_TRUE(canonicalized);
  EXPECT_THAT(comp->root_instruction(),
              op::Reshape(AllOf(op::Dot(op::Reshape(), op::Reshape(),
                                        /*lhs_contracting_dim=*/1,
                                        /*rhs_contracting_dim=*/0),
                                op::Shape("f32[4032,512]"))));

  // Verify idempotency: running a second time on the canonicalized computation
  // should make no changes and return false.
  ASSERT_OK_AND_ASSIGN(bool canonicalized_again,
                       DotDecomposer::RunOnComputation(comp));
  EXPECT_FALSE(canonicalized_again);
}

TEST_F(DotDecomposerTest, PreservesBoundedDynamicSizeOneNonContractingDims) {
  constexpr absl::string_view kLhsHlo = R"(
  HloModule lhs_dyn_one
  ENTRY main {
    p0 = f32[1,4] parameter(0)
    p1 = f32[4,2,3] parameter(1)
    s = s32[] parameter(2)
    lhs = f32[<=1,4] set-dimension-size(p0, s), dimensions={0}
    ROOT dot = f32[<=1,2,3] dot(lhs, p1), lhs_contracting_dims={1},
                                          rhs_contracting_dims={0}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> lhs_mod,
                       ParseAndReturnVerifiedModule(kLhsHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, DotDecomposer().Run(lhs_mod.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* dot =
      lhs_mod->entry_computation()->root_instruction()->operand(0);
  EXPECT_TRUE(dot->shape().is_dynamic_dimension(0));
  EXPECT_TRUE(dot->operand(0)->shape().is_dynamic_dimension(0));
  ASSERT_OK_AND_ASSIGN(changed, DotDecomposer().Run(lhs_mod.get()));
  EXPECT_FALSE(changed);
  Literal p0 = LiteralUtil::CreateR2<float>({{1.0f, 2.0f, 3.0f, 4.0f}});
  Literal p1 =
      LiteralUtil::CreateR3<float>({{{1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                                    {{1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                                    {{1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
                                    {{1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f}}});
  Literal s1 = LiteralUtil::CreateR0<int32_t>(1);
  Literal s0 = LiteralUtil::CreateR0<int32_t>(0);
  // Reducing the <=1 output dimension verifies DynamicPadder sees exact
  // runtime sizes 1 (sum = 10) and 0 (empty sum = 0).
  std::unique_ptr<HloModule> lhs_sliced = lhs_mod->Clone();
  ASSERT_OK(DynamicPadder().Run(lhs_sliced.get()).status());
  const HloInstruction* lhs_root =
      lhs_sliced->entry_computation()->root_instruction();
  EXPECT_TRUE(lhs_root->IsCustomCall("SliceToDynamic"));
  EXPECT_TRUE(lhs_root->shape().is_dynamic_dimension(0));
  DynamicPadderOptions padder_opts;
  padder_opts.slice_dynamic_output = false;
  ASSERT_OK(DynamicPadder(padder_opts).Run(lhs_mod.get()).status());
  ASSERT_OK_AND_ASSIGN(Literal out1,
                       HloEvaluator().Evaluate(*lhs_mod, {&p0, &p1, &s1}));
  EXPECT_EQ(out1.Get<float>({0, 0, 0}), 10.0f);
  EXPECT_EQ(out1.Get<float>({0, 1, 2}), 10.0f);

  constexpr absl::string_view kRhsHlo = R"(
  HloModule rhs_dyn_one
  ENTRY main {
    p0 = f32[2,3,4] parameter(0)
    p1 = f32[4,1] parameter(1)
    s = s32[] parameter(2)
    rhs = f32[4,<=1] set-dimension-size(p1, s), dimensions={1}
    dot = f32[2,3,<=1] dot(p0, rhs), lhs_contracting_dims={2},
                                     rhs_contracting_dims={0}
    z = f32[] constant(0)
    ROOT sum = f32[2,3] reduce(dot, z), dimensions={2}, to_apply={
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT add = f32[] add(a, b)
    }
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> rhs_mod,
                       ParseAndReturnVerifiedModule(kRhsHlo));
  ASSERT_OK_AND_ASSIGN(changed, DotDecomposer().Run(rhs_mod.get()));
  EXPECT_TRUE(changed);
  dot =
      rhs_mod->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_TRUE(dot->shape().is_dynamic_dimension(1));
  EXPECT_TRUE(dot->operand(1)->shape().is_dynamic_dimension(1));
  ASSERT_OK_AND_ASSIGN(changed, DotDecomposer().Run(rhs_mod.get()));
  EXPECT_FALSE(changed);
  Literal rhs_p0 = LiteralUtil::CreateR3<float>({{{1.0f, 2.0f, 3.0f, 4.0f},
                                                  {1.0f, 2.0f, 3.0f, 4.0f},
                                                  {1.0f, 2.0f, 3.0f, 4.0f}},
                                                 {{1.0f, 2.0f, 3.0f, 4.0f},
                                                  {1.0f, 2.0f, 3.0f, 4.0f},
                                                  {1.0f, 2.0f, 3.0f, 4.0f}}});
  Literal rhs_p1 =
      LiteralUtil::CreateR2<float>({{1.0f}, {1.0f}, {1.0f}, {1.0f}});
  ASSERT_OK(DynamicPadder(padder_opts).Run(rhs_mod.get()).status());
  ASSERT_OK_AND_ASSIGN(
      Literal rhs_out1,
      HloEvaluator().Evaluate(*rhs_mod, {&rhs_p0, &rhs_p1, &s1}));
  EXPECT_EQ(rhs_out1.Get<float>({0, 0}), 10.0f);
  EXPECT_EQ(rhs_out1.Get<float>({1, 2}), 10.0f);
  ASSERT_OK_AND_ASSIGN(
      Literal rhs_out0,
      HloEvaluator().Evaluate(*rhs_mod, {&rhs_p0, &rhs_p1, &s0}));
  EXPECT_EQ(rhs_out0.Get<float>({0, 0}), 0.0f);
  EXPECT_EQ(rhs_out0.Get<float>({1, 2}), 0.0f);

  for (absl::string_view batched_hlo : {absl::string_view(R"(
           HloModule batched_lhs
           ENTRY main {
             p0 = f32[64,4,<=1,1] parameter(0)
             p1 = f32[64,4] parameter(1)
             ROOT d = f32[64,<=1,1] dot(p0, p1), lhs_batch_dims={0},
                 lhs_contracting_dims={1}, rhs_batch_dims={0},
                 rhs_contracting_dims={1}
           })"),
                                        absl::string_view(R"(
           HloModule batched_rhs
           ENTRY main {
             p0 = f32[64,4] parameter(0)
             p1 = f32[64,4,1,<=1] parameter(1)
             ROOT d = f32[64,1,<=1] dot(p0, p1), lhs_batch_dims={0},
                 lhs_contracting_dims={1}, rhs_batch_dims={0},
                 rhs_contracting_dims={1}
           })")}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
                         ParseAndReturnVerifiedModule(batched_hlo));
    ASSERT_OK_AND_ASSIGN(bool c1, DotDecomposer().Run(mod.get()));
    EXPECT_TRUE(c1);
    EXPECT_TRUE(mod->entry_computation()
                    ->root_instruction()
                    ->operand(0)
                    ->shape()
                    .is_dynamic_dimension(1));
    ASSERT_OK(HloVerifier(/*layout_sensitive=*/false,
                          /*allow_mixed_precision=*/false)
                  .Run(mod.get())
                  .status());
    ASSERT_OK_AND_ASSIGN(bool c2, DotDecomposer().Run(mod.get()));
    EXPECT_FALSE(c2);
  }
}

TEST_F(DotDecomposerTest, PreservesAsymmetricRhsDynamicBatchDimension) {
  constexpr absl::string_view kDynOut = R"(
  HloModule rhs_dyn_batch
  ENTRY main {
    p0 = f32[16,4,8,1] parameter(0)
    p1 = f32[<=16,8,5] parameter(1)
    ROOT dot = f32[<=16,4,1,5] dot(p0, p1), lhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
                       ParseAndReturnVerifiedModule(kDynOut));
  ASSERT_OK_AND_ASSIGN(bool changed, DotDecomposer().Run(mod.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* dot =
      mod->entry_computation()->root_instruction()->operand(0);
  EXPECT_TRUE(dot->operand(0)->shape().is_static());
  EXPECT_TRUE(dot->operand(1)->shape().is_dynamic_dimension(0));
  EXPECT_TRUE(dot->shape().is_dynamic_dimension(0));
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/false)
          .Run(mod.get())
          .status());

  constexpr absl::string_view kStaticOut = R"(
  HloModule rhs_dyn_batch_static_out
  ENTRY main {
    p0 = f32[16,4,8,1] parameter(0)
    p1 = f32[<=16,8,5] parameter(1)
    ROOT dot = f32[16,4,1,5] dot(p0, p1), lhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> static_mod,
                       ParseAndReturnVerifiedModule(kStaticOut));
  ASSERT_OK_AND_ASSIGN(changed, DotDecomposer().Run(static_mod.get()));
  EXPECT_TRUE(changed);
  EXPECT_TRUE(static_mod->entry_computation()
                  ->root_instruction()
                  ->operand(0)
                  ->shape()
                  .is_static());
}

TEST_F(DotDecomposerTest, SkipsUnboundedOverflowingAndMalformedDots) {
  for (int64_t second_dim : {int64_t{2}, int64_t{1}}) {
    auto mod = CreateNewUnverifiedModule();
    HloComputation::Builder b("entry");
    Shape lhs_shape = ShapeUtil::MakeShape(
        F32, {Shape::kUnboundedSize, second_dim, 8}, {true, false, false});
    Shape rhs_shape = ShapeUtil::MakeShape(F32, {8, 4});
    Shape out_shape = ShapeUtil::MakeShape(
        F32, {Shape::kUnboundedSize, second_dim, 4}, {true, false, false});
    DotDimensionNumbers dnums;
    dnums.add_lhs_contracting_dimensions(2);
    dnums.add_rhs_contracting_dimensions(0);
    HloInstruction* p0 =
        b.AddInstruction(HloInstruction::CreateParameter(0, lhs_shape, "p0"));
    HloInstruction* p1 =
        b.AddInstruction(HloInstruction::CreateParameter(1, rhs_shape, "p1"));
    b.AddInstruction(
        HloInstruction::CreateDot(out_shape, p0, p1, dnums, PrecisionConfig()));
    mod->AddEntryComputation(b.Build());
    ASSERT_OK_AND_ASSIGN(bool changed, DotDecomposer().Run(mod.get()));
    EXPECT_FALSE(changed);
  }

  for (absl::string_view overflow_hlo : {absl::string_view(R"(
           HloModule c_overflow
           ENTRY main {
             p0 = s8[0,4294967296,4294967296] parameter(0)
             p1 = s8[0,4294967296,4294967296] parameter(1)
             ROOT d = s8[0,0] dot(p0, p1), lhs_contracting_dims={1,2},
                                           rhs_contracting_dims={1,2}
           })"),
                                         absl::string_view(R"(
           HloModule permuted_c_overflow
           ENTRY main {
             p0 = s8[0,4294967296,4294967296] parameter(0)
             p1 = s8[0,4294967296,4294967296] parameter(1)
             ROOT d = s8[] dot(p0, p1), lhs_contracting_dims={1,2,0},
                                        rhs_contracting_dims={1,2,0}
           })"),
                                         absl::string_view(R"(
           HloModule nc_overflow
           ENTRY main {
             p0 = s8[0,4294967296,4294967296,1] parameter(0)
             p1 = s8[0,1] parameter(1)
             ROOT d = s8[0,4294967296,4294967296] dot(p0, p1),
                 lhs_batch_dims={0}, rhs_batch_dims={0},
                 lhs_contracting_dims={3}, rhs_contracting_dims={1}
           })"),
                                         absl::string_view(R"(
           HloModule f32_byte_overflow
           ENTRY main {
             p0 = f32[0,2147483648,1073741824] parameter(0)
             p1 = f32[0,2147483648,1073741824] parameter(1)
             ROOT d = f32[0,0] dot(p0, p1), lhs_contracting_dims={1,2},
                                            rhs_contracting_dims={1,2}
           })")}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
                         ParseAndReturnVerifiedModule(overflow_hlo));
    ASSERT_OK_AND_ASSIGN(bool changed, DotDecomposer().Run(mod.get()));
    EXPECT_FALSE(changed);
  }

  // Buffer shapes, out-of-range dnums, and non-2 operand count are skipped.
  {
    auto mod = CreateNewUnverifiedModule();
    HloComputation::Builder b("entry");
    ASSERT_OK_AND_ASSIGN(Shape buf_shape,
                         ShapeUtil::MakeValidatedBufferShape(
                             ShapeUtil::MakeShape(F32, {2, 3, 4})));
    HloInstruction* p0 =
        b.AddInstruction(HloInstruction::CreateParameter(0, buf_shape, "p0"));
    HloInstruction* p1 = b.AddInstruction(HloInstruction::CreateParameter(
        1, ShapeUtil::MakeShape(F32, {4, 5}), "p1"));
    DotDimensionNumbers dnums;
    dnums.add_lhs_contracting_dimensions(2);
    dnums.add_rhs_contracting_dimensions(0);
    b.AddInstruction(
        HloInstruction::CreateDot(ShapeUtil::MakeShape(F32, {2, 3, 5}), p0, p1,
                                  dnums, PrecisionConfig()));
    mod->AddEntryComputation(b.Build());
    ASSERT_OK_AND_ASSIGN(bool changed, DotDecomposer().Run(mod.get()));
    EXPECT_FALSE(changed);
  }
  {
    auto mod = CreateNewUnverifiedModule();
    HloComputation::Builder b("entry");
    HloInstruction* p0 = b.AddInstruction(HloInstruction::CreateParameter(
        0, ShapeUtil::MakeShape(F32, {2, 3, 4}), "p0"));
    HloInstruction* p1 = b.AddInstruction(HloInstruction::CreateParameter(
        1, ShapeUtil::MakeShape(F32, {4, 5}), "p1"));
    DotDimensionNumbers bad_dnums;
    bad_dnums.add_lhs_contracting_dimensions(5);
    bad_dnums.add_rhs_contracting_dimensions(0);
    b.AddInstruction(
        HloInstruction::CreateDot(ShapeUtil::MakeShape(F32, {2, 3, 5}), p0, p1,
                                  bad_dnums, PrecisionConfig()));
    mod->AddEntryComputation(b.Build());
    ASSERT_OK_AND_ASSIGN(bool changed, DotDecomposer().Run(mod.get()));
    EXPECT_FALSE(changed);
  }
  {
    auto mod = CreateNewUnverifiedModule();
    HloComputation::Builder b("entry");
    HloInstruction* p0 = b.AddInstruction(HloInstruction::CreateParameter(
        0, ShapeUtil::MakeShape(F32, {2, 3, 4}), "p0"));
    HloInstruction* p1 = b.AddInstruction(HloInstruction::CreateParameter(
        1, ShapeUtil::MakeShape(F32, {4, 5}), "p1"));
    HloInstruction* p2 = b.AddInstruction(HloInstruction::CreateParameter(
        2, ShapeUtil::MakeShape(F32, {4}), "p2"));
    DotDimensionNumbers dnums;
    dnums.add_lhs_contracting_dimensions(2);
    dnums.add_rhs_contracting_dimensions(0);
    HloInstruction* dot = b.AddInstruction(
        HloInstruction::CreateDot(ShapeUtil::MakeShape(F32, {2, 3, 5}), p0, p1,
                                  dnums, PrecisionConfig()));
    dot->AppendOperand(p2);
    mod->AddEntryComputation(b.Build());
    ASSERT_OK_AND_ASSIGN(bool changed, DotDecomposer().Run(mod.get()));
    EXPECT_FALSE(changed);
    EXPECT_EQ(dot->operand_count(), 3);
  }
}

TEST_F(DotDecomposerTest, RelaysControlDependenciesWithoutOrphans) {
  constexpr absl::string_view kHlo = R"(
  HloModule ctrl_deps
  ENTRY main {
    p0 = f32[4,3,8] parameter(0)
    p1 = f32[8,5] parameter(1)
    before = s32[] constant(1)
    dot = f32[4,3,5] dot(p0, p1), lhs_contracting_dims={2},
        rhs_contracting_dims={0}, control-predecessors={before}
    after = s32[] constant(2), control-predecessors={dot}
    ROOT out = f32[4,3,5] negate(dot)
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       HloPassFix<DotDecomposer>().Run(mod.get()));
  EXPECT_TRUE(changed);
  HloComputation* entry = mod->entry_computation();
  const HloInstruction* replacement = entry->root_instruction()->operand(0);
  const HloInstruction* dot = replacement->operand(0);
  const HloInstruction* before = FindInstruction(mod.get(), "before");
  const HloInstruction* after = FindInstruction(mod.get(), "after");
  EXPECT_EQ(replacement->opcode(), HloOpcode::kReshape);
  EXPECT_THAT(dot->operand(0)->control_predecessors(),
              ::testing::ElementsAre(before));
  EXPECT_THAT(dot->operand(1)->control_predecessors(),
              ::testing::ElementsAre(before));
  EXPECT_THAT(after->control_predecessors(),
              ::testing::ElementsAre(replacement));
  EXPECT_EQ(entry->instruction_count(), 9);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/false)
          .Run(mod.get())
          .status());

  constexpr absl::string_view kSelfDot = R"(
  HloModule self_dot_ctrl
  ENTRY main {
    p0 = f32[2,2,4] parameter(0)
    ROOT dot = f32[2,2,2,2] dot(p0, p0), lhs_contracting_dims={2},
        rhs_contracting_dims={2}, control-predecessors={p0}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> self_mod,
                       ParseAndReturnVerifiedModule(kSelfDot));
  ASSERT_OK_AND_ASSIGN(changed,
                       HloPassFix<DotDecomposer>().Run(self_mod.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/false)
          .Run(self_mod.get())
          .status());
}

TEST_F(DotDecomposerTest, ValidatesShardingOnDecomposedDot) {
  constexpr absl::string_view kRankMismatch = R"(
  HloModule tiled_sharding
  ENTRY main {
    p0 = f32[64,63,512] parameter(0)
    p1 = f32[512,512] parameter(1)
    ROOT dot = f32[64,63,512] dot(p0, p1), lhs_contracting_dims={2},
        rhs_contracting_dims={0}, sharding={devices=[2,1,2]<=[4]}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
                       ParseAndReturnVerifiedModule(kRankMismatch));
  ASSERT_OK_AND_ASSIGN(bool changed, DotDecomposer().Run(mod.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* root = mod->entry_computation()->root_instruction();
  EXPECT_TRUE(root->has_sharding());
  EXPECT_FALSE(root->operand(0)->has_sharding());
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/false)
          .Run(mod.get())
          .status());

  for (absl::string_view kept_hlo : {absl::string_view(R"(
           HloModule replicated_sharding
           ENTRY main {
             p0 = f32[64,63,512] parameter(0)
             p1 = f32[512,512] parameter(1)
             ROOT dot = f32[64,63,512] dot(p0, p1), lhs_contracting_dims={2},
                 rhs_contracting_dims={0}, sharding={replicated}
           })"),
                                     absl::string_view(R"(
           HloModule manual_sharding
           ENTRY main {
             p0 = f32[64,63,512] parameter(0)
             p1 = f32[512,512] parameter(1)
             ROOT dot = f32[64,63,512] dot(p0, p1), lhs_contracting_dims={2},
                 rhs_contracting_dims={0}, sharding={manual}
           })"),
                                     absl::string_view(R"(
           HloModule same_rank_batch_sharding
           ENTRY main {
             p0 = f32[64,4,32,8] parameter(0)
             p1 = f32[128,4,8,32] parameter(1)
             ROOT dot = f32[32,8,64,128] dot(p0, p1), lhs_batch_dims={2,3},
                 lhs_contracting_dims={1}, rhs_batch_dims={3,2},
                 rhs_contracting_dims={1}, sharding={devices=[2,1,2,1]<=[4]}
           })")}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> kept,
                         ParseAndReturnVerifiedModule(kept_hlo));
    ASSERT_OK_AND_ASSIGN(bool c, DotDecomposer().Run(kept.get()));
    EXPECT_TRUE(c);
    EXPECT_TRUE(kept->entry_computation()
                    ->root_instruction()
                    ->operand(0)
                    ->has_sharding());
    ASSERT_OK(
        HloVerifier(/*layout_sensitive=*/false, /*allow_mixed_precision=*/false)
            .Run(kept.get())
            .status());
  }
}

TEST_F(DotDecomposerTest, PreservesComputeTypeFrontendAttributesOnDotOnly) {
  constexpr absl::string_view kHlo = R"(
  HloModule frontend_attrs
  ENTRY main {
    p0 = f32[4,3,8] parameter(0)
    p1 = f32[8,5] parameter(1)
    d0 = f32[4,3,5] dot(p0, p1), lhs_contracting_dims={2},
        rhs_contracting_dims={0},
        frontend_attributes={_xla_compute_type="host"}
    d1 = f32[4,3,5] dot(p0, p1), lhs_contracting_dims={2},
        rhs_contracting_dims={0},
        frontend_attributes={_xla_compute_type="host",custom="1"}
    ROOT out = f32[4,3,5] add(d0, d1)
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed, DotDecomposer().Run(mod.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* out = mod->entry_computation()->root_instruction();
  for (int i : {0, 1}) {
    const HloInstruction* reshape = out->operand(i);
    const HloInstruction* dot = reshape->operand(0);
    EXPECT_TRUE(reshape->frontend_attributes().map().empty());
    ASSERT_TRUE(dot->frontend_attributes().map().contains("_xla_compute_type"));
    EXPECT_EQ(dot->frontend_attributes().map().at("_xla_compute_type"), "host");
  }
  EXPECT_EQ(
      out->operand(1)->operand(0)->frontend_attributes().map().at("custom"),
      "1");
}

TEST_F(DotDecomposerTest,
       PreservesLayoutAttributesScheduleAndOmitsIdentityTranspose) {
  constexpr absl::string_view kHlo = R"(
  HloModule layout_and_schedule, is_scheduled=true
  ENTRY main {
    p0 = s4[4,3,8]{2,1,0:E(4)S(1)} parameter(0)
    p1 = s4[8,5]{0,1:E(4)S(1)} parameter(1)
    ROOT dot = s4[4,3,5]{2,1,0:E(4)S(1)} dot(p0, p1),
        lhs_contracting_dims={2}, rhs_contracting_dims={0}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
                       ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* orig_p0 = mod->entry_computation()->parameter_instruction(0);
  orig_p0->mutable_shape()->mutable_layout()->add_tiles()->add_dimensions(8);
  ASSERT_OK_AND_ASSIGN(
      bool changed, DotDecomposer::RunOnComputation(mod->entry_computation()));
  EXPECT_TRUE(changed);
  for (const HloInstruction* inst : mod->entry_computation()->instructions()) {
    EXPECT_NE(inst->opcode(), HloOpcode::kTranspose);
  }
  const HloInstruction* dot =
      mod->entry_computation()->root_instruction()->operand(0);
  for (const HloInstruction* inst : {dot, dot->operand(0), dot->operand(1)}) {
    EXPECT_EQ(inst->shape().layout().memory_space(), 1);
    EXPECT_EQ(inst->shape().layout().element_size_in_bits(), 4);
    EXPECT_TRUE(inst->shape().layout().tiles().empty());
  }
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/true, /*allow_mixed_precision=*/false)
          .Run(mod.get())
          .status());
  ASSERT_OK(mod->schedule().Verify());

  // Module-scoped Run() also keeps scheduled transposed dots valid.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> sched_run,
                       ParseAndReturnVerifiedModule(R"(
  HloModule scheduled_run, is_scheduled=true
  ENTRY main {
    p0 = f32[8,4,3]{2,1,0:S(1)} parameter(0)
    p1 = f32[5,8]{1,0:S(1)} parameter(1)
    ROOT dot = f32[4,3,5]{2,1,0:S(1)} dot(p0, p1),
        lhs_contracting_dims={0}, rhs_contracting_dims={1}
  })"));
  sched_run->entry_computation()
      ->parameter_instruction(0)
      ->mutable_shape()
      ->mutable_layout()
      ->add_split_configs(SplitConfig(0, {4}));
  ASSERT_OK(UpdateEntryComputationLayoutToMatchProgramLayout(sched_run.get()));
  ASSERT_OK_AND_ASSIGN(changed, DotDecomposer().Run(sched_run.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* sched_dot =
      sched_run->entry_computation()->root_instruction()->operand(0);
  EXPECT_TRUE(sched_dot->operand(0)->shape().layout().split_configs().empty());
  EXPECT_TRUE(sched_dot->operand(0)
                  ->operand(0)
                  ->shape()
                  .layout()
                  .split_configs()
                  .empty());
  ASSERT_OK(sched_run->schedule().Verify());
  ASSERT_OK(
      HloVerifier(/*layout_sensitive=*/true, /*allow_mixed_precision=*/false)
          .Run(sched_run.get())
          .status());

  // Layoutless shapes remain layoutless.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> no_layout,
                       ParseAndReturnVerifiedModule(R"(
  HloModule layoutless
  ENTRY main {
    p0 = f32[8,4,3] parameter(0)
    p1 = f32[8,5] parameter(1)
    ROOT dot = f32[4,3,5] dot(p0, p1), lhs_contracting_dims={0},
                                       rhs_contracting_dims={0}
  })"));
  for (HloInstruction* inst : no_layout->entry_computation()->instructions()) {
    inst->mutable_shape()->clear_layout();
  }
  ASSERT_OK_AND_ASSIGN(changed, DotDecomposer().Run(no_layout.get()));
  EXPECT_TRUE(changed);
  for (const HloInstruction* inst :
       no_layout->entry_computation()->instructions()) {
    EXPECT_FALSE(inst->shape().has_layout());
  }
}

}  // namespace
}  // namespace xla
