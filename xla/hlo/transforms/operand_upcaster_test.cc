/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/hlo/transforms/operand_upcaster.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <tuple>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "tsl/platform/statusor.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/literal.h"
#include "xla/primitive_util.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

namespace op = ::xla::testing::opcode_matchers;

class OperandUpcasterTest
    : public HloHardwareIndependentTestBase,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, PrimitiveType, PrimitiveType>> {};

bool ShouldUpcast(PrimitiveType operand_type, PrimitiveType result_type) {
  return operand_type != result_type &&
         primitive_util::HigherPrecisionType(operand_type, result_type) ==
             result_type;
}

TEST_P(OperandUpcasterTest, ConvertInserted) {
  PrimitiveType lhs_type, rhs_type, result_type;
  std::tie(lhs_type, rhs_type, result_type) = GetParam();
  absl::string_view module_tmpl = R"(
  HloModule module

  ENTRY main {
    p0 = $0[2,3]{1,0} parameter(0)
    p1 = $1[3,2]{1,0} parameter(1)
    ROOT dot = $2[2,2]{1,0} dot(p0, p1), lhs_contracting_dims={1},
                                         rhs_contracting_dims={0}
  })";
  auto module_string = absl::Substitute(
      module_tmpl, primitive_util::LowercasePrimitiveTypeName(lhs_type),
      primitive_util::LowercasePrimitiveTypeName(rhs_type),
      primitive_util::LowercasePrimitiveTypeName(result_type));
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(module_string));
  TF_ASSERT_OK_AND_ASSIGN(bool upcasted, OperandUpcaster().Run(module.get()));
  EXPECT_EQ(upcasted, ShouldUpcast(lhs_type, result_type) ||
                          ShouldUpcast(rhs_type, result_type));
  auto original_lhs = op::Parameter(0);
  auto original_rhs = op::Parameter(1);
  auto upcasted_lhs =
      ShouldUpcast(lhs_type, result_type)
          ? AllOf(op::Convert(original_lhs),
                  op::Shape(absl::Substitute(
                      "$0[2,3]{1,0}",
                      primitive_util::LowercasePrimitiveTypeName(result_type))))
          : original_lhs;
  auto upcasted_rhs =
      ShouldUpcast(rhs_type, result_type)
          ? AllOf(op::Convert(original_rhs),
                  op::Shape(absl::Substitute(
                      "$0[3,2]{1,0}",
                      primitive_util::LowercasePrimitiveTypeName(result_type))))
          : original_rhs;
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      AllOf(op::Dot(upcasted_lhs, upcasted_rhs),
            op::Shape(absl::Substitute(
                "$0[2,2]{1,0}",
                primitive_util::LowercasePrimitiveTypeName(result_type)))));
}

INSTANTIATE_TEST_SUITE_P(S16U16, OperandUpcasterTest,
                         ::testing::Values(std::make_tuple(S8, S8, S16),
                                           std::make_tuple(U8, U8, U16)));

INSTANTIATE_TEST_SUITE_P(S32, OperandUpcasterTest,
                         ::testing::Combine(::testing::Values(S8, U8, S16),
                                            ::testing::Values(S8, U8, S16),
                                            ::testing::Values(S32)));

INSTANTIATE_TEST_SUITE_P(U32, OperandUpcasterTest,
                         ::testing::Combine(::testing::Values(U8, U16),
                                            ::testing::Values(U8, U16),
                                            ::testing::Values(U32)));

INSTANTIATE_TEST_SUITE_P(BF16, OperandUpcasterTest,
                         ::testing::Combine(::testing::Values(BF16, S8, U8),
                                            ::testing::Values(BF16, S8, U8),
                                            ::testing::Values(BF16)));

INSTANTIATE_TEST_SUITE_P(F32, OperandUpcasterTest,
                         ::testing::Combine(::testing::Values(BF16, F16),
                                            ::testing::Values(BF16, F16),
                                            ::testing::Values(F32)));

INSTANTIATE_TEST_SUITE_P(NoUpcast, OperandUpcasterTest,
                         ::testing::Values(std::make_tuple(F32, F32, BF16),
                                           std::make_tuple(S32, S32, U32)));

class OperandUpcasterExecutionTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<std::unique_ptr<HloModule>> ParseAndRunUpcaster(
      absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> mod,
                          ParseAndReturnVerifiedModule(hlo));
    ABSL_ASSIGN_OR_RETURN(bool changed, OperandUpcaster().Run(mod.get()));
    if (!changed) {
      return absl::FailedPreconditionError(
          "Expected OperandUpcaster to modify module.");
    }
    return mod;
  }
};

class OperandUpcasterLossyResultTest
    : public OperandUpcasterExecutionTest,
      public ::testing::WithParamInterface<
          std::tuple<PrimitiveType, PrimitiveType, PrimitiveType>> {};

TEST_P(OperandUpcasterLossyResultTest, PromotesDotAndConvolutionToF32) {
  auto [lhs_type, rhs_type, result_type] = GetParam();
  absl::string_view lhs = primitive_util::LowercasePrimitiveTypeName(lhs_type);
  absl::string_view rhs = primitive_util::LowercasePrimitiveTypeName(rhs_type);
  absl::string_view res =
      primitive_util::LowercasePrimitiveTypeName(result_type);

  constexpr absl::string_view kDotTmpl = R"hlo(HloModule m
  ENTRY main {
    p0 = $0[2,3]{1,0} parameter(0)
    p1 = $1[3,2]{1,0} parameter(1)
    ROOT d = $2[2,2]{1,0} dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}, metadata={op_name="lossy_dot"}
  })hlo";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> dot_mod,
      ParseAndRunUpcaster(absl::Substitute(kDotTmpl, lhs, rhs, res)));
  const HloInstruction* dot_root =
      dot_mod->entry_computation()->root_instruction();
  auto d_lhs = AllOf(op::Convert(op::Parameter(0)), op::Shape("f32[2,3]{1,0}"));
  auto d_rhs = AllOf(op::Convert(op::Parameter(1)), op::Shape("f32[3,2]{1,0}"));
  EXPECT_THAT(dot_root,
              AllOf(op::Convert(AllOf(op::Dot(d_lhs, d_rhs),
                                      op::Shape("f32[2,2]{1,0}"))),
                    op::Shape(absl::Substitute("$0[2,2]{1,0}", res))));
  EXPECT_EQ(dot_root->metadata().op_name(), "lossy_dot");
  EXPECT_EQ(dot_root->operand(0)->metadata().op_name(), "lossy_dot");

  constexpr absl::string_view kConvTmpl = R"hlo(HloModule m
  ENTRY main {
    p0 = $0[1,4,2]{2,1,0} parameter(0)
    p1 = $1[2,4,1]{2,1,0} parameter(1)
    ROOT c = $2[1,2,2]{2,1,0} convolution(p0, p1), window={size=1}, dim_labels=bf0_oi0->bf0
  })hlo";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> conv_mod,
      ParseAndRunUpcaster(absl::Substitute(kConvTmpl, lhs, rhs, res)));
  auto c_lhs =
      AllOf(op::Convert(op::Parameter(0)), op::Shape("f32[1,4,2]{2,1,0}"));
  auto c_rhs =
      AllOf(op::Convert(op::Parameter(1)), op::Shape("f32[2,4,1]{2,1,0}"));
  EXPECT_THAT(conv_mod->entry_computation()->root_instruction(),
              AllOf(op::Convert(AllOf(op::Convolution(c_lhs, c_rhs),
                                      op::Shape("f32[1,2,2]{2,1,0}"))),
                    op::Shape(absl::Substitute("$0[1,2,2]{2,1,0}", res))));
}

INSTANTIATE_TEST_SUITE_P(LossyFloatOutputs, OperandUpcasterLossyResultTest,
                         ::testing::Values(std::make_tuple(U16, U16, F16),
                                           std::make_tuple(U16, U16, BF16),
                                           std::make_tuple(F16, F16, BF16),
                                           std::make_tuple(S16, S16, F16),
                                           std::make_tuple(S16, S16, BF16),
                                           std::make_tuple(F8E4M3FN, F8E4M3FN,
                                                           F8E5M2),
                                           std::make_tuple(S8, S8, F8E4M3FN)));

TEST_F(OperandUpcasterExecutionTest, AvoidsOverflowAndTruncation) {
  auto eval_upcast = [&](absl::string_view hlo) -> absl::StatusOr<Literal> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> m,
                          ParseAndRunUpcaster(hlo));
    return HloEvaluator().Evaluate(*m, {});
  };
  ASSERT_OK_AND_ASSIGN(Literal u16_out, eval_upcast(R"hlo(HloModule m
  ENTRY main {
    c0 = u16[1,2]{1,0} constant({{65535, 1}})
    c1 = u16[2,1]{1,0} constant({{0}, {1}})
    ROOT d = f16[1,1]{1,0} dot(c0, c1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  })hlo"));
  EXPECT_EQ(static_cast<float>(u16_out.Get<half>({0, 0})), 1.0f);

  ASSERT_OK_AND_ASSIGN(Literal f16_out, eval_upcast(R"hlo(HloModule m
  ENTRY main {
    c0 = f16[1,2]{1,0} constant({{1.0009765625, -1}})
    c1 = f16[2,1]{1,0} constant({{1024}, {1024}})
    ROOT d = bf16[1,1]{1,0} dot(c0, c1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  })hlo"));
  EXPECT_EQ(static_cast<float>(f16_out.Get<bfloat16>({0, 0})), 1.0f);

  ASSERT_OK_AND_ASSIGN(Literal s16_out, eval_upcast(R"hlo(HloModule m
  ENTRY main {
    c0 = s16[1,2,1]{2,1,0} constant({{{257}, {-256}}})
    c1 = s16[1,2,1]{2,1,0} constant({{{1}, {1}}})
    ROOT c = bf16[1,1,1]{2,1,0} convolution(c0, c1), window={size=1}, dim_labels=bf0_oi0->bf0
  })hlo"));
  EXPECT_EQ(static_cast<float>(s16_out.Get<bfloat16>({0, 0, 0})), 1.0f);
}

TEST_F(OperandUpcasterExecutionTest, ClearsSubbyteElementSizeInBits) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> sub_mod,
                       ParseAndRunUpcaster(R"hlo(HloModule m
  ENTRY main {
    p0 = s4[2,4]{1,0:E(4)} parameter(0)
    p1 = bf16[4,2]{1,0} parameter(1)
    ROOT d = bf16[2,2]{1,0} dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  })hlo"));
  const HloInstruction* sub_lhs =
      sub_mod->entry_computation()->root_instruction()->operand(0);
  EXPECT_EQ(sub_lhs->shape().layout().element_size_in_bits(), 0);
}

TEST_F(OperandUpcasterExecutionTest, UpdatesSubbyteElementSizeOnSubbyteUpcast) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> packed_s4_mod,
                       ParseAndRunUpcaster(R"hlo(HloModule m
  ENTRY main {
    p0 = u2[2,4]{1,0:E(2)} parameter(0)
    p1 = s4[4,2]{1,0:E(4)} parameter(1)
    ROOT d = s4[2,2]{1,0:E(4)} dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  })hlo"));
  const HloInstruction* packed_s4_lhs =
      packed_s4_mod->entry_computation()->root_instruction()->operand(0);
  EXPECT_EQ(packed_s4_lhs->shape().element_type(), S4);
  EXPECT_EQ(packed_s4_lhs->shape().layout().element_size_in_bits(), 4);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> packed_f4_mod,
                       ParseAndRunUpcaster(R"hlo(HloModule m
  ENTRY main {
    p0 = u1[2,4]{1,0:E(1)} parameter(0)
    p1 = f4e2m1fn[4,2]{1,0:E(4)} parameter(1)
    ROOT d = f4e2m1fn[2,2]{1,0:E(4)} dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  })hlo"));
  const HloInstruction* packed_f4_lhs =
      packed_f4_mod->entry_computation()->root_instruction()->operand(0);
  EXPECT_EQ(packed_f4_lhs->shape().element_type(), F4E2M1FN);
  EXPECT_EQ(packed_f4_lhs->shape().layout().element_size_in_bits(), 4);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> unpacked_s4_mod,
                       ParseAndRunUpcaster(R"hlo(HloModule m
  ENTRY main {
    p0 = u2[2,4]{1,0} parameter(0)
    p1 = s4[4,2]{1,0} parameter(1)
    ROOT d = s4[2,2]{1,0} dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  })hlo"));
  const HloInstruction* unpacked_s4_lhs =
      unpacked_s4_mod->entry_computation()->root_instruction()->operand(0);
  EXPECT_EQ(unpacked_s4_lhs->shape().element_type(), S4);
  EXPECT_EQ(unpacked_s4_lhs->shape().layout().element_size_in_bits(), 0);
}

TEST_F(OperandUpcasterExecutionTest, PreservesExplicitPrecisionAlgorithm) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> alg_mod,
                       ParseAndRunUpcaster(R"hlo(HloModule m
  ENTRY main {
    p0 = f8e4m3fn[2,4]{1,0} parameter(0)
    p1 = f8e4m3fn[4,2]{1,0} parameter(1)
    ROOT d = f8e5m2[2,2]{1,0} dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}, algorithm=dot_any_f8_any_f8_f32
  })hlo"));
  EXPECT_EQ(alg_mod->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kDot);
}

TEST_F(OperandUpcasterExecutionTest,
       PreservesOriginalValueAndControlDependencies) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
                       ParseAndRunUpcaster(R"hlo(HloModule m
  ENTRY main {
    p0 = u16[2,3]{1,0} parameter(0)
    p1 = u16[3,2]{1,0} parameter(1)
    ctrl_pred = u16[2,3]{1,0} copy(p0)
    d = f16[2,2]{1,0} dot(p0, p1), lhs_contracting_dims={1},
        rhs_contracting_dims={0}, control-predecessors={ctrl_pred},
        origin={{"orig_dot"}}
    ctrl_succ = u16[2,3]{1,0} copy(p0), control-predecessors={d}
    ROOT out = (f16[2,2]{1,0}, u16[2,3]{1,0}) tuple(d, ctrl_succ)
  })hlo"));
  const HloInstruction* root = mod->entry_computation()->root_instruction();
  const HloInstruction* convert = root->operand(0);
  const HloInstruction* dot = convert->operand(0);
  const HloInstruction* ctrl_pred = FindInstruction(mod.get(), "ctrl_pred");
  const HloInstruction* ctrl_succ = FindInstruction(mod.get(), "ctrl_succ");
  ASSERT_EQ(convert->opcode(), HloOpcode::kConvert);
  ASSERT_EQ(dot->opcode(), HloOpcode::kDot);
  ASSERT_NE(convert->original_value(), nullptr);
  EXPECT_EQ(convert->original_value()->ToString(), "{\"orig_dot\"}");
  EXPECT_EQ(dot->original_value(), nullptr);
  EXPECT_THAT(dot->control_predecessors(), ::testing::ElementsAre(ctrl_pred));
  EXPECT_THAT(dot->control_successors(), ::testing::IsEmpty());
  EXPECT_THAT(convert->control_predecessors(), ::testing::IsEmpty());
  EXPECT_THAT(convert->control_successors(), ::testing::ElementsAre(ctrl_succ));
  EXPECT_THAT(ctrl_succ->control_predecessors(),
              ::testing::ElementsAre(convert));
}

}  // namespace

}  // namespace xla
