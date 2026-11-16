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

#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_utils.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

class CudnnFusionUtilsTest : public HloHardwareIndependentTestBase {
 protected:
  std::unique_ptr<HloModule> ParseAndVerifySnippet(
      const HloModuleProto& snippet_proto) {
    EXPECT_EQ(snippet_proto.id(), 0);
    for (const HloComputationProto& comp : snippet_proto.computations()) {
      for (const HloInstructionProto& inst : comp.instructions()) {
        EXPECT_FALSE(inst.has_metadata());
      }
    }
    HloModuleConfig config =
        HloModule::CreateModuleConfigFromProto(snippet_proto, DebugOptions())
            .value();
    std::unique_ptr<HloModule> snippet_module =
        HloModule::CreateFromProto(snippet_proto, config).value();
    EXPECT_OK(verifier().Run(snippet_module.get()).status());
    return snippet_module;
  }
};

TEST_F(CudnnFusionUtilsTest, ExtractCudnnFusionSnippetWithNestedComputations) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule TestModule

    max_reducer {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT out = f32[] maximum(a, b)
    }

    cudnn_fusion {
      p0 = f32[32,64] parameter(0)
      p1 = f32[64,16] parameter(1)
      dot = f32[32,16] dot(p0, p1), lhs_contracting_dims={1},
                                      rhs_contracting_dims={0}
      zero = f32[] constant(0)
      zero_bc = f32[32,16] broadcast(zero), dimensions={}
      added = f32[32,16] add(dot, zero_bc)
      amax = f32[] reduce(added, zero), dimensions={0,1}, to_apply=max_reducer
      ws = s8[128] custom-call(), custom_call_target="__nop"
      ROOT out = (f32[32,16], f32[], s8[128]) tuple(added, amax, ws)
    }

    ENTRY main {
      p0 = f32[32,64] parameter(0)
      p1 = f32[64,16] parameter(1)
      p0_neg = f32[32,64] negate(p0)
      f = (f32[32,16], f32[], s8[128]) fusion(p0_neg, p1), kind=kCustom,
        calls=cudnn_fusion,
        metadata={op_type="dot" op_name="main/dot" source_file="foo.py" source_line=42},
        backend_config={"fusion_backend_config":{"kind":"__cudnn$fusion","cudnn_fusion_config":{"plan_id":3}}}
      ROOT res = f32[32,16] get-tuple-element(f), index=0
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* fusion = FindInstruction(module.get(), "f");
  ASSERT_NE(fusion, nullptr);

  ASSERT_OK_AND_ASSIGN(HloModuleProto snippet_proto,
                       ExtractCudnnInstructionToModuleProto(*fusion));
  std::unique_ptr<HloModule> snippet_module =
      ParseAndVerifySnippet(snippet_proto);

  const HloInstruction* root =
      snippet_module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(root->operand_count(), 2);
  EXPECT_TRUE(IsWorkspaceAllocationRoot(*root->fused_expression_root()));
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_config,
                       root->backend_config<GpuBackendConfig>());
  EXPECT_FALSE(
      gpu_config.fusion_backend_config().cudnn_fusion_config().has_plan_id());
  // Entry computation has only 2 parameters and the fusion; nested reducer and
  // constant inside fusion are preserved.
  EXPECT_EQ(snippet_module->entry_computation()->instruction_count(), 3);
  EXPECT_EQ(snippet_module->computation_count(), 3);
}

TEST_F(CudnnFusionUtilsTest, ExtractForwardFmhaCustomCallSnippet) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule TestModule

    score_mod_fwd {
      score = f32[1,2,32,32] parameter(0)
      bias = f32[1,2,32,32] parameter(1)
      ROOT out = f32[1,2,32,32] add(score, bias)
    }

    ENTRY main {
      q = bf16[1,2,32,64] parameter(0)
      k = bf16[1,2,32,64] parameter(1)
      v = bf16[1,2,32,64] parameter(2)
      bias = f32[1,2,32,32] parameter(3)
      fmha = (bf16[1,2,32,64], f32[1,2,32], u8[64]) custom-call(q, k, v, bias),
        custom_call_target="__cudnn$fmhaSoftmax",
        called_computations={score_mod_fwd},
        metadata={op_name="fmha_fwd"}
      ROOT out = bf16[1,2,32,64] get-tuple-element(fmha), index=0
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* fmha = FindInstruction(module.get(), "fmha");
  ASSERT_NE(fmha, nullptr);

  ASSERT_OK_AND_ASSIGN(HloModuleProto snippet_proto,
                       ExtractCudnnInstructionToModuleProto(*fmha));
  std::unique_ptr<HloModule> snippet_module =
      ParseAndVerifySnippet(snippet_proto);

  const HloInstruction* root =
      snippet_module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kCustomCall);
  EXPECT_EQ(root->custom_call_target(), "__cudnn$fmhaSoftmax");
  EXPECT_EQ(root->operand_count(), 4);
  EXPECT_EQ(root->called_computations().size(), 1);
}

TEST_F(CudnnFusionUtilsTest, ExtractBackwardFmhaWithScoreModStubAndFinder) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule TestModule

    score_mod_fwd {
      score = f32[1,2,32,32] parameter(0)
      bias = f32[1,2,32,32] parameter(1)
      ROOT out = f32[1,2,32,32] add(score, bias)
    }

    score_mod_bwd {
      grad = f32[1,2,32,32] parameter(0)
      ROOT out = f32[1,2,32,32] negate(grad)
    }

    ENTRY main {
      q = bf16[1,2,32,64] parameter(0)
      k = bf16[1,2,32,64] parameter(1)
      v = bf16[1,2,32,64] parameter(2)
      bias = f32[1,2,32,32] parameter(3)
      d_o = bf16[1,2,32,64] parameter(4)
      fwd = (bf16[1,2,32,64], f32[1,2,32], u8[0]) custom-call(q, k, v, bias),
        custom_call_target="__cudnn$fmhaSoftmax",
        called_computations={score_mod_fwd}
      fwd_out = bf16[1,2,32,64] get-tuple-element(fwd), index=0
      stats = f32[1,2,32] get-tuple-element(fwd), index=1
      bwd = (bf16[1,2,32,64], bf16[1,2,32,64], bf16[1,2,32,64], u8[128])
        custom-call(q, k, v, stats, d_o, fwd_out, bias),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={score_mod_bwd}
      ROOT dq = bf16[1,2,32,64] get-tuple-element(bwd), index=0
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* bwd = FindInstruction(module.get(), "bwd");
  ASSERT_NE(bwd, nullptr);

  ASSERT_OK_AND_ASSIGN(HloModuleProto snippet_proto,
                       ExtractCudnnInstructionToModuleProto(*bwd));
  std::unique_ptr<HloModule> snippet_module =
      ParseAndVerifySnippet(snippet_proto);

  const HloInstruction* root =
      snippet_module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kCustomCall);
  EXPECT_EQ(root->custom_call_target(), "__cudnn$fmhaSoftmaxBackward");
  EXPECT_EQ(root->operand_count(), 7);
  ASSERT_EQ(root->called_computations().size(), 1);
  EXPECT_EQ(root->called_computations()[0]->root_instruction()->opcode(),
            HloOpcode::kNegate);

  ASSERT_OK_AND_ASSIGN(const HloComputation* found_fwd_comp,
                       FindFmhaFwdScoreModComputation(*root));
  EXPECT_EQ(found_fwd_comp->root_instruction()->opcode(), HloOpcode::kAdd);
}

TEST_F(CudnnFusionUtilsTest,
       ExtractBackwardFmhaMissingFwdScoreModReturnsError) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule TestModule

    score_mod_bwd {
      grad = f32[1,2,32,32] parameter(0)
      ROOT out = f32[1,2,32,32] negate(grad)
    }

    ENTRY main {
      q = bf16[1,2,32,64] parameter(0)
      k = bf16[1,2,32,64] parameter(1)
      v = bf16[1,2,32,64] parameter(2)
      stats = f32[1,2,32] parameter(3)
      d_o = bf16[1,2,32,64] parameter(4)
      fwd_out = bf16[1,2,32,64] parameter(5)
      bias = f32[1,2,32,32] parameter(6)
      bwd = (bf16[1,2,32,64], bf16[1,2,32,64], bf16[1,2,32,64], u8[128])
        custom-call(q, k, v, stats, d_o, fwd_out, bias),
        custom_call_target="__cudnn$fmhaSoftmaxBackward",
        called_computations={score_mod_bwd}
      ROOT dq = bf16[1,2,32,64] get-tuple-element(bwd), index=0
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* bwd = FindInstruction(module.get(), "bwd");
  ASSERT_NE(bwd, nullptr);

  EXPECT_THAT(ExtractCudnnInstructionToModuleProto(*bwd),
              absl_testing::StatusIs(absl::StatusCode::kInternal));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
