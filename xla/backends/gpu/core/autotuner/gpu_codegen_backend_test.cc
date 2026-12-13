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

#include "xla/backends/gpu/core/autotuner/gpu_codegen_backend.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/shape_util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

class GpuCodegenBackendTest : public ::testing::Test {};

TEST_F(GpuCodegenBackendTest, AdjustDebugOptionsForAutotuning) {
  DebugOptions debug_options = GetDebugOptionsFromFlags();
  debug_options.set_xla_enable_dumping(true);
  debug_options.set_xla_gpu_force_compilation_parallelism(4);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  debug_options.set_xla_gpu_async_dot(true);
  debug_options.set_xla_gpu_enable_latency_hiding_scheduler(true);
  debug_options.set_xla_gpu_collect_cost_model_stats(true);
  debug_options.set_xla_embed_ir_in_executable(true);
  debug_options.set_xla_gpu_kernel_cache_file("foo.txt");
  debug_options.set_xla_gpu_filter_kernels_spilling_registers_on_autotuning(
      true);
  debug_options.set_xla_run_hlo_passes_starting_from("dot-merger");

  GpuCodegenBackend::AdjustDebugOptionsForAutotuning(debug_options);

  EXPECT_FALSE(debug_options.xla_enable_dumping());
  EXPECT_EQ(debug_options.xla_gpu_force_compilation_parallelism(), 1);
  EXPECT_TRUE(debug_options.xla_gpu_enable_command_buffer().empty());
  EXPECT_FALSE(debug_options.xla_gpu_async_dot());
  EXPECT_TRUE(debug_options.has_xla_gpu_enable_latency_hiding_scheduler());
  EXPECT_FALSE(debug_options.xla_gpu_enable_latency_hiding_scheduler());
  EXPECT_FALSE(debug_options.xla_gpu_collect_cost_model_stats());
  EXPECT_FALSE(debug_options.xla_embed_ir_in_executable());
  EXPECT_EQ(debug_options.xla_gpu_kernel_cache_file(), "");
  EXPECT_EQ(debug_options.xla_run_hlo_passes_starting_from(), "");

  // Also explicitly disable LHS when the optional flag was unset, so
  // IsLHSEnabled cannot turn it back on via the SoL estimator.
  DebugOptions unset_options;
  unset_options.clear_xla_gpu_enable_latency_hiding_scheduler();
  GpuCodegenBackend::AdjustDebugOptionsForAutotuning(unset_options);
  EXPECT_TRUE(unset_options.has_xla_gpu_enable_latency_hiding_scheduler());
  EXPECT_FALSE(unset_options.xla_gpu_enable_latency_hiding_scheduler());
}

bool HasDynamicSliceConfig(const HloModule& module,
                           absl::string_view instr_name) {
  const HloInstruction* instr =
      module.entry_computation()->GetInstructionWithName(instr_name);
  CHECK(instr != nullptr) << instr_name;
  absl::StatusOr<GpuBackendConfig> config =
      instr->backend_config<GpuBackendConfig>();
  CHECK_OK(config);
  return config->has_dynamic_slice_config();
}

TEST_F(GpuCodegenBackendTest, ClearDynamicSliceConfigs) {
  constexpr absl::string_view kHlo = R"(
    HloModule m

    ENTRY e {
      p0 = bf16[4,128,128] parameter(0)
      p1 = s32[] parameter(1)
      p2 = bf16[1,128,128] parameter(2)
      c0 = s32[] constant(0)
      ds = bf16[1,128,128] dynamic-slice(p0, p1, c0, c0),
        dynamic_slice_sizes={1,128,128},
        backend_config={"dynamic_slice_config":{"loop_index":"0",
          "linear":{"byte_offset":"0","byte_stride":"32768"}}}
      dus = bf16[4,128,128] dynamic-update-slice(p0, p2, p1, c0, c0),
        backend_config={"dynamic_slice_config":{"loop_index":"0",
          "linear":{"byte_offset":"0","byte_stride":"32768"}}}
      ROOT t = (bf16[1,128,128], bf16[4,128,128]) tuple(ds, dus)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));

  ASSERT_OK(GpuCodegenBackend::ClearDynamicSliceConfigs(*module));

  EXPECT_FALSE(HasDynamicSliceConfig(*module, "ds"));
  EXPECT_FALSE(HasDynamicSliceConfig(*module, "dus"));
}

TEST_F(GpuCodegenBackendTest, ClearDynamicSliceConfigsInFusedComputations) {
  constexpr absl::string_view kHlo = R"(
    HloModule m

    fused_computation {
      p0 = bf16[4,128,128] parameter(0)
      p1 = s32[] parameter(1)
      c0 = s32[] constant(0)
      ROOT ds = bf16[1,128,128] dynamic-slice(p0, p1, c0, c0),
        dynamic_slice_sizes={1,128,128},
        backend_config={"dynamic_slice_config":{"loop_index":"0",
          "linear":{"byte_offset":"0","byte_stride":"32768"}}}
    }

    ENTRY e {
      p0 = bf16[4,128,128] parameter(0)
      p1 = s32[] parameter(1)
      ROOT fusion = bf16[1,128,128] fusion(p0, p1), kind=kLoop,
        calls=fused_computation
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo));

  ASSERT_OK(GpuCodegenBackend::ClearDynamicSliceConfigs(*module));

  const HloInstruction* ds = module->entry_computation()
                                 ->root_instruction()
                                 ->fused_instructions_computation()
                                 ->root_instruction();
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig config,
                       ds->backend_config<GpuBackendConfig>());
  EXPECT_FALSE(config.has_dynamic_slice_config());
}

TEST_F(GpuCodegenBackendTest, StripTrailingScratchOutputStripsRank1S8) {
  constexpr absl::string_view kTwoElement = R"(
    HloModule m
    ENTRY e {
      p0 = bf16[4,4] parameter(0)
      p1 = s8[1024] parameter(1)
      ROOT t = (bf16[4,4], s8[1024]) tuple(p0, p1)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> two_elem,
                       ParseAndReturnUnverifiedModule(kTwoElement));
  GpuCodegenBackend::StripTrailingScratchOutput(*two_elem);
  const HloInstruction* root =
      two_elem->entry_computation()->root_instruction();
  EXPECT_FALSE(root->shape().IsTuple());
  EXPECT_EQ(root->shape().element_type(), BF16);
  EXPECT_EQ(two_elem->entry_computation_layout().result_shape(), root->shape());

  constexpr absl::string_view kThreeElement = R"(
    HloModule m
    ENTRY e {
      p0 = bf16[4,4] parameter(0)
      p1 = bf16[4,4] parameter(1)
      p2 = s8[1024] parameter(2)
      ROOT t = (bf16[4,4], bf16[4,4], s8[1024]) tuple(p0, p1, p2)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> three_elem,
                       ParseAndReturnUnverifiedModule(kThreeElement));
  GpuCodegenBackend::StripTrailingScratchOutput(*three_elem);
  const HloInstruction* root3 =
      three_elem->entry_computation()->root_instruction();
  ASSERT_TRUE(root3->shape().IsTuple());
  EXPECT_EQ(root3->shape().tuple_shapes().size(), 2);
  EXPECT_EQ(three_elem->entry_computation_layout().result_shape(),
            root3->shape());
}

TEST_F(GpuCodegenBackendTest, StripTrailingScratchOutputPreservesNonScratch) {
  constexpr absl::string_view kAuxTuple = R"(
    HloModule m
    ENTRY e {
      p0 = bf16[4,4] parameter(0)
      p1 = f32[] parameter(1)
      ROOT t = (bf16[4,4], f32[]) tuple(p0, p1)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> aux_module,
                       ParseAndReturnUnverifiedModule(kAuxTuple));
  GpuCodegenBackend::StripTrailingScratchOutput(*aux_module);
  const HloInstruction* aux_root =
      aux_module->entry_computation()->root_instruction();
  ASSERT_TRUE(aux_root->shape().IsTuple());
  EXPECT_EQ(aux_root->shape().tuple_shapes().size(), 2);

  constexpr absl::string_view kRank2S8Tuple = R"(
    HloModule m
    ENTRY e {
      p0 = bf16[4,4] parameter(0)
      p1 = s8[2,4] parameter(1)
      ROOT t = (bf16[4,4], s8[2,4]) tuple(p0, p1)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> rank2_module,
                       ParseAndReturnUnverifiedModule(kRank2S8Tuple));
  GpuCodegenBackend::StripTrailingScratchOutput(*rank2_module);
  const HloInstruction* rank2_root =
      rank2_module->entry_computation()->root_instruction();
  ASSERT_TRUE(rank2_root->shape().IsTuple());
  EXPECT_EQ(rank2_root->shape().tuple_shapes().size(), 2);

  constexpr absl::string_view kDynamicS8Tuple = R"(
    HloModule m
    ENTRY e {
      p0 = bf16[4,4] parameter(0)
      p1 = s8[<=1024] parameter(1)
      ROOT t = (bf16[4,4], s8[<=1024]) tuple(p0, p1)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> dyn_module,
                       ParseAndReturnUnverifiedModule(kDynamicS8Tuple));
  EXPECT_FALSE(GpuCodegenBackend::IsRank1S8Workspace(
      dyn_module->entry_computation()->parameter_instruction(1)->shape()));
  GpuCodegenBackend::StripTrailingScratchOutput(*dyn_module);
  const HloInstruction* dyn_root =
      dyn_module->entry_computation()->root_instruction();
  ASSERT_TRUE(dyn_root->shape().IsTuple());
  EXPECT_EQ(dyn_root->shape().tuple_shapes().size(), 2);
}

TEST_F(GpuCodegenBackendTest, ValidateInFusionWorkspaceResizeRejectsAliases) {
  using ::absl_testing::StatusIs;

  // Inner custom-call aliasing the workspace slot must be rejected.
  constexpr absl::string_view kInnerWsAliased = R"(
    HloModule m
    fused_comp {
      p0 = bf16[4,4] parameter(0)
      p1 = s8[1024] parameter(1)
      cc = (bf16[4,4], s8[1024]) custom-call(p0, p1),
        custom_call_target="__cublas$lt$matmul",
        output_to_operand_aliasing={{1}: (1, {})}
      g0 = bf16[4,4] get-tuple-element(cc), index=0
      g1 = s8[1024] get-tuple-element(cc), index=1
      ROOT t = (bf16[4,4], s8[1024]) tuple(g0, g1)
    }
    ENTRY e {
      p0 = bf16[4,4] parameter(0)
      p1 = s8[1024] parameter(1)
      ROOT f = (bf16[4,4], s8[1024]) fusion(p0, p1), kind=kCustom,
        calls=fused_comp
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> inner_ws,
                       ParseAndReturnUnverifiedModule(kInnerWsAliased));
  const HloInstruction* cc_inner =
      inner_ws->GetComputationWithName("fused_comp")
          ->GetInstructionWithName("cc");
  EXPECT_THAT(GpuCodegenBackend::ValidateInFusionWorkspaceResize(*cc_inner, 1),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Inner custom-call aliasing only output slot 0 (not workspace slot 1) is ok.
  constexpr absl::string_view kInnerOutputAliased = R"(
    HloModule m
    fused_comp {
      p0 = bf16[4,4] parameter(0)
      cc = (bf16[4,4], s8[1024]) custom-call(p0),
        custom_call_target="__cublas$lt$matmul",
        output_to_operand_aliasing={{0}: (0, {})}
      g0 = bf16[4,4] get-tuple-element(cc), index=0
      g1 = s8[1024] get-tuple-element(cc), index=1
      ROOT t = (bf16[4,4], s8[1024]) tuple(g0, g1)
    }
    ENTRY e {
      p0 = bf16[4,4] parameter(0)
      ROOT f = (bf16[4,4], s8[1024]) fusion(p0), kind=kCustom,
        calls=fused_comp
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> inner_out,
                       ParseAndReturnUnverifiedModule(kInnerOutputAliased));
  const HloInstruction* cc_out = inner_out->GetComputationWithName("fused_comp")
                                     ->GetInstructionWithName("cc");
  EXPECT_OK(GpuCodegenBackend::ValidateInFusionWorkspaceResize(*cc_out, 1));

  // Enclosing fusion aliasing its workspace output slot must be rejected.
  constexpr absl::string_view kFusionWsAliased = R"(
    HloModule m
    fused_comp {
      p0 = bf16[4,4] parameter(0)
      p1 = s8[1024] parameter(1)
      cc = (bf16[4,4], s8[1024]) custom-call(p0, p1),
        custom_call_target="__cublas$lt$matmul"
      g0 = bf16[4,4] get-tuple-element(cc), index=0
      g1 = s8[1024] get-tuple-element(cc), index=1
      ROOT t = (bf16[4,4], s8[1024]) tuple(g0, g1)
    }
    ENTRY e {
      p0 = bf16[4,4] parameter(0)
      p1 = s8[1024] parameter(1)
      ROOT f = (bf16[4,4], s8[1024]) fusion(p0, p1), kind=kCustom,
        output_to_operand_aliasing={{1}: (1, {})}, calls=fused_comp
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> fusion_ws,
                       ParseAndReturnUnverifiedModule(kFusionWsAliased));
  const HloInstruction* cc_fusion_ws =
      fusion_ws->GetComputationWithName("fused_comp")
          ->GetInstructionWithName("cc");
  EXPECT_THAT(
      GpuCodegenBackend::ValidateInFusionWorkspaceResize(*cc_fusion_ws, 1),
      StatusIs(absl::StatusCode::kFailedPrecondition));

  // Entry input-output alias on an outer tuple slot containing the workspace
  // must be rejected; aliasing only the data output slot is allowed.
  constexpr absl::string_view kEntryAliased = R"(
    HloModule m, input_output_alias={ {0}: (0, {}, may-alias) }
    fused_comp {
      p0 = bf16[4,4] parameter(0)
      cc = (bf16[4,4], s8[1024]) custom-call(p0),
        custom_call_target="__cublas$lt$matmul"
      g0 = bf16[4,4] get-tuple-element(cc), index=0
      g1 = s8[1024] get-tuple-element(cc), index=1
      ROOT t = (bf16[4,4], s8[1024]) tuple(g0, g1)
    }
    ENTRY e {
      p0 = bf16[4,4] parameter(0)
      p1 = s8[1024] parameter(1)
      f = (bf16[4,4], s8[1024]) fusion(p0), kind=kCustom, calls=fused_comp
      g0 = bf16[4,4] get-tuple-element(f), index=0
      g1 = s8[1024] get-tuple-element(f), index=1
      ROOT root_t = (bf16[4,4], s8[1024]) tuple(g0, g1)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> entry_ok,
                       ParseAndReturnUnverifiedModule(kEntryAliased));
  EXPECT_OK(GpuCodegenBackend::ValidateInFusionWorkspaceResize(
      *entry_ok->GetComputationWithName("fused_comp")
           ->GetInstructionWithName("cc"),
      1));
  ASSERT_OK(entry_ok->input_output_alias_config().SetUpAlias(
      ShapeIndex{1}, /*param_number=*/1, ShapeIndex{}));
  EXPECT_THAT(GpuCodegenBackend::ValidateInFusionWorkspaceResize(
                  *entry_ok->GetComputationWithName("fused_comp")
                       ->GetInstructionWithName("cc"),
                  1),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Direct fusion root aliased through input_output_alias at the workspace
  // slot.
  constexpr absl::string_view kEntryFusionRootAliased = R"(
    HloModule m, input_output_alias={ {1}: (1, {}, may-alias) }
    fused_comp {
      p0 = bf16[4,4] parameter(0)
      ROOT cc = (bf16[4,4], s8[1024]) custom-call(p0),
        custom_call_target="__cublas$lt$matmul"
    }
    ENTRY e {
      p0 = bf16[4,4] parameter(0)
      p1 = s8[1024] parameter(1)
      ROOT f = (bf16[4,4], s8[1024]) fusion(p0), kind=kCustom, calls=fused_comp
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> entry_root_ws,
                       ParseAndReturnUnverifiedModule(kEntryFusionRootAliased));
  EXPECT_THAT(GpuCodegenBackend::ValidateInFusionWorkspaceResize(
                  *entry_root_ws->GetComputationWithName("fused_comp")
                       ->GetInstructionWithName("cc"),
                  1),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
