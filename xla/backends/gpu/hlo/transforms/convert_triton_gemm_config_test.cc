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

#include "xla/backends/gpu/hlo/transforms/convert_triton_gemm_config.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/gpu_device_info_for_tests.h"
#include "xla/service/gpu/matmul_utils.h"
#include "xla/service/pattern_matcher.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

class ConvertTritonGemmConfigTest : public HloHardwareIndependentTestBase {
 protected:
  ConvertTritonGemmConfigTest() { RegisterSymbolicExprStorage(&mlir_context_); }
  const se::DeviceDescription device_description_{
      TestGpuDeviceInfo::RTXA6000DeviceInfo(
          se::GpuComputeCapability{se::CudaComputeCapability::Ampere()})};
  mlir::MLIRContext mlir_context_;

  std::unique_ptr<VerifiedHloModule> RunConvertTritonGemmConfig(
      absl::string_view hlo, const bool expect_change = true) {
    std::unique_ptr<VerifiedHloModule> module =
        ParseAndReturnVerifiedModule(hlo).value();
    EXPECT_THAT(ConvertTritonGemmConfig(device_description_, &mlir_context_)
                    .Run(module.get()),
                IsOkAndHolds(expect_change));
    EXPECT_OK(verifier().Run(module.get()).status());
    return module;
  }
};

TEST_F(ConvertTritonGemmConfigTest, BasicDot) {
  absl::string_view hlo = R"(
dot {
  lhs = f32[8192,512] parameter(0)
  rhs = f32[512,512] parameter(1)
  ROOT  dot = f32[8192,512] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY entry {
  p0 = f32[8192,512] parameter(0)
  p1 = f32[512,512] parameter(1)
  ROOT fusion = f32[8192,512] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm",  "triton_gemm_config": {
          "block_m":"64", "block_n":"256", "block_k":"32",
          "num_stages":"5", "num_warps":"4", "num_ctas":"3"
        }
      }
    }
})";

  std::unique_ptr<VerifiedHloModule> module = RunConvertTritonGemmConfig(hlo);
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    CHECK: ROOT {{.*}} = f32[8192,512]{1,0} dot(
    CHECK-SAME: backend_config={"sizes":["32"]}
    CHECK: ENTRY
    CHECK: ROOT{{.*}}fusion(
    CHECK-SAME: kind=kCustom
    CHECK-SAME: "block_level_fusion_config"
    CHECK-SAME: "num_ctas":3
    CHECK-SAME: "num_stages":5
    CHECK-SAME: "num_warps":"4"
    CHECK-SAME: "output_tiles":[{"sizes":["64","256"]}]
    CHECK-SAME: "kind":"__triton_nested_gemm_fusion"
)"));
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(match::Fusion(&fusion)));
  // The old GEMM config should have been deleted.
  EXPECT_FALSE(fusion->backend_config<GpuBackendConfig>()
                   ->fusion_backend_config()
                   .has_triton_gemm_config());
}

TEST_F(ConvertTritonGemmConfigTest, ScaledDot) {
  absl::string_view hlo = R"(
scaled_dot {
  lhs = bf16[4,4] parameter(0)
  rhs = bf16[4,4] parameter(1)
  lhs_scale = bf16[1,1] parameter(2)
  rhs_scale = bf16[1,1] parameter(3)
  ROOT dot = bf16[4,4] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
      lhs_contracting_dims={1}, rhs_contracting_dims={1}
}

ENTRY entry {
  p0 = bf16[4,4] parameter(0)
  p1 = bf16[4,4] parameter(1)
  p2 = bf16[1,1] parameter(2)
  p3 = bf16[1,1] parameter(3)
  ROOT fusion = bf16[4,4] fusion(p0, p1, p2, p3),
    kind=kCustom, calls=scaled_dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm",
        "triton_gemm_config": {
          "block_m":"16", "block_n":"32", "block_k":"64",
          "num_stages":"1", "num_warps":"4", "num_ctas":"1"
        }
      }
    }
})";

  std::unique_ptr<VerifiedHloModule> module =
      ParseAndReturnVerifiedModule(hlo).value();
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_scaled_dot_with_triton(true);
  EXPECT_THAT(ConvertTritonGemmConfig(device_description_, &mlir_context_)
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_OK(verifier().Run(module.get()).status());
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    CHECK: ROOT {{.*}} = bf16[4,4]{1,0} scaled-dot({{.*}}backend_config={"sizes":["64"]}
    CHECK: ENTRY
    CHECK: ROOT{{.*}}fusion(
    CHECK-SAME: "output_tiles":[{"sizes":["16","32"]}]
    CHECK-SAME: "kind":"__triton_nested_gemm_fusion"
)"));
}

TEST_F(ConvertTritonGemmConfigTest, WavesPerEuPassthrough) {
  absl::string_view hlo = R"(
dot {
  lhs = f32[8192,512] parameter(0)
  rhs = f32[512,512] parameter(1)
  ROOT  dot = f32[8192,512] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY entry {
  p0 = f32[8192,512] parameter(0)
  p1 = f32[512,512] parameter(1)
  ROOT fusion = f32[8192,512] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm",  "triton_gemm_config": {
          "block_m":"64", "block_n":"256", "block_k":"32",
          "num_stages":"5", "num_warps":"4", "num_ctas":"1",
          "waves_per_eu":"4"
        }
      }
    }
})";

  std::unique_ptr<VerifiedHloModule> module = RunConvertTritonGemmConfig(hlo);
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    CHECK: ROOT{{.*}}fusion(
    CHECK-SAME: "block_level_fusion_config"
    CHECK-SAME: "waves_per_eu":4
)"));
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(match::Fusion(&fusion)));
  EXPECT_FALSE(fusion->backend_config<GpuBackendConfig>()
                   ->fusion_backend_config()
                   .has_triton_gemm_config());
}

TEST_F(ConvertTritonGemmConfigTest, MfmaSizePassthrough) {
  absl::string_view hlo = R"(
dot {
  lhs = f32[8192,512] parameter(0)
  rhs = f32[512,512] parameter(1)
  ROOT  dot = f32[8192,512] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY entry {
  p0 = f32[8192,512] parameter(0)
  p1 = f32[512,512] parameter(1)
  ROOT fusion = f32[8192,512] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm",  "triton_gemm_config": {
          "block_m":"64", "block_n":"256", "block_k":"32",
          "num_stages":"5", "num_warps":"4", "num_ctas":"1",
          "mfma_size":"16"
        }
      }
    }
})";

  std::unique_ptr<VerifiedHloModule> module = RunConvertTritonGemmConfig(hlo);
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
    CHECK: ROOT{{.*}}fusion(
    CHECK-SAME: "block_level_fusion_config"
    CHECK-SAME: "mfma_size":16
)"),
              IsOkAndHolds(true));
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(match::Fusion(&fusion)));
  EXPECT_FALSE(fusion->backend_config<GpuBackendConfig>()
                   ->fusion_backend_config()
                   .has_triton_gemm_config());
}

TEST_F(ConvertTritonGemmConfigTest, TransposeDot) {
  absl::string_view hlo = R"(
dot {
  lhs = f32[8192,512] parameter(0)
  rhs = f32[512,512] parameter(1)
  dot = f32[8192,512] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT transpose = f32[512,8192] transpose(dot), dimensions={1,0}
}

ENTRY entry {
  p0 = f32[8192,512] parameter(0)
  p1 = f32[512,512] parameter(1)
  ROOT fusion = f32[512,8192] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm",  "triton_gemm_config": {
          "block_m":"64", "block_n":"256", "block_k":"32",
          "num_stages":"5", "num_warps":"4", "num_ctas":"3"
        }
      }
    }
})";

  std::unique_ptr<VerifiedHloModule> module = RunConvertTritonGemmConfig(hlo);
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    CHECK: "output_tiles":[{"sizes":["256","64"]}]
)"));
}

TEST_F(ConvertTritonGemmConfigTest, BatchGemm) {
  absl::string_view hlo = R"(
dot {
  lhs = f32[2,8192,512] parameter(0)
  rhs = f32[2,512,512] parameter(1)
  ROOT dot = f32[2,8192,512] dot(lhs, rhs),
    lhs_batch_dims={0}, rhs_batch_dims={0},
    lhs_contracting_dims={2}, rhs_contracting_dims={1}
}

ENTRY entry {
  p0 = f32[2,8192,512] parameter(0)
  p1 = f32[2,512,512] parameter(1)
  ROOT fusion = f32[2,8192,512] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm", "triton_gemm_config": {
          "block_m":"64", "block_n":"256", "block_k":"32",
          "num_stages":"5", "num_warps":"4", "num_ctas":"3"
        }
      }
    }
})";

  std::unique_ptr<VerifiedHloModule> module = RunConvertTritonGemmConfig(hlo);
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    CHECK: "output_tiles":[{"sizes":["1","64","256"]}]
)"));
}

TEST_F(ConvertTritonGemmConfigTest, VectorMatrixDot) {
  absl::string_view hlo = R"(
dot {
  lhs = f32[512] parameter(0)
  rhs = f32[512,8192] parameter(1)
  ROOT dot = f32[8192] dot(lhs, rhs),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
}

ENTRY entry {
  p0 = f32[512] parameter(0)
  p1 = f32[512,8192] parameter(1)
  ROOT fusion = f32[8192] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm", "triton_gemm_config": {
          "block_m":"16", "block_n":"256", "block_k":"32",
          "num_stages":"5", "num_warps":"4", "num_ctas":"1"
        }
      }
    }
})";

  std::unique_ptr<VerifiedHloModule> module = RunConvertTritonGemmConfig(hlo);
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
    CHECK: "output_tiles":[{"sizes":["256"]}]
)"));
}

TEST_F(ConvertTritonGemmConfigTest, HighRankBatchedTransposedGemm) {
  absl::string_view hlo = R"hlo(
dot {
  lhs = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,256,64] parameter(0)
  rhs = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,64,128] parameter(1)
  d = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,256,128] dot(lhs, rhs),
    lhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17},
    rhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17},
    lhs_contracting_dims={19}, rhs_contracting_dims={18}
  t = f32[128,256,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2] transpose(d),
    dimensions={19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0}
  ROOT out = f32[128,256,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2] negate(t)
}

ENTRY entry {
  p0 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,256,64] parameter(0)
  p1 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,64,128] parameter(1)
  ROOT fusion = f32[128,256,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm", "triton_gemm_config": {
          "block_m":"64", "block_n":"128", "block_k":"32",
          "num_stages":"2", "num_warps":"4", "num_ctas":"1"
        }
      }
    }
})hlo";

  std::unique_ptr<VerifiedHloModule> module = RunConvertTritonGemmConfig(hlo);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_config,
                       fusion->backend_config<GpuBackendConfig>());
  const auto params = xtile::BlockLevelParameters::FromBlockLevelFusionConfig(
      gpu_config.fusion_backend_config().block_level_fusion_config());
  std::vector<int64_t> expected(20, 1);
  expected[0] = 128;
  expected[1] = 64;
  EXPECT_THAT(params.output_tile_sizes, ElementsAre(expected));
}

TEST_F(ConvertTritonGemmConfigTest,
       HighRankBatchedGemmWithEpilogueReshapeBroadcastAndTranspose) {
  // Rank 16 dot -> reshape splitting M (128 -> 2x64) -> broadcast inserting an
  // extra dim -> transpose moving M's inner dim to pos 3 and N to pos 11.
  absl::string_view hlo = R"hlo(
dot {
  lhs = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,64] parameter(0)
  rhs = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,64,256] parameter(1)
  d = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,256] dot(lhs, rhs),
    lhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13},
    rhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13},
    lhs_contracting_dims={15}, rhs_contracting_dims={14}
  r = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,64,256] reshape(d)
  b = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,64,256] broadcast(r),
    dimensions={1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17}
  ROOT t = f32[2,2,2,64,2,2,2,2,2,2,2,256,2,2,2,2,2,2] transpose(b),
    dimensions={0,1,15,16,2,3,4,5,6,7,8,17,9,10,11,12,13,14}
}

ENTRY entry {
  p0 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,64] parameter(0)
  p1 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,64,256] parameter(1)
  ROOT fusion = f32[2,2,2,64,2,2,2,2,2,2,2,256,2,2,2,2,2,2] fusion(p0, p1),
    kind=kCustom, calls=dot, backend_config={
      "fusion_backend_config": {
        "kind":"__triton_gemm", "triton_gemm_config": {
          "block_m":"64", "block_n":"128", "block_k":"32",
          "num_stages":"2", "num_warps":"4", "num_ctas":"1"
        }
      }
    }
})hlo";

  std::unique_ptr<VerifiedHloModule> module = RunConvertTritonGemmConfig(hlo);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_config,
                       fusion->backend_config<GpuBackendConfig>());
  const auto params = xtile::BlockLevelParameters::FromBlockLevelFusionConfig(
      gpu_config.fusion_backend_config().block_level_fusion_config());
  std::vector<int64_t> expected(18, 1);
  expected[3] = 64;
  expected[11] = 128;
  EXPECT_THAT(params.output_tile_sizes, ElementsAre(expected));
}

TEST_F(ConvertTritonGemmConfigTest,
       HighRankBatchedVectorMatrixAndUnitBlockDot) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
dot_comp {
  lhs = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,64] parameter(0)
  rhs = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,64,256] parameter(1)
  d = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,256] dot(lhs, rhs),
    lhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16},
    rhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16},
    lhs_contracting_dims={17}, rhs_contracting_dims={17}
  ROOT t = f32[2,2,2,2,2,256,2,2,2,2,2,2,2,2,2,2,2,2] transpose(d),
    dimensions={0,1,2,3,4,17,5,6,7,8,9,10,11,12,13,14,15,16}
}

ENTRY entry {
  p0 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,64] parameter(0)
  p1 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,64,256] parameter(1)
  ROOT fusion = f32[2,2,2,2,2,256,2,2,2,2,2,2,2,2,2,2,2,2] fusion(p0, p1),
    kind=kCustom, calls=dot_comp
})hlo"));
  const HloInstruction* dot =
      module->GetComputationWithName("dot_comp")->GetInstructionWithName("d");
  TritonGemmConfig config(/*block_m=*/16, /*block_n=*/128, /*block_k=*/32,
                          /*split_k=*/1, /*num_stages=*/2, /*num_warps=*/4,
                          /*num_ctas=*/1);
  ASSERT_OK_AND_ASSIGN(xtile::BlockLevelParameters params,
                       FindBlockLevelParameters(dot, config, &mlir_context_,
                                                device_description_));
  std::vector<int64_t> expected(18, 1);
  expected[5] = 128;
  EXPECT_THAT(params.output_tile_sizes, ElementsAre(expected));

  // Also test a 2-sided batched GEMM where block_m == 1 and block_n > 1.
  ASSERT_OK_AND_ASSIGN(auto unit_m_module, ParseAndReturnVerifiedModule(R"hlo(
dot_comp {
  lhs = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,16,64] parameter(0)
  rhs = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,64,256] parameter(1)
  d = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,16,256] dot(lhs, rhs),
    lhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    rhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    lhs_contracting_dims={17}, rhs_contracting_dims={16}
  ROOT t = f32[2,2,256,2,2,2,2,16,2,2,2,2,2,2,2,2,2,2] transpose(d),
    dimensions={0,1,17,2,3,4,5,16,6,7,8,9,10,11,12,13,14,15}
}

ENTRY entry {
  p0 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,16,64] parameter(0)
  p1 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,64,256] parameter(1)
  ROOT fusion = f32[2,2,256,2,2,2,2,16,2,2,2,2,2,2,2,2,2,2] fusion(p0, p1),
    kind=kCustom, calls=dot_comp
})hlo"));
  const HloInstruction* unit_m_dot =
      unit_m_module->GetComputationWithName("dot_comp")
          ->GetInstructionWithName("d");
  TritonGemmConfig unit_m_config(/*block_m=*/1, /*block_n=*/64, /*block_k=*/32,
                                 /*split_k=*/1, /*num_stages=*/2,
                                 /*num_warps=*/4, /*num_ctas=*/1);
  ASSERT_OK_AND_ASSIGN(
      xtile::BlockLevelParameters unit_m_params,
      FindBlockLevelParameters(unit_m_dot, unit_m_config, &mlir_context_,
                               device_description_));
  std::vector<int64_t> expected_unit_m(18, 1);
  expected_unit_m[2] = 64;
  EXPECT_THAT(unit_m_params.output_tile_sizes, ElementsAre(expected_unit_m));
}

TEST_F(ConvertTritonGemmConfigTest, HighRankUnsatisfiableGemmConfigFailsFast) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
dot_comp {
  lhs = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,64] parameter(0)
  rhs = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,64,192] parameter(1)
  d = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,192] dot(lhs, rhs),
    lhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20},
    rhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20},
    lhs_contracting_dims={22}, rhs_contracting_dims={21}
  r1 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,64,3] reshape(d)
  ROOT r2 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,192] reshape(r1)
}

ENTRY entry {
  p0 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,64] parameter(0)
  p1 = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,64,192] parameter(1)
  ROOT fusion = f32[2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,192]
    fusion(p0, p1), kind=kCustom, calls=dot_comp
})hlo"));
  const HloInstruction* dot =
      module->GetComputationWithName("dot_comp")->GetInstructionWithName("d");
  // block_n=128 is not divisible by the inner factor 3 of the [64, 3] reshape.
  TritonGemmConfig bad_reshape(/*block_m=*/64, /*block_n=*/128, /*block_k=*/32,
                               /*split_k=*/1, /*num_stages=*/2, /*num_warps=*/4,
                               /*num_ctas=*/1);
  EXPECT_THAT(FindBlockLevelParameters(dot, bad_reshape, &mlir_context_,
                                       device_description_),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Couldn't find output tile sizes")));

  // block_m=512 exceeds the 256 MMA dimension cap (even with valid block_n=192
  // excluded; use block_n=1 so only block_m fails).
  TritonGemmConfig bad_mma(/*block_m=*/512, /*block_n=*/1, /*block_k=*/32,
                           /*split_k=*/1, /*num_stages=*/2, /*num_warps=*/4,
                           /*num_ctas=*/1);
  EXPECT_THAT(FindBlockLevelParameters(dot, bad_mma, &mlir_context_,
                                       device_description_),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Couldn't find output tile sizes")));
}

TEST_F(ConvertTritonGemmConfigTest,
       HighRankEqualBlockSizesAndScaledDotTransposed) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
scaled_dot_comp {
  lhs = bf16[2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,64] parameter(0)
  rhs = bf16[2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,64] parameter(1)
  lhs_scale = bf16[2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1] parameter(2)
  rhs_scale = bf16[2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1] parameter(3)
  d = bf16[2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,128]
      scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
      lhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13},
      rhs_batch_dims={0,1,2,3,4,5,6,7,8,9,10,11,12,13},
      lhs_contracting_dims={15}, rhs_contracting_dims={15}
  ROOT t = bf16[2,128,2,2,2,2,2,2,128,2,2,2,2,2,2,2] transpose(d),
      dimensions={0,15,1,2,3,4,5,6,14,7,8,9,10,11,12,13}
}

ENTRY entry {
  p0 = bf16[2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,64] parameter(0)
  p1 = bf16[2,2,2,2,2,2,2,2,2,2,2,2,2,2,128,64] parameter(1)
  p2 = bf16[2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1] parameter(2)
  p3 = bf16[2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1] parameter(3)
  ROOT fusion = bf16[2,128,2,2,2,2,2,2,128,2,2,2,2,2,2,2]
      fusion(p0, p1, p2, p3), kind=kCustom, calls=scaled_dot_comp
})hlo"));
  const HloInstruction* dot = module->GetComputationWithName("scaled_dot_comp")
                                  ->GetInstructionWithName("d");

  TritonGemmConfig equal_mn(/*block_m=*/64, /*block_n=*/64, /*block_k=*/32,
                            /*split_k=*/1, /*num_stages=*/1, /*num_warps=*/4,
                            /*num_ctas=*/1);
  ASSERT_OK_AND_ASSIGN(xtile::BlockLevelParameters equal_params,
                       FindBlockLevelParameters(dot, equal_mn, &mlir_context_,
                                                device_description_));
  std::vector<int64_t> expected_equal(16, 1);
  expected_equal[1] = 64;
  expected_equal[8] = 64;
  EXPECT_THAT(equal_params.output_tile_sizes, ElementsAre(expected_equal));

  TritonGemmConfig all_unit(/*block_m=*/1, /*block_n=*/1, /*block_k=*/32,
                            /*split_k=*/1, /*num_stages=*/1, /*num_warps=*/4,
                            /*num_ctas=*/1);
  ASSERT_OK_AND_ASSIGN(xtile::BlockLevelParameters unit_params,
                       FindBlockLevelParameters(dot, all_unit, &mlir_context_,
                                                device_description_));
  EXPECT_THAT(unit_params.output_tile_sizes,
              ElementsAre(std::vector<int64_t>(16, 1)));
}

TEST_F(ConvertTritonGemmConfigTest,
       PrologueCollapseWithContractingAndTrailingUnitSlots) {
  // Collapse across [M, K] where K is fully covered by block_k=16.
  ASSERT_OK_AND_ASSIGN(auto mk_module, ParseAndReturnVerifiedModule(R"hlo(
dot_comp {
  p0 = f32[256] parameter(0)
  lhs = f32[16,16] bitcast(p0)
  rhs = f32[16,32] parameter(1)
  ROOT d = f32[16,32] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY entry {
  p0 = f32[256] parameter(0)
  p1 = f32[16,32] parameter(1)
  ROOT fusion = f32[16,32] fusion(p0, p1), kind=kCustom, calls=dot_comp
})hlo"));
  const HloInstruction* mk_dot = mk_module->GetComputationWithName("dot_comp")
                                     ->GetInstructionWithName("d");
  TritonGemmConfig cfg(/*block_m=*/16, /*block_n=*/16, /*block_k=*/16,
                       /*split_k=*/1, /*num_stages=*/1, /*num_warps=*/4,
                       /*num_ctas=*/1);
  ASSERT_OK_AND_ASSIGN(xtile::BlockLevelParameters mk_params,
                       FindBlockLevelParameters(mk_dot, cfg, &mlir_context_,
                                                device_description_));
  EXPECT_THAT(mk_params.output_tile_sizes,
              ElementsAre(std::vector<int64_t>{16, 16}));

  // Strided prologue collapse across [M_minor, M_major] where trailing M_major
  // stays at tile size 1.
  ASSERT_OK_AND_ASSIGN(auto strided_module, ParseAndReturnVerifiedModule(R"hlo(
dot_comp {
  p0 = bf16[32,12] parameter(0)
  rhs = bf16[12,32] transpose(p0), dimensions={1,0}
  b1 = bf16[32,3,4] bitcast(p0)
  lhs = bf16[32,4,3] transpose(b1), dimensions={0,2,1}
  ROOT d = bf16[4,3,12] dot(lhs, rhs),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
}

ENTRY entry {
  p0 = bf16[32,12] parameter(0)
  ROOT fusion = bf16[4,3,12] fusion(p0), kind=kCustom, calls=dot_comp
})hlo"));
  const HloInstruction* strided_dot =
      strided_module->GetComputationWithName("dot_comp")
          ->GetInstructionWithName("d");
  ASSERT_OK_AND_ASSIGN(
      xtile::BlockLevelParameters strided_params,
      FindBlockLevelParameters(strided_dot, cfg, &mlir_context_,
                               device_description_));
  EXPECT_THAT(strided_params.output_tile_sizes,
              ElementsAre(std::vector<int64_t>{1, 16, 16}));
}

}  // namespace
}  // namespace xla::gpu
