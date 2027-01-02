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
#include "xla/backends/gpu/codegen/emitters/scatter.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "absl/strings/string_view.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"

namespace xla::gpu {
namespace {

class ScatterFusionTest : public HloHardwareIndependentTestBase {
 protected:
  void VerifyScatterEmitsMlir(absl::string_view hlo_text) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(hlo_text));
    const auto* fusion = Cast<HloFusionInstruction>(
        module->entry_computation()->root_instruction());
    se::DeviceDescription device_info =
        TestGpuDeviceInfo::RTXA6000DeviceInfo();
    HloFusionAnalysis analysis =
        HloFusionAnalysis::Create(*fusion, device_info);
    std::unique_ptr<ScatterFusion> emitter = CreateScatterFusion(analysis);
    ASSERT_NE(emitter, nullptr);

    mlir::MLIRContext mlir_context(MlirKernelEmitter::GetDialectRegistry());
    mlir_context.loadAllAvailableDialects();
    ASSERT_OK_AND_ASSIGN(
        mlir::OwningOpRef<mlir::ModuleOp> mlir_module,
        emitter->CreateMLIRModule(mlir_context, *fusion, "scatter",
                                  /*buffer_assignment=*/nullptr, {}));
    EXPECT_NE(mlir_module.get(), nullptr);
  }
};

TEST_F(ScatterFusionTest, SortedNonUniqueComplexScatterDoesNotCrash) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m

add_c64 {
  lhs = c64[] parameter(0)
  rhs = c64[] parameter(1)
  ROOT sum = c64[] add(lhs, rhs)
}

scatter_fusion {
  operand = c64[100] parameter(0)
  indices = s32[2008,1] parameter(1)
  updates = c64[2008,32] parameter(2)
  ROOT s = c64[100] scatter(operand, indices, updates),
    update_window_dims={1},
    inserted_window_dims={},
    scatter_dims_to_operand_dims={0},
    index_vector_dim=1,
    indices_are_sorted=true,
    unique_indices=false,
    to_apply=add_c64
}

ENTRY main {
  p0 = c64[100] parameter(0)
  p1 = s32[2008,1] parameter(1)
  p2 = c64[2008,32] parameter(2)
  ROOT fusion = c64[100] fusion(p0, p1, p2), kind=kLoop,
    calls=scatter_fusion
}
)hlo";
  VerifyScatterEmitsMlir(kHlo);
}

TEST_F(ScatterFusionTest, SortedNonUniqueF8E8M0FNUScatterDoesNotCrash) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m

overwrite {
  lhs = f8e8m0fnu[] parameter(0)
  ROOT rhs = f8e8m0fnu[] parameter(1)
}

scatter_fusion {
  operand = f8e8m0fnu[100] parameter(0)
  indices = s32[2008,1] parameter(1)
  updates = f8e8m0fnu[2008,32] parameter(2)
  ROOT s = f8e8m0fnu[100] scatter(operand, indices, updates),
    update_window_dims={1},
    inserted_window_dims={},
    scatter_dims_to_operand_dims={0},
    index_vector_dim=1,
    indices_are_sorted=true,
    unique_indices=false,
    to_apply=overwrite
}

ENTRY main {
  p0 = f8e8m0fnu[100] parameter(0)
  p1 = s32[2008,1] parameter(1)
  p2 = f8e8m0fnu[2008,32] parameter(2)
  ROOT fusion = f8e8m0fnu[100] fusion(p0, p1, p2), kind=kLoop,
    calls=scatter_fusion
}
)hlo";
  VerifyScatterEmitsMlir(kHlo);
}

TEST_F(ScatterFusionTest, PredSortedScatterUsesByteStorageWidthForVectorSize) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule m

or_pred {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT res = pred[] or(lhs, rhs)
}

scatter_fusion {
  operand = pred[100,1024] parameter(0)
  indices = s32[2008,1] parameter(1)
  updates = pred[2008,1024] parameter(2)
  ROOT s = pred[100,1024] scatter(operand, indices, updates),
    update_window_dims={1},
    inserted_window_dims={0},
    scatter_dims_to_operand_dims={0},
    index_vector_dim=1,
    indices_are_sorted=true,
    unique_indices=false,
    to_apply=or_pred
}

ENTRY main {
  p0 = pred[100,1024] parameter(0)
  p1 = s32[2008,1] parameter(1)
  p2 = pred[2008,1024] parameter(2)
  ROOT fusion = pred[100,1024] fusion(p0, p1, p2), kind=kLoop,
    calls=scatter_fusion
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const auto* fusion = Cast<HloFusionInstruction>(
      module->entry_computation()->root_instruction());
  se::DeviceDescription device_info = TestGpuDeviceInfo::RTXA6000DeviceInfo();
  HloFusionAnalysis analysis = HloFusionAnalysis::Create(*fusion, device_info);
  std::unique_ptr<ScatterFusion> emitter = CreateScatterFusion(analysis);
  ASSERT_NE(emitter, nullptr);
  mlir::MLIRContext mlir_context(MlirKernelEmitter::GetDialectRegistry());
  mlir_context.loadAllAvailableDialects();
  ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> mlir_module,
      emitter->CreateMLIRModule(mlir_context, *fusion, "scatter",
                                /*buffer_assignment=*/nullptr, {}));
  std::string mlir_str;
  llvm::raw_string_ostream os(mlir_str);
  mlir_module->print(os);
  // PRED is stored as 1 byte (i8), so max_vectorized_elements = 128/8 = 16
  // (giving vector<2x16xi8> for a 1024-element slice on a 32-thread warp),
  // rather than 128/1 = 128 (which would emit vector<1x32xi8>, 256 bits).
  EXPECT_NE(mlir_str.find("vector<2x16xi8>"), std::string::npos) << mlir_str;
  EXPECT_EQ(mlir_str.find("vector<1x32xi8>"), std::string::npos) << mlir_str;
}

}  // namespace
}  // namespace xla::gpu
