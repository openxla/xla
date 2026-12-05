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

#include "xla/backends/gpu/codegen/triton/topk_kernel.h"

#include <cstdint>
#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/SCF/IR/SCFDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/backends/gpu/codegen/triton/topk_config.h"
#include "xla/comparison_util.h"
#include "xla/service/gpu/gpu_device_info_for_tests.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::Not;

TopKKernelSpec Spec(int64_t batch, int64_t n, int64_t k,
                    PrimitiveType type = F32,
                    ComparisonOrder order = ComparisonOrder::kTotal) {
  return TopKKernelSpec{type, order, batch, n, k};
}

class TopKKernelTest : public ::testing::Test {
 protected:
  TopKKernelTest() {
    context_.loadDialect<mlir::triton::TritonDialect, mlir::arith::ArithDialect,
                         mlir::scf::SCFDialect>();
  }

  absl::StatusOr<TopKKernelConfig> Config(const TopKKernelSpec& spec) {
    std::optional<TopKKernelConfig> config =
        GetTopKKernelConfig(spec, TestGpuDeviceInfo::AMDMI350DeviceInfo());
    if (!config.has_value()) {
      return absl::NotFoundError(
          absl::StrCat("no kernel config for ", spec.ToString()));
    }
    return *config;
  }

  // Builds the kernel with the configuration of the routing rule and returns
  // its IR as text.
  absl::StatusOr<std::string> Build(const TopKKernelSpec& spec) {
    ABSL_ASSIGN_OR_RETURN(TopKKernelConfig config, Config(spec));
    ABSL_ASSIGN_OR_RETURN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          BuildTopKKernel(spec, config, "topk", context_));
    std::string ir;
    llvm::raw_string_ostream os(ir);
    module->print(os);
    return ir;
  }

  mlir::MLIRContext context_;
};

TEST_F(TopKKernelTest, F32TotalKernel) {
  // block_n = 128, rows_per_program = 32, k rounded up to 8.
  ASSERT_OK_AND_ASSIGN(std::string ir, Build(Spec(64, 128, 8)));
  EXPECT_THAT(ir,
              HasSubstr("tt.func @topk(%arg0: !tt.ptr<f32> "
                        "{tt.divisibility = 16 : i32}, %arg1: "
                        "!tt.ptr<f32> {tt.divisibility = 16 : i32}, "
                        "%arg2: !tt.ptr<i32> {tt.divisibility = 16 : i32})"));
  EXPECT_THAT(ir, HasSubstr("tt.load"));
  EXPECT_THAT(ir,
              HasSubstr(": tensor<32x128x!tt.ptr<f32>>, tensor<32x128xi32>"));
  EXPECT_THAT(ir, HasSubstr("scf.for"));
  EXPECT_THAT(ir, HasSubstr("\"tt.reduce\""));
  EXPECT_THAT(ir, HasSubstr("arith.maxui"));
  EXPECT_THAT(ir, HasSubstr("tensor<32x8xi64>"));
  EXPECT_THAT(ir, HasSubstr("tt.store"));
  // TOTAL keys have no -0.0 bit.
  EXPECT_THAT(ir, Not(HasSubstr("2147483647")));
}

TEST_F(TopKKernelTest, F32PartialKernel) {
  ASSERT_OK_AND_ASSIGN(std::string ir,
                       Build(Spec(64, 128, 8, F32, ComparisonOrder::kPartial)));
  // The PARTIAL index is 0x7FFFFFFF - idx.
  EXPECT_THAT(ir, HasSubstr("2147483647"));
}

TEST_F(TopKKernelTest, LargeInputsUseI64Offsets) {
  // 2^21 rows of 2^11 elements need offsets of 32 bits or more.
  ASSERT_OK_AND_ASSIGN(std::string ir, Build(Spec(int64_t{1} << 21, 2048, 8)));
  EXPECT_THAT(ir, HasSubstr(": tensor<2x2048x!tt.ptr<f32>>, "
                            "tensor<2x2048xi64>"));
}

TEST_F(TopKKernelTest, RejectsConfigsThatDoNotCoverTheInput) {
  TopKKernelSpec spec = Spec(64, 128, 8);
  ASSERT_OK_AND_ASSIGN(TopKKernelConfig config, Config(spec));
  TopKKernelConfig short_rows = config;
  short_rows.block_n = 64;
  EXPECT_THAT(BuildTopKKernel(spec, short_rows, "topk", context_).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not cover")));
  TopKKernelConfig few_programs = config;
  few_programs.num_programs = 1;
  EXPECT_THAT(BuildTopKKernel(spec, few_programs, "topk", context_).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not cover")));
  TopKKernelConfig odd_rows = config;
  odd_rows.rows_per_program = 3;
  odd_rows.num_programs = 22;
  EXPECT_THAT(BuildTopKKernel(spec, odd_rows, "topk", context_).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not cover")));
}

TEST_F(TopKKernelTest, RejectsSpecsOutsideTheLimits) {
  TopKKernelSpec spec = Spec(64, 128, 8, F16);
  ASSERT_OK_AND_ASSIGN(TopKKernelConfig config, Config(Spec(64, 128, 8)));
  EXPECT_THAT(BuildTopKKernel(spec, config, "topk", context_).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported type f16")));
}

// Every configuration the routing rule picks must give a valid kernel.
TEST_F(TopKKernelTest, EveryConfigOfTheRuleBuilds) {
  const se::DeviceDescription mi350 = TestGpuDeviceInfo::AMDMI350DeviceInfo();
  int built = 0;
  for (PrimitiveType type : {F32}) {
    for (ComparisonOrder order :
         {ComparisonOrder::kTotal, ComparisonOrder::kPartial}) {
      for (int64_t batch : {1, 3, 64, 1000, 24576}) {
        for (int64_t n :
             {2, 16, 64, 100, 256, 1000, 4096, 8192, 20000, 32768, 1 << 20}) {
          for (int64_t k : {1, 2, 6, 8, 16, 100, 128}) {
            TopKKernelSpec spec{type, order, batch, n, k};
            if (!CheckTopKKernelLimits(spec).ok()) {
              continue;
            }
            std::optional<TopKKernelConfig> config =
                GetTopKKernelConfig(spec, mi350);
            if (!config.has_value()) {
              continue;
            }
            EXPECT_THAT(
                BuildTopKKernel(spec, *config, "topk", context_).status(),
                IsOk())
                << spec.ToString() << " " << config->ToString();
            ++built;
          }
        }
      }
    }
  }
  EXPECT_GT(built, 0);
}

}  // namespace
}  // namespace xla::gpu
