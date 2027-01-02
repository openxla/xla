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

#include "xla/backends/cpu/onednn_support.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/status/status_matchers.h"
#include "oneapi/dnnl/dnnl.hpp"
#include "xla/backends/cpu/codegen/target_machine_features.h"
#include "xla/backends/cpu/libraries/onednn/onednn_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using ::absl_testing::IsOkAndHolds;

class FakeTargetMachineFeatures : public TargetMachineFeatures {
 public:
  explicit FakeTargetMachineFeatures(bool has_avx512bf16,
                                     bool has_avx512fp16 = false)
      : TargetMachineFeatures(/*target_machine=*/nullptr),
        has_avx512bf16_(has_avx512bf16),
        has_avx512fp16_(has_avx512fp16) {}

  bool has_avx512bf16() const override { return has_avx512bf16_; }
  bool has_avx512fp16() const override { return has_avx512fp16_; }

 private:
  bool has_avx512bf16_;
  bool has_avx512fp16_;
};

DotDimensionNumbers MakeMatMulDims() {
  DotDimensionNumbers dims;
  dims.add_lhs_contracting_dimensions(1);
  dims.add_rhs_contracting_dimensions(0);
  return dims;
}

Shape MakeRowMajorMatrixShape(PrimitiveType dtype) {
  return ShapeUtil::MakeShapeWithDescendingLayout(dtype, {16, 16});
}

TEST(OneDnnSupportTest, DotDTypeBf16RespectsHostAndTargetCapabilities) {
  FakeTargetMachineFeatures no_bf16(/*has_avx512bf16=*/false);
  FakeTargetMachineFeatures with_bf16(/*has_avx512bf16=*/true);

  // When host supports BF16 dot (e.g., avx512_core_bf16 or avx2_vnni_2), BF16
  // is supported regardless of target features.
  EXPECT_TRUE(IsOneDnnSupportedDotDType(BF16, /*cpu_features=*/nullptr,
                                        HostBf16DotSupport::kSupported));
  EXPECT_TRUE(IsOneDnnSupportedDotDType(BF16, &no_bf16,
                                        HostBf16DotSupport::kSupported));
  EXPECT_TRUE(IsOneDnnSupportedDotDType(BF16, &with_bf16,
                                        HostBf16DotSupport::kSupported));

  // When host lacks BF16 dot support (e.g., Skylake avx512_core), BF16
  // requires explicit target AVX-512 BF16 features.
  EXPECT_FALSE(IsOneDnnSupportedDotDType(BF16, /*cpu_features=*/nullptr,
                                         HostBf16DotSupport::kUnsupported));
  EXPECT_FALSE(IsOneDnnSupportedDotDType(BF16, &no_bf16,
                                         HostBf16DotSupport::kUnsupported));
  EXPECT_TRUE(IsOneDnnSupportedDotDType(BF16, &with_bf16,
                                        HostBf16DotSupport::kUnsupported));

  // Non-BF16 dtypes delegate to IsOneDnnSupportedDType.
  EXPECT_TRUE(IsOneDnnSupportedDotDType(F32, /*cpu_features=*/nullptr,
                                        HostBf16DotSupport::kUnsupported));
  EXPECT_FALSE(IsOneDnnSupportedDotDType(F64, &with_bf16,
                                         HostBf16DotSupport::kSupported));
}

TEST(OneDnnSupportTest, Bf16DotNullCpuFeaturesFollowsHostDotSupport) {
  const Shape shape = MakeRowMajorMatrixShape(BF16);
  const bool expected = IsSupportedDotType(BF16);
  if (dnnl::get_effective_cpu_isa() == dnnl::cpu_isa::avx512_core) {
    EXPECT_FALSE(expected);
  }
  EXPECT_THAT(IsDotSupportedByOneDnn(MakeMatMulDims(), shape, shape, shape,
                                     /*cpu_features=*/nullptr),
              IsOkAndHolds(expected));
}

TEST(OneDnnSupportTest, Bf16DotWithoutTargetAvx512Bf16FollowsHostDotSupport) {
  const Shape shape = MakeRowMajorMatrixShape(BF16);
  FakeTargetMachineFeatures no_bf16_features(/*has_avx512bf16=*/false);
  EXPECT_THAT(IsDotSupportedByOneDnn(MakeMatMulDims(), shape, shape, shape,
                                     &no_bf16_features),
              IsOkAndHolds(IsSupportedDotType(BF16)));
}

TEST(OneDnnSupportTest, Bf16DotWithTargetAvx512Bf16AlwaysSupported) {
  const Shape shape = MakeRowMajorMatrixShape(BF16);
  FakeTargetMachineFeatures bf16_features(/*has_avx512bf16=*/true);
  EXPECT_THAT(IsDotSupportedByOneDnn(MakeMatMulDims(), shape, shape, shape,
                                     &bf16_features),
              IsOkAndHolds(true));
}

TEST(OneDnnSupportTest, NonBf16DotUsesOneDnnSupportedDType) {
  FakeTargetMachineFeatures bf16_features(/*has_avx512bf16=*/true);
  FakeTargetMachineFeatures no_features(/*has_avx512bf16=*/false);

  const Shape f32_shape = MakeRowMajorMatrixShape(F32);
  EXPECT_THAT(IsDotSupportedByOneDnn(MakeMatMulDims(), f32_shape, f32_shape,
                                     f32_shape, /*cpu_features=*/nullptr),
              IsOkAndHolds(true));

  const Shape f64_shape = MakeRowMajorMatrixShape(F64);
  EXPECT_THAT(IsDotSupportedByOneDnn(MakeMatMulDims(), f64_shape, f64_shape,
                                     f64_shape, &bf16_features),
              IsOkAndHolds(false));

  const Shape f16_shape = MakeRowMajorMatrixShape(F16);
  EXPECT_THAT(IsDotSupportedByOneDnn(MakeMatMulDims(), f16_shape, f16_shape,
                                     f16_shape, &no_features),
              IsOkAndHolds(IsSupportedType(F16)));
  FakeTargetMachineFeatures f16_features(/*has_avx512bf16=*/false,
                                         /*has_avx512fp16=*/true);
  EXPECT_THAT(IsDotSupportedByOneDnn(MakeMatMulDims(), f16_shape, f16_shape,
                                     f16_shape, &f16_features),
              IsOkAndHolds(true));
}

}  // namespace
}  // namespace xla::cpu
