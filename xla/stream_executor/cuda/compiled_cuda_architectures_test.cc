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

#include "xla/stream_executor/cuda/compiled_cuda_architectures.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <optional>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"

namespace stream_executor::cuda {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::Field;
using ::testing::Ge;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Property;
using ::testing::Truly;
using FeatureExtension = TargetCudaComputeCapability::FeatureExtension;

TEST(CompiledCudaArchitecturesTest, ParseValidEntries) {
  EXPECT_THAT(
      ParseCompiledCudaArchitecture("sm_80"),
      IsOkAndHolds(CompiledCudaArchitecture{
          TargetCudaComputeCapability::Ampere(), /*includes_ptx=*/false}));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_86"),
              IsOkAndHolds(CompiledCudaArchitecture{
                  TargetCudaComputeCapability::Create<8, 6>(),
                  /*includes_ptx=*/false}));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_90a"),
              IsOkAndHolds(CompiledCudaArchitecture{
                  TargetCudaComputeCapability::H100Accelerated(),
                  /*includes_ptx=*/false}));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_100f"),
              IsOkAndHolds(CompiledCudaArchitecture{
                  TargetCudaComputeCapability::BlackwellFamily(),
                  /*includes_ptx=*/false}));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_103a"),
              IsOkAndHolds(CompiledCudaArchitecture{
                  TargetCudaComputeCapability::Create<
                      10, 3, FeatureExtension::kAcceleratedFeatures>(),
                  /*includes_ptx=*/false}));
  EXPECT_THAT(
      ParseCompiledCudaArchitecture("compute_90"),
      IsOkAndHolds(CompiledCudaArchitecture{
          TargetCudaComputeCapability::Hopper(), /*includes_ptx=*/true}));
  EXPECT_THAT(ParseCompiledCudaArchitecture("compute_120"),
              IsOkAndHolds(CompiledCudaArchitecture{
                  TargetCudaComputeCapability::Create<12, 0>(),
                  /*includes_ptx=*/true}));
  EXPECT_THAT(ParseCompiledCudaArchitecture("compute_100a"),
              IsOkAndHolds(CompiledCudaArchitecture{
                  TargetCudaComputeCapability::B200Accelerated(),
                  /*includes_ptx=*/true}));
}

TEST(CompiledCudaArchitecturesTest, ParseInvalidEntries) {
  EXPECT_THAT(ParseCompiledCudaArchitecture(""),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("gfx942"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_8"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_09"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_1000"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_100x"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_ab"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_-80"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("compute_"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("compute_9"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_89a"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ParseCompiledCudaArchitecture("sm_90f"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CompiledCudaArchitecturesTest, HasCompiledCubinForMatchesCompatibility) {
  EXPECT_FALSE(HasCompiledCubinFor(DeviceCudaComputeCapability(8, 0), {}));

  const std::vector<CompiledCudaArchitecture> archs = {
      {TargetCudaComputeCapability::Ampere(), /*includes_ptx=*/false},
      {TargetCudaComputeCapability::B200Accelerated(), /*includes_ptx=*/false},
      {TargetCudaComputeCapability::Create<
           10, 3, FeatureExtension::kAcceleratedFeatures>(),
       /*includes_ptx=*/false},
  };

  EXPECT_FALSE(HasCompiledCubinFor(DeviceCudaComputeCapability(7, 5), archs));
  EXPECT_TRUE(HasCompiledCubinFor(DeviceCudaComputeCapability(8, 0), archs));
  EXPECT_TRUE(HasCompiledCubinFor(DeviceCudaComputeCapability(8, 6), archs));
  EXPECT_TRUE(HasCompiledCubinFor(DeviceCudaComputeCapability(8, 9), archs));
  EXPECT_FALSE(HasCompiledCubinFor(DeviceCudaComputeCapability(9, 0), archs));
  EXPECT_TRUE(HasCompiledCubinFor(DeviceCudaComputeCapability(10, 0), archs));
  EXPECT_FALSE(HasCompiledCubinFor(DeviceCudaComputeCapability(10, 1), archs));
  EXPECT_TRUE(HasCompiledCubinFor(DeviceCudaComputeCapability(10, 3), archs));
  EXPECT_FALSE(HasCompiledCubinFor(DeviceCudaComputeCapability(12, 0), archs));

  // Same-major lower-minor target is not covered by a higher-minor CUBIN.
  const std::vector<CompiledCudaArchitecture> sm86_only = {
      {TargetCudaComputeCapability::Create<8, 6>(), /*includes_ptx=*/false},
  };
  EXPECT_FALSE(
      HasCompiledCubinFor(DeviceCudaComputeCapability(8, 0), sm86_only));
  EXPECT_TRUE(
      HasCompiledCubinFor(DeviceCudaComputeCapability(8, 6), sm86_only));
  EXPECT_TRUE(
      HasCompiledCubinFor(DeviceCudaComputeCapability(8, 9), sm86_only));

  // Non-accelerated sm_100 (OSS style) covers later minor Blackwell devices.
  const std::vector<CompiledCudaArchitecture> oss_blackwell = {
      {TargetCudaComputeCapability::Blackwell(), /*includes_ptx=*/false},
  };
  EXPECT_TRUE(
      HasCompiledCubinFor(DeviceCudaComputeCapability(10, 3), oss_blackwell));
  EXPECT_FALSE(
      HasCompiledCubinFor(DeviceCudaComputeCapability(12, 0), oss_blackwell));

  // Family-compatible sm_100f covers same-major >= minor devices only.
  const std::vector<CompiledCudaArchitecture> family_blackwell = {
      {TargetCudaComputeCapability::BlackwellFamily(), /*includes_ptx=*/false},
  };
  EXPECT_TRUE(HasCompiledCubinFor(DeviceCudaComputeCapability(10, 0),
                                  family_blackwell));
  EXPECT_TRUE(HasCompiledCubinFor(DeviceCudaComputeCapability(10, 3),
                                  family_blackwell));
  EXPECT_FALSE(
      HasCompiledCubinFor(DeviceCudaComputeCapability(9, 0), family_blackwell));
  EXPECT_FALSE(HasCompiledCubinFor(DeviceCudaComputeCapability(12, 0),
                                   family_blackwell));
}

TEST(CompiledCudaArchitecturesTest,
     BestCompiledPtxForSelectsHighestCompatible) {
  EXPECT_EQ(BestCompiledPtxFor(DeviceCudaComputeCapability(8, 0), {}),
            std::nullopt);

  const std::vector<CompiledCudaArchitecture> archs = {
      {TargetCudaComputeCapability::Ampere(), /*includes_ptx=*/true},
      {TargetCudaComputeCapability::Create<8, 6>(), /*includes_ptx=*/true},
      {TargetCudaComputeCapability::Hopper(), /*includes_ptx=*/true},
      {TargetCudaComputeCapability::B200Accelerated(), /*includes_ptx=*/false},
  };

  EXPECT_EQ(BestCompiledPtxFor(DeviceCudaComputeCapability(7, 5), archs),
            std::nullopt);
  EXPECT_EQ(BestCompiledPtxFor(DeviceCudaComputeCapability(8, 0), archs),
            TargetCudaComputeCapability::Ampere());
  EXPECT_EQ(BestCompiledPtxFor(DeviceCudaComputeCapability(8, 6), archs),
            (TargetCudaComputeCapability::Create<8, 6>()));
  EXPECT_EQ(BestCompiledPtxFor(DeviceCudaComputeCapability(8, 9), archs),
            (TargetCudaComputeCapability::Create<8, 6>()));
  EXPECT_EQ(BestCompiledPtxFor(DeviceCudaComputeCapability(9, 0), archs),
            TargetCudaComputeCapability::Hopper());
  EXPECT_EQ(BestCompiledPtxFor(DeviceCudaComputeCapability(10, 0), archs),
            TargetCudaComputeCapability::Hopper());

  // Descending input order selects the same highest compatible PTX.
  const std::vector<CompiledCudaArchitecture> descending = {
      {TargetCudaComputeCapability::Hopper(), /*includes_ptx=*/true},
      {TargetCudaComputeCapability::Ampere(), /*includes_ptx=*/true},
  };
  EXPECT_EQ(BestCompiledPtxFor(DeviceCudaComputeCapability(8, 6), descending),
            TargetCudaComputeCapability::Ampere());
  EXPECT_EQ(BestCompiledPtxFor(DeviceCudaComputeCapability(10, 0), descending),
            TargetCudaComputeCapability::Hopper());

  // Ties on (major, minor) prefer kAcceleratedFeatures >
  // kFamilyCompatibleFeatures > kNone regardless of input order.
  const TargetCudaComputeCapability sm100_base =
      TargetCudaComputeCapability::Blackwell();
  const TargetCudaComputeCapability sm100_family =
      TargetCudaComputeCapability::BlackwellFamily();
  const TargetCudaComputeCapability sm100_accel =
      TargetCudaComputeCapability::B200Accelerated();
  const std::vector<CompiledCudaArchitecture> ext_asc = {
      {sm100_base, /*includes_ptx=*/true},
      {sm100_family, /*includes_ptx=*/true},
      {sm100_accel, /*includes_ptx=*/true},
  };
  const std::vector<CompiledCudaArchitecture> ext_desc = {
      {sm100_accel, /*includes_ptx=*/true},
      {sm100_family, /*includes_ptx=*/true},
      {sm100_base, /*includes_ptx=*/true},
  };
  const DeviceCudaComputeCapability device_100(10, 0);
  const DeviceCudaComputeCapability device_103(10, 3);
  EXPECT_EQ(BestCompiledPtxFor(device_100, ext_asc), sm100_accel);
  EXPECT_EQ(BestCompiledPtxFor(device_100, ext_desc), sm100_accel);
  EXPECT_EQ(BestCompiledPtxFor(device_103, ext_asc), sm100_family);
  EXPECT_EQ(BestCompiledPtxFor(device_103, ext_desc), sm100_family);
  EXPECT_EQ(BestCompiledPtxFor(DeviceCudaComputeCapability(12, 0), ext_asc),
            sm100_base);
  EXPECT_EQ(BestCompiledPtxFor(DeviceCudaComputeCapability(12, 0), ext_desc),
            sm100_base);
}

TEST(CompiledCudaArchitecturesTest, BuildConfiguredArchitecturesAreConsistent) {
  constexpr bool kExpectCudaArchitectures =
      XLA_TEST_EXPECT_CUDA_ARCHITECTURES != 0;
  const absl::Span<const CompiledCudaArchitecture> archs =
      CompiledCudaArchitectures();
  if (kExpectCudaArchitectures) {
    EXPECT_THAT(archs, Not(IsEmpty()));
  } else {
    EXPECT_THAT(archs, IsEmpty());
  }
  EXPECT_THAT(
      archs,
      Each(AllOf(
          Field("compute_capability",
                &CompiledCudaArchitecture::compute_capability,
                Property("major_version",
                         &TargetCudaComputeCapability::major_version, Ge(3))),
          Truly([](const CompiledCudaArchitecture& arch) {
            return HasCompiledCubinFor(
                arch.compute_capability.device_capability());
          }),
          Truly([](const CompiledCudaArchitecture& arch) {
            const DeviceCudaComputeCapability device_cc =
                arch.compute_capability.device_capability();
            const std::optional<TargetCudaComputeCapability> ptx =
                BestCompiledPtxFor(device_cc);
            if (ptx.has_value()) {
              return ptx->CanRunPtxOn(device_cc);
            }
            return !arch.includes_ptx;
          }))));
}

}  // namespace
}  // namespace stream_executor::cuda
