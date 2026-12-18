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

#include "xla/backends/gpu/target_config/target_config.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>

#include "absl/status/status.h"
#include "google/protobuf/text_format.h"
#include "tsl/platform/path.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/status_matchers.h"

namespace xla::gpu {
namespace {

using ::testing::HasSubstr;
using ::tsl::testing::IsOk;
using ::tsl::testing::StatusIs;

struct GpuTargetConfigTestCase {
  std::string test_name;
  GpuModel gpu_model;
  bool expect_ok;
};

using GetGpuTargetConfigTest =
    ::testing::TestWithParam<GpuTargetConfigTestCase>;

TEST_P(GetGpuTargetConfigTest, TestProtoRetrieval) {
  const GpuTargetConfigTestCase& test_case = GetParam();
  auto config = GetGpuTargetConfig(test_case.gpu_model);

  if (test_case.expect_ok) {
    ASSERT_THAT(config, absl_testing::IsOk());
    EXPECT_TRUE(config->has_gpu_device_info());
    EXPECT_GT(config->gpu_device_info().threads_per_block_limit(), 0);
  } else {
    EXPECT_THAT(config,
                absl_testing::StatusIs(absl::StatusCode::kNotFound,
                                       HasSubstr("Embedded file not found")));
  }
}

INSTANTIATE_TEST_SUITE_P(
    GetGpuTargetConfigTests, GetGpuTargetConfigTest,
    ::testing::ValuesIn<GpuTargetConfigTestCase>({
        {"A100_PCIE_80", GpuModel::A100_PCIE_80, true},
        {"A100_SXM_40", GpuModel::A100_SXM_40, true},
        {"A100_SXM_80", GpuModel::A100_SXM_80, true},
        {"A6000", GpuModel::A6000, true},
        {"B200", GpuModel::B200, true},
        {"B200_MIG", GpuModel::B200_MIG, true},
        {"B300", GpuModel::B300, true},
        {"BMG_G21", GpuModel::BMG_G21, true},
        {"H100_PCIE", GpuModel::H100_PCIE, true},
        {"H100_SXM", GpuModel::H100_SXM, true},
        {"H100_SXM_MIG", GpuModel::H100_SXM_MIG, true},
        {"H200", GpuModel::H200, true},
        {"MI200", GpuModel::MI200, true},
        {"MI300", GpuModel::MI300, true},
        {"MI350", GpuModel::MI350, true},
        {"MI450", GpuModel::MI450, true},
        {"GFX1250_STRICT", GpuModel::GFX1250_STRICT, true},
        {"P100", GpuModel::P100, true},
        {"PVC", GpuModel::PVC, true},
        {"VR_NVL72", GpuModel::VR_NVL72, true},
        {"V100", GpuModel::V100, true},
        {"GB200", GpuModel::GB200, true},
        {"GB300", GpuModel::GB300, true},
        {"RTX6000PRO", GpuModel::RTX6000PRO, true},
    }),
    [](const ::testing::TestParamInfo<GetGpuTargetConfigTest::ParamType>&
           info) { return info.param.test_name; });

TEST(TargetConfigTest, CompareEqualFromSameProto) {
  stream_executor::GpuTargetConfigProto config_proto;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "platform"
        runtime_version { major: 12 }
        gpu_device_info { threads_per_block_limit: 5 }
        device_description_str: "foo"
      )pb",
      &config_proto));

  ASSERT_OK_AND_ASSIGN(auto config1, GpuTargetConfig::FromProto(config_proto));
  ASSERT_OK_AND_ASSIGN(auto config2, GpuTargetConfig::FromProto(config_proto));
  EXPECT_THAT(config1, ::testing::Eq(config2));
}

TEST(TargetConfigTest, MatchesTargetConfigMemoryBusWidth) {
  const struct {
    std::optional<int64_t> local_width;
    std::optional<int64_t> target_width;
    bool matches;
  } cases[] = {
      {std::nullopt, std::nullopt, true},
      {5120, std::nullopt, true},
      {0, std::nullopt, true},
      {std::nullopt, 5120, false},
      {std::nullopt, 0, false},
      {5120, 5120, true},
      {5120, 4096, false},
      {5120, 0, false},
      {0, 5120, false},
      {0, 0, true},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "local=" << ::testing::PrintToString(test_case.local_width)
                 << ", target="
                 << ::testing::PrintToString(test_case.target_width));
    ASSERT_OK_AND_ASSIGN(auto local, GpuTargetConfig::FromProto({}));
    local.device_description.set_memory_bus_width(test_case.local_width);
    auto target = local;
    target.device_description.set_memory_bus_width(test_case.target_width);
    const auto local_before = local;
    const auto target_before = target;

    EXPECT_EQ(local.MatchesTargetConfig(target), test_case.matches);
    EXPECT_EQ(local, local_before);
    EXPECT_EQ(target, target_before);
    EXPECT_EQ(local == target, test_case.local_width == test_case.target_width);
  }
}

TEST(TargetConfigTest, LegacyTargetStillRequiresOtherFieldsToMatch) {
  ASSERT_OK_AND_ASSIGN(auto local, GpuTargetConfig::FromProto({}));
  local.device_description.set_memory_bus_width(5120);
  local.device_description.set_core_count(80);
  local.platform_name = "CUDA";
  local.device_description_str = "test GPU";
  auto target = local;
  target.device_description.set_memory_bus_width(std::nullopt);
  ASSERT_TRUE(local.MatchesTargetConfig(target));

  target.device_description.set_core_count(81);
  EXPECT_FALSE(local.MatchesTargetConfig(target));
  target.device_description.set_core_count(80);
  target.platform_name = "ROCM";
  EXPECT_FALSE(local.MatchesTargetConfig(target));
  target.platform_name = "CUDA";
  target.device_description_str = "different GPU";
  EXPECT_FALSE(local.MatchesTargetConfig(target));
}

TEST(TargetConfigTest, MatchesTargetConfigLegacyDataCaches) {
  stream_executor::GpuTargetConfigProto legacy_proto;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "CUDA"
        device_description_str: "test GPU"
        gpu_device_info { core_count: 80 l2_cache_size: 52428800 }
      )pb",
      &legacy_proto));
  ASSERT_OK_AND_ASSIGN(auto legacy_target,
                       GpuTargetConfig::FromProto(legacy_proto));

  // Matches a live config with concrete L2 num_instances and missing
  // memory_bus_width on the legacy target.
  ASSERT_OK_AND_ASSIGN(auto local_cuda,
                       GpuTargetConfig::FromProto(legacy_proto));
  local_cuda.device_description.set_memory_bus_width(5120);
  ASSERT_OK(local_cuda.device_description.set_data_caches(
      {stream_executor::DataCacheInfo{/*level=*/2, 52428800,
                                      /*num_instances=*/1}}));
  const auto local_before = local_cuda;
  const auto target_before = legacy_target;
  EXPECT_TRUE(local_cuda.MatchesTargetConfig(legacy_target));
  EXPECT_FALSE(legacy_target.MatchesTargetConfig(local_cuda));
  EXPECT_NE(local_cuda, legacy_target);
  EXPECT_EQ(local_cuda, local_before);
  EXPECT_EQ(legacy_target, target_before);

  // Matches a multi-level cache hierarchy when L2 size matches.
  auto local_multi = local_cuda;
  ASSERT_OK(local_multi.device_description.set_data_caches({
      stream_executor::DataCacheInfo{/*level=*/1, 32768, /*num_instances=*/80},
      stream_executor::DataCacheInfo{/*level=*/2, 52428800,
                                     /*num_instances=*/8},
      stream_executor::DataCacheInfo{/*level=*/3, 268435456,
                                     /*num_instances=*/1},
  }));
  EXPECT_TRUE(local_multi.MatchesTargetConfig(legacy_target));

  // Fails when L2 size differs or local has no L2.
  auto local_diff_l2 = local_cuda;
  ASSERT_OK(local_diff_l2.device_description.set_data_caches(
      {stream_executor::DataCacheInfo{/*level=*/2, 41943040,
                                      /*num_instances=*/1}}));
  EXPECT_FALSE(local_diff_l2.MatchesTargetConfig(legacy_target));

  auto local_no_l2 = local_cuda;
  ASSERT_OK(local_no_l2.device_description.set_data_caches(
      {stream_executor::DataCacheInfo{/*level=*/1, 32768,
                                      /*num_instances=*/80}}));
  EXPECT_FALSE(local_no_l2.MatchesTargetConfig(legacy_target));

  // Explicit num_instances on target requires exact cache hierarchy match.
  auto modern_target = local_cuda;
  EXPECT_TRUE(local_cuda.MatchesTargetConfig(modern_target));
  EXPECT_FALSE(local_multi.MatchesTargetConfig(modern_target));
  EXPECT_FALSE(legacy_target.MatchesTargetConfig(modern_target));
}

TEST(TargetConfigTest, GetTargetConfigFromFile) {
  std::string filename =
      tsl::io::JoinPath(testing::TempDir(), "target_config.textproto");
  std::string proto_content = R"pb(
    platform_name: "platform"
    gpu_device_info { threads_per_block_limit: 5 }
  )pb";
  ASSERT_OK(
      tsl::WriteStringToFile(tsl::Env::Default(), filename, proto_content));

  ASSERT_OK_AND_ASSIGN(GpuTargetConfig config,
                       GetTargetConfigFromFile(filename));
  EXPECT_EQ(config.platform_name, "platform");
  EXPECT_EQ(config.device_description.threads_per_block_limit(), 5);
}

TEST(TargetConfigTest, FromProtoPreservesExplicitDeviceName) {
  stream_executor::GpuTargetConfigProto config_proto;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "CUDA"
        gpu_device_info { name: "NVIDIA B300 SXM6 AC" }
        device_description_str: "NVIDIA B300"
      )pb",
      &config_proto));

  ASSERT_OK_AND_ASSIGN(GpuTargetConfig config,
                       GpuTargetConfig::FromProto(config_proto));
  EXPECT_EQ(config.device_description.name(), "NVIDIA B300 SXM6 AC");
  EXPECT_EQ(config.device_description_str, "NVIDIA B300");

  stream_executor::GpuTargetConfigProto round_trip = config.ToProto();
  EXPECT_EQ(round_trip.gpu_device_info().name(), "NVIDIA B300 SXM6 AC");
  EXPECT_EQ(round_trip.device_description_str(), "NVIDIA B300");
}

TEST(TargetConfigTest, EmbeddedB300SpecPreservesGpuDeviceInfoName) {
  ASSERT_OK_AND_ASSIGN(stream_executor::GpuTargetConfigProto config_proto,
                       GetGpuTargetConfig(GpuModel::B300));
  ASSERT_FALSE(config_proto.gpu_device_info().name().empty());
  ASSERT_NE(config_proto.gpu_device_info().name(), "<undefined>");

  ASSERT_OK_AND_ASSIGN(GpuTargetConfig config,
                       GpuTargetConfig::FromProto(config_proto));
  EXPECT_EQ(config.device_description.name(),
            config_proto.gpu_device_info().name());
  EXPECT_EQ(config.device_description_str,
            config_proto.device_description_str());
}

TEST(TargetConfigTest, FromProtoFallsBackToDeviceDescriptionStrWhenNameEmpty) {
  stream_executor::GpuTargetConfigProto config_proto;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "CUDA"
        gpu_device_info { threads_per_block_limit: 1024 }
        device_description_str: "NVIDIA A100 80GB PCIe"
      )pb",
      &config_proto));

  ASSERT_OK_AND_ASSIGN(GpuTargetConfig config,
                       GpuTargetConfig::FromProto(config_proto));
  EXPECT_EQ(config.device_description.name(), "NVIDIA A100 80GB PCIe");
  EXPECT_EQ(config.device_description_str, "NVIDIA A100 80GB PCIe");
}

TEST(TargetConfigTest,
     FromProtoFallsBackToDeviceDescriptionStrWhenNameUndefined) {
  stream_executor::GpuTargetConfigProto config_proto;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(
      R"pb(
        platform_name: "CUDA"
        gpu_device_info { name: "<undefined>" }
        device_description_str: "NVIDIA H100 80GB HBM3"
      )pb",
      &config_proto));

  ASSERT_OK_AND_ASSIGN(GpuTargetConfig config,
                       GpuTargetConfig::FromProto(config_proto));
  EXPECT_EQ(config.device_description.name(), "NVIDIA H100 80GB HBM3");
  EXPECT_EQ(config.device_description_str, "NVIDIA H100 80GB HBM3");
}

}  // namespace
}  // namespace xla::gpu
