/* Copyright 2023 The OpenXLA Authors.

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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/compiler.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/platform_util.h"
#include "xla/service/symbol_repository.h"
#include "xla/service/xla_compile_result.pb.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/tools/xla_compile_lib.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla.pb.h"
#include "tsl/platform/path.h"

namespace xla {
namespace {

using ::testing::IsEmpty;
using ::testing::Not;

absl::StatusOr<Compiler::GpuTargetConfig> GetGpuTargetConfig() {
  const std::string spec_file = [&] {
    const std::string platform_name =
        PlatformUtil::CanonicalPlatformName("gpu").value_or("");
    if (platform_name == "rocm") {
      return "mi200.txtpb";
    }
    if (platform_name == "sycl") {
      return "bmg_g21.txtpb";
    }
    return "h100_sxm.txtpb";
  }();
  const std::string target_config_path =
      tsl::io::JoinPath(tsl::testing::XlaSrcRoot(),
                        "backends/gpu/target_config/specs", spec_file);
  stream_executor::GpuTargetConfigProto target_config_proto;
  ABSL_RETURN_IF_ERROR(tsl::ReadTextProto(
      tsl::Env::Default(), target_config_path, &target_config_proto));
  return Compiler::GpuTargetConfig::FromProto(target_config_proto);
}

class XlaDevicelessCompileLibTest : public testing::TestWithParam<bool> {};

TEST_F(XlaDevicelessCompileLibTest, CompilesForGpuWithoutDevice) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnUnverifiedModule(R"hlo(
    HloModule module
    ENTRY entry_computation {
      a = f32[2,10] parameter(0)
      b = bf16[10,2] parameter(1)
      b_f32 = f32[10,2] convert(b)
      ROOT dot = f32[2,2] dot(a, b_f32), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    })hlo"));

  TF_ASSERT_OK_AND_ASSIGN(gpu::GpuTargetConfig target_config,
                          GetGpuTargetConfig());

  CompilationResult result;
  ASSERT_THAT(
      CompileExecutable(std::move(module), BackendType::kGpu, target_config,
                        /*cpu_target_config=*/std::nullopt,
                        /*num_partitions=*/1, /*num_replicas=*/1, result),
      absl_testing::IsOkAndHolds(Not(IsEmpty())));
  EXPECT_TRUE(result.has_hlo_module()) << result.DebugString();
}

TEST_F(XlaDevicelessCompileLibTest, CompilesWithModuleConfig) {
  std::string hlo_string = R"hlo(
    HloModule module
    ENTRY entry_computation {
      p = f32[2,2] parameter(0)
      zero = f32[2,2] constant(0)
      ROOT add = f32[2,2] add(p, zero)
    })hlo";

  std::string tmp_dir = tsl::testing::TmpDir();
  std::string hlo_path = tsl::io::JoinPath(tmp_dir, "module.hlo");
  ASSERT_THAT(tsl::WriteStringToFile(tsl::Env::Default(), hlo_path, hlo_string),
              absl_testing::IsOk());

  HloModuleConfigProto config_proto;
  config_proto.mutable_debug_options()->add_xla_disable_hlo_passes(
      "priority-fusion");
  config_proto.mutable_debug_options()->add_xla_disable_hlo_passes(
      "multi_output_fusion");
  std::string config_path = tsl::io::JoinPath(tmp_dir, "config.txtpb");
  ASSERT_THAT(
      tsl::WriteTextProto(tsl::Env::Default(), config_path, config_proto),
      absl_testing::IsOk());

  ASSERT_OK_AND_ASSIGN(gpu::GpuTargetConfig target_config,
                       GetGpuTargetConfig());
  std::string target_config_path =
      tsl::io::JoinPath(tmp_dir, "gpu_target_config_2.txtpb");
  ASSERT_THAT(tsl::WriteTextProto(tsl::Env::Default(), target_config_path,
                                  target_config.ToProto()),
              absl_testing::IsOk());

  XlaCompileOptions options;
  options.module_path = hlo_path;
  options.module_config_path = config_path;
  options.platform = "gpu";
  options.gpu_options.gpu_target_config_path = target_config_path;
  options.result_output_file = tsl::io::JoinPath(tmp_dir, "result_disabled.pb");

  ASSERT_THAT(XlaCompileMain(options), absl_testing::IsOk());

  std::string result_str;
  ASSERT_THAT(tsl::ReadFileToString(tsl::Env::Default(),
                                    options.result_output_file, &result_str),
              absl_testing::IsOk());
  CompilationResult result;
  ASSERT_TRUE(result.ParseFromString(result_str));
  ASSERT_TRUE(result.has_hlo_module());

  ASSERT_OK_AND_ASSIGN(
      ProgramShape shape,
      ProgramShape::FromProto(result.hlo_module().host_program_shape()));
  HloModuleConfig config(shape);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> out_module,
                       HloModule::CreateFromProto(result.hlo_module(), config));
  const HloInstruction* root =
      out_module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kCopy);
}

void ExpectSizes(const absl::StatusOr<DevicelessGpuTopologySizes>& sizes,
                 int32_t num_hosts_per_partition,
                 int32_t num_devices_per_host) {
  ASSERT_THAT(sizes, absl_testing::IsOk());
  EXPECT_EQ(sizes->num_hosts_per_partition, num_hosts_per_partition);
  EXPECT_EQ(sizes->num_devices_per_host, num_devices_per_host);
}

TEST(DevicelessGpuTopologySizesTest, UnsetPutsAllDevicesOnOneHost) {
  ExpectSizes(GetDevicelessGpuTopologySizes(/*num_partitions=*/16,
                                            /*num_replicas=*/1,
                                            /*devices_per_host=*/std::nullopt),
              /*num_hosts_per_partition=*/1, /*num_devices_per_host=*/16);
  ExpectSizes(GetDevicelessGpuTopologySizes(2, 4, std::nullopt), 1, 8);
}

TEST(DevicelessGpuTopologySizesTest, NonPositiveCountsAreTreatedAsOne) {
  ExpectSizes(GetDevicelessGpuTopologySizes(0, 0, std::nullopt), 1, 1);
  ExpectSizes(GetDevicelessGpuTopologySizes(-1, 4, std::nullopt), 1, 4);
}

TEST(DevicelessGpuTopologySizesTest, NonPositiveDevicesPerHostIsAnError) {
  EXPECT_THAT(GetDevicelessGpuTopologySizes(16, 1, 0),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(GetDevicelessGpuTopologySizes(16, 1, -8),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(DevicelessGpuTopologySizesTest, SpmdPartitionsUseGivenDevicesPerHost) {
  // A multi-node SPMD job: 16 partitions, one replica, 8 GPUs per node.
  ExpectSizes(GetDevicelessGpuTopologySizes(16, 1, 8), 1, 8);
}

TEST(DevicelessGpuTopologySizesTest, ReplicasSpanHostsLikeJit) {
  ExpectSizes(GetDevicelessGpuTopologySizes(1, 16, 8), 2, 8);
  ExpectSizes(GetDevicelessGpuTopologySizes(1, 12, 8), 2, 8);
  ExpectSizes(GetDevicelessGpuTopologySizes(2, 8, 8), 1, 8);
  ExpectSizes(GetDevicelessGpuTopologySizes(1, 4, 8), 1, 8);
}

constexpr absl::string_view kAllReduceAcross16Partitions = R"hlo(
    HloModule module, num_partitions=16

    add {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT add = f32[] add(x, y)
    }

    ENTRY entry_computation {
      p = f32[1024] parameter(0)
      ROOT ar = f32[1024] all-reduce(p), channel_id=1,
        replica_groups={{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}},
        use_global_device_ids=true, to_apply=add
    })hlo";

class DevicesPerHostCompileTest
    : public testing::TestWithParam<std::optional<int32_t>> {};

TEST_P(DevicesPerHostCompileTest, CompilesMultiHostAllReduceWithoutDevice) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnUnverifiedModule(kAllReduceAcross16Partitions));
  TF_ASSERT_OK_AND_ASSIGN(gpu::GpuTargetConfig target_config,
                          GetGpuTargetConfig());

  CompilationResult result;
  ASSERT_THAT(
      CompileExecutable(std::move(module), BackendType::kGpu, target_config,
                        /*cpu_target_config=*/std::nullopt,
                        /*num_partitions=*/16, /*num_replicas=*/1, result,
                        /*target_platform_version=*/"",
                        /*use_attached_device=*/false,
                        /*cpu_sanitizer_options=*/{},
                        /*devices_per_host=*/GetParam()),
      absl_testing::IsOkAndHolds(Not(IsEmpty())));
  ASSERT_TRUE(result.has_hlo_module()) << result.DebugString();
  bool has_all_reduce = false;
  for (const HloComputationProto& computation :
       result.hlo_module().computations()) {
    for (const HloInstructionProto& instruction : computation.instructions()) {
      has_all_reduce |= absl::StartsWith(instruction.opcode(), "all-reduce");
    }
  }
  EXPECT_TRUE(has_all_reduce) << result.hlo_module().DebugString();
}

TEST(DevicesPerHostCompileErrorTest, RejectsNonPositiveDevicesPerHost) {
  TF_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnUnverifiedModule(kAllReduceAcross16Partitions));
  TF_ASSERT_OK_AND_ASSIGN(gpu::GpuTargetConfig target_config,
                          GetGpuTargetConfig());

  CompilationResult result;
  EXPECT_THAT(
      CompileExecutable(std::move(module), BackendType::kGpu, target_config,
                        /*cpu_target_config=*/std::nullopt,
                        /*num_partitions=*/16, /*num_replicas=*/1, result,
                        /*target_platform_version=*/"",
                        /*use_attached_device=*/false,
                        /*cpu_sanitizer_options=*/{},
                        /*devices_per_host=*/0),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

INSTANTIATE_TEST_SUITE_P(DevicesPerHost, DevicesPerHostCompileTest,
                         testing::Values(std::nullopt, 4, 8, 16));

TEST(XlaCompileMainDevicesPerHostTest, PassesFlagThroughToCompile) {
  std::string tmp_dir = tsl::testing::TmpDir();
  std::string hlo_path = tsl::io::JoinPath(tmp_dir, "multi_host.hlo");
  ASSERT_THAT(tsl::WriteStringToFile(tsl::Env::Default(), hlo_path,
                                     kAllReduceAcross16Partitions),
              absl_testing::IsOk());

  ASSERT_OK_AND_ASSIGN(gpu::GpuTargetConfig target_config,
                       GetGpuTargetConfig());
  std::string target_config_path =
      tsl::io::JoinPath(tmp_dir, "multi_host_target_config.txtpb");
  ASSERT_THAT(tsl::WriteTextProto(tsl::Env::Default(), target_config_path,
                                  target_config.ToProto()),
              absl_testing::IsOk());

  XlaCompileOptions options;
  options.module_path = hlo_path;
  options.platform = "gpu";
  options.num_partitions = 16;
  options.gpu_options.gpu_target_config_path = target_config_path;
  options.gpu_options.num_devices_per_host = 8;
  options.output_file = tsl::io::JoinPath(tmp_dir, "multi_host.executable");
  options.result_output_file =
      tsl::io::JoinPath(tmp_dir, "multi_host_result.pb");

  ASSERT_THAT(XlaCompileMain(options), absl_testing::IsOk());

  std::string executable;
  ASSERT_THAT(tsl::ReadFileToString(tsl::Env::Default(), options.output_file,
                                    &executable),
              absl_testing::IsOk());
  EXPECT_THAT(executable, Not(IsEmpty()));
}

}  // namespace
}  // namespace xla
