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

#include "xla/pjrt/extensions/abi_version/abi_version_extension.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_abi_version_extension.h"
#include "xla/pjrt/c/pjrt_c_api_wrapper_impl.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/proto/pjrt_abi_version.pb.h"

namespace pjrt {
namespace {

TEST(CommonRuntimeAbiVersionFromProtoTest, FailsOnInvalidStructSize) {
  PJRT_RuntimeAbiVersion_FromProto_Args args{};
  args.struct_size = 1;
  args.serialized_proto = "";
  args.serialized_proto_size = 0;

  const auto from_proto = [](const xla::PjRtRuntimeAbiVersionProto& proto)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> {
    return absl::UnimplementedError("Not implemented");
  };

  PJRT_Error* error = CommonRuntimeAbiVersionFromProto(from_proto, &args);
  ASSERT_NE(error, nullptr);
  absl::Cleanup cleanup_error = [&] {
    PJRT_Error_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.error = error;
    pjrt::PJRT_Error_Destroy(&destroy_args);
  };

  PJRT_Error_GetCode_Args get_code_args{};
  get_code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  get_code_args.error = error;
  EXPECT_EQ(pjrt::PJRT_Error_GetCode(&get_code_args), nullptr);
  EXPECT_EQ(get_code_args.code, PJRT_Error_Code_INVALID_ARGUMENT);
}

TEST(CommonRuntimeAbiVersionFromProtoTest, FailsOnInvalidProto) {
  PJRT_RuntimeAbiVersion_FromProto_Args args{};
  args.struct_size = PJRT_RuntimeAbiVersion_FromProto_Args_STRUCT_SIZE;
  args.serialized_proto = "\0";
  args.serialized_proto_size = 1;

  const auto from_proto = [](const xla::PjRtRuntimeAbiVersionProto& proto)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> {
    return absl::UnimplementedError("Not implemented");
  };

  PJRT_Error* error = CommonRuntimeAbiVersionFromProto(from_proto, &args);
  ASSERT_NE(error, nullptr);
  absl::Cleanup cleanup_error = [&] {
    PJRT_Error_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.error = error;
    pjrt::PJRT_Error_Destroy(&destroy_args);
  };

  PJRT_Error_GetCode_Args get_code_args{};
  get_code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  get_code_args.error = error;
  EXPECT_EQ(pjrt::PJRT_Error_GetCode(&get_code_args), nullptr);
  EXPECT_EQ(get_code_args.code, PJRT_Error_Code_INVALID_ARGUMENT);
}

TEST(CommonRuntimeAbiVersionFromProtoTest, CallsFromProtoFactoryFunction) {
  PJRT_RuntimeAbiVersion_FromProto_Args args{};
  args.struct_size = PJRT_RuntimeAbiVersion_FromProto_Args_STRUCT_SIZE;

  xla::PjRtRuntimeAbiVersionProto proto;
  std::string serialized = proto.SerializeAsString();
  args.serialized_proto = serialized.c_str();
  args.serialized_proto_size = serialized.size();

  const auto from_proto = [](const xla::PjRtRuntimeAbiVersionProto& proto)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> {
    return absl::UnimplementedError("Not implemented");
  };

  PJRT_Error* error = CommonRuntimeAbiVersionFromProto(from_proto, &args);
  ASSERT_NE(error, nullptr);
  absl::Cleanup cleanup_error = [&] {
    PJRT_Error_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.error = error;
    pjrt::PJRT_Error_Destroy(&destroy_args);
  };

  PJRT_Error_GetCode_Args get_code_args{};
  get_code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  get_code_args.error = error;
  EXPECT_EQ(pjrt::PJRT_Error_GetCode(&get_code_args), nullptr);
  EXPECT_EQ(get_code_args.code, PJRT_Error_Code_UNIMPLEMENTED);
}

TEST(CommonExecutableAbiVersionFromProtoTest, FailsOnInvalidStructSize) {
  PJRT_ExecutableAbiVersion_FromProto_Args args{};
  args.struct_size = 1;
  args.serialized_proto = "";
  args.serialized_proto_size = 0;

  const auto from_proto = [](const xla::PjRtExecutableAbiVersionProto& proto)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtExecutableAbiVersion>> {
    return absl::UnimplementedError("Not implemented");
  };

  PJRT_Error* error = CommonExecutableAbiVersionFromProto(from_proto, &args);
  ASSERT_NE(error, nullptr);
  absl::Cleanup cleanup_error = [&] {
    PJRT_Error_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.error = error;
    pjrt::PJRT_Error_Destroy(&destroy_args);
  };

  PJRT_Error_GetCode_Args get_code_args{};
  get_code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  get_code_args.error = error;
  EXPECT_EQ(pjrt::PJRT_Error_GetCode(&get_code_args), nullptr);
  EXPECT_EQ(get_code_args.code, PJRT_Error_Code_INVALID_ARGUMENT);
}

TEST(CommonExecutableAbiVersionFromProtoTest, FailsOnInvalidProto) {
  PJRT_ExecutableAbiVersion_FromProto_Args args{};
  args.struct_size = PJRT_ExecutableAbiVersion_FromProto_Args_STRUCT_SIZE;
  args.serialized_proto = "\0";
  args.serialized_proto_size = 1;

  const auto from_proto = [](const xla::PjRtExecutableAbiVersionProto& proto)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtExecutableAbiVersion>> {
    return absl::UnimplementedError("Not implemented");
  };

  PJRT_Error* error = CommonExecutableAbiVersionFromProto(from_proto, &args);
  ASSERT_NE(error, nullptr);
  absl::Cleanup cleanup_error = [&] {
    PJRT_Error_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.error = error;
    pjrt::PJRT_Error_Destroy(&destroy_args);
  };

  PJRT_Error_GetCode_Args get_code_args{};
  get_code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  get_code_args.error = error;
  EXPECT_EQ(pjrt::PJRT_Error_GetCode(&get_code_args), nullptr);
  EXPECT_EQ(get_code_args.code, PJRT_Error_Code_INVALID_ARGUMENT);
}

TEST(CommonExecutableAbiVersionFromProtoTest, CallsFromProtoFactoryFunction) {
  PJRT_ExecutableAbiVersion_FromProto_Args args{};
  args.struct_size = PJRT_ExecutableAbiVersion_FromProto_Args_STRUCT_SIZE;

  xla::PjRtExecutableAbiVersionProto proto;
  std::string serialized = proto.SerializeAsString();
  args.serialized_proto = serialized.c_str();
  args.serialized_proto_size = serialized.size();

  const auto from_proto = [](const xla::PjRtExecutableAbiVersionProto& proto)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtExecutableAbiVersion>> {
    return absl::UnimplementedError("Not implemented");
  };

  PJRT_Error* error = CommonExecutableAbiVersionFromProto(from_proto, &args);
  ASSERT_NE(error, nullptr);
  absl::Cleanup cleanup_error = [&] {
    PJRT_Error_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.error = error;
    pjrt::PJRT_Error_Destroy(&destroy_args);
  };

  PJRT_Error_GetCode_Args get_code_args{};
  get_code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  get_code_args.error = error;
  EXPECT_EQ(pjrt::PJRT_Error_GetCode(&get_code_args), nullptr);
  EXPECT_EQ(get_code_args.code, PJRT_Error_Code_UNIMPLEMENTED);
}

class FakeRuntimeAbiVersion : public xla::PjRtRuntimeAbiVersion {
 public:
  explicit FakeRuntimeAbiVersion(xla::PjRtPlatformId platform_id)
      : platform_id_(platform_id) {}

  absl::Status IsCompatibleWith(
      const xla::PjRtRuntimeAbiVersion&) const override {
    return absl::OkStatus();
  }
  absl::Status IsCompatibleWith(
      const xla::PjRtExecutableAbiVersion&) const override {
    return absl::OkStatus();
  }
  absl::StatusOr<xla::PjRtRuntimeAbiVersionProto> ToProto() const override {
    xla::PjRtRuntimeAbiVersionProto proto;
    proto.set_platform(platform_id_);
    return proto;
  }
  xla::PjRtPlatformId platform_id() const override { return platform_id_; }

 private:
  xla::PjRtPlatformId platform_id_;
};

TEST(CommonPluginTargetRuntimeAbiVersionTest, FailsOnInvalidStructSize) {
  PJRT_Plugin_TargetRuntimeAbiVersion_Args args{};
  args.struct_size = 1;

  const auto factory = [](const xla::PjRtTopologyDescription*)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> {
    return absl::UnimplementedError("Not implemented");
  };

  PJRT_Error* error = CommonPluginTargetRuntimeAbiVersion(factory, &args);
  ASSERT_NE(error, nullptr);
  absl::Cleanup cleanup_error = [&] {
    PJRT_Error_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.error = error;
    pjrt::PJRT_Error_Destroy(&destroy_args);
  };

  PJRT_Error_GetCode_Args get_code_args{};
  get_code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  get_code_args.error = error;
  EXPECT_EQ(pjrt::PJRT_Error_GetCode(&get_code_args), nullptr);
  EXPECT_EQ(get_code_args.code, PJRT_Error_Code_INVALID_ARGUMENT);
}

TEST(CommonPluginTargetRuntimeAbiVersionTest, FailsOnNullUnderlyingTopology) {
  PJRT_TopologyDescription c_topology{};
  c_topology.topology = nullptr;

  PJRT_Plugin_TargetRuntimeAbiVersion_Args args{};
  args.struct_size = PJRT_Plugin_TargetRuntimeAbiVersion_Args_STRUCT_SIZE;
  args.topology = &c_topology;

  const auto factory = [](const xla::PjRtTopologyDescription*)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> {
    return std::make_unique<FakeRuntimeAbiVersion>(42);
  };

  PJRT_Error* error = CommonPluginTargetRuntimeAbiVersion(factory, &args);
  ASSERT_NE(error, nullptr);
  absl::Cleanup cleanup_error = [&] {
    PJRT_Error_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.error = error;
    pjrt::PJRT_Error_Destroy(&destroy_args);
  };

  PJRT_Error_GetCode_Args get_code_args{};
  get_code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  get_code_args.error = error;
  EXPECT_EQ(pjrt::PJRT_Error_GetCode(&get_code_args), nullptr);
  EXPECT_EQ(get_code_args.code, PJRT_Error_Code_INVALID_ARGUMENT);
}

TEST(CommonPluginTargetRuntimeAbiVersionTest, PropagatesFactoryError) {
  PJRT_Plugin_TargetRuntimeAbiVersion_Args args{};
  args.struct_size = PJRT_Plugin_TargetRuntimeAbiVersion_Args_STRUCT_SIZE;
  args.topology = nullptr;

  const auto factory = [](const xla::PjRtTopologyDescription*)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> {
    return absl::FailedPreconditionError("target unavailable");
  };

  PJRT_Error* error = CommonPluginTargetRuntimeAbiVersion(factory, &args);
  ASSERT_NE(error, nullptr);
  absl::Cleanup cleanup_error = [&] {
    PJRT_Error_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.error = error;
    pjrt::PJRT_Error_Destroy(&destroy_args);
  };

  PJRT_Error_GetCode_Args get_code_args{};
  get_code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  get_code_args.error = error;
  EXPECT_EQ(pjrt::PJRT_Error_GetCode(&get_code_args), nullptr);
  EXPECT_EQ(get_code_args.code, PJRT_Error_Code_FAILED_PRECONDITION);
}

TEST(CommonPluginTargetRuntimeAbiVersionTest, FailsOnNullArgs) {
  const auto factory = [](const xla::PjRtTopologyDescription*)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> {
    return std::make_unique<FakeRuntimeAbiVersion>(42);
  };

  PJRT_Error* error =
      CommonPluginTargetRuntimeAbiVersion(factory, /*args=*/nullptr);
  ASSERT_NE(error, nullptr);
  absl::Cleanup cleanup_error = [&] {
    PJRT_Error_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.error = error;
    pjrt::PJRT_Error_Destroy(&destroy_args);
  };

  PJRT_Error_GetCode_Args get_code_args{};
  get_code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  get_code_args.error = error;
  EXPECT_EQ(pjrt::PJRT_Error_GetCode(&get_code_args), nullptr);
  EXPECT_EQ(get_code_args.code, PJRT_Error_Code_INVALID_ARGUMENT);
}

TEST(CommonPluginTargetRuntimeAbiVersionTest, FailsOnNullFactoryResult) {
  PJRT_Plugin_TargetRuntimeAbiVersion_Args args{};
  args.struct_size = PJRT_Plugin_TargetRuntimeAbiVersion_Args_STRUCT_SIZE;
  args.topology = nullptr;
  args.abi_version = nullptr;

  const auto factory = [](const xla::PjRtTopologyDescription*)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> {
    return std::unique_ptr<xla::PjRtRuntimeAbiVersion>(nullptr);
  };

  PJRT_Error* error = CommonPluginTargetRuntimeAbiVersion(factory, &args);
  ASSERT_NE(error, nullptr);
  EXPECT_EQ(args.abi_version, nullptr);
  absl::Cleanup cleanup_error = [&] {
    PJRT_Error_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    destroy_args.error = error;
    pjrt::PJRT_Error_Destroy(&destroy_args);
  };

  PJRT_Error_GetCode_Args get_code_args{};
  get_code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
  get_code_args.error = error;
  EXPECT_EQ(pjrt::PJRT_Error_GetCode(&get_code_args), nullptr);
  EXPECT_EQ(get_code_args.code, PJRT_Error_Code_INTERNAL);
}

TEST(CommonPluginTargetRuntimeAbiVersionTest,
     ForwardsNullAndNonNullTopologyAndWrapsResult) {
  PJRT_AbiVersion_Extension extension =
      CreateAbiVersionExtension(/*runtime_abi_version_from_proto=*/nullptr,
                                /*executable_abi_version_from_proto=*/nullptr);
  EXPECT_EQ(extension.base.struct_size, PJRT_AbiVersion_Extension_STRUCT_SIZE);
  EXPECT_EQ(extension.plugin_target_runtime_abi_version, nullptr);

  const xla::PjRtTopologyDescription* observed_topology = nullptr;
  auto factory = [&](const xla::PjRtTopologyDescription* topology)
      -> absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> {
    observed_topology = topology;
    return std::make_unique<FakeRuntimeAbiVersion>(topology == nullptr ? 10
                                                                       : 20);
  };

  // Null topology path.
  PJRT_Plugin_TargetRuntimeAbiVersion_Args null_args{};
  null_args.struct_size = PJRT_Plugin_TargetRuntimeAbiVersion_Args_STRUCT_SIZE;
  null_args.topology = nullptr;
  ASSERT_EQ(CommonPluginTargetRuntimeAbiVersion(factory, &null_args), nullptr);
  ASSERT_NE(null_args.abi_version, nullptr);
  EXPECT_EQ(observed_topology, nullptr);
  {
    PJRT_RuntimeAbiVersion_PlatformId_Args pid_args{};
    pid_args.struct_size = PJRT_RuntimeAbiVersion_PlatformId_Args_STRUCT_SIZE;
    pid_args.abi_version = null_args.abi_version;
    ASSERT_EQ(extension.runtime_abi_version_platform_id(&pid_args), nullptr);
    EXPECT_EQ(pid_args.platform_id, 10);

    PJRT_RuntimeAbiVersion_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_RuntimeAbiVersion_Destroy_Args_STRUCT_SIZE;
    destroy_args.abi_version = null_args.abi_version;
    EXPECT_EQ(extension.runtime_abi_version_destroy(&destroy_args), nullptr);
  }

  // Non-null topology path.
  const auto* fake_topology =
      reinterpret_cast<const xla::PjRtTopologyDescription*>(0x12340);
  PJRT_TopologyDescription c_topology{};
  c_topology.topology = fake_topology;

  PJRT_Plugin_TargetRuntimeAbiVersion_Args topo_args{};
  topo_args.struct_size = PJRT_Plugin_TargetRuntimeAbiVersion_Args_STRUCT_SIZE;
  topo_args.topology = &c_topology;
  ASSERT_EQ(CommonPluginTargetRuntimeAbiVersion(factory, &topo_args), nullptr);
  ASSERT_NE(topo_args.abi_version, nullptr);
  EXPECT_EQ(observed_topology, fake_topology);
  {
    PJRT_RuntimeAbiVersion_PlatformId_Args pid_args{};
    pid_args.struct_size = PJRT_RuntimeAbiVersion_PlatformId_Args_STRUCT_SIZE;
    pid_args.abi_version = topo_args.abi_version;
    ASSERT_EQ(extension.runtime_abi_version_platform_id(&pid_args), nullptr);
    EXPECT_EQ(pid_args.platform_id, 20);

    PJRT_RuntimeAbiVersion_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_RuntimeAbiVersion_Destroy_Args_STRUCT_SIZE;
    destroy_args.abi_version = topo_args.abi_version;
    EXPECT_EQ(extension.runtime_abi_version_destroy(&destroy_args), nullptr);
  }
}

TEST(CreateAbiVersionExtensionTest, WiresCustomTargetRuntimeAbiCallback) {
  PJRT_Plugin_TargetRuntimeAbiVersion* callback =
      +[](PJRT_Plugin_TargetRuntimeAbiVersion_Args*) -> PJRT_Error* {
    return nullptr;
  };
  PJRT_AbiVersion_Extension extension = CreateAbiVersionExtension(
      /*runtime_abi_version_from_proto=*/nullptr,
      /*executable_abi_version_from_proto=*/nullptr, /*next=*/nullptr,
      callback);
  EXPECT_EQ(extension.base.struct_size, PJRT_AbiVersion_Extension_STRUCT_SIZE);
  EXPECT_EQ(extension.plugin_target_runtime_abi_version, callback);
}

}  // namespace
}  // namespace pjrt
