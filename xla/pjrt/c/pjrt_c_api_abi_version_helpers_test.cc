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

#include "xla/pjrt/c/pjrt_c_api_abi_version_helpers.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_abi_version_extension.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/c/pjrt_c_api_wrapper_impl.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/proto/pjrt_abi_version.pb.h"

namespace pjrt {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

PJRT_Error* FakePluginTargetRuntimeAbiVersionError(
    PJRT_Plugin_TargetRuntimeAbiVersion_Args* /*args*/) {
  return StatusToPjRtError(absl::InvalidArgumentError("bad target topology"));
}

PJRT_Error* FakePluginTargetRuntimeAbiVersionNullOut(
    PJRT_Plugin_TargetRuntimeAbiVersion_Args* args) {
  args->abi_version = nullptr;
  return nullptr;
}

PJRT_Error* FakeRuntimeAbiVersionFromProto(
    PJRT_RuntimeAbiVersion_FromProto_Args* args) {
  args->abi_version = reinterpret_cast<PJRT_RuntimeAbiVersion*>(0x12345);
  return nullptr;
}

PJRT_Error* FakeExecutableAbiVersionFromProto(
    PJRT_ExecutableAbiVersion_FromProto_Args* args) {
  args->abi_version = reinterpret_cast<PJRT_ExecutableAbiVersion*>(0x6789A);
  return nullptr;
}

PJRT_Error* FakeRuntimeAbiVersionDestroy(
    PJRT_RuntimeAbiVersion_Destroy_Args* args) {
  return nullptr;
}

PJRT_Error* FakeExecutableAbiVersionDestroy(
    PJRT_ExecutableAbiVersion_Destroy_Args* args) {
  return nullptr;
}

TEST(PjRtCApiAbiVersionHelpersTest, ExtensionNull) {
  PJRT_Api c_api;
  c_api.struct_size = sizeof(PJRT_Api);
  c_api.extension_start = nullptr;

  xla::PjRtRuntimeAbiVersionProto runtime_proto;
  auto runtime_status = CApiRuntimeAbiVersionFromProto(runtime_proto, &c_api);
  // Fallback to nullptr check message.
  EXPECT_THAT(runtime_status,
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("not implemented in this PJRT plugin")));

  xla::PjRtExecutableAbiVersionProto executable_proto;
  auto executable_status =
      CApiExecutableAbiVersionFromProto(executable_proto, &c_api);
  // Fallback to nullptr check message.
  EXPECT_THAT(executable_status,
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("not implemented in this PJRT plugin")));

  EXPECT_THAT(CApiTargetRuntimeAbiVersion(&c_api),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("not implemented in this PJRT plugin")));
}

TEST(PjRtCApiAbiVersionHelpersTest, ExtensionTooSmall) {
  PJRT_AbiVersion_Extension extension;
  extension.base.struct_size = PJRT_STRUCT_SIZE(
      PJRT_AbiVersion_Extension, executable_abi_version_platform_id);
  extension.base.type = PJRT_Extension_Type::PJRT_Extension_Type_AbiVersion;
  extension.base.next = nullptr;

  PJRT_Api c_api;
  c_api.struct_size = sizeof(PJRT_Api);
  c_api.extension_start = &extension.base;

  xla::PjRtRuntimeAbiVersionProto runtime_proto;
  auto runtime_status = CApiRuntimeAbiVersionFromProto(runtime_proto, &c_api);
  EXPECT_THAT(
      runtime_status,
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("does not implement runtime_abi_version_from_proto")));

  xla::PjRtExecutableAbiVersionProto executable_proto;
  auto executable_status =
      CApiExecutableAbiVersionFromProto(executable_proto, &c_api);
  EXPECT_THAT(
      executable_status,
      StatusIs(
          absl::StatusCode::kUnimplemented,
          HasSubstr("does not implement executable_abi_version_from_proto")));
}

TEST(PjRtCApiAbiVersionHelpersTest, FunctionPointerNull) {
  PJRT_AbiVersion_Extension extension;
  extension.base.struct_size = PJRT_STRUCT_SIZE(
      PJRT_AbiVersion_Extension, executable_abi_version_from_proto);
  extension.base.type = PJRT_Extension_Type::PJRT_Extension_Type_AbiVersion;
  extension.base.next = nullptr;
  extension.runtime_abi_version_from_proto = nullptr;
  extension.executable_abi_version_from_proto = nullptr;

  PJRT_Api c_api;
  c_api.struct_size = sizeof(PJRT_Api);
  c_api.extension_start = &extension.base;

  xla::PjRtRuntimeAbiVersionProto runtime_proto;
  auto runtime_status = CApiRuntimeAbiVersionFromProto(runtime_proto, &c_api);
  EXPECT_THAT(
      runtime_status,
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("does not implement runtime_abi_version_from_proto")));

  xla::PjRtExecutableAbiVersionProto executable_proto;
  auto executable_status =
      CApiExecutableAbiVersionFromProto(executable_proto, &c_api);
  EXPECT_THAT(
      executable_status,
      StatusIs(
          absl::StatusCode::kUnimplemented,
          HasSubstr("does not implement executable_abi_version_from_proto")));
}

TEST(PjRtCApiAbiVersionHelpersTest, Success) {
  PJRT_AbiVersion_Extension extension;
  extension.base.struct_size = PJRT_STRUCT_SIZE(
      PJRT_AbiVersion_Extension, executable_abi_version_from_proto);
  extension.base.type = PJRT_Extension_Type::PJRT_Extension_Type_AbiVersion;
  extension.base.next = nullptr;
  extension.runtime_abi_version_destroy = FakeRuntimeAbiVersionDestroy;
  extension.executable_abi_version_destroy = FakeExecutableAbiVersionDestroy;
  extension.runtime_abi_version_from_proto = FakeRuntimeAbiVersionFromProto;
  extension.executable_abi_version_from_proto =
      FakeExecutableAbiVersionFromProto;

  PJRT_Api c_api;
  c_api.struct_size = sizeof(PJRT_Api);
  c_api.extension_start = &extension.base;

  xla::PjRtRuntimeAbiVersionProto runtime_proto;
  auto runtime_status = CApiRuntimeAbiVersionFromProto(runtime_proto, &c_api);
  EXPECT_TRUE(runtime_status.ok()) << runtime_status.status();

  xla::PjRtExecutableAbiVersionProto executable_proto;
  auto executable_status =
      CApiExecutableAbiVersionFromProto(executable_proto, &c_api);
  EXPECT_TRUE(executable_status.ok()) << executable_status.status();
}

TEST(PjRtCApiAbiVersionHelpersTest, TargetRuntimeAbiVersionNullApi) {
  EXPECT_THAT(CApiTargetRuntimeAbiVersion(/*c_api=*/nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("PJRT_Api is null")));
}

TEST(PjRtCApiAbiVersionHelpersTest, TargetRuntimeAbiVersionV1TooSmall) {
  PJRT_AbiVersion_Extension extension{};
  extension.base.struct_size = PJRT_STRUCT_SIZE(
      PJRT_AbiVersion_Extension, executable_abi_version_from_proto);
  extension.base.type = PJRT_Extension_Type::PJRT_Extension_Type_AbiVersion;
  extension.base.next = nullptr;

  PJRT_Api c_api{};
  c_api.struct_size = sizeof(PJRT_Api);
  c_api.extension_start = &extension.base;

  EXPECT_THAT(CApiTargetRuntimeAbiVersion(&c_api),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("does not implement "
                                 "plugin_target_runtime_abi_version")));
}

TEST(PjRtCApiAbiVersionHelpersTest, TargetRuntimeAbiVersionCallbackNull) {
  PJRT_AbiVersion_Extension extension{};
  extension.base.struct_size = PJRT_AbiVersion_Extension_STRUCT_SIZE;
  extension.base.type = PJRT_Extension_Type::PJRT_Extension_Type_AbiVersion;
  extension.base.next = nullptr;
  extension.plugin_target_runtime_abi_version = nullptr;

  PJRT_Api c_api{};
  c_api.struct_size = sizeof(PJRT_Api);
  c_api.extension_start = &extension.base;

  EXPECT_THAT(CApiTargetRuntimeAbiVersion(&c_api),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("does not implement "
                                 "plugin_target_runtime_abi_version")));
}

TEST(PjRtCApiAbiVersionHelpersTest, TargetRuntimeAbiVersionSuccessAndError) {
  static const PJRT_TopologyDescription* last_topology = nullptr;
  last_topology = reinterpret_cast<const PJRT_TopologyDescription*>(0x1);

  PJRT_AbiVersion_Extension extension{};
  extension.base.struct_size = PJRT_AbiVersion_Extension_STRUCT_SIZE;
  extension.base.type = PJRT_Extension_Type::PJRT_Extension_Type_AbiVersion;
  extension.base.next = nullptr;
  extension.plugin_target_runtime_abi_version =
      +[](PJRT_Plugin_TargetRuntimeAbiVersion_Args* args) -> PJRT_Error* {
    last_topology = args->topology;
    args->abi_version = reinterpret_cast<PJRT_RuntimeAbiVersion*>(0x54321);
    return nullptr;
  };

  PJRT_Api c_api{};
  c_api.struct_size = sizeof(PJRT_Api);
  c_api.extension_start = &extension.base;
  c_api.PJRT_Error_Destroy = pjrt::PJRT_Error_Destroy;
  c_api.PJRT_Error_Message = pjrt::PJRT_Error_Message;
  c_api.PJRT_Error_GetCode = pjrt::PJRT_Error_GetCode;
  c_api.PJRT_Error_ForEachPayload = pjrt::PJRT_Error_ForEachPayload;

  // Null runtime_abi_version_destroy is rejected before invoking the callback.
  EXPECT_THAT(CApiTargetRuntimeAbiVersion(&c_api),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("null runtime_abi_version_destroy")));

  extension.runtime_abi_version_destroy = FakeRuntimeAbiVersionDestroy;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtRuntimeAbiVersion> unscoped,
                       CApiTargetRuntimeAbiVersion(&c_api));
  EXPECT_NE(unscoped, nullptr);
  EXPECT_EQ(last_topology, nullptr);

  const auto* fake_topology =
      reinterpret_cast<const PJRT_TopologyDescription*>(0xABCDE);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtRuntimeAbiVersion> scoped,
                       CApiTargetRuntimeAbiVersion(&c_api, fake_topology));
  EXPECT_NE(scoped, nullptr);
  EXPECT_EQ(last_topology, fake_topology);

  extension.plugin_target_runtime_abi_version =
      FakePluginTargetRuntimeAbiVersionNullOut;
  EXPECT_THAT(
      CApiTargetRuntimeAbiVersion(&c_api, fake_topology),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("returned nullptr")));

  extension.plugin_target_runtime_abi_version =
      FakePluginTargetRuntimeAbiVersionError;
  EXPECT_THAT(CApiTargetRuntimeAbiVersion(&c_api, fake_topology),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("bad target topology")));
}

}  // namespace
}  // namespace pjrt
