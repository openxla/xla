/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#include "xla/backends/gpu/thunk_emitter/triton_call.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::gpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

// Builds a minimal __gpu$xla.gpu.triton backend config dictionary, optionally
// appending an extra attribute (e.g. serialized_metadata).
std::string BackendConfig(const std::string& extra_attrs) {
  std::string config =
      R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = 4 : i32, )"
      R"(grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32)";
  if (!extra_attrs.empty()) {
    config += ", " + extra_attrs;
  }
  config += '}';
  return config;
}

TEST(TritonCallTest, ParseValidConfiguration) {
  mlir::MLIRContext ctx;
  ASSERT_OK_AND_ASSIGN(
      TritonCall call,
      TritonCall::Parse(
          BackendConfig(
              R"(global_scratch_memory_size = 64 : i64, is_tma_allowed = true, )"
              R"(zeroed_outputs = [0 : i32, 2 : i64], )"
              R"(serialized_metadata = "{\"waves_per_eu\": 2}")"),
          &ctx));
  EXPECT_EQ(call.name, "k");
  EXPECT_EQ(call.ir, "");
  EXPECT_EQ(call.num_stages, 1);
  EXPECT_EQ(call.num_warps, 4);
  EXPECT_EQ(call.grid_x, 1);
  EXPECT_EQ(call.grid_y, 1);
  EXPECT_EQ(call.grid_z, 1);
  EXPECT_EQ(call.global_scratch_memory_size, 64);
  EXPECT_TRUE(call.is_tma_allowed);
  EXPECT_THAT(call.zeroed_outputs, ElementsAre(0, 2));
  EXPECT_EQ(call.waves_per_eu, 2);
}

TEST(TritonCallTest, WavesPerEuDefaultsToZeroWhenAbsent) {
  mlir::MLIRContext ctx;
  ASSERT_OK_AND_ASSIGN(
      TritonCall call,
      TritonCall::Parse(BackendConfig(/*extra_attrs=*/""), &ctx));
  EXPECT_EQ(call.waves_per_eu, 0);
}

TEST(TritonCallTest, WavesPerEuParsedFromSerializedMetadataStringValue) {
  mlir::MLIRContext ctx;
  ASSERT_OK_AND_ASSIGN(
      TritonCall call,
      TritonCall::Parse(
          BackendConfig(R"(serialized_metadata = "{\"waves_per_eu\": \"2\"}")"),
          &ctx));
  EXPECT_EQ(call.waves_per_eu, 2);
}

TEST(TritonCallTest, WavesPerEuParsedFromSerializedMetadataNumberValue) {
  mlir::MLIRContext ctx;
  ASSERT_OK_AND_ASSIGN(
      TritonCall call,
      TritonCall::Parse(
          BackendConfig(R"(serialized_metadata = "{\"waves_per_eu\": 3}")"),
          &ctx));
  EXPECT_EQ(call.waves_per_eu, 3);
}

TEST(TritonCallTest, WavesPerEuUnsetWhenMetadataHasNoSuchKey) {
  mlir::MLIRContext ctx;
  ASSERT_OK_AND_ASSIGN(
      TritonCall call,
      TritonCall::Parse(
          BackendConfig(R"(serialized_metadata = "{\"other\": \"1\"}")"),
          &ctx));
  EXPECT_EQ(call.waves_per_eu, 0);
}

TEST(TritonCallTest, WavesPerEuUnsetWhenMetadataIsNotValidJson) {
  mlir::MLIRContext ctx;
  ASSERT_OK_AND_ASSIGN(
      TritonCall call,
      TritonCall::Parse(
          BackendConfig(R"(serialized_metadata = "not-json")"), &ctx));
  EXPECT_EQ(call.waves_per_eu, 0);
}

TEST(TritonCallTest, ParseUnsignedByteIntegersWithoutSignExtension) {
  mlir::MLIRContext ctx;
  ASSERT_OK_AND_ASSIGN(
      TritonCall call,
      TritonCall::Parse(
          R"({name = "k", ir = "", num_stages = 255 : ui8, num_warps = 4 : i32, )"
          R"(grid_x = 255 : ui8, grid_y = 1 : i32, grid_z = 1 : i32, )"
          R"(global_scratch_memory_size = 255 : ui8, )"
          R"(zeroed_outputs = [255 : ui8]})",
          &ctx));
  EXPECT_EQ(call.num_stages, 255);
  EXPECT_EQ(call.grid_x, 255);
  EXPECT_EQ(call.global_scratch_memory_size, 255);
  EXPECT_THAT(call.zeroed_outputs, ElementsAre(255));
}

TEST(TritonCallTest, RejectsNullMlirContext) {
  EXPECT_THAT(TritonCall::Parse(BackendConfig(/*extra_attrs=*/""), nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("mlir_context must not be null")));
}

TEST(TritonCallTest, RejectsInvalidAndNonDictionaryBackendConfig) {
  mlir::MLIRContext ctx;
  const absl::string_view kBadConfigs[] = {
      "",
      "   ",
      "AAAAAAAA",
      "not an attribute",
      "[1, 2]",
      "1 : i32",
      R"("hello")",
      "true",
      "dense<1> : tensor<2xi32>",
  };
  for (absl::string_view config : kBadConfigs) {
    EXPECT_THAT(
        TritonCall::Parse(config, &ctx),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr(
                     "Failed to parse backend_config as a dictionary "
                     "attribute")))
        << "config: " << config;
  }
}

TEST(TritonCallTest, RejectsMissingRequiredFields) {
  mlir::MLIRContext ctx;
  struct BadCase {
    absl::string_view config;
    absl::string_view expected_error;
  };
  const BadCase kBadCases[] = {
      {R"({ir = "", num_stages = 1 : i32, num_warps = 4 : i32, grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "field 'name'"},
      {R"({name = "k", num_stages = 1 : i32, num_warps = 4 : i32, grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "field 'ir'"},
      {R"({name = "k", ir = "", num_warps = 4 : i32, grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "field 'num_stages'"},
      {R"({name = "k", ir = "", num_stages = 1 : i32, grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "field 'num_warps'"},
      {R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = 4 : i32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "field 'grid_x'"},
      {R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = 4 : i32, grid_x = 1 : i32, grid_z = 1 : i32})",
       "field 'grid_y'"},
      {R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = 4 : i32, grid_x = 1 : i32, grid_y = 1 : i32})",
       "field 'grid_z'"},
  };
  for (const BadCase& tc : kBadCases) {
    EXPECT_THAT(TritonCall::Parse(tc.config, &ctx),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr(tc.expected_error)))
        << "config: " << tc.config;
  }
}

TEST(TritonCallTest, RejectsMistypedRequiredFields) {
  mlir::MLIRContext ctx;
  struct BadCase {
    absl::string_view config;
    absl::string_view expected_error;
  };
  const BadCase kBadCases[] = {
      {R"({name = 1 : i32, ir = "", num_stages = 1 : i32, num_warps = 4 : i32, grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "field 'name'"},
      {R"({name = "k", ir = 1 : i32, num_stages = 1 : i32, num_warps = 4 : i32, grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "field 'ir'"},
      {R"({name = "k", ir = "", num_stages = "1", num_warps = 4 : i32, grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "field 'num_stages'"},
      {R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = "4", grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "field 'num_warps'"},
      {R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = 4 : i32, grid_x = "1", grid_y = 1 : i32, grid_z = 1 : i32})",
       "field 'grid_x'"},
      {R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = 4 : i32, grid_x = 1 : i32, grid_y = true, grid_z = 1 : i32})",
       "field 'grid_y'"},
      {R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = 4 : i32, grid_x = 1 : i32, grid_y = 1 : i32, grid_z = [1]})",
       "field 'grid_z'"},
  };
  for (const BadCase& tc : kBadCases) {
    EXPECT_THAT(TritonCall::Parse(tc.config, &ctx),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr(tc.expected_error)))
        << "config: " << tc.config;
  }
}

TEST(TritonCallTest, RejectsInvalidOptionalFieldsAndOverflow) {
  mlir::MLIRContext ctx;
  struct BadCase {
    absl::string_view input;
    absl::string_view expected_error;
  };
  const BadCase kBadExtraAttrs[] = {
      {R"(global_scratch_memory_size = "bad")",
       "global_scratch_memory_size"},
      {R"(global_scratch_memory_size = true)",
       "global_scratch_memory_size"},
      {R"(global_scratch_memory_size = 9223372036854775808 : ui64)",
       "out of int64 range"},
      {R"(global_scratch_memory_size = 1 : i128)",
       "integer bit width exceeds 64"},
      {R"(is_tma_allowed = 1 : i32)", "expected a bool attribute"},
      {R"(zeroed_outputs = "bad")", "expected an array attribute"},
      {R"(zeroed_outputs = [0 : i32, "bad"])", "expected an integer attribute"},
      {R"(zeroed_outputs = [true])", "expected an integer attribute"},
      {R"(zeroed_outputs = [9223372036854775808 : ui64])", "out of int64 range"},
      {R"(zeroed_outputs = [1 : i128])", "integer bit width exceeds 64"},
      {R"(serialized_metadata = 123 : i32)", "expected a string attribute"},
  };
  for (const BadCase& tc : kBadExtraAttrs) {
    EXPECT_THAT(TritonCall::Parse(BackendConfig(std::string(tc.input)), &ctx),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr(tc.expected_error)))
        << "extra: " << tc.input;
  }

  const BadCase kOverflowConfigs[] = {
      {R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = 4 : i32, grid_x = 2147483648 : i64, grid_y = 1 : i32, grid_z = 1 : i32})",
       "out of int32 range"},
      {R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = 4 : i32, grid_x = 2147483648 : ui32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "out of int32 range"},
      {R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = 4 : i32, grid_x = 9223372036854775808 : ui64, grid_y = 1 : i32, grid_z = 1 : i32})",
       "out of int64 range"},
      {R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = 4 : i32, grid_x = 1 : i128, grid_y = 1 : i32, grid_z = 1 : i32})",
       "integer bit width exceeds 64"},
      {R"({name = "k", ir = "", num_stages = 9223372036854775808 : ui64, num_warps = 4 : i32, grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "out of int64 range"},
      {R"({name = "k", ir = "", num_stages = 1 : i128, num_warps = 4 : i32, grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "integer bit width exceeds 64"},
      {R"({name = "k", ir = "", num_stages = 1 : i32, num_warps = 1 : i128, grid_x = 1 : i32, grid_y = 1 : i32, grid_z = 1 : i32})",
       "integer bit width exceeds 64"},
  };
  for (const BadCase& tc : kOverflowConfigs) {
    EXPECT_THAT(TritonCall::Parse(tc.input, &ctx),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr(tc.expected_error)))
        << "config: " << tc.input;
  }
}

}  // namespace
}  // namespace xla::gpu
