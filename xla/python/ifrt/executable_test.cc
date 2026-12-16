/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/python/ifrt/executable.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "xla/python/ifrt/attribute_map.h"
#include "xla/python/ifrt/compiler.h"
#include "xla/python/ifrt/execute_options.pb.h"
#include "xla/python/ifrt/mock.h"
#include "xla/python/ifrt/serdes_test_util.h"
#include "xla/python/ifrt/serdes_version.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"

namespace xla {
namespace ifrt {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Eq;
using ::testing::IsNull;
using ::testing::Optional;
using ::testing::Pair;
using ::testing::Return;
using ::testing::UnorderedElementsAre;

class ExecuteOptionsSerDesTest : public testing::TestWithParam<SerDesVersion> {
 public:
  ExecuteOptionsSerDesTest() : version_(GetParam()) {}

  SerDesVersion version() const { return version_; }

 private:
  SerDesVersion version_;
};

TEST_P(ExecuteOptionsSerDesTest, RoundTrip) {
  LoadedExecutable::ExecuteOptions options;
  options.launch_id = 1234;
  options.non_donatable_input_indices.insert(0);
  options.non_donatable_input_indices.insert(3);
  options.fill_status = true;
  options.custom_options = AttributeMap(
      AttributeMap::Map({{"foo", AttributeMap::StringValue("bar")}}));
  TF_ASSERT_OK_AND_ASSIGN(ExecuteOptionsProto serialized,
                          options.ToProto(version()));
  TF_ASSERT_OK_AND_ASSIGN(
      auto deserialized,
      LoadedExecutable::ExecuteOptions::FromProto(serialized));
  EXPECT_EQ(deserialized.launch_id, 1234);
  EXPECT_THAT(deserialized.non_donatable_input_indices,
              UnorderedElementsAre(0, 3));
  EXPECT_TRUE(deserialized.fill_status);
  ASSERT_TRUE(deserialized.custom_options.has_value());
  EXPECT_THAT(deserialized.custom_options->Get<std::string>("foo"),
              IsOkAndHolds("bar"));

  options.fill_recovery_future = true;
  EXPECT_THAT(options.ToProto(version()),
              StatusIs(absl::StatusCode::kUnimplemented));
}

INSTANTIATE_TEST_SUITE_P(
    SerDesVersion, ExecuteOptionsSerDesTest,
    testing::ValuesIn(test_util::AllSupportedSerDesVersions()),
    [](const testing::TestParamInfo<SerDesVersion>& info) {
      return absl::StrCat(info.param.version_number().value());
    });

TEST(ExecutableTest, CacheKeyAndLoadCachedExecutableDefaultsAndMocks) {
  const std::string kHandle("\x80\x00key\xff", 6);

  MockExecutable exec;
  EXPECT_THAT(exec.Executable::GetCacheKey(), IsOkAndHolds(std::nullopt));
  EXPECT_CALL(exec, GetCacheKey())
      .WillOnce(Return(kHandle))
      .WillOnce(Return(std::nullopt))
      .WillOnce(Return(absl::FailedPreconditionError("deleted")));
  EXPECT_THAT(exec.GetCacheKey(), IsOkAndHolds(Optional(kHandle)));
  EXPECT_THAT(exec.GetCacheKey(), IsOkAndHolds(std::nullopt));
  EXPECT_THAT(exec.GetCacheKey(),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  MockMpmdLoadedExecutable unoverridden;
  EXPECT_THAT(static_cast<const LoadedExecutable&>(unoverridden).GetCacheKey(),
              IsOkAndHolds(std::nullopt));
  MockLoadedExecutable loaded;
  EXPECT_THAT(loaded.LoadedExecutable::GetCacheKey(),
              IsOkAndHolds(std::nullopt));
  EXPECT_CALL(loaded, GetCacheKey())
      .WillOnce(Return(kHandle))
      .WillOnce(Return(std::nullopt))
      .WillOnce(Return(absl::UnavailableError("rpc failed")));
  EXPECT_THAT(loaded.GetCacheKey(), IsOkAndHolds(Optional(kHandle)));
  EXPECT_THAT(loaded.GetCacheKey(), IsOkAndHolds(std::nullopt));
  EXPECT_THAT(loaded.GetCacheKey(), StatusIs(absl::StatusCode::kUnavailable));

  MockCompiler compiler;
  EXPECT_THAT(compiler.Compiler::LoadCachedExecutable(kHandle, nullptr).Await(),
              StatusIs(absl::StatusCode::kUnimplemented));
  auto out = std::make_unique<MockLoadedExecutable>();
  MockLoadedExecutable* raw = out.get();
  EXPECT_CALL(compiler, LoadCachedExecutable(Eq(kHandle), IsNull()))
      .WillOnce(Return(LoadedExecutableRef(std::move(out))))
      .WillOnce(Return(absl::NotFoundError("missing")));
  TF_ASSERT_OK_AND_ASSIGN(
      LoadedExecutableRef res,
      compiler.LoadCachedExecutable(kHandle, nullptr).Await());
  EXPECT_EQ(res.get(), raw);
  EXPECT_THAT(compiler.LoadCachedExecutable(kHandle, nullptr).Await(),
              StatusIs(absl::StatusCode::kNotFound));
}

}  // namespace ifrt
}  // namespace xla
