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

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdint>
#include <string>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "tsl/platform/path.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/testing/temporary_directory.h"

namespace tsl {
namespace {

using ::absl_testing::IsOk;

void DeleteAndExpectOk(const std::string& path) {
  int64_t undeleted_files, undeleted_dirs;
  EXPECT_THAT(Env::Default()->DeleteRecursively(path, &undeleted_files,
                                                &undeleted_dirs),
              IsOk());
  EXPECT_EQ(undeleted_files, 0);
  EXPECT_EQ(undeleted_dirs, 0);
  EXPECT_TRUE(absl::IsNotFound(Env::Default()->FileExists(path)));
}

TEST(DeleteRecursivelyTest, DoesNotFollowLinksInDirectory) {
  Env* env = Env::Default();
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  const std::string other = io::JoinPath(temp_dir.path(), "other");
  const std::string other_file = io::JoinPath(other, "file");
  ASSERT_OK(env->CreateDir(other));
  ASSERT_OK(WriteStringToFile(env, other_file, "x"));

  const std::string tree = io::JoinPath(temp_dir.path(), "tree");
  const std::string dir = io::JoinPath(tree, "dir");
  ASSERT_OK(env->RecursivelyCreateDir(dir));
  ASSERT_OK(WriteStringToFile(env, io::JoinPath(dir, "file"), "x"));
  ASSERT_EQ(symlink(other.c_str(), io::JoinPath(tree, "link").c_str()), 0);
  ASSERT_EQ(symlink("missing", io::JoinPath(dir, "dangling").c_str()), 0);

  DeleteAndExpectOk(tree);
  EXPECT_THAT(env->FileExists(other_file), IsOk());
}

TEST(DeleteRecursivelyTest, DeletesOnlyLinkToDirectory) {
  Env* env = Env::Default();
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  const std::string dir = io::JoinPath(temp_dir.path(), "dir");
  const std::string file = io::JoinPath(dir, "file");
  const std::string link = io::JoinPath(temp_dir.path(), "link");
  ASSERT_OK(env->CreateDir(dir));
  ASSERT_OK(WriteStringToFile(env, file, "x"));
  ASSERT_EQ(symlink(dir.c_str(), link.c_str()), 0);

  DeleteAndExpectOk(link);
  EXPECT_THAT(env->FileExists(file), IsOk());
}

}  // namespace
}  // namespace tsl
