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

#include "xla/stream_executor/gpu/nccl_cumem_env.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <optional>
#include <string>

#include "xla/tsl/platform/env.h"

namespace stream_executor::gpu {
namespace {

class NcclCuMemEnabledTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (const char* value = std::getenv("NCCL_CUMEM_ENABLE")) {
      original_value_ = value;
    }
  }

  void TearDown() override {
    if (original_value_.has_value()) {
      EXPECT_EQ(tsl::setenv("NCCL_CUMEM_ENABLE", original_value_->c_str(),
                            /*overwrite=*/1),
                0);
    } else {
      EXPECT_EQ(tsl::unsetenv("NCCL_CUMEM_ENABLE"), 0);
    }
  }

 private:
  std::optional<std::string> original_value_;
};

TEST_F(NcclCuMemEnabledTest, UnsetReturnsFalse) {
  ASSERT_EQ(tsl::unsetenv("NCCL_CUMEM_ENABLE"), 0);
  EXPECT_FALSE(internal::ReadNcclCuMemEnabledFromEnv());
}

TEST_F(NcclCuMemEnabledTest, ZeroAndNegativeReturnFalse) {
  for (const char* value : {"0", "-1", "-100"}) {
    ASSERT_EQ(tsl::setenv("NCCL_CUMEM_ENABLE", value, /*overwrite=*/1), 0);
    EXPECT_FALSE(internal::ReadNcclCuMemEnabledFromEnv()) << "value=" << value;
  }
}

TEST_F(NcclCuMemEnabledTest, PositiveReturnsTrue) {
  for (const char* value : {"1", "2", "42"}) {
    ASSERT_EQ(tsl::setenv("NCCL_CUMEM_ENABLE", value, /*overwrite=*/1), 0);
    EXPECT_TRUE(internal::ReadNcclCuMemEnabledFromEnv()) << "value=" << value;
  }
}

TEST_F(NcclCuMemEnabledTest, UnparsableReturnsFalse) {
  for (const char* value : {"", "abc", "true", "1abc"}) {
    ASSERT_EQ(tsl::setenv("NCCL_CUMEM_ENABLE", value, /*overwrite=*/1), 0);
    EXPECT_FALSE(internal::ReadNcclCuMemEnabledFromEnv()) << "value=" << value;
  }
}

}  // namespace
}  // namespace stream_executor::gpu
