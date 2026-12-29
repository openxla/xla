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

#include "xla/backends/gpu/collectives/oneccl_collectives.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/core/collectives/collectives.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::IsEmpty;

TEST(OnecclCollectivesTest, SplitCommunicatorsEmptyComms) {
  OnecclCollectives collectives;
  GpuCollectives::Config config;
  EXPECT_THAT(collectives.SplitCommunicators(/*comms=*/{}, /*color=*/0,
                                             /*keys=*/{}, config, /*ranks=*/{}),
              IsOkAndHolds(IsEmpty()));
}

TEST(OnecclCollectivesTest, SplitCommunicatorsMismatchedKeysSize) {
  OnecclCollectives collectives;
  GpuCollectives::Config config;
  EXPECT_THAT(collectives.SplitCommunicators(/*comms=*/{}, /*color=*/0,
                                             /*keys=*/{RankId(0)}, config,
                                             /*ranks=*/{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(OnecclCollectivesTest, SplitCommunicatorsMismatchedRanksSize) {
  OnecclCollectives collectives;
  GpuCollectives::Config config;
  GpuCollectives::Device device(/*stream_executor=*/nullptr);
  EXPECT_THAT(collectives.SplitCommunicators(
                  /*comms=*/{}, /*color=*/0, /*keys=*/{}, config,
                  /*ranks=*/{Collectives::DeviceRank(&device, RankId(0))}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace xla::gpu
