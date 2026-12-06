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

#include "xla/backends/cpu/runtime/ragged_all_to_all_plan.h"

#include <array>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>


namespace xla::cpu {
namespace {

TEST(RaggedAllToAllPlanTest, PacksNoncontiguousRowsAcrossChunkBoundaries) {
  constexpr std::array<int64_t, 8> metadata = {0, 3, 2, 1, 0, 3, 2, 1};
  RaggedExchangePlan plan;
  ASSERT_EQ(PlanRaggedExchange(metadata, 1, 0, 4, 4, 2, plan),
            RaggedCopyError::kNone);
  EXPECT_EQ(plan.max_peer_bytes, 6);
  const std::array input = {std::byte{1}, std::byte{2}, std::byte{3},
                            std::byte{4}, std::byte{5}, std::byte{6},
                            std::byte{7}, std::byte{8}};
  std::array<std::byte, 8> output{};
  RaggedStreamCursor pack;
  RaggedStreamCursor unpack;
  for (size_t i = 0; i < 2; ++i) {
    std::array<std::byte, 3> buffer{};
    ASSERT_EQ(pack.Pack(plan.sends[0], input.data(), buffer.data(), 3), 3);
    ASSERT_EQ(unpack.Unpack(plan.receives[0], buffer.data(), output.data(), 3), 3);
  }
  EXPECT_EQ(output[3], input[3]);
  EXPECT_EQ(output[4], std::byte{0});
  EXPECT_EQ(output[6], input[6]);
}

TEST(RaggedAllToAllPlanTest, EveryRankRejectsInvalidRemoteMetadata) {
  std::array<int64_t, 16> metadata{};
  // Rank zero sends a row, but the remote rank's receive count is zero.
  metadata[3] = 1;
  for (size_t rank = 0; rank < 2; ++rank) {
    RaggedExchangePlan plan;
    EXPECT_EQ(PlanRaggedExchange(metadata, 2, rank, 1, 1, 1, plan),
              RaggedCopyError::kMismatchedCounts);
    EXPECT_TRUE(plan.sends.empty());
  }
}

}  // namespace
}  // namespace xla::cpu
