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

#include "xla/backends/profiler/gpu/kernel_details_parser.h"

#include <optional>

#include <gtest/gtest.h>
#include "xla/backends/profiler/gpu/gpu_kernel_launch.pb.h"

namespace xla::profiler {
namespace {

TEST(KernelDetailsParserTest, ParsesCuptiKernelDetails) {
  std::optional<GpuKernelLaunchProto> launch = ParseKernelDetails(
      "regs:255 static_shared:56 dynamic_shared:213240 grid:128,1,1 "
      "block:256,1,1 occ_pct:12.5");
  ASSERT_TRUE(launch.has_value());
  EXPECT_EQ(launch->num_blocks(), 128);
  EXPECT_EQ(launch->threads_per_block(), 256);
  EXPECT_EQ(launch->registers_per_thread(), 255);
  EXPECT_EQ(launch->shared_memory_bytes(), 56 + 213240);
  EXPECT_EQ(launch->theoretical_occupancy_pct(), 12.5);
}

TEST(KernelDetailsParserTest, IgnoresUnknownKeys) {
  std::optional<GpuKernelLaunchProto> launch = ParseKernelDetails(
      "regs:32 static_shared:0 dynamic_shared:0 grid:64,2,1 block:256,1,1 "
      "new_key:7 occ_pct:50");
  ASSERT_TRUE(launch.has_value());
  EXPECT_EQ(launch->num_blocks(), 128);
  EXPECT_EQ(launch->threads_per_block(), 256);
  EXPECT_EQ(launch->theoretical_occupancy_pct(), 50);
}

TEST(KernelDetailsParserTest, MultipliesGridAndBlockDims) {
  std::optional<GpuKernelLaunchProto> launch =
      ParseKernelDetails("grid:64,32,2 block:32,4,2");
  ASSERT_TRUE(launch.has_value());
  EXPECT_EQ(launch->num_blocks(), 64 * 32 * 2);
  EXPECT_EQ(launch->threads_per_block(), 32 * 4 * 2);
}

TEST(KernelDetailsParserTest, RejectsMissingOrMalformedDims) {
  EXPECT_FALSE(ParseKernelDetails("regs:16 block:1,1,1").has_value());
  EXPECT_FALSE(ParseKernelDetails("regs:16 grid:1,1,1").has_value());
  EXPECT_FALSE(ParseKernelDetails("grid:abc block:1,1,1").has_value());
  EXPECT_FALSE(ParseKernelDetails("grid:1,-1,1 block:1,1,1").has_value());
  EXPECT_FALSE(ParseKernelDetails("").has_value());
}

TEST(KernelDetailsParserTest, MergeKeepsWidestLaunch) {
  GpuKernelLaunchProto narrow;
  narrow.set_num_blocks(1);
  GpuKernelLaunchProto wide;
  wide.set_num_blocks(4096);

  std::optional<GpuKernelLaunchProto> merged;
  MergeKernelLaunch(narrow, &merged);
  ASSERT_TRUE(merged.has_value());
  EXPECT_EQ(merged->num_blocks(), 1);
  MergeKernelLaunch(wide, &merged);
  EXPECT_EQ(merged->num_blocks(), 4096);
  MergeKernelLaunch(narrow, &merged);
  EXPECT_EQ(merged->num_blocks(), 4096);
}

}  // namespace
}  // namespace xla::profiler
