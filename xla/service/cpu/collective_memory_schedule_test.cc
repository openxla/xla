// Copyright 2026 The OpenXLA Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

#include "xla/service/cpu/collective_memory_schedule.h"

#include <initializer_list>

#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/parser/hlo_parser.h"

namespace xla::cpu {
namespace {

HloInstructionSequence MakeSequence(
    HloComputation& computation, std::initializer_list<const char*> names) {
  HloInstructionSequence schedule;
  for (const char* name : names) {
    schedule.push_back(computation.GetInstructionWithName(name));
  }
  return schedule;
}

TEST(CollectiveMemoryScheduleTest, BitcastKeepsGatherStorageLive) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
    HloModule layers, replica_count=2
    ENTRY main {
      p0 = f32[8] parameter(0)
      p1 = f32[8] parameter(1)
      g0 = f32[16] all-gather(p0), replica_groups={{0,1}}, dimensions={0}
      view = f32[4,4] bitcast(g0)
      matrix = f32[4,4] negate(view)
      g1 = f32[16] all-gather(p1), replica_groups={{0,1}}, dimensions={0}
      vector = f32[16] negate(g1)
      ROOT result = (f32[4,4], f32[16]) tuple(matrix, vector)
    }
  )"));
  auto& computation = *module->entry_computation();
  const auto baseline = MakeSequence(
      computation,
      {"p0", "p1", "g0", "view", "g1", "matrix", "vector", "result"});
  const auto candidate = MakeSequence(
      computation,
      {"p0", "p1", "g0", "view", "matrix", "g1", "vector", "result"});
  const auto reordered = MakeSequence(
      computation,
      {"p0", "p1", "g1", "vector", "g0", "view", "matrix", "result"});
  EXPECT_EQ(PeakLiveAllGatherBytes(baseline), 128);
  EXPECT_EQ(PeakLiveAllGatherBytes(candidate), 64);
  EXPECT_EQ(PeakLiveAllGatherBytes(reordered), 64);
  EXPECT_TRUE(ShouldUseCollectiveMemorySchedule(baseline, candidate));
  EXPECT_FALSE(ShouldUseCollectiveMemorySchedule(baseline, reordered));
  EXPECT_FALSE(ShouldUseCollectiveMemorySchedule(baseline, baseline));
}

TEST(CollectiveMemoryScheduleTest, VariadicResultsHaveIndependentLifetimes) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(R"(
    HloModule variadic_layers, replica_count=2
    ENTRY main {
      p0 = f32[8] parameter(0)
      p1 = f32[8] parameter(1)
      pair = (f32[16], f32[16]) all-gather(p0, p1),
          replica_groups={{0,1}}, dimensions={0}
      first = f32[16] get-tuple-element(pair), index=0
      second = f32[16] get-tuple-element(pair), index=1
      early = f32[16] negate(first)
      next = f32[16] all-gather(p0), replica_groups={{0,1}}, dimensions={0}
      ROOT result = (f32[16], f32[16], f32[16]) tuple(early, second, next)
    }
  )"));
  auto& computation = *module->entry_computation();
  EXPECT_EQ(PeakLiveAllGatherBytes(MakeSequence(
                computation, {"p0", "p1", "pair", "first", "second", "next",
                              "early", "result"})),
            192);
  EXPECT_EQ(PeakLiveAllGatherBytes(MakeSequence(
                computation, {"p0", "p1", "pair", "first", "second", "early",
                              "next", "result"})),
            128);
}

}  // namespace
}  // namespace xla::cpu
