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

#include "xla/codegen/xtile/staged_kernel_plan.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {
namespace {

using ::tsl::proto_testing::EqualsProto;
using Kind = StagedKernelPhase::Kind;

// Push on 4 + 2 pids, then a barrier per push range, then read on 4 + 4 pids.
// push0 has two roots. Fields: name, pid_offset, num_pids, roots, tile_sizes,
// num_tiles, kind, signal_stride.
StagedKernelPlan MakePlan(const HloInstruction* p0, const HloInstruction* p1) {
  StagedKernelPlan plan;
  plan.steps = {
      StagedKernelStep{{{"push0", 0, 4, {p0, p1}, {{16, 32}, {8, 64}}, 4},
                        {"push1", 4, 2, {p1}, {{32, 64}}, 2}}},
      StagedKernelStep{{{"barrier0", 0, 4, {}, {}, 0, Kind::kBarrier, 2},
                        {"barrier1", 4, 2, {}, {}, 0, Kind::kBarrier, 0}}},
      StagedKernelStep{{{"read0", 0, 4, {p0}, {{16, 32}}, 4},
                        {"read1", 4, 4, {p1}, {{8, 64}}, 8}}},
  };
  return plan;
}

TEST(StagedKernelPlanTest, GridSizeIsLargestPidRangeEnd) {
  Shape shape = ShapeUtil::MakeShape(F32, {64, 64});
  auto p0 = HloInstruction::CreateParameter(0, shape, "p0");
  auto p1 = HloInstruction::CreateParameter(1, shape, "p1");
  StagedKernelPlan plan = MakePlan(p0.get(), p1.get());
  EXPECT_EQ(plan.GridSize(), 8);
  EXPECT_EQ(plan.steps[0].phases[0].roots.size(), 2);
  EXPECT_EQ(plan.steps[0].phases[0].tile_sizes.size(), 2);
  EXPECT_EQ(plan.steps[0].phases[0].kind, Kind::kCompute);
  EXPECT_EQ(plan.steps[1].phases[0].kind, Kind::kBarrier);
  EXPECT_EQ(plan.steps[1].phases[0].signal_stride, 2);
  EXPECT_EQ(StagedKernelPlan().GridSize(), 0);

  // A step that only runs on [4, 8) still needs 8 pids. A phase with no pids
  // does not count, even at a large offset.
  StagedKernelPlan offset_plan;
  offset_plan.steps = {StagedKernelStep{
      {{"read1", 4, 4, {p1.get()}, {{8, 64}}, 8}, {"idle", 16, 0, {}, {}, 0}}}};
  EXPECT_EQ(offset_plan.GridSize(), 8);
}

TEST(StagedKernelPlanTest, ToProto) {
  Shape shape = ShapeUtil::MakeShape(F32, {64, 64});
  auto p0 = HloInstruction::CreateParameter(0, shape, "p0");
  auto p1 = HloInstruction::CreateParameter(1, shape, "p1");
  EXPECT_THAT(MakePlan(p0.get(), p1.get()).ToProto(), EqualsProto(R"pb(
                steps {
                  phases {
                    name: "push0"
                    pid_offset: 0
                    num_pids: 4
                    roots: "p0"
                    roots: "p1"
                    tile_sizes { sizes: 16 sizes: 32 }
                    tile_sizes { sizes: 8 sizes: 64 }
                    num_tiles: 4
                  }
                  phases {
                    name: "push1"
                    pid_offset: 4
                    num_pids: 2
                    roots: "p1"
                    tile_sizes { sizes: 32 sizes: 64 }
                    num_tiles: 2
                  }
                }
                steps {
                  phases {
                    name: "barrier0"
                    pid_offset: 0
                    num_pids: 4
                    kind: KIND_BARRIER
                    signal_stride: 2
                  }
                  phases {
                    name: "barrier1"
                    pid_offset: 4
                    num_pids: 2
                    kind: KIND_BARRIER
                  }
                }
                steps {
                  phases {
                    name: "read0"
                    pid_offset: 0
                    num_pids: 4
                    roots: "p0"
                    tile_sizes { sizes: 16 sizes: 32 }
                    num_tiles: 4
                  }
                  phases {
                    name: "read1"
                    pid_offset: 4
                    num_pids: 4
                    roots: "p1"
                    tile_sizes { sizes: 8 sizes: 64 }
                    num_tiles: 8
                  }
                }
              )pb"));
}

}  // namespace
}  // namespace xla::xtile
