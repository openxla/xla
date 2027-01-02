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

#include "xla/backends/cpu/thunk_emitter/thunk_emitter.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>

#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/codegen/target_machine_features.h"
#include "xla/backends/cpu/codegen/target_machine_test_base.h"
#include "xla/backends/cpu/runtime/collective_thunk.h"
#include "xla/backends/cpu/runtime/host_execution_abi.h"
#include "xla/backends/cpu/runtime/thunk.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/logical_buffer.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla::cpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;

constexpr absl::string_view kCollectiveBroadcastHlo = R"(
  HloModule m, is_scheduled=true, replica_count=2

  ENTRY e {
    p = f32[4] parameter(0)
    ROOT b = f32[4] collective-broadcast(p), replica_groups={{1, 0}}
  })";

class ThunkEmitterTest : public TargetMachineTestBase {
 protected:
  absl::StatusOr<ThunkSequence> EmitThunks(absl::string_view hlo,
                                           int32_t host_execution_abi_version) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(hlo, /*replica_count=*/2));
    AliasInfo alias_info;
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<BufferAssignment> assignment,
        BufferAssigner::Run(
            module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
            [](const BufferValue& buffer) {
              return CpuExecutable::ShapeSizeBytes(buffer.shape());
            },
            &alias_info, [](LogicalBuffer::Color) { return /*alignment=*/1; },
            BufferAssigner::Options()));
    std::unique_ptr<TargetMachineFeatures> features =
        CreateTargetMachineFeatures("x86_64-unknown-linux-gnu", /*cpu_name=*/"",
                                    /*features=*/"");
    tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test", 1);
    ThunkEmitter emitter(thread_pool, *assignment, *features, *module,
                         ThunkEmitter::Options{/*is_aot_compilation=*/false,
                                               host_execution_abi_version});
    return emitter.EmitEntryComputation(*module);
  }
};

TEST_F(ThunkEmitterTest, EmitsCollectiveBroadcast) {
  ASSERT_OK_AND_ASSIGN(ThunkSequence thunks,
                       EmitThunks(kCollectiveBroadcastHlo,
                                  kLastAbiBeforeCollectiveBroadcast + 1));
  ASSERT_EQ(thunks.size(), 1);
  ASSERT_EQ(thunks[0]->kind(), Thunk::Kind::kCollective);
  const auto& thunk = absl::down_cast<const CollectiveThunk&>(*thunks[0]);
  EXPECT_EQ(thunk.collective_kind(),
            CollectiveThunk::CollectiveKind::kCollectiveBroadcast);
  // The first id in the group is the root, so the order has to be kept.
  ASSERT_EQ(thunk.op_params().group.size(), 1);
  EXPECT_THAT(thunk.op_params().group[0].replica_ids(), ElementsAre(1, 0));
}

TEST_F(ThunkEmitterTest, RejectsCollectiveBroadcastForOldAbi) {
  EXPECT_THAT(
      EmitThunks(kCollectiveBroadcastHlo, kLastAbiBeforeCollectiveBroadcast),
      StatusIs(absl::StatusCode::kUnimplemented));
}

}  // namespace
}  // namespace xla::cpu
