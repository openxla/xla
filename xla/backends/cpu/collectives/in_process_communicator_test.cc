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

#include "xla/backends/cpu/collectives/in_process_communicator.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/time/time.h"
#include "xla/backends/cpu/collectives/cpu_collectives.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/executable_run_options.h"
#include "xla/runtime/device_id.h"
#include "xla/service/collective_rendezvous.h"
#include "xla/stream_executor/device_address.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;

CpuCollectives::Executor MakeExecutor(int num_ranks) {
  std::vector<GlobalDeviceId> devices;
  for (int i = 0; i < num_ranks; ++i) {
    devices.push_back(GlobalDeviceId(i));
  }
  return CpuCollectives::Executor(
      RendezvousKey(RunId(0), devices, num_ranks, RendezvousKey::kCrossReplica,
                    /*op_id=*/0),
      absl::Seconds(5));
}

se::DeviceAddressBase AsDeviceMemory(std::vector<int32_t>& data) {
  return se::DeviceAddressBase(data.data(), data.size() * sizeof(int32_t));
}

TEST(InProcessCommunicatorTest, Broadcast) {
  constexpr int kNumRanks = 3;
  constexpr int kRoot = 1;
  std::vector<std::vector<int32_t>> send = {{1, 2}, {3, 4}, {5, 6}};
  std::vector<std::vector<int32_t>> recv(kNumRanks, std::vector<int32_t>(2));
  std::vector<absl::Status> statuses(kNumRanks);
  {
    tsl::thread::ThreadPool pool(tsl::Env::Default(), "ranks", kNumRanks);
    for (int rank = 0; rank < kNumRanks; ++rank) {
      pool.Schedule([&, rank] {
        // The root broadcasts in place.
        std::vector<int32_t>& dest = rank == kRoot ? send[rank] : recv[rank];
        InProcessCommunicator communicator(rank, kNumRanks);
        CpuCollectives::Executor executor = MakeExecutor(kNumRanks);
        statuses[rank] =
            communicator
                .Broadcast(AsDeviceMemory(send[rank]), AsDeviceMemory(dest),
                           S32, /*count=*/2, RankId(kRoot), executor)
                .Await();
      });
    }
  }
  EXPECT_THAT(statuses, Each(IsOk()));
  EXPECT_THAT(recv[0], ElementsAre(3, 4));
  EXPECT_THAT(send[kRoot], ElementsAre(3, 4));
  EXPECT_THAT(recv[2], ElementsAre(3, 4));
}

TEST(InProcessCommunicatorTest, BroadcastRejectsPackedTypes) {
  std::vector<int32_t> data(1);
  InProcessCommunicator communicator(/*rank=*/0, /*num_ranks=*/1);
  CpuCollectives::Executor executor = MakeExecutor(/*num_ranks=*/1);
  EXPECT_THAT(communicator
                  .Broadcast(AsDeviceMemory(data), AsDeviceMemory(data), S4,
                             /*count=*/8, RankId(0), executor)
                  .Await(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace xla::cpu
