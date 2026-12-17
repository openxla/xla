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

#include <array>
#include <cstdint>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/time/time.h"
#include "xla/backends/cpu/collectives/cpu_collectives.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/executable_run_options.h"
#include "xla/runtime/device_id.h"
#include "xla/service/collective_rendezvous.h"
#include "xla/stream_executor/device_address.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

TEST(InProcessCommunicatorTest, BroadcastHandlesOverlappingRootBuffer) {
  const std::vector<GlobalDeviceId> devices = {
      GlobalDeviceId(0), GlobalDeviceId(1), GlobalDeviceId(2)};
  const RendezvousKey key(RunId(0), devices, devices.size(),
                          RendezvousKey::CollectiveOpKind::kCrossModule, 0);
  std::vector<std::thread> threads;
  for (int rank = 0; rank < 3; ++rank) {
    threads.emplace_back([&, rank] {
      InProcessCommunicator comm(rank, devices.size());
      CpuCollectives::Executor executor(key, absl::Seconds(10));
      for (int root = 0; root < 3; ++root) {
        std::array<int32_t, 3> data = {rank + 10, rank + 20, 0};
        se::DeviceAddressBase send(data.data(), 2 * sizeof(int32_t));
        se::DeviceAddressBase recv(data.data() + 1, 2 * sizeof(int32_t));
        ASSERT_TRUE(comm.Broadcast(send, recv, S32, 2, RankId(root), executor)
                        .Await()
                        .ok());
        EXPECT_EQ(data[1], root + 10);
        EXPECT_EQ(data[2], root + 20);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
}

TEST(InProcessCommunicatorTest, BroadcastRejectsPackedTypes) {
  const std::vector<GlobalDeviceId> devices = {GlobalDeviceId(0)};
  const RendezvousKey key(RunId(1), devices, devices.size(),
                          RendezvousKey::CollectiveOpKind::kCrossModule, 0);
  InProcessCommunicator comm(0, devices.size());
  CpuCollectives::Executor executor(key, absl::Seconds(10));
  EXPECT_EQ(comm.Broadcast(se::DeviceAddressBase(), se::DeviceAddressBase(), S4,
                           0, RankId(0), executor)
                .Await()
                .code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(InProcessCommunicatorTest, BroadcastRejectsDisagreementOnRoot) {
  const std::vector<GlobalDeviceId> devices = {GlobalDeviceId(0),
                                               GlobalDeviceId(1)};
  const RendezvousKey key(RunId(1), devices, devices.size(),
                          RendezvousKey::CollectiveOpKind::kCrossModule, 0);
  std::thread peer([&] {
    InProcessCommunicator comm(1, devices.size());
    CpuCollectives::Executor executor(key, absl::Seconds(10));
    EXPECT_EQ(comm.Broadcast(se::DeviceAddressBase(), se::DeviceAddressBase(),
                             U8, 0, RankId(1), executor)
                  .Await()
                  .code(),
              absl::StatusCode::kInvalidArgument);
  });
  InProcessCommunicator comm(0, devices.size());
  CpuCollectives::Executor executor(key, absl::Seconds(10));
  EXPECT_EQ(comm.Broadcast(se::DeviceAddressBase(), se::DeviceAddressBase(), U8,
                           0, RankId(0), executor)
                .Await()
                .code(),
            absl::StatusCode::kInvalidArgument);
  peer.join();
}

}  // namespace
}  // namespace xla::cpu
