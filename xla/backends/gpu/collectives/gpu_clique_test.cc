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

#include "xla/backends/gpu/collectives/gpu_clique.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/synchronization/barrier.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/cancellation_token.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/mock_gpu_communicator.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/runtime/device_id.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/mock_stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/util/tied_ref.h"

namespace xla::gpu {
namespace {

using ::absl::StatusCode;
using ::absl_testing::StatusIs;
using ::testing::AnyOf;
using ::testing::HasSubstr;
using ::testing::NiceMock;
using ::testing::Return;
using ::testing::StrictMock;

using CancelPtr = std::shared_ptr<CancellationToken>;

template <typename Fn>
GpuClique MakeGpuClique(
    size_t n, Fn configure,
    CancelPtr cancel = std::make_shared<CancellationToken>()) {
  absl::btree_map<RankId, std::unique_ptr<Communicator>> comms;
  std::vector<GlobalDeviceId> devices;
  for (size_t i = 0; i < n; ++i) {
    devices.emplace_back(i);
    auto c = std::make_unique<NiceMock<MockGpuCommunicator>>();
    configure(*c, i, cancel);
    comms[RankId(i)] = std::move(c);
  }
  return GpuClique(GpuCliqueKey(std::move(devices), n), std::nullopt,
                   std::move(comms), false, std::move(cancel));
}

GpuClique MakeAbortClique(absl::Span<const absl::Status> statuses,
                          std::atomic<int>* calls = nullptr) {
  return MakeGpuClique(statuses.size(), [&](MockGpuCommunicator& c, size_t idx,
                                            const CancelPtr&) {
    ON_CALL(c, Abort).WillByDefault([st = statuses[idx], calls] {
      if (calls != nullptr) {
        ++(*calls);
      }
      return st;
    });
  });
}

TEST(GpuCliqueTest, ReleaseSymmetricMemoryOnlyOnMatchingDevice) {
  NiceMock<se::MockStreamExecutor> executor0;
  NiceMock<se::MockStreamExecutor> executor1;
  ON_CALL(executor0, device_ordinal()).WillByDefault(Return(0));
  ON_CALL(executor1, device_ordinal()).WillByDefault(Return(1));

  auto comm0 = std::make_unique<StrictMock<MockGpuCommunicator>>();
  auto comm1 = std::make_unique<StrictMock<MockGpuCommunicator>>();
  auto comm_without_executor =
      std::make_unique<StrictMock<MockGpuCommunicator>>();
  EXPECT_CALL(*comm0, stream_executor()).WillRepeatedly(Return(&executor0));
  EXPECT_CALL(*comm1, stream_executor()).WillRepeatedly(Return(&executor1));
  EXPECT_CALL(*comm_without_executor, stream_executor())
      .WillRepeatedly(Return(nullptr));

  se::DeviceAddressBase addr(reinterpret_cast<void*>(0x1000), 1024);
  EXPECT_CALL(*comm1, ReleaseSymmetricMemory(addr));

  absl::btree_map<RankId, std::unique_ptr<Communicator>> comms;
  comms[RankId(0)] = std::move(comm0);
  comms[RankId(1)] = std::move(comm1);
  comms[RankId(2)] = std::move(comm_without_executor);
  GpuClique clique(
      GpuCliqueKey({GlobalDeviceId(0), GlobalDeviceId(1), GlobalDeviceId(2)},
                   /*num_local_participants=*/3),
      /*ids=*/std::nullopt, std::move(comms), /*peer_access_enabled=*/false,
      std::make_shared<CancellationToken>());

  clique.ReleaseSymmetricMemory(LocalDeviceId(1), addr);
}

TEST(GpuCliqueTest, HealthCheckSkipsRemainingRanksAfterCancel) {
  std::atomic<int> rank1_checks{0};
  GpuClique clique = MakeGpuClique(
      2, [&](MockGpuCommunicator& c, size_t idx, const CancelPtr& cancel) {
        ON_CALL(c, HealthCheck).WillByDefault([&, idx, cancel] {
          if (idx == 0) {
            cancel->Cancel();
            return absl::FailedPreconditionError("aborted");
          }
          ++rank1_checks;
          return absl::OkStatus();
        });
      });
  EXPECT_THAT(clique.HealthCheck(), StatusIs(StatusCode::kFailedPrecondition));
  EXPECT_EQ(rank1_checks.load(), 0);
}

TEST(GpuCliqueTest, GpuCliqueAbortPropagatesErrorSingleAndMultiComm) {
  EXPECT_THAT(MakeAbortClique({absl::InternalError("e0")}).Abort(),
              StatusIs(StatusCode::kInternal, HasSubstr("e0")));
  EXPECT_THAT(
      MakeAbortClique({absl::DataLossError("r0"), absl::OkStatus()}).Abort(),
      StatusIs(StatusCode::kDataLoss, HasSubstr("r0")));
  EXPECT_THAT(
      MakeAbortClique({absl::DataLossError("r0"), absl::InternalError("r1")})
          .Abort(),
      AnyOf(StatusIs(StatusCode::kDataLoss), StatusIs(StatusCode::kInternal)));
}

TEST(GpuCliqueTest, GpuCliqueAbortsMultipleCommunicatorsConcurrently) {
  absl::Barrier abort_barrier(2);
  absl::btree_map<RankId, std::unique_ptr<Communicator>> comms;
  auto cancel = std::make_shared<CancellationToken>();
  for (size_t i = 0; i < 2; ++i) {
    auto c = std::make_unique<NiceMock<MockGpuCommunicator>>();
    ON_CALL(*c, Abort).WillByDefault([cancel, &abort_barrier] {
      EXPECT_TRUE(cancel->IsCancelled());
      abort_barrier.Block();
      return absl::OkStatus();
    });
    comms[RankId(i)] = std::move(c);
  }
  LockableGpuClique clique(
      GpuCliqueKey({GlobalDeviceId(0), GlobalDeviceId(1)}, 2), std::nullopt,
      std::move(comms), false, std::move(cancel));
  EXPECT_FALSE(clique.IsCancelled());
  EXPECT_OK(clique.Abort());
  EXPECT_TRUE(clique.IsCancelled());
}

TEST(GpuCliqueTest, AbortIsIdempotentAndCachesStatus) {
  auto verify = [](absl::Span<const absl::Status> statuses, StatusCode code) {
    std::atomic<int> calls{0};
    GpuClique clique = MakeAbortClique(statuses, &calls);
    EXPECT_THAT(clique.Abort(), StatusIs(code));
    EXPECT_THAT(clique.Abort(), StatusIs(code));
    EXPECT_EQ(calls.load(), statuses.size());
  };
  verify({absl::InternalError("e0")}, StatusCode::kInternal);
  verify({absl::DataLossError("r0"), absl::OkStatus()}, StatusCode::kDataLoss);
}

TEST(GpuCliqueTest,
     AbortDestroysPreAbortTiedObjectsBeforeCommAbortAndKeepsRegularTied) {
  std::atomic<bool> pre_abort_destroyed{false};
  std::atomic<bool> regular_destroyed{false};
  std::atomic<int> comm_aborts{0};

  struct RegularTied {
    std::atomic<bool>* destroyed;
    ~RegularTied() { destroyed->store(true, std::memory_order_release); }
  };
  struct PreAbortTied {
    GpuClique* clique;
    std::atomic<bool>* pre_abort_destroyed;
    std::atomic<bool>* regular_destroyed;
    std::atomic<int>* comm_aborts;
    ~PreAbortTied() {
      // Calling TieBeforeAbort() here proves `GpuClique::mu_` is not held
      // during pre-abort teardown, rejects new ties, and leaves the caller's
      // unique_ptr intact.
      auto probe = std::make_unique<int>(1);
      EXPECT_THAT(clique->TieBeforeAbort(&probe),
                  StatusIs(StatusCode::kCancelled));
      EXPECT_NE(probe, nullptr);
      EXPECT_EQ(comm_aborts->load(std::memory_order_relaxed), 0);
      EXPECT_FALSE(regular_destroyed->load(std::memory_order_acquire));
      pre_abort_destroyed->store(true, std::memory_order_release);
    }
  };

  {
    GpuClique clique =
        MakeGpuClique(2, [&](MockGpuCommunicator& c, size_t, const CancelPtr&) {
          ON_CALL(c, Abort).WillByDefault([&] {
            EXPECT_TRUE(pre_abort_destroyed.load(std::memory_order_acquire));
            EXPECT_FALSE(regular_destroyed.load(std::memory_order_acquire));
            comm_aborts.fetch_add(1, std::memory_order_relaxed);
            return absl::OkStatus();
          });
        });

    ASSERT_OK_AND_ASSIGN(
        tsl::TiedRef<RegularTied> regular_ref,
        clique.Tie(std::make_unique<RegularTied>(&regular_destroyed)));
    auto pre_abort_obj = std::make_unique<PreAbortTied>(
        &clique, &pre_abort_destroyed, &regular_destroyed, &comm_aborts);
    ASSERT_OK_AND_ASSIGN(tsl::TiedRef<PreAbortTied> pre_abort_ref,
                         clique.TieBeforeAbort(&pre_abort_obj));
    EXPECT_EQ(pre_abort_obj, nullptr);
    EXPECT_FALSE(pre_abort_ref.Expired());
    EXPECT_FALSE(regular_ref.Expired());

    EXPECT_OK(clique.Abort());
    EXPECT_TRUE(pre_abort_destroyed.load(std::memory_order_acquire));
    EXPECT_FALSE(regular_destroyed.load(std::memory_order_acquire));
    EXPECT_EQ(comm_aborts.load(std::memory_order_relaxed), 2);
    EXPECT_TRUE(pre_abort_ref.Expired());
    EXPECT_FALSE(regular_ref.Expired());

    auto rejected = std::make_unique<int>(2);
    EXPECT_THAT(clique.TieBeforeAbort(&rejected),
                StatusIs(StatusCode::kCancelled));
    EXPECT_NE(rejected, nullptr);
  }
  EXPECT_TRUE(regular_destroyed.load(std::memory_order_acquire));
}

TEST(GpuCliqueTest, ConcurrentHealthCheckAndAbortSerializeCleanly) {
  absl::Notification entered_health_check;
  std::atomic<bool> health_check_exited{false};
  GpuClique clique = MakeGpuClique(
      1, [&](MockGpuCommunicator& c, size_t, const CancelPtr& cancel) {
        ON_CALL(c, HealthCheck).WillByDefault([&, cancel] {
          entered_health_check.Notify();
          while (!cancel->IsCancelled()) {
            absl::SleepFor(absl::Milliseconds(1));
          }
          health_check_exited.store(true, std::memory_order_release);
          return absl::FailedPreconditionError("cancelled");
        });
        ON_CALL(c, Abort).WillByDefault([&] {
          EXPECT_TRUE(health_check_exited.load(std::memory_order_acquire));
          return absl::OkStatus();
        });
      });

  absl::Status health_status;
  std::unique_ptr<tsl::Thread> health_thread(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions(), "health_check",
      [&] { health_status = clique.HealthCheck(); }));
  entered_health_check.WaitForNotification();

  EXPECT_OK(clique.Abort());
  health_thread.reset();
  EXPECT_THAT(health_status, StatusIs(StatusCode::kFailedPrecondition));
}

}  // namespace
}  // namespace xla::gpu
