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

#include "xla/pjrt/slice_lease.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <memory>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/synchronization/notification.h"
#include "xla/pjrt/device_event.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/platform/env.h"

namespace xla {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::ResultOf;

void* RawEvent(const PjRtDeviceEventRef& event) {
  return event.ptr().ToC().device_event;
}

TEST(SliceLeaseTableTest, OverlappingSharedLeasesReleaseIndependently) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> first,
                       table->AcquireShared(0, 8));
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> second,
                       table->AcquireShared(4, 12));

  first.reset();

  EXPECT_OK(table->AcquireExclusive(0, 4));
  EXPECT_THAT(table->AcquireExclusive(4, 8),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  second.reset();
  EXPECT_OK(table->AcquireExclusive(4, 12));
}

TEST(SliceLeaseTableTest, ExclusiveLeaseRejectsOverlappingNonEmptyLeases) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> lease,
                       table->AcquireExclusive(4, 12));

  EXPECT_TRUE(lease->is_exclusive());
  EXPECT_THAT(table->AcquireShared(0, 8),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(table->AcquireExclusive(8, 16),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_OK(table->AcquireExclusive(4, 4));
  EXPECT_OK(table->AcquireExclusive(6, 6));
  EXPECT_OK(table->AcquireShared(6, 6));
}

TEST(SliceLeaseTableTest, ReleasingExclusiveLeaseKeepsNeighborsExclusive) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> left,
                       table->AcquireExclusive(0, 4));
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> middle,
                       table->AcquireExclusive(4, 12));
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> right,
                       table->AcquireExclusive(12, 16));

  middle.reset();

  EXPECT_OK(table->AcquireExclusive(4, 12));
  EXPECT_THAT(table->AcquireShared(0, 4),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(table->AcquireShared(12, 16),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(SliceLeaseTableTest, TryReleaseFreesRangeOnce) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> lease,
                       table->AcquireExclusive(0, 8));

  EXPECT_TRUE(lease->TryRelease());
  EXPECT_FALSE(lease->TryRelease());
  EXPECT_OK(table->AcquireExclusive(0, 8));
}

TEST(SliceLeaseTableTest, SharedOwnershipKeepsRangeReservedUntilLastDrop) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> first,
                       table->AcquireShared(0, 8));
  tsl::RCReference<ActiveSliceLease> second = first;

  first.reset();
  EXPECT_THAT(table->AcquireExclusive(0, 8),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  second.reset();
  EXPECT_OK(table->AcquireExclusive(0, 8));
}

TEST(SliceLeaseTableTest, HasActiveLeasesTracksEmptyLeases) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  EXPECT_FALSE(table->HasActiveLeases());

  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> empty,
                       table->AcquireShared(0, 0));
  EXPECT_TRUE(table->HasActiveLeases());

  empty.reset();
  EXPECT_FALSE(table->HasActiveLeases());
}

TEST(SliceLeaseTableTest, TableReturnsOwningTable) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  auto other = tsl::MakeRef<SliceLeaseTable>();
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> lease,
                       table->AcquireExclusive(0, 8));

  EXPECT_EQ(lease->table(), table);
  EXPECT_NE(lease->table(), other);
}

TEST(SliceLeaseTableTest, GetPendingUsageEventsReturnsOnlyOverlappingPending) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  auto pending_av = tsl::MakeConstructedAsyncValueRef<bool>(true);
  auto empty_av = tsl::MakeConstructedAsyncValueRef<bool>(true);
  PjRtDeviceEventRef pending(pending_av);
  PjRtDeviceEventRef empty_event(empty_av);
  PjRtDeviceEventRef ready(tsl::MakeAvailableAsyncValueRef<bool>(true));
  PjRtDeviceEventRef errored(tsl::AsyncValueRef<bool>(
      tsl::MakeErrorAsyncValueRef(absl::CancelledError("read failed"))));

  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> reader,
                       table->AcquireShared(4, 12));
  EXPECT_TRUE(reader->RecordPendingUsageEvents({pending, ready, errored}));
  reader.reset();

  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> empty_reader,
                       table->AcquireShared(6, 6));
  EXPECT_TRUE(empty_reader->RecordPendingUsageEvents({empty_event}));
  empty_reader.reset();

  EXPECT_THAT(table->GetPendingUsageEvents(0, 4), IsEmpty());
  EXPECT_THAT(table->GetPendingUsageEvents(12, 16), IsEmpty());
  EXPECT_THAT(table->GetPendingUsageEvents(6, 6), IsEmpty());
  EXPECT_THAT(table->GetPendingUsageEvents(0, 8),
              ElementsAre(ResultOf(RawEvent, RawEvent(pending))));
  EXPECT_THAT(table->GetPendingUsageEvents(8, 16),
              ElementsAre(ResultOf(RawEvent, RawEvent(pending))));

  pending_av.SetStateConcrete();
  EXPECT_THAT(table->GetPendingUsageEvents(4, 12), IsEmpty());
}

TEST(SliceLeaseTableTest, HasActiveLeasesTracksPendingEventsUntilAvailable) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  auto pending_av = tsl::MakeConstructedAsyncValueRef<bool>(true);
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> reader,
                       table->AcquireShared(0, 8));
  EXPECT_TRUE(
      reader->RecordPendingUsageEvents({PjRtDeviceEventRef(pending_av)}));
  reader.reset();

  EXPECT_TRUE(table->HasActiveLeases());
  pending_av.SetError(absl::CancelledError("aborted"));
  EXPECT_FALSE(table->HasActiveLeases());
}

TEST(SliceLeaseTableTest, RecordPendingUsageEventsPrunesAtDoublingThreshold) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> reader,
                       table->AcquireShared(0, 8));
  auto make_pending = [] {
    return PjRtDeviceEventRef(tsl::MakeConstructedAsyncValueRef<bool>(true));
  };
  auto first = tsl::MakeConstructedAsyncValueRef<bool>(true);
  auto second = tsl::MakeConstructedAsyncValueRef<bool>(true);
  auto kept = tsl::MakeConstructedAsyncValueRef<bool>(true);
  PjRtDeviceEventRef ready(tsl::MakeAvailableAsyncValueRef<bool>(true));

  EXPECT_TRUE(reader->RecordPendingUsageEvents({
      PjRtDeviceEventRef(first),
      PjRtDeviceEventRef(second),
      PjRtDeviceEventRef(kept),
      make_pending(),
  }));
  first.SetStateConcrete();

  // Already-ready inputs do not trigger a prune.
  EXPECT_TRUE(reader->RecordPendingUsageEvents({ready}));
  EXPECT_FALSE(first.IsUnique());

  // Reaching the initial threshold of 4 prunes `first` and doubles the
  // threshold to 8 (4 live events remain after insertion).
  EXPECT_TRUE(reader->RecordPendingUsageEvents({make_pending()}));
  EXPECT_TRUE(first.IsUnique());

  // Completing one event does not trigger a rescan until size reaches 8.
  second.SetStateConcrete();
  EXPECT_TRUE(reader->RecordPendingUsageEvents({
      make_pending(),
      make_pending(),
      make_pending(),
      make_pending(),
  }));
  EXPECT_FALSE(second.IsUnique());

  EXPECT_TRUE(reader->RecordPendingUsageEvents({make_pending()}));
  EXPECT_TRUE(second.IsUnique());
  EXPECT_FALSE(kept.IsUnique());
}

TEST(SliceLeaseTableTest, InvalidateAllReturnsPendingEventsAndRejectsRecords) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  auto pending_av = tsl::MakeConstructedAsyncValueRef<bool>(true);
  auto completed_av = tsl::MakeConstructedAsyncValueRef<bool>(true);
  PjRtDeviceEventRef pending(pending_av);
  PjRtDeviceEventRef completed(completed_av);

  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> dropped,
                       table->AcquireShared(0, 8));
  EXPECT_TRUE(dropped->RecordPendingUsageEvents({pending, completed}));
  dropped.reset();
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> surviving,
                       table->AcquireShared(0, 8));
  completed_av.SetStateConcrete();

  PjRtDeviceEventRefVector drained =
      table->InvalidateAll([](CommonPjRtBufferImpl*) {});

  ASSERT_EQ(drained.size(), 1);
  EXPECT_EQ(drained[0].ToC().device_event, RawEvent(pending));
  EXPECT_FALSE(table->HasActiveLeases());
  EXPECT_FALSE(surviving->RecordPendingUsageEvents({pending}));
}

TEST(SliceLeaseTableTest, InvalidateAllClearsLeasesAndRejectsNewAliases) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  ASSERT_OK_AND_ASSIGN(tsl::RCReference<ActiveSliceLease> lease,
                       table->AcquireExclusive(0, 8));
  int storage[3] = {};
  auto* kept = reinterpret_cast<CommonPjRtBufferImpl*>(&storage[0]);
  auto* removed = reinterpret_cast<CommonPjRtBufferImpl*>(&storage[1]);
  auto* late = reinterpret_cast<CommonPjRtBufferImpl*>(&storage[2]);
  ASSERT_TRUE(table->RegisterAlias(kept));
  ASSERT_TRUE(table->RegisterAlias(removed));
  EXPECT_TRUE(table->UnregisterAlias(removed));

  std::vector<CommonPjRtBufferImpl*> released;
  table->InvalidateAll(
      [&released](CommonPjRtBufferImpl* alias) { released.push_back(alias); });

  EXPECT_THAT(released, ElementsAre(kept));
  EXPECT_FALSE(table->UnregisterAlias(kept));
  EXPECT_FALSE(table->HasActiveLeases());
  EXPECT_FALSE(table->RegisterAlias(late));
  EXPECT_TRUE(lease->TryRelease());
  EXPECT_FALSE(lease->TryRelease());
}

TEST(SliceLeaseTableTest, InvalidateAllSkipsAliasUnregisteredDuringCallback) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  int storage[2] = {};
  auto* first = reinterpret_cast<CommonPjRtBufferImpl*>(&storage[0]);
  auto* second = reinterpret_cast<CommonPjRtBufferImpl*>(&storage[1]);
  ASSERT_TRUE(table->RegisterAlias(first));
  ASSERT_TRUE(table->RegisterAlias(second));

  std::vector<CommonPjRtBufferImpl*> released;
  table->InvalidateAll([&](CommonPjRtBufferImpl* alias) {
    released.push_back(alias);
    EXPECT_TRUE(table->UnregisterAlias(alias == first ? second : first));
  });

  EXPECT_EQ(released.size(), 1);
}

TEST(SliceLeaseTableTest, UnregisterAliasWaitsForInFlightInvalidation) {
  auto table = tsl::MakeRef<SliceLeaseTable>();
  int storage[2] = {};
  auto* alias = reinterpret_cast<CommonPjRtBufferImpl*>(&storage[0]);
  auto* successor = reinterpret_cast<CommonPjRtBufferImpl*>(&storage[1]);
  ASSERT_TRUE(table->RegisterAlias(alias));

  absl::Notification entered;
  absl::Notification allow_finish;
  absl::Notification unregister_started;
  absl::Notification unregister_done;
  std::atomic<bool> callback_finished = false;

  std::unique_ptr<tsl::Thread> invalidator(
      tsl::Env::Default()->StartThread(tsl::ThreadOptions{}, "invalidate", [&] {
        table->InvalidateAll([&](CommonPjRtBufferImpl* current) {
          EXPECT_EQ(current, alias);
          entered.Notify();
          allow_finish.WaitForNotification();
          callback_finished.store(true, std::memory_order_release);
        });
      }));
  entered.WaitForNotification();
  EXPECT_FALSE(table->RegisterAlias(successor));

  std::unique_ptr<tsl::Thread> unregisterer(
      tsl::Env::Default()->StartThread(tsl::ThreadOptions{}, "unregister", [&] {
        unregister_started.Notify();
        EXPECT_FALSE(table->UnregisterAlias(alias));
        EXPECT_TRUE(callback_finished.load(std::memory_order_acquire));
        unregister_done.Notify();
      }));
  unregister_started.WaitForNotification();
  EXPECT_FALSE(unregister_done.HasBeenNotified());

  allow_finish.Notify();
}

}  // namespace
}  // namespace xla
