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

#ifndef XLA_PJRT_SLICE_LEASE_H_
#define XLA_PJRT_SLICE_LEASE_H_

#include <cstddef>
#include <cstdint>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/pjrt/device_event.h"
#include "xla/tsl/concurrency/ref_count.h"

namespace xla {

class ActiveSliceLease;
class CommonPjRtBufferImpl;

// Tracks active half-open [start, end) byte-range leases, pending usage events
// from dropped shared leases, and live alias buffers across a parent
// PjRtBuffer's in-place donation lineage.
//
// Thread-safe. Uses a leaf lock and never holds it while invoking callbacks or
// acquiring external locks.
class SliceLeaseTable : public tsl::ReferenceCounted<SliceLeaseTable> {
 public:
  SliceLeaseTable() = default;
  SliceLeaseTable(const SliceLeaseTable&) = delete;
  SliceLeaseTable& operator=(const SliceLeaseTable&) = delete;

  // Acquires a shared lease on [start, end) (0 <= start <= end). Non-empty
  // ranges conflict with overlapping exclusive leases and return
  // FAILED_PRECONDITION. Empty ranges never conflict. Must not be called after
  // `InvalidateAll()`.
  absl::StatusOr<tsl::RCReference<ActiveSliceLease>> AcquireShared(
      int64_t start, int64_t end);

  // Acquires an exclusive lease on [start, end) (0 <= start <= end). Non-empty
  // ranges conflict with any overlapping active lease and return
  // FAILED_PRECONDITION. Empty ranges never conflict. Must not be called after
  // `InvalidateAll()`.
  absl::StatusOr<tsl::RCReference<ActiveSliceLease>> AcquireExclusive(
      int64_t start, int64_t end);

  // Returns still-pending usage events recorded from dropped shared leases
  // overlapping [start, end) (0 <= start <= end). Empty ranges never overlap.
  // Must not be called after `InvalidateAll()`.
  absl::InlinedVector<PjRtDeviceEventRef, 2> GetPendingUsageEvents(
      int64_t start, int64_t end);

  // Returns true if any active lease or pending usage event from a dropped
  // shared lease remains.
  bool HasActiveLeases();

  // Registers a live alias buffer for invalidation. Returns false without
  // registering if `InvalidateAll()` has already started.
  bool RegisterAlias(CommonPjRtBufferImpl* absl_nonnull alias);

  // Removes `alias` and blocks until any in-progress `InvalidateAll()` callback
  // for `alias` returns, so callers may safely destroy `alias` afterward.
  // Returns true if `alias` was removed, or false if it was not registered or
  // `InvalidateAll()` had already removed it.
  bool UnregisterAlias(CommonPjRtBufferImpl* absl_nonnull alias);

  // Marks the table invalidated, clears all tracked ranges and pending events,
  // calls `release_alias` once per registered alias with the table mutex
  // unlocked, and returns all still-pending events recorded from dropped
  // shared leases. Must be called at most once. `release_alias` must not call
  // `UnregisterAlias()` on the alias passed to it (or block on another thread
  // doing so), or it will deadlock.
  PjRtDeviceEventRefVector InvalidateAll(
      absl::FunctionRef<void(CommonPjRtBufferImpl*)> release_alias);

 private:
  friend class ActiveSliceLease;

  struct PendingUsageEvent {
    int64_t start;
    int64_t end;
    PjRtDeviceEventRef event;
  };

  static constexpr size_t kMinPruneThreshold = 4;

  absl::StatusOr<tsl::RCReference<ActiveSliceLease>> Acquire(int64_t start,
                                                             int64_t end,
                                                             bool exclusive);

  bool HasConflictLocked(int64_t start, int64_t end, bool exclusive) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  void AdjustRangeLocked(int64_t start, int64_t end, int delta)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  // Removes already-available entries from `pending_usage_events_`, resets
  // `prune_threshold_`, and returns the removed event refs so callers destroy
  // them after unlocking `mu_`.
  absl::InlinedVector<PjRtDeviceEventRef, 4> TakeReadyEventsLocked()
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  absl::Mutex mu_;

  // Step function mapping offset to lease count on [offset, next_offset): 0 is
  // free, -1 is an exclusive writer, and > 0 is the shared reader count.
  // Implicitly 0 before begin(), with no adjacent equal values.
  absl::btree_map<int64_t, int> state_ ABSL_GUARDED_BY(mu_);

  // Pending usage events converted from dropped shared leases, retained until
  // available or drained by `InvalidateAll()`.
  absl::InlinedVector<PendingUsageEvent, kMinPruneThreshold>
      pending_usage_events_ ABSL_GUARDED_BY(mu_);

  // Next `pending_usage_events_` size at which recording prunes ready entries.
  // Doubled after each prune so insertion stays amortized O(1).
  size_t prune_threshold_ ABSL_GUARDED_BY(mu_) = kMinPruneThreshold;

  int64_t active_lease_count_ ABSL_GUARDED_BY(mu_) = 0;

  bool invalidated_ ABSL_GUARDED_BY(mu_) = false;

  absl::flat_hash_set<CommonPjRtBufferImpl*> aliases_ ABSL_GUARDED_BY(mu_);

  // Alias currently being passed to `InvalidateAll()`'s callback.
  CommonPjRtBufferImpl* in_flight_ ABSL_GUARDED_BY(mu_) = nullptr;
};

// Handle for one lease in a `SliceLeaseTable`, shared by all owners keeping the
// range reserved (such as the alias buffer, external references, or pending
// completion callbacks for dropped exclusive leases). Releases the range when
// `TryRelease()` is called or when the last owner is destroyed.
class ActiveSliceLease : public tsl::ReferenceCounted<ActiveSliceLease> {
 public:
  ActiveSliceLease(tsl::RCReference<SliceLeaseTable> table, int64_t start,
                   int64_t end, bool exclusive);
  ActiveSliceLease(const ActiveSliceLease&) = delete;
  ActiveSliceLease& operator=(const ActiveSliceLease&) = delete;
  ~ActiveSliceLease() { TryRelease(); }

  const tsl::RCReference<SliceLeaseTable>& table() const { return table_; }

  bool is_exclusive() const { return exclusive_; }

  // Records still-pending usage events on this shared lease's range so
  // `GetPendingUsageEvents()` returns them for overlapping ranges and
  // `InvalidateAll()` returns them if still pending when the parent drops.
  // Must be called on a shared (`!is_exclusive()`) lease before it is released.
  // Returns false without recording if the table has already been invalidated.
  bool RecordPendingUsageEvents(
      absl::Span<const PjRtDeviceEventRef> usage_events);

  // Releases the lease from its table. Returns false if already released.
  bool TryRelease();

 private:
  const tsl::RCReference<SliceLeaseTable> table_;
  const int64_t start_;
  const int64_t end_;
  const bool exclusive_;
  bool released_ ABSL_GUARDED_BY(table_->mu_);
};

}  // namespace xla

#endif  // XLA_PJRT_SLICE_LEASE_H_
