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

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/pjrt/c/pjrt_c_api_device_event.h"
#include "xla/pjrt/device_event.h"
#include "xla/tsl/concurrency/ref_count.h"

namespace xla {
namespace {

int AccessDelta(bool exclusive) { return exclusive ? -1 : 1; }

bool IsPending(PjRtDeviceEventPtr event) {
  return event && event.state() == PJRT_DeviceEvent_State_Unavailable;
}

}  // namespace

absl::StatusOr<tsl::RCReference<ActiveSliceLease>>
SliceLeaseTable::AcquireShared(int64_t start, int64_t end) {
  return Acquire(start, end, /*exclusive=*/false);
}

absl::StatusOr<tsl::RCReference<ActiveSliceLease>>
SliceLeaseTable::AcquireExclusive(int64_t start, int64_t end) {
  return Acquire(start, end, /*exclusive=*/true);
}

absl::StatusOr<tsl::RCReference<ActiveSliceLease>> SliceLeaseTable::Acquire(
    int64_t start, int64_t end, bool exclusive) {
  CHECK_GE(start, 0);
  CHECK_LE(start, end);
  {
    absl::MutexLock lock(mu_);
    CHECK(!invalidated_);
    if (start < end && HasConflictLocked(start, end, exclusive)) {
      return absl::FailedPreconditionError(
          absl::StrFormat("Slice lease [%d, %d) (%s) conflicts with an active "
                          "lease.",
                          start, end, exclusive ? "write" : "read"));
    }
    AdjustRangeLocked(start, end, AccessDelta(exclusive));
    ++active_lease_count_;
  }
  return tsl::MakeRef<ActiveSliceLease>(tsl::FormRef(this), start, end,
                                        exclusive);
}

absl::InlinedVector<PjRtDeviceEventRef, 2>
SliceLeaseTable::GetPendingUsageEvents(int64_t start, int64_t end) {
  CHECK_GE(start, 0);
  CHECK_LE(start, end);
  absl::InlinedVector<PjRtDeviceEventRef, 2> result;
  if (start == end) {
    return result;
  }
  absl::InlinedVector<PjRtDeviceEventRef, 4> ready;
  absl::MutexLock lock(mu_);
  CHECK(!invalidated_);
  ready = TakeReadyEventsLocked();
  for (const PendingUsageEvent& entry : pending_usage_events_) {
    if (entry.start < entry.end && entry.start < end && start < entry.end) {
      result.push_back(entry.event);
    }
  }
  return result;
}

bool SliceLeaseTable::HasActiveLeases() {
  absl::InlinedVector<PjRtDeviceEventRef, 4> ready;
  absl::MutexLock lock(mu_);
  if (active_lease_count_ > 0) {
    return true;
  }
  ready = TakeReadyEventsLocked();
  return !pending_usage_events_.empty();
}

bool SliceLeaseTable::RegisterAlias(CommonPjRtBufferImpl* absl_nonnull alias) {
  CHECK_NE(alias, nullptr);
  absl::MutexLock lock(mu_);
  if (invalidated_) {
    return false;
  }
  CHECK(aliases_.insert(alias).second);
  return true;
}

bool SliceLeaseTable::UnregisterAlias(
    CommonPjRtBufferImpl* absl_nonnull alias) {
  CHECK_NE(alias, nullptr);
  absl::MutexLock lock(mu_);
  if (aliases_.erase(alias) > 0) {
    DCHECK_NE(in_flight_, alias);
    return true;
  }
  auto not_in_flight = [this, alias]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    return in_flight_ != alias;
  };
  mu_.Await(absl::Condition(&not_in_flight));
  return false;
}

PjRtDeviceEventRefVector SliceLeaseTable::InvalidateAll(
    absl::FunctionRef<void(CommonPjRtBufferImpl*)> release_alias) {
  absl::InlinedVector<PendingUsageEvent, kMinPruneThreshold> drained_events;
  PjRtDeviceEventRefVector pending;
  absl::MutexLock lock(mu_);
  CHECK(!invalidated_);
  invalidated_ = true;
  state_.clear();
  active_lease_count_ = 0;
  drained_events.swap(pending_usage_events_);
  prune_threshold_ = kMinPruneThreshold;
  // Snapshot once so draining stays linear instead of rescanning from slot 0 on
  // each `begin()`. `invalidated_` blocks new insertions, so an erased address
  // cannot be reused in `aliases_` while `mu_` is unlocked.
  absl::InlinedVector<CommonPjRtBufferImpl*, 4> aliases(aliases_.begin(),
                                                        aliases_.end());
  for (CommonPjRtBufferImpl* alias : aliases) {
    if (aliases_.erase(alias) == 0) {
      continue;
    }
    in_flight_ = alias;
    mu_.unlock();
    release_alias(alias);
    mu_.lock();
    in_flight_ = nullptr;
  }
  DCHECK(aliases_.empty());
  // Release backing storage so surviving invalidated aliases only retain an
  // empty table (`erase()` keeps capacity).
  absl::flat_hash_set<CommonPjRtBufferImpl*>().swap(aliases_);
  for (PendingUsageEvent& entry : drained_events) {
    if (IsPending(entry.event.ptr())) {
      pending.push_back(std::move(entry.event));
    }
  }
  return pending;
}

bool SliceLeaseTable::HasConflictLocked(int64_t start, int64_t end,
                                        bool exclusive) const {
  auto it = state_.upper_bound(start);
  if (it != state_.begin()) {
    --it;
  }
  for (; it != state_.end() && it->first < end; ++it) {
    if (it->second < 0 || (exclusive && it->second > 0)) {
      return true;
    }
  }
  return false;
}

void SliceLeaseTable::AdjustRangeLocked(int64_t start, int64_t end, int delta) {
  if (start == end) {
    return;
  }
  auto count_at = [this](int64_t pos) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    auto it = state_.upper_bound(pos);
    return it == state_.begin() ? 0 : std::prev(it)->second;
  };
  const int start_val = count_at(start);
  const int end_val = count_at(end);
  auto start_it = state_.try_emplace(start, start_val).first;
  auto [end_it, end_inserted] = state_.try_emplace(end, end_val);
  if (end_inserted) {
    // Inserting into absl::btree_map invalidates existing iterators.
    start_it = state_.find(start);
  }
  for (auto it = start_it; it != end_it; ++it) {
    it->second += delta;
    DCHECK_GE(it->second, -1);
  }
  auto erase_if_redundant =
      [this](absl::btree_map<int64_t, int>::iterator it)
          ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
            const int prev = it == state_.begin() ? 0 : std::prev(it)->second;
            if (it->second == prev) {
              state_.erase(it);
              return true;
            }
            return false;
          };
  if (erase_if_redundant(end_it)) {
    start_it = state_.find(start);
  }
  erase_if_redundant(start_it);
}

absl::InlinedVector<PjRtDeviceEventRef, 4>
SliceLeaseTable::TakeReadyEventsLocked() {
  absl::InlinedVector<PjRtDeviceEventRef, 4> ready;
  absl::erase_if(pending_usage_events_, [&ready](PendingUsageEvent& entry) {
    if (IsPending(entry.event.ptr())) {
      return false;
    }
    ready.push_back(std::move(entry.event));
    return true;
  });
  prune_threshold_ =
      std::max(kMinPruneThreshold, 2 * pending_usage_events_.size());
  return ready;
}

ActiveSliceLease::ActiveSliceLease(tsl::RCReference<SliceLeaseTable> table,
                                   int64_t start, int64_t end, bool exclusive)
    : table_(std::move(table)),
      start_(start),
      end_(end),
      exclusive_(exclusive),
      released_(false) {}

bool ActiveSliceLease::RecordPendingUsageEvents(
    absl::Span<const PjRtDeviceEventRef> usage_events) {
  CHECK(!exclusive_);
  absl::InlinedVector<PjRtDeviceEventRef, 4> ready;
  absl::MutexLock lock(table_->mu_);
  CHECK(!released_);
  if (table_->invalidated_) {
    return false;
  }
  bool pruned = false;
  for (const PjRtDeviceEventRef& ev : usage_events) {
    if (!IsPending(ev.ptr())) {
      continue;
    }
    if (!pruned &&
        table_->pending_usage_events_.size() >= table_->prune_threshold_) {
      ready = table_->TakeReadyEventsLocked();
      pruned = true;
    }
    table_->pending_usage_events_.push_back({start_, end_, ev});
  }
  if (pruned) {
    table_->prune_threshold_ =
        std::max(SliceLeaseTable::kMinPruneThreshold,
                 2 * table_->pending_usage_events_.size());
  }
  return true;
}

bool ActiveSliceLease::TryRelease() {
  absl::MutexLock lock(table_->mu_);
  if (released_) {
    return false;
  }
  released_ = true;
  if (!table_->invalidated_) {
    table_->AdjustRangeLocked(start_, end_, -AccessDelta(exclusive_));
    CHECK_GT(table_->active_lease_count_, 0);
    --table_->active_lease_count_;
  }
  return true;
}

}  // namespace xla
