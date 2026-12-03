/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/pjrt/se/event_pool.h"

#include <atomic>
#include <memory>
#include <utility>

#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {

EventPool::Handle::~Handle() {
  // event_ == nullptr is ONLY possible when Handle is in an invalid
  // 'moved from' state.
  if (pool_ && event_) {
    absl::MutexLock lock(pool_->mu_free_events_);
    pool_->free_events_.push(std::move(event_));
  }
}

EventPool::EventPool(bool allow_reuse) : allow_reuse_(allow_reuse) {}

absl::StatusOr<EventPool::Handle> EventPool::AllocateEvent(
    se::StreamExecutor* executor) {
  std::unique_ptr<se::Event> event;

  EventPool* pool = nullptr;
  if (allow_reuse_) {
    pool = this;
    absl::MutexLock lock(mu_free_events_);
    if (!free_events_.empty()) {
      event = std::move(free_events_.top());
      free_events_.pop();
    }
  }
  if (!event) {
    ABSL_ASSIGN_OR_RETURN(event, executor->CreateEvent());
  }
  return EventPool::Handle(pool, std::move(event));
}

void EventPool::ThenRecordEvent(se::Stream* stream, EventPool::Handle& handle) {
  StreamRecordLock* stream_lock = nullptr;
  {
    absl::MutexLock lock(mu_stream_locks_);
    StreamRecordLock& entry = stream_locks_[stream];
    ++entry.active_recorders;
    stream_lock = &entry;
  }
  struct StreamLockReleaser {
    EventPool* pool;
    se::Stream* stream;
    ~StreamLockReleaser() {
      absl::MutexLock lock(pool->mu_stream_locks_);
      auto it = pool->stream_locks_.find(stream);
      if (it != pool->stream_locks_.end() &&
          --it->second.active_recorders == 0) {
        pool->stream_locks_.erase(it);
      }
    }
  } releaser{this, stream};
  absl::MutexLock lock(stream_lock->mu);
  stream->RecordEvent(handle.event_.get()).IgnoreError();
  handle.sequence_number_ =
      next_sequence_number_.fetch_add(1, std::memory_order_relaxed);
}

absl::StatusOr<EventPool::Handle> EventPool::ThenAllocateAndRecordEvent(
    se::Stream* stream) {
  ABSL_ASSIGN_OR_RETURN(EventPool::Handle handle,
                        AllocateEvent(stream->parent()));
  ThenRecordEvent(stream, handle);
  return handle;
}

}  // namespace xla
