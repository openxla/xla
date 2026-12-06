/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/cpu/runtime/collective_trace.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace xla::cpu {
namespace {

uint64_t SaturatingAdd(uint64_t lhs, uint64_t rhs) {
  constexpr uint64_t max = std::numeric_limits<uint64_t>::max();
  return rhs > max - lhs ? max : lhs + rhs;
}

size_t PercentileIndex(size_t count, size_t percent) {
  // Nearest rank, with the product split so it cannot overflow.
  return (count / 100) * percent +
         ((count % 100) * percent + 99) / 100 - 1;
}

}  // namespace

void CollectiveTraceRecorder::Configure(size_t capacity) {
  std::vector<CollectiveTraceEvent> ring(capacity);
  std::lock_guard lock(mutex_);
  ring_.swap(ring);
  next_slot_ = 0;
  overwritten_ = 0;
  in_flight_overwritten_ = 0;
  enabled_.store(capacity != 0, std::memory_order_relaxed);
}

CollectiveTraceRecorder::Ticket CollectiveTraceRecorder::Begin(
    CollectiveTraceContext context, Clock::time_point now) {
  std::lock_guard lock(mutex_);
  if (ring_.empty() || last_sequence_ == std::numeric_limits<uint64_t>::max()) {
    return {};
  }
  const size_t slot = next_slot_;
  next_slot_ = (slot + 1) % ring_.size();
  auto& event = ring_[slot];
  if (event.sequence != 0) {
    ++overwritten_;
    if (!event.completed) {
      ++in_flight_overwritten_;
    }
  }
  event = CollectiveTraceEvent{};
  event.sequence = ++last_sequence_;
  event.context = context;
  event.started = now;
  return Ticket{event.sequence, slot};
}

CollectiveTraceEvent* CollectiveTraceRecorder::Find(Ticket ticket) {
  if (ticket.sequence == 0 || ticket.slot >= ring_.size() ||
      ring_[ticket.slot].sequence != ticket.sequence) {
    return nullptr;
  }
  return &ring_[ticket.slot];
}

void CollectiveTraceRecorder::CliqueResolved(
    Ticket ticket, int64_t participants, int32_t rank, Clock::time_point now) {
  std::lock_guard lock(mutex_);
  auto* event = Find(ticket);
  if (event && event->stage == CollectiveTraceStage::kRendezvous) {
    event->stage = CollectiveTraceStage::kCommunicatorLookup;
    event->participants = participants;
    event->rank = rank;
    event->clique_resolved = now;
  }
}

void CollectiveTraceRecorder::TransportStarted(Ticket ticket,
                                                Clock::time_point now) {
  std::lock_guard lock(mutex_);
  auto* event = Find(ticket);
  if (event && event->stage == CollectiveTraceStage::kCommunicatorLookup) {
    event->stage = CollectiveTraceStage::kTransport;
    event->transport_started = now;
  }
}

void CollectiveTraceRecorder::Finish(
    Ticket ticket, int status_code, Clock::time_point now) {
  std::lock_guard lock(mutex_);
  auto* event = Find(ticket);
  if (event && !event->completed) {
    event->stage = CollectiveTraceStage::kCompleted;
    event->completed = now;
    event->status_code = status_code;
  }
}

CollectiveTraceSnapshot CollectiveTraceRecorder::Snapshot(
    std::optional<int64_t> run_id) const {
  std::lock_guard lock(mutex_);
  CollectiveTraceSnapshot snapshot;
  snapshot.overwritten = overwritten_;
  snapshot.in_flight_overwritten = in_flight_overwritten_;
  for (size_t i = 0, slot = next_slot_; i < ring_.size(); ++i) {
    const auto& event = ring_[slot];
    if (event.sequence != 0 && (!run_id || event.context.run_id == *run_id)) {
      snapshot.events.push_back(event);
    }
    slot = (slot + 1) % ring_.size();
  }
  return snapshot;
}

std::vector<CollectiveTraceSummary> SummarizeCollectiveTrace(
    const CollectiveTraceSnapshot& snapshot) {
  struct Accumulator {
    CollectiveTraceSummary summary{};
    std::vector<std::chrono::nanoseconds> durations;
  };
  std::map<CollectiveTraceKind, Accumulator> groups;
  for (const auto& event : snapshot.events) {
    auto& [summary, durations] = groups[event.context.kind];
    summary.kind = event.context.kind;
    if (!event.completed) {
      ++summary.in_flight;
      continue;
    }
    ++summary.completed;
    if (event.status_code != 0) {
      ++summary.failed;
      continue;
    }
    summary.input_bytes = SaturatingAdd(summary.input_bytes,
                                        event.context.input_bytes);
    summary.output_bytes = SaturatingAdd(summary.output_bytes,
                                         event.context.output_bytes);
    durations.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(
        *event.completed - event.started));
  }
  std::vector<CollectiveTraceSummary> result;
  result.reserve(groups.size());
  for (auto& [kind, group] : groups) {
    auto& [summary, durations] = group;
    if (!durations.empty()) {
      std::sort(durations.begin(), durations.end());
      summary.p50 = durations[PercentileIndex(durations.size(), 50)];
      summary.p95 = durations[PercentileIndex(durations.size(), 95)];
    }
    result.push_back(summary);
  }
  return result;
}

CollectiveTraceRecorder& GetCpuCollectiveTrace() {
  // Completion callbacks can outlive other process-wide runtime objects.
  static auto* recorder = new CollectiveTraceRecorder;
  return *recorder;
}

}  // namespace xla::cpu
