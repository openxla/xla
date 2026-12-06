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

#ifndef XLA_BACKENDS_CPU_RUNTIME_COLLECTIVE_TRACE_H_
#define XLA_BACKENDS_CPU_RUNTIME_COLLECTIVE_TRACE_H_

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <mutex>
#include <optional>
#include <vector>

namespace xla::cpu {

enum class CollectiveTraceKind {
  kAllGather,
  kAllReduce,
  kAllToAll,
  kCollectivePermute,
  kReduceScatter,
};

enum class CollectiveTraceStage {
  kRendezvous,
  kCommunicatorLookup,
  kTransport,
  kCompleted
};

struct CollectiveTraceContext {
  int64_t run_id = 0;
  int64_t op_id = 0;
  int64_t device_id = 0;
  CollectiveTraceKind kind = CollectiveTraceKind::kAllGather;
  bool cross_module = false;
  uint64_t input_bytes = 0;
  uint64_t output_bytes = 0;
};

struct CollectiveTraceEvent {
  using TimePoint = std::chrono::steady_clock::time_point;
  uint64_t sequence = 0;
  CollectiveTraceContext context;
  CollectiveTraceStage stage = CollectiveTraceStage::kRendezvous;
  int64_t participants = 0;
  int32_t rank = -1;
  TimePoint started;
  std::optional<TimePoint> clique_resolved;
  std::optional<TimePoint> transport_started;
  std::optional<TimePoint> completed;
  int status_code = 0;
};

struct CollectiveTraceSnapshot {
  std::vector<CollectiveTraceEvent> events;
  uint64_t overwritten = 0;
  uint64_t in_flight_overwritten = 0;
};

struct CollectiveTraceSummary {
  CollectiveTraceKind kind;
  uint64_t completed = 0;
  uint64_t failed = 0;
  uint64_t in_flight = 0;
  uint64_t input_bytes = 0;
  uint64_t output_bytes = 0;
  std::chrono::nanoseconds p50{};
  std::chrono::nanoseconds p95{};
};

std::vector<CollectiveTraceSummary> SummarizeCollectiveTrace(
    const CollectiveTraceSnapshot& snapshot);

// Writes a Chrome Trace Event JSON document. Timestamps are relative to this
// snapshot and are not synchronized with snapshots taken on other hosts.
void WriteCollectiveTraceJson(const CollectiveTraceSnapshot& snapshot,
                              int64_t process_id, std::ostream& output);

// Configure(0) disables recording. Reconfiguration clears the ring, and
// tickets from prior configurations cannot update new events.
class CollectiveTraceRecorder {
 public:
  using Clock = std::chrono::steady_clock;
  struct Ticket {
    uint64_t sequence = 0;
    size_t slot = 0;
  };

  bool enabled() const { return enabled_.load(std::memory_order_relaxed); }
  void Configure(size_t capacity);
  Ticket Begin(CollectiveTraceContext context, Clock::time_point now);
  void CliqueResolved(Ticket ticket, int64_t participants, int32_t rank,
                      Clock::time_point now);
  void TransportStarted(Ticket ticket, Clock::time_point now);
  void Finish(Ticket ticket, int status_code, Clock::time_point now);
  CollectiveTraceSnapshot Snapshot(
      std::optional<int64_t> run_id = std::nullopt) const;

 private:
  CollectiveTraceEvent* Find(Ticket ticket);

  std::atomic<bool> enabled_{false};
  mutable std::mutex mutex_;
  std::vector<CollectiveTraceEvent> ring_;
  size_t next_slot_ = 0;
  uint64_t last_sequence_ = 0;
  uint64_t overwritten_ = 0;
  uint64_t in_flight_overwritten_ = 0;
};

// Process-local. Available to CPU runtime embedders and diagnostic tools.
CollectiveTraceRecorder& GetCpuCollectiveTrace();

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_RUNTIME_COLLECTIVE_TRACE_H_
