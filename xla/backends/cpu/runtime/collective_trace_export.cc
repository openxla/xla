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
#include <cstdint>
#include <ios>
#include <locale>
#include <ostream>
#include <sstream>
#include <string_view>

namespace xla::cpu {
namespace {

std::string_view KindName(CollectiveTraceKind kind) {
  switch (kind) {
    case CollectiveTraceKind::kAllGather:
      return "all-gather";
    case CollectiveTraceKind::kAllReduce:
      return "all-reduce";
    case CollectiveTraceKind::kAllToAll:
      return "all-to-all";
    case CollectiveTraceKind::kCollectivePermute:
      return "collective-permute";
    case CollectiveTraceKind::kReduceScatter:
      return "reduce-scatter";
  }
  return "collective";
}

std::string_view StageName(CollectiveTraceStage stage) {
  switch (stage) {
    case CollectiveTraceStage::kRendezvous:
      return "rendezvous";
    case CollectiveTraceStage::kCommunicatorLookup:
      return "communicator_lookup";
    case CollectiveTraceStage::kTransport:
      return "transport";
    case CollectiveTraceStage::kCompleted:
      return "completed";
  }
  return "unknown";
}

int64_t Micros(CollectiveTraceEvent::TimePoint from,
               CollectiveTraceEvent::TimePoint to) {
  return std::chrono::duration_cast<std::chrono::microseconds>(to - from)
      .count();
}

}  // namespace

void WriteCollectiveTraceJson(const CollectiveTraceSnapshot& snapshot,
                              int64_t process_id, std::ostream& output) {
  // Numeric JSON must be independent of the caller's stream formatting/locale.
  // Reuse one record buffer rather than building a second copy of the snapshot.
  std::ostringstream record;
  record.imbue(std::locale::classic());
  auto write = [&](std::string_view bytes) {
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  };
  write("{\"traceEvents\":[");
  bool first = true;
  const auto origin = snapshot.events.empty()
                          ? CollectiveTraceEvent::TimePoint{}
                          : std::min_element(
                                snapshot.events.begin(), snapshot.events.end(),
                                [](const auto& lhs, const auto& rhs) {
                                  return lhs.started < rhs.started;
                                })->started;
  for (const auto& event : snapshot.events) {
    if (!first) {
      output.put(',');
    }
    first = false;
    record.str("");
    record << "{\"name\":\"" << KindName(event.context.kind)
           << "\",\"cat\":\"xla.cpu.collective\",\"pid\":" << process_id
           << ",\"tid\":" << event.context.device_id
           << ",\"ts\":" << Micros(origin, event.started);
    if (event.completed) {
      record << ",\"ph\":\"X\",\"dur\":"
             << Micros(event.started, *event.completed);
    } else {
      record << ",\"ph\":\"i\",\"s\":\"t\"";
    }
    record << ",\"args\":{\"sequence\":" << event.sequence
           << ",\"run_id\":" << event.context.run_id
           << ",\"op_id\":" << event.context.op_id
           << ",\"stage\":\"" << StageName(event.stage)
           << "\",\"rank\":" << event.rank
           << ",\"participants\":" << event.participants
           << ",\"cross_module\":" << (event.context.cross_module ? "true" : "false")
           << ",\"input_bytes\":" << event.context.input_bytes
           << ",\"output_bytes\":" << event.context.output_bytes;
    if (event.clique_resolved) {
      record << ",\"rendezvous_us\":" << Micros(event.started, *event.clique_resolved);
    }
    if (event.clique_resolved && event.transport_started) {
      record << ",\"communicator_lookup_us\":"
             << Micros(*event.clique_resolved, *event.transport_started);
    }
    if (event.completed) {
      record << ",\"status_code\":" << event.status_code;
      if (event.transport_started) {
        record << ",\"transport_us\":"
               << Micros(*event.transport_started, *event.completed);
      }
    }
    record << "}}";
    write(record.view());
  }
  record.str("");
  record << "],\"metadata\":{\"overwritten\":" << snapshot.overwritten
         << ",\"in_flight_overwritten\":" << snapshot.in_flight_overwritten
         << "}}";
  write(record.view());
}

}  // namespace xla::cpu
