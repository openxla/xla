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

#include <chrono>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace xla::cpu {
namespace {

using namespace std::chrono_literals;
using TimePoint = CollectiveTraceRecorder::Clock::time_point;

TEST(CollectiveTraceTest, CapturesRendezvousTransportAndFailure) {
  CollectiveTraceRecorder recorder;
  recorder.Configure(8);
  const TimePoint start{};
  const auto pending = recorder.Begin({.run_id = 11, .op_id = 14}, start);
  ASSERT_NE(pending.sequence, 0);
  auto snapshot = recorder.Snapshot();
  ASSERT_EQ(snapshot.events.size(), 1);
  EXPECT_EQ(snapshot.events[0].stage, CollectiveTraceStage::kRendezvous);
  recorder.CliqueResolved(pending, 8, 3, start + 1ms);
  EXPECT_EQ(recorder.Snapshot().events[0].stage,
            CollectiveTraceStage::kCommunicatorLookup);
  recorder.TransportStarted(pending, start + 3ms);
  EXPECT_EQ(recorder.Snapshot().events[0].stage,
            CollectiveTraceStage::kTransport);
  recorder.Finish(pending, 4, start + 10ms);
  snapshot = recorder.Snapshot(11);
  ASSERT_EQ(snapshot.events.size(), 1);
  EXPECT_EQ(snapshot.events[0].status_code, 4);
  EXPECT_EQ(snapshot.events[0].rank, 3);
  EXPECT_EQ(snapshot.events[0].participants, 8);
  EXPECT_EQ(snapshot.events[0].completed, start + 10ms);
  EXPECT_TRUE(recorder.Snapshot(12).events.empty());
}

TEST(CollectiveTraceTest, ExportsCompletedAndInFlightEvents) {
  CollectiveTraceRecorder recorder;
  recorder.Configure(2);
  const TimePoint start{};
  const auto completed = recorder.Begin({.run_id = 10}, start);
  recorder.Finish(completed, 0, start + 2ms);
  recorder.Begin({.run_id = 11}, start + 1ms);
  std::ostringstream output;
  WriteCollectiveTraceJson(recorder.Snapshot(), 7, output);
  const std::string json = output.str();
  EXPECT_NE(json.find("\"pid\":7"), std::string::npos);
  EXPECT_NE(json.find("\"ph\":\"X\",\"dur\":2000"), std::string::npos);
  EXPECT_NE(json.find("\"ph\":\"i\""), std::string::npos);
  EXPECT_NE(json.find("\"run_id\":11"), std::string::npos);
}

TEST(CollectiveTraceTest, IgnoresEvictedAndResetTickets) {
  CollectiveTraceRecorder recorder;
  recorder.Configure(2);
  const TimePoint start{};
  const auto old = recorder.Begin({.op_id = 1}, start);
  const auto recent = recorder.Begin({.op_id = 2}, start);
  recorder.Begin({.op_id = 3}, start);
  recorder.Finish(old, 9, start + 1ms);
  auto snapshot = recorder.Snapshot();
  ASSERT_EQ(snapshot.events.size(), 2);
  EXPECT_EQ(snapshot.overwritten, 1);
  EXPECT_EQ(snapshot.in_flight_overwritten, 1);
  EXPECT_EQ(snapshot.events[0].context.op_id, 2);
  EXPECT_EQ(snapshot.events[1].context.op_id, 3);
  EXPECT_FALSE(snapshot.events[1].completed.has_value());
  recorder.Configure(1);
  recorder.Begin({.op_id = 4}, start);
  recorder.Finish(recent, 9, start + 2ms);
  EXPECT_FALSE(recorder.Snapshot().events[0].completed.has_value());
  recorder.Configure(0);
  EXPECT_FALSE(recorder.enabled());
  EXPECT_EQ(recorder.Begin({}, start).sequence, 0);
}

TEST(CollectiveTraceTest, SummarizesCompletedSamplesAndKeepsBoundUnderLoad) {
  CollectiveTraceRecorder recorder;
  recorder.Configure(128);
  std::vector<std::thread> workers;
  for (int rank = 0; rank < 8; ++rank) {
    workers.emplace_back([&] {
      const TimePoint start{};
      for (int i = 0; i < 400; ++i) {
        const auto ticket = recorder.Begin(
            {.kind = CollectiveTraceKind::kAllToAll,
             .input_bytes = 8,
             .output_bytes = 16}, start);
        recorder.Finish(ticket, 0, start + 5ms);
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  const auto snapshot = recorder.Snapshot();
  ASSERT_EQ(snapshot.events.size(), 128);
  EXPECT_EQ(snapshot.overwritten, 3200 - 128);
  const auto summary = SummarizeCollectiveTrace(snapshot);
  ASSERT_EQ(summary.size(), 1);
  EXPECT_EQ(summary[0].completed, 128);
  EXPECT_EQ(summary[0].p95, 5ms);
  EXPECT_EQ(summary[0].output_bytes, 128 * 16);
}

}  // namespace
}  // namespace xla::cpu
