/* Copyright 2018 The TensorFlow Authors. All Rights Reserved.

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
#include "xla/backends/profiler/cpu/host_tracer.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <any>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/blocking_counter.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/lib/traceme.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/profiler/backends/cpu/host_tracer_utils.h"
#include "xla/tsl/profiler/backends/cpu/traceme_recorder.h"
#include "xla/tsl/profiler/utils/tf_xplane_visitor.h"
#include "xla/tsl/profiler/utils/timespan.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"

namespace xla {
namespace profiler {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Pair;
using ::tsl::Env;
using ::tsl::Thread;
using ::tsl::ThreadOptions;
using ::tsl::profiler::StatType;
using ::tsl::profiler::Timespan;
using ::tsl::profiler::TraceMe;
using ::tsl::profiler::XEventVisitor;
using ::tsl::profiler::XLineVisitor;
using ::tsl::profiler::XPlaneVisitor;
using ::tsl::profiler::XStatVisitor;

TEST(HostTracerTest, CollectsTraceMeEventsAsXSpace) {
  int64_t thread_id;
  std::string thread_name = "MyThreadName";
  tensorflow::profiler::XSpace space;

  // We start a thread with a known and controlled name. As of the time of
  // writing, not all platforms (example: Windows) allow reading through the
  // system to the current thread name/description. By starting a thread with a
  // name, we control this behavior entirely within the TensorFlow subsystems.
  std::unique_ptr<Thread> traced_thread(
      Env::Default()->StartThread(ThreadOptions(), thread_name, [&] {
        // Some implementations add additional information to the thread name.
        // Recapture this information.
        ASSERT_TRUE(Env::Default()->GetCurrentThreadName(&thread_name));
        thread_id = Env::Default()->GetCurrentThreadId();

        auto tracer = CreateHostTracer({});

        TF_ASSERT_OK(tracer->Start());
        {
          TraceMe traceme("hello");
        }
        {
          TraceMe traceme("world");
        }
        {
          TraceMe traceme("contains#inside");
        }
        {
          TraceMe traceme("good#key1=value1#");
        }
        {
          TraceMe traceme("morning#key1=value1,key2=value2#");
        }
        {
          TraceMe traceme("incomplete#key1=value1,key2#");
        }
        // Special cases for tf.data
        {
          TraceMe traceme("Iterator::XXX::YYY::ParallelMap");
        }
        TF_ASSERT_OK(tracer->Stop());

        TF_ASSERT_OK(tracer->CollectData(&space));
      }));
  traced_thread.reset();      // Join thread, waiting for completion.
  ASSERT_NO_FATAL_FAILURE();  // Test for failure in child thread.

  ASSERT_EQ(space.planes_size(), 1);
  const auto& plane = space.planes(0);
  XPlaneVisitor xplane(&plane);
  ASSERT_EQ(plane.name(), ::tsl::profiler::kHostThreadsPlaneName);
  ASSERT_EQ(plane.lines_size(), 1);
  ASSERT_EQ(plane.event_metadata_size(), 7);
  ASSERT_EQ(plane.stat_metadata_size(), 4);
  const auto& line = plane.lines(0);
  EXPECT_EQ(line.id(), thread_id);
  EXPECT_EQ(line.name(), thread_name);
  ASSERT_EQ(line.events_size(), 7);
  const auto& events = line.events();

  XEventVisitor e0(&xplane, &line, &events[0]);
  EXPECT_EQ(e0.Name(), "hello");
  ASSERT_EQ(events[0].stats_size(), 0);

  XEventVisitor e1(&xplane, &line, &events[1]);
  EXPECT_EQ(e1.Name(), "world");
  ASSERT_EQ(events[1].stats_size(), 0);

  XEventVisitor e2(&xplane, &line, &events[2]);
  EXPECT_EQ(e2.Name(), "contains#inside");
  ASSERT_EQ(events[2].stats_size(), 0);

  XEventVisitor e3(&xplane, &line, &events[3]);
  EXPECT_EQ(e3.Name(), "good");
  ASSERT_EQ(events[3].stats_size(), 1);
  {
    std::optional<std::string> value;
    e3.ForEachStat([&](const XStatVisitor& stat) {
      if (stat.Name() == "key1") value = stat.ToString();
    });
    ASSERT_TRUE(value);           // The stat key is present.
    EXPECT_EQ(*value, "value1");  // The stat value is expected.
  }

  XEventVisitor e4(&xplane, &line, &events[4]);
  EXPECT_EQ(e4.Name(), "morning");
  ASSERT_EQ(events[4].stats_size(), 2);
  {
    std::optional<std::string> value1, value2;
    e4.ForEachStat([&](const XStatVisitor& stat) {
      if (stat.Name() == "key1") {
        value1 = stat.ToString();
      } else if (stat.Name() == "key2") {
        value2 = stat.ToString();
      }
    });
    ASSERT_TRUE(value1 && value2);  // The stat keys are presents.
    EXPECT_EQ(*value1, "value1");   // The stat value1 is expected.
    EXPECT_EQ(*value2, "value2");   // The stat value2 is expected.
  }

  XEventVisitor e5(&xplane, &line, &events[5]);
  EXPECT_EQ(e5.Name(), "incomplete");
  ASSERT_EQ(events[5].stats_size(), 1);
  {
    std::optional<std::string> value1, value2;
    e5.ForEachStat([&](const XStatVisitor& stat) {
      if (stat.Name() == "key1") {
        value1 = stat.ToString();
      } else if (stat.Name() == "key2") {
        value2 = stat.ToString();
      }
    });
    ASSERT_TRUE(value1 && !value2);  // One of the stat key is present.
    EXPECT_EQ(*value1, "value1");    // The stat value is expected.
  }

  // Dataset Ops will trim intermediate namespace.
  XEventVisitor e6(&xplane, &line, &events[6]);
  EXPECT_EQ(e6.Name(), "Iterator::XXX::YYY::ParallelMap");

  EXPECT_EQ(e6.DisplayName(), "Iterator::ParallelMap");
}

TEST(HostTracerTest, CollectEventsFromThreadPool) {
  auto thread_pool =
      std::make_unique<tsl::thread::ThreadPool>(/*env=*/Env::Default(),
                                                /*name=*/"HostTracerTest",
                                                /*num_threads=*/1);
  absl::BlockingCounter counter(1);
  auto tracer = CreateHostTracer({});
  TF_EXPECT_OK(tracer->Start());
  thread_pool->Schedule([&counter] {
    TraceMe traceme("hello");
    counter.DecrementCount();
  });
  counter.Wait();
  // Explicitly delete the thread_pool before trying to collect performance data
  // to ensure that there's no window between the ThreadPool ending the region
  // and collecting the trace data.  This was the cause of this test being racy
  // in the past.
  thread_pool.reset();
  TF_EXPECT_OK(tracer->Stop());
  tensorflow::profiler::XSpace space;
  TF_EXPECT_OK(tracer->CollectData(&space));

  EXPECT_THAT(space.planes(), testing::SizeIs(1));
  XPlaneVisitor xplane = tsl::profiler::CreateTfXPlaneVisitor(&space.planes(0));

  bool has_record_event = false;
  bool has_start_region_event = false;
  bool has_end_region_event = false;
  int64_t record_region_id = 0;
  int64_t start_region_id = 0;

  Timespan region_timespan;
  Timespan traceme_timespan;

  xplane.ForEachLine([&](const XLineVisitor& line) {
    line.ForEachEvent([&](const XEventVisitor& event) {
      if (event.Name() == tsl::profiler::kThreadpoolListenerRecord) {
        has_record_event = true;
        const auto& stat = event.GetStat(StatType::kProducerId);
        EXPECT_TRUE(stat.has_value());
        record_region_id = stat->IntOrUintValue();
      } else if (event.Name() ==
                 tsl::profiler::kThreadpoolListenerStartRegion) {
        has_start_region_event = true;
        const auto& stat = event.GetStat(StatType::kConsumerId);
        EXPECT_TRUE(stat.has_value());
        start_region_id = stat->IntOrUintValue();
        region_timespan = event.GetTimespan();
      } else if (event.Name() == tsl::profiler::kThreadpoolListenerStopRegion) {
        has_end_region_event = true;
        region_timespan = Timespan::FromEndPoints(region_timespan.begin_ps(),
                                                  event.GetTimespan().end_ps());
      } else if (event.Name() == "hello") {
        traceme_timespan = event.GetTimespan();
      }
    });
  });

  EXPECT_TRUE(has_record_event);
  EXPECT_TRUE(has_start_region_event);
  EXPECT_TRUE(has_end_region_event);

  EXPECT_EQ(record_region_id, start_region_id);

  EXPECT_TRUE(region_timespan.Includes(traceme_timespan));
}

constexpr uint64_t kSelectiveFilterMask =
    uint64_t{1} << tsl::profiler::kTraceMeHostEnqueueCallbackFilter;

absl::StatusOr<std::vector<std::string>> CollectThreadPoolEventNames(
    uint64_t filter_mask) {
  auto thread_pool =
      std::make_unique<tsl::thread::ThreadPool>(/*env=*/Env::Default(),
                                                /*name=*/"HostTracerFilterTest",
                                                /*num_threads=*/1);
  HostTracerOptions options;
  options.filter_mask = filter_mask;
  auto tracer = CreateHostTracer(options);
  if (absl::Status status = tracer->Start(); !status.ok()) {
    return status;
  }
  absl::BlockingCounter counter(1);
  thread_pool->Schedule([&counter] {
    {
      TraceMe tagged("tagged_event", /*level=*/1, kSelectiveFilterMask);
    }
    {
      TraceMe untagged("untagged_event");
    }
    counter.DecrementCount();
  });
  counter.Wait();
  // Destroy thread_pool before Stop() so RunClosure StopRegion finishes.
  thread_pool.reset();
  if (absl::Status status = tracer->Stop(); !status.ok()) {
    return status;
  }
  tensorflow::profiler::XSpace space;
  if (absl::Status status = tracer->CollectData(&space); !status.ok()) {
    return status;
  }
  std::vector<std::string> event_names;
  for (const auto& plane : space.planes()) {
    XPlaneVisitor xplane = tsl::profiler::CreateTfXPlaneVisitor(&plane);
    xplane.ForEachLine([&](const XLineVisitor& line) {
      line.ForEachEvent([&](const XEventVisitor& event) {
        event_names.push_back(std::string(event.Name()));
      });
    });
  }
  return event_names;
}

TEST(HostTracerTest, SelectiveFilterMaskExcludesThreadPoolEvents) {
  ASSERT_OK_AND_ASSIGN(std::vector<std::string> event_names,
                       CollectThreadPoolEventNames(kSelectiveFilterMask));
  EXPECT_THAT(event_names, Contains("tagged_event"));
  EXPECT_THAT(event_names, Not(Contains("untagged_event")));
  EXPECT_THAT(event_names,
              Not(Contains(tsl::profiler::kThreadpoolListenerRecord)));
  EXPECT_THAT(event_names,
              Not(Contains(tsl::profiler::kThreadpoolListenerStartRegion)));
  EXPECT_THAT(event_names,
              Not(Contains(tsl::profiler::kThreadpoolListenerStopRegion)));
}

TEST(HostTracerTest, DefaultFilterMaskIncludesThreadPoolEvents) {
  ASSERT_OK_AND_ASSIGN(
      std::vector<std::string> event_names,
      CollectThreadPoolEventNames(tsl::profiler::kTraceMeDefaultFilterMask));
  EXPECT_THAT(event_names, Contains("untagged_event"));
  EXPECT_THAT(event_names, Not(Contains("tagged_event")));
  EXPECT_THAT(event_names, Contains(tsl::profiler::kThreadpoolListenerRecord));
  EXPECT_THAT(event_names,
              Contains(tsl::profiler::kThreadpoolListenerStartRegion));
  EXPECT_THAT(event_names,
              Contains(tsl::profiler::kThreadpoolListenerStopRegion));
}

TEST(HostTracerTest, ConsumeSucceedsWhileRecording) {
  auto tracer = CreateHostTracer({});
  ASSERT_OK(tracer->Start());

  {
    TraceMe traceme("streaming_event_1");
  }

  ASSERT_OK_AND_ASSIGN(auto consume_result_1, tracer->Consume());
  auto* data_vector_1 =
      std::any_cast<std::vector<std::any>>(&consume_result_1.data);
  ASSERT_NE(data_vector_1, nullptr);
  ASSERT_GE(data_vector_1->size(), 1);
  auto* chunk_1 = std::any_cast<HostTracerChunk>(&(*data_vector_1)[0]);
  ASSERT_NE(chunk_1, nullptr);
  EXPECT_GT(chunk_1->session_start_timestamp_ns, 0);
  EXPECT_EQ(chunk_1->session_start_timestamp_ns, chunk_1->start_timestamp_ns);
  auto* events_1 = &chunk_1->events;
  ASSERT_NE(events_1, nullptr);
  EXPECT_FALSE(events_1->empty());

  {
    TraceMe traceme("streaming_event_2");
  }

  ASSERT_OK_AND_ASSIGN(auto consume_result_2, tracer->Consume());
  auto* data_vector_2 =
      std::any_cast<std::vector<std::any>>(&consume_result_2.data);
  ASSERT_NE(data_vector_2, nullptr);
  ASSERT_GE(data_vector_2->size(), 1);
  auto* chunk_2 = std::any_cast<HostTracerChunk>(&(*data_vector_2)[0]);
  ASSERT_NE(chunk_2, nullptr);
  EXPECT_EQ(chunk_2->session_start_timestamp_ns,
            chunk_1->session_start_timestamp_ns);
  EXPECT_GE(chunk_2->start_timestamp_ns, chunk_1->start_timestamp_ns);
  auto* events_2 = &chunk_2->events;
  ASSERT_NE(events_2, nullptr);
  EXPECT_FALSE(events_2->empty());

  ASSERT_OK(tracer->Stop());

  // Verify the trailing remainder
  ASSERT_OK_AND_ASSIGN(auto consume_result_3, tracer->Consume());

  tensorflow::profiler::XSpace space1;
  ASSERT_OK(tracer->Serialize(std::move(consume_result_1.data), &space1));
  tensorflow::profiler::XSpace space2;
  ASSERT_OK(tracer->Serialize(std::move(consume_result_2.data), &space2));

  ASSERT_EQ(space1.planes_size(), 1);
  ASSERT_EQ(space2.planes_size(), 1);

  bool trace1_found = false;
  XPlaneVisitor xplane1(&space1.planes(0));
  xplane1.ForEachLine([&](const XLineVisitor& line) {
    line.ForEachEvent([&](const XEventVisitor& event) {
      if (event.Name() == "streaming_event_1") {
        trace1_found = true;
      }
    });
  });
  EXPECT_TRUE(trace1_found);
  ASSERT_EQ(space1.planes(0).name(), ::tsl::profiler::kHostThreadsPlaneName);

  bool trace2_found = false;
  XPlaneVisitor xplane2(&space2.planes(0));
  xplane2.ForEachLine([&](const XLineVisitor& line) {
    line.ForEachEvent([&](const XEventVisitor& event) {
      if (event.Name() == "streaming_event_2") {
        trace2_found = true;
      }
    });
  });
  EXPECT_TRUE(trace2_found);
  ASSERT_EQ(space2.planes(0).name(), ::tsl::profiler::kHostThreadsPlaneName);
}

TEST(HostTracerTest, SerializeFailsWithNullSpace) {
  auto tracer = CreateHostTracer({});
  HostTracerChunk chunk;
  chunk.start_timestamp_ns = 0;
  chunk.events = tsl::profiler::TraceMeRecorder::Events();

  std::vector<std::any> data_vector;
  data_vector.push_back(std::move(chunk));
  data_vector.push_back(std::any());
  std::any data = std::move(data_vector);

  absl::Status status = tracer->Serialize(std::move(data), nullptr);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
}

TEST(HostTracerTest, SerializeFailsWithInvalidDataType) {
  auto tracer = CreateHostTracer({});
  tensorflow::profiler::XSpace space;
  std::any invalid_data = 42;  // Int instead of HostTracerChunk

  absl::Status status = tracer->Serialize(std::move(invalid_data), &space);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), absl::StatusCode::kInvalidArgument);
}

TEST(HostTracerTest, SerializeOkWithEmptyEvents) {
  auto tracer = CreateHostTracer({});
  HostTracerChunk chunk;
  chunk.start_timestamp_ns = 0;
  chunk.events = tsl::profiler::TraceMeRecorder::Events();  // Empty events

  std::vector<std::any> data_vector;
  data_vector.push_back(std::move(chunk));
  data_vector.push_back(std::any());

  tensorflow::profiler::XSpace space;
  ASSERT_OK(tracer->Serialize(std::move(data_vector), &space));
  EXPECT_EQ(space.planes_size(),
            0);  // Should not create planes for empty events
}

TEST(HostTracerTest, ConsumeAndSerializeHappyPath) {
  auto tracer = CreateHostTracer({});
  ASSERT_OK(tracer->Start());
  {
    TraceMe traceme("consume_and_serialize_test");
  }
  ASSERT_OK(tracer->Stop());

  ASSERT_OK_AND_ASSIGN(auto consume_result, tracer->Consume());
  auto* data_vector =
      std::any_cast<std::vector<std::any>>(&consume_result.data);
  ASSERT_NE(data_vector, nullptr);
  ASSERT_GE(data_vector->size(), 1);
  auto* chunk = std::any_cast<HostTracerChunk>(&(*data_vector)[0]);
  ASSERT_NE(chunk, nullptr);
  auto* events = &chunk->events;
  ASSERT_NE(events, nullptr);
  EXPECT_FALSE(events->empty());

  tensorflow::profiler::XSpace space;
  ASSERT_OK(tracer->Serialize(std::move(consume_result.data), &space));

  ASSERT_EQ(space.planes_size(), 1);
  const auto& plane = space.planes(0);
  XPlaneVisitor xplane(&plane);
  ASSERT_EQ(plane.name(), ::tsl::profiler::kHostThreadsPlaneName);

  bool trace_found = false;
  xplane.ForEachLine([&](const XLineVisitor& line) {
    line.ForEachEvent([&](const XEventVisitor& event) {
      if (event.Name() == "consume_and_serialize_test") {
        trace_found = true;
      }
    });
  });
  EXPECT_TRUE(trace_found);
}

tsl::profiler::TraceMeRecorder::Events MakeThreadEvents(
    std::vector<tsl::profiler::TraceMeRecorder::Event> thread_events) {
  tsl::profiler::TraceMeRecorder::Events events;
  tsl::profiler::TraceMeRecorder::ThreadEvents entry;
  entry.thread.tid = 42;
  entry.thread.name = "worker";
  for (auto& event : thread_events) {
    entry.events.push_back(std::move(event));
  }
  events.push_back(std::move(entry));
  return events;
}

TEST(HostTracerTest, SerializeMatchesOneShotBaselineAndFiltersPreStart) {
  auto tracer = CreateHostTracer({});
  HostTracerChunk chunk{
      /*start_timestamp_ns=*/1000,
      MakeThreadEvents({
          {"pre_start", 900, 1200},
          {"incomplete", 1100, -1},
          {"valid", 1250, 1400},
      }),
      /*session_start_timestamp_ns=*/1000,
  };
  tensorflow::profiler::XSpace actual;
  ASSERT_THAT(
      tracer->Serialize(std::vector<std::any>{std::move(chunk), {}}, &actual),
      IsOk());

  tensorflow::profiler::XSpace expected;
  tsl::profiler::ConvertCompleteEventsToXPlane(1000,
                                               MakeThreadEvents({
                                                   {"pre_start", 900, 1200},
                                                   {"incomplete", 1100, -1},
                                                   {"valid", 1250, 1400},
                                               }),
                                               expected.add_planes());
  expected.mutable_planes(0)->set_name(::tsl::profiler::kHostThreadsPlaneName);

  ASSERT_EQ(actual.planes_size(), 1);
  ASSERT_EQ(expected.planes_size(), 1);
  EXPECT_EQ(actual.planes(0).name(), expected.planes(0).name());
  ASSERT_EQ(actual.planes(0).lines_size(), 1);
  ASSERT_EQ(expected.planes(0).lines_size(), 1);
  EXPECT_EQ(actual.planes(0).lines(0).timestamp_ns(), 1000);
  EXPECT_EQ(expected.planes(0).lines(0).timestamp_ns(), 1000);
  ASSERT_EQ(actual.planes(0).lines(0).events_size(), 1);
  ASSERT_EQ(expected.planes(0).lines(0).events_size(), 1);
  const auto& actual_event = actual.planes(0).lines(0).events(0);
  const auto& expected_event = expected.planes(0).lines(0).events(0);
  EXPECT_EQ(
      actual.planes(0).event_metadata().at(actual_event.metadata_id()).name(),
      "valid");
  EXPECT_EQ(expected.planes(0)
                .event_metadata()
                .at(expected_event.metadata_id())
                .name(),
            "valid");
  EXPECT_EQ(actual_event.offset_ps(), 250'000);
  EXPECT_EQ(actual_event.offset_ps(), expected_event.offset_ps());
  EXPECT_EQ(actual_event.duration_ps(), 150'000);
  EXPECT_EQ(actual_event.duration_ps(), expected_event.duration_ps());
}

TEST(HostTracerTest, SerializeAllPreStartDropsEvents) {
  auto tracer = CreateHostTracer({});
  HostTracerChunk chunk{/*start_timestamp_ns=*/1000,
                        MakeThreadEvents({{"pre_start", 900, 950}}),
                        /*session_start_timestamp_ns=*/1000};
  tensorflow::profiler::XSpace space;
  ASSERT_THAT(
      tracer->Serialize(std::vector<std::any>{std::move(chunk), {}}, &space),
      IsOk());

  ASSERT_EQ(space.planes_size(), 1);
  ASSERT_EQ(space.planes(0).lines_size(), 1);
  EXPECT_EQ(space.planes(0).lines(0).timestamp_ns(), 1000);
  EXPECT_EQ(space.planes(0).lines(0).events_size(), 0);
}

TEST(HostTracerTest, SerializePreservesStraddlingSpanAndDropsPreStart) {
  auto tracer = CreateHostTracer({});
  HostTracerChunk chunk{
      /*start_timestamp_ns=*/2000,
      MakeThreadEvents({{"pre_start", 900, 2400},
                        {"open_start", 1200, -1},
                        {"straddle", 1500, 2300}}),
      /*session_start_timestamp_ns=*/1000,
  };
  tensorflow::profiler::XSpace space;
  ASSERT_THAT(
      tracer->Serialize(std::vector<std::any>{std::move(chunk), {}}, &space),
      IsOk());

  ASSERT_EQ(space.planes_size(), 1);
  ASSERT_EQ(space.planes(0).lines_size(), 1);
  const auto& line = space.planes(0).lines(0);
  EXPECT_EQ(line.timestamp_ns(), 1500);
  ASSERT_EQ(line.events_size(), 1);
  EXPECT_EQ(line.events(0).offset_ps(), 0);
  EXPECT_EQ(line.events(0).duration_ps(), 800'000);
}

TEST(HostTracerTest, SerializeRetainsExactSessionBoundaryEvent) {
  auto tracer = CreateHostTracer({});
  HostTracerChunk chunk{
      /*start_timestamp_ns=*/2000,
      MakeThreadEvents({{"pre_start", 999, 2100},
                        {"at_session_start", 1000, 2100},
                        {"later", 2050, 2200}}),
      /*session_start_timestamp_ns=*/1000,
  };
  tensorflow::profiler::XSpace space;
  ASSERT_THAT(
      tracer->Serialize(std::vector<std::any>{std::move(chunk), {}}, &space),
      IsOk());

  ASSERT_EQ(space.planes_size(), 1);
  ASSERT_EQ(space.planes(0).lines_size(), 1);
  const auto& line = space.planes(0).lines(0);
  EXPECT_EQ(line.timestamp_ns(), 1000);
  ASSERT_EQ(line.events_size(), 2);
  EXPECT_EQ(line.events(0).offset_ps(), 0);
  EXPECT_EQ(line.events(0).duration_ps(), 1'100'000);
  EXPECT_EQ(line.events(1).offset_ps(), 1'050'000);
}

TEST(HostTracerTest, SerializeHandlesZeroStartTimestampWithoutOverflow) {
  auto tracer = CreateHostTracer({});
  constexpr int64_t kEpochNs = 1'700'000'000'000'000'000LL;
  HostTracerChunk epoch_chunk{
      /*start_timestamp_ns=*/0,
      MakeThreadEvents({{"epoch", kEpochNs, kEpochNs + 500}}),
      /*session_start_timestamp_ns=*/0,
  };
  tensorflow::profiler::XSpace epoch_space;
  ASSERT_THAT(
      tracer->Serialize(std::vector<std::any>{std::move(epoch_chunk), {}},
                        &epoch_space),
      IsOk());
  ASSERT_EQ(epoch_space.planes_size(), 1);
  ASSERT_EQ(epoch_space.planes(0).lines_size(), 1);
  const auto& epoch_line = epoch_space.planes(0).lines(0);
  EXPECT_EQ(epoch_line.timestamp_ns(), kEpochNs);
  ASSERT_EQ(epoch_line.events_size(), 1);
  EXPECT_EQ(epoch_line.events(0).offset_ps(), 0);
  EXPECT_EQ(epoch_line.events(0).duration_ps(), 500'000);

  HostTracerChunk pre_session_chunk{
      /*start_timestamp_ns=*/0,
      MakeThreadEvents({{"pre_session", 900, 950}}),
      /*session_start_timestamp_ns=*/1000,
  };
  tensorflow::profiler::XSpace pre_space;
  ASSERT_THAT(
      tracer->Serialize(std::vector<std::any>{std::move(pre_session_chunk), {}},
                        &pre_space),
      IsOk());
  ASSERT_EQ(pre_space.planes_size(), 1);
  ASSERT_EQ(pre_space.planes(0).lines_size(), 1);
  EXPECT_EQ(pre_space.planes(0).lines(0).timestamp_ns(), 1000);
  EXPECT_EQ(pre_space.planes(0).lines(0).events_size(), 0);
}

TEST(HostTracerTest, SerializeHandlesChunkStartBeforeSessionFloor) {
  // Exercises Serialize() baseline clamping on a hand-built backward chunk
  // (not the live Consume() wallclock clamp).
  auto tracer = CreateHostTracer({});
  HostTracerChunk chunk{
      /*start_timestamp_ns=*/900,
      MakeThreadEvents({{"pre_or_step", 950, 1200}, {"after", 1100, 1200}}),
      /*session_start_timestamp_ns=*/1000,
  };
  tensorflow::profiler::XSpace space;
  ASSERT_THAT(
      tracer->Serialize(std::vector<std::any>{std::move(chunk), {}}, &space),
      IsOk());
  ASSERT_EQ(space.planes_size(), 1);
  ASSERT_EQ(space.planes(0).lines_size(), 1);
  const auto& line = space.planes(0).lines(0);
  EXPECT_EQ(line.timestamp_ns(), 1000);
  ASSERT_EQ(line.events_size(), 1);
  EXPECT_EQ(line.events(0).offset_ps(), 100'000);
  EXPECT_EQ(line.events(0).duration_ps(), 100'000);
}

TEST(HostTracerTest, SerializeRebasesEarlierChunkWithoutNegativeOffset) {
  auto tracer = CreateHostTracer({});
  tensorflow::profiler::XSpace space;

  HostTracerChunk later{/*start_timestamp_ns=*/2000,
                        MakeThreadEvents({{"later", 2100, 2200}}),
                        /*session_start_timestamp_ns=*/1000};
  ASSERT_THAT(
      tracer->Serialize(std::vector<std::any>{std::move(later), {}}, &space),
      IsOk());

  HostTracerChunk earlier{/*start_timestamp_ns=*/2000,
                          MakeThreadEvents({{"straddle", 1500, 2300}}),
                          /*session_start_timestamp_ns=*/1000};
  ASSERT_THAT(
      tracer->Serialize(std::vector<std::any>{std::move(earlier), {}}, &space),
      IsOk());

  ASSERT_EQ(space.planes_size(), 1);
  ASSERT_EQ(space.planes(0).lines_size(), 1);
  const auto& line = space.planes(0).lines(0);
  EXPECT_EQ(line.timestamp_ns(), 1500);
  ASSERT_EQ(line.events_size(), 2);
  EXPECT_EQ(line.events(0).offset_ps(), 600'000);
  EXPECT_EQ(line.events(0).duration_ps(), 100'000);
  EXPECT_EQ(line.events(1).offset_ps(), 0);
  EXPECT_EQ(line.events(1).duration_ps(), 800'000);

  HostTracerChunk latest{/*start_timestamp_ns=*/3000,
                         MakeThreadEvents({{"latest", 3100, 3200}}),
                         /*session_start_timestamp_ns=*/1000};
  ASSERT_THAT(
      tracer->Serialize(std::vector<std::any>{std::move(latest), {}}, &space),
      IsOk());
  EXPECT_EQ(line.timestamp_ns(), 1500);
  ASSERT_EQ(line.events_size(), 3);
  EXPECT_EQ(line.events(2).offset_ps(), 1'600'000);
}

TEST(HostTracerTest,
     SerializeRebasesCrossThreadOutOfOrderAndAnnotatedLateEvents) {
  auto make_thread =
      [](int64_t tid, std::string name,
         std::vector<tsl::profiler::TraceMeRecorder::Event> evs) {
        tsl::profiler::TraceMeRecorder::ThreadEvents entry;
        entry.thread.tid = tid;
        entry.thread.name = std::move(name);
        for (auto& ev : evs) {
          entry.events.push_back(std::move(ev));
        }
        return entry;
      };

  auto tracer = CreateHostTracer({});
  tensorflow::profiler::XSpace space;

  tsl::profiler::TraceMeRecorder::Events chunk1_events;
  chunk1_events.push_back(make_thread(42, "worker_a", {{"a1", 2100, 2200}}));
  chunk1_events.push_back(make_thread(43, "worker_b", {{"b1", 2100, 2200}}));
  chunk1_events.push_back(make_thread(44, "worker_c", {{"c1", 2100, 2200}}));
  HostTracerChunk chunk1{/*start_timestamp_ns=*/2000, std::move(chunk1_events),
                         /*session_start_timestamp_ns=*/1000};
  ASSERT_THAT(
      tracer->Serialize(std::vector<std::any>{std::move(chunk1), {}}, &space),
      IsOk());

  // Thread 42's straddling event pulls the chunk baseline to 1500.
  // Thread 43 receives out-of-order starts [2100, 1700] plus an annotated late
  // event (testing rebasing before both metadata paths).
  // Thread 44 receives only incomplete, pre-start, and >=2000 events, so it
  // must not rebase its anchor from 2000.
  tsl::profiler::TraceMeRecorder::Events chunk2_events;
  chunk2_events.push_back(
      make_thread(42, "worker_a", {{"straddle_a", 1500, 2300}}));
  chunk2_events.push_back(make_thread(43, "worker_b",
                                      {{"b2_in_window", 2100, 2200},
                                       {"b3_late", 1700, 1900},
                                       {"b4_tagged#k=v#", 1600, 1800}}));
  chunk2_events.push_back(make_thread(44, "worker_c",
                                      {{"c_incomplete", 1400, -1},
                                       {"c_pre_start", 900, 1600},
                                       {"c2_in_window", 2200, 2300}}));
  HostTracerChunk chunk2{/*start_timestamp_ns=*/2000, std::move(chunk2_events),
                         /*session_start_timestamp_ns=*/1000};
  ASSERT_THAT(
      tracer->Serialize(std::vector<std::any>{std::move(chunk2), {}}, &space),
      IsOk());

  ASSERT_EQ(space.planes_size(), 1);
  ASSERT_EQ(space.planes(0).lines_size(), 3);
  XPlaneVisitor xplane(&space.planes(0));

  bool checked_a = false;
  bool checked_b = false;
  bool checked_c = false;
  xplane.ForEachLine([&](const XLineVisitor& line) {
    if (line.Id() == 42) {
      checked_a = true;
      EXPECT_EQ(line.TimestampNs(), 1500);
      EXPECT_EQ(line.NumEvents(), 2);
    } else if (line.Id() == 43) {
      checked_b = true;
      EXPECT_EQ(line.TimestampNs(), 1500);
      EXPECT_EQ(line.NumEvents(), 4);
      std::vector<int64_t> offsets;
      std::vector<int64_t> durations;
      std::string tagged_stat;
      line.ForEachEvent([&](const XEventVisitor& ev) {
        offsets.push_back(ev.OffsetPs());
        durations.push_back(ev.DurationPs());
        if (ev.Name() == "b4_tagged") {
          ev.ForEachStat([&](const XStatVisitor& st) {
            if (st.Name() == "k") {
              tagged_stat = st.ToString();
            }
          });
        }
      });
      EXPECT_THAT(offsets, ElementsAre(600'000, 600'000, 200'000, 100'000));
      EXPECT_THAT(durations, ElementsAre(100'000, 100'000, 200'000, 200'000));
      EXPECT_EQ(tagged_stat, "v");
    } else if (line.Id() == 44) {
      checked_c = true;
      EXPECT_EQ(line.TimestampNs(), 2000);
      EXPECT_EQ(line.NumEvents(), 2);
    }
  });
  EXPECT_TRUE(checked_a);
  EXPECT_TRUE(checked_b);
  EXPECT_TRUE(checked_c);
}

TEST(HostTracerTest,
     ConvertCompleteEventsPreservesZeroNegativeAndNonEmptyZeroAnchors) {
  // 1. start_timestamp_ns == 0 must not move an existing positive anchor to 0,
  //    but must rebase to an earlier incoming event's start_time rather than
  //    writing a negative offset_ps.
  {
    tensorflow::profiler::XPlane plane;
    tsl::profiler::ConvertCompleteEventsToXPlane(
        2000, MakeThreadEvents({{"first", 2100, 2200}}), &plane);
    tsl::profiler::ConvertCompleteEventsToXPlane(
        0, MakeThreadEvents({{"second", 2300, 2400}}), &plane);
    ASSERT_EQ(plane.lines_size(), 1);
    EXPECT_EQ(plane.lines(0).timestamp_ns(), 2000);
    ASSERT_EQ(plane.lines(0).events_size(), 2);
    EXPECT_EQ(plane.lines(0).events(0).offset_ps(), 100'000);
    EXPECT_EQ(plane.lines(0).events(1).offset_ps(), 300'000);

    tsl::profiler::ConvertCompleteEventsToXPlane(
        0, MakeThreadEvents({{"earlier", 1500, 1700}}), &plane);
    EXPECT_EQ(plane.lines(0).timestamp_ns(), 1500);
    ASSERT_EQ(plane.lines(0).events_size(), 3);
    EXPECT_EQ(plane.lines(0).events(0).offset_ps(), 600'000);
    EXPECT_EQ(plane.lines(0).events(1).offset_ps(), 800'000);
    EXPECT_EQ(plane.lines(0).events(2).offset_ps(), 0);
  }

  // 2. Existing negative line anchor stays negative without unsigned wrap.
  {
    tensorflow::profiler::XPlane plane;
    auto* line = plane.add_lines();
    line->set_id(42);
    line->set_name("worker");
    line->set_timestamp_ns(-10);
    tsl::profiler::ConvertCompleteEventsToXPlane(
        1500, MakeThreadEvents({{"ev", 1600, 1700}}), &plane);
    ASSERT_EQ(plane.lines_size(), 1);
    EXPECT_EQ(plane.lines(0).timestamp_ns(), -10);
    ASSERT_EQ(plane.lines(0).events_size(), 1);
    EXPECT_EQ(plane.lines(0).events(0).offset_ps(), 1'610'000);
  }

  // 3. Non-empty line anchored at 0 keeps existing offsets intact when
  //    appending representable raw-domain timestamps.
  {
    tensorflow::profiler::XPlane plane;
    tsl::profiler::ConvertCompleteEventsToXPlane(
        0, MakeThreadEvents({{"first", 100, 200}}), &plane);
    ASSERT_EQ(plane.lines_size(), 1);
    ASSERT_EQ(plane.lines(0).timestamp_ns(), 0);
    tsl::profiler::ConvertCompleteEventsToXPlane(
        1500, MakeThreadEvents({{"second", 1600, 1700}}), &plane);
    ASSERT_EQ(plane.lines_size(), 1);
    EXPECT_EQ(plane.lines(0).timestamp_ns(), 0);
    ASSERT_EQ(plane.lines(0).events_size(), 2);
    EXPECT_EQ(plane.lines(0).events(0).offset_ps(), 100'000);
    EXPECT_EQ(plane.lines(0).events(1).offset_ps(), 1'600'000);
  }

  // 4. Clock-domain boundary counterexample (documented precondition):
  //    mixing a zero-anchored line with a raw Unix-epoch event overflows
  //    signed int64_t picoseconds because NanoToPico multiplies unsigned.
  {
    constexpr int64_t kEpochNs = 1'750'000'000'000'000'000LL;
    tensorflow::profiler::XPlane plane;
    tsl::profiler::ConvertCompleteEventsToXPlane(
        0, MakeThreadEvents({{"normalized", 100, 200}}), &plane);
    tsl::profiler::ConvertCompleteEventsToXPlane(
        kEpochNs, MakeThreadEvents({{"raw_epoch", kEpochNs, kEpochNs + 100}}),
        &plane);
    ASSERT_EQ(plane.lines_size(), 1);
    EXPECT_EQ(plane.lines(0).timestamp_ns(), 0);
    ASSERT_EQ(plane.lines(0).events_size(), 2);
    EXPECT_EQ(plane.lines(0).events(0).offset_ps(), 100'000);
    EXPECT_LT(plane.lines(0).events(1).offset_ps(), 0);
  }
}

struct RecordedEvent {
  std::string name;
  std::string display_name;
  std::map<std::string, std::string> stats;
  int64_t offset_ps = 0;
  int64_t duration_ps = 0;
};

struct CaptureResult {
  int64_t line_ts_ns = 0;
  std::vector<RecordedEvent> events;
};

enum class CaptureMode { kOneShot, kMultiTickConsume };

CaptureResult CaptureAndExtract(CaptureMode mode) {
  int64_t tid = 0;
  tensorflow::profiler::XSpace space;
  std::unique_ptr<Thread> worker(
      Env::Default()->StartThread(ThreadOptions(), "ParityWorker", [&] {
        tid = Env::Default()->GetCurrentThreadId();
        auto tracer = CreateHostTracer({});
        ASSERT_THAT(tracer->Start(), IsOk());
        std::vector<std::any> chunks;
        {
          TraceMe straddle("straddling_span");
          {
            TraceMe long_ev("non_sso_event_name_longer_than_22_bytes");
          }
          {
            TraceMe tagged("annotated#k1=v1,k2=v2#");
          }
          if (mode == CaptureMode::kMultiTickConsume) {
            ASSERT_OK_AND_ASSIGN(auto chunk, tracer->Consume());
            EXPECT_GT(chunk.estimated_size_bytes, 0);
            chunks.push_back(std::move(chunk.data));
          }
          {
            TraceMe dataset("Iterator::XXX::YYY::ParallelMap");
          }
        }
        ASSERT_THAT(tracer->Stop(), IsOk());
        if (mode == CaptureMode::kOneShot) {
          ASSERT_THAT(tracer->CollectData(&space), IsOk());
        } else {
          ASSERT_OK_AND_ASSIGN(auto tail, tracer->Consume());
          chunks.push_back(std::move(tail.data));
          for (auto& chunk : chunks) {
            ASSERT_THAT(tracer->Serialize(std::move(chunk), &space), IsOk());
          }
        }
      }));
  worker.reset();
  if (testing::Test::HasFatalFailure()) {
    return {};
  }
  CaptureResult result;
  for (const auto& plane : space.planes()) {
    if (plane.name() != ::tsl::profiler::kHostThreadsPlaneName) {
      continue;
    }
    XPlaneVisitor xplane(&plane);
    xplane.ForEachLine([&](const XLineVisitor& line) {
      if (line.Id() != tid) {
        return;
      }
      result.line_ts_ns = line.TimestampNs();
      line.ForEachEvent([&](const XEventVisitor& ev) {
        RecordedEvent rec{std::string(ev.Name()),
                          std::string(ev.DisplayName()),
                          {},
                          ev.OffsetPs(),
                          ev.DurationPs()};
        ev.ForEachStat([&](const XStatVisitor& s) {
          rec.stats.emplace(std::string(s.Name()), s.ToString());
        });
        result.events.push_back(std::move(rec));
      });
    });
  }
  absl::c_sort(result.events,
               [](const RecordedEvent& a, const RecordedEvent& b) {
                 return a.name < b.name;
               });
  return result;
}

void ExpectWorkloadEvents(const CaptureResult& result) {
  EXPECT_GT(result.line_ts_ns, 0);
  const std::vector<RecordedEvent>& events = result.events;
  ASSERT_EQ(events.size(), 4);
  for (const auto& ev : events) {
    EXPECT_GE(ev.offset_ps, 0);
    EXPECT_GE(ev.duration_ps, 0);
  }
  EXPECT_EQ(events[0].name, "Iterator::XXX::YYY::ParallelMap");
  EXPECT_EQ(events[0].display_name, "Iterator::ParallelMap");
  EXPECT_THAT(events[0].stats, IsEmpty());
  EXPECT_EQ(events[1].name, "annotated");
  EXPECT_THAT(events[1].stats, ElementsAre(Pair("k1", "v1"), Pair("k2", "v2")));
  EXPECT_EQ(events[2].name, "non_sso_event_name_longer_than_22_bytes");
  EXPECT_THAT(events[2].stats, IsEmpty());
  EXPECT_EQ(events[3].name, "straddling_span");
  for (int i = 0; i < 3; ++i) {
    EXPECT_LE(events[3].offset_ps, events[i].offset_ps);
    EXPECT_GE(events[3].offset_ps + events[3].duration_ps,
              events[i].offset_ps + events[i].duration_ps);
  }
}

TEST(HostTracerTest, OneShotAndMultiTickMatchExpectedEvents) {
  CaptureResult one = CaptureAndExtract(CaptureMode::kOneShot);
  CaptureResult multi = CaptureAndExtract(CaptureMode::kMultiTickConsume);
  {
    SCOPED_TRACE("one_shot");
    ASSERT_NO_FATAL_FAILURE(ExpectWorkloadEvents(one));
  }
  {
    SCOPED_TRACE("multi_tick");
    ASSERT_NO_FATAL_FAILURE(ExpectWorkloadEvents(multi));
  }
}

TEST(HostTracerTest, EmptyConsumeAndRepeatPostStopDrainAreNoOps) {
  HostTracerOptions opts;
  opts.filter_mask = kSelectiveFilterMask;
  auto tracer = CreateHostTracer(opts);
  ASSERT_THAT(tracer->Start(), IsOk());

  ASSERT_OK_AND_ASSIGN(auto empty_live, tracer->Consume());
  EXPECT_EQ(empty_live.estimated_size_bytes, 0);
  auto* live_vec = std::any_cast<std::vector<std::any>>(&empty_live.data);
  ASSERT_NE(live_vec, nullptr);
  ASSERT_GE(live_vec->size(), 1);
  EXPECT_FALSE((*live_vec)[0].has_value());

  {
    TraceMe tagged("only_once", /*level=*/1, kSelectiveFilterMask);
  }
  ASSERT_THAT(tracer->Stop(), IsOk());

  ASSERT_OK_AND_ASSIGN(auto first, tracer->Consume());
  ASSERT_OK_AND_ASSIGN(auto second, tracer->Consume());
  auto* second_vec = std::any_cast<std::vector<std::any>>(&second.data);
  ASSERT_NE(second_vec, nullptr);
  ASSERT_GE(second_vec->size(), 1);
  EXPECT_FALSE((*second_vec)[0].has_value());

  tensorflow::profiler::XSpace space;
  ASSERT_THAT(tracer->Serialize(std::move(first.data), &space), IsOk());
  ASSERT_THAT(tracer->Serialize(std::move(second.data), &space), IsOk());
  ASSERT_THAT(tracer->CollectData(&space), IsOk());
  ASSERT_EQ(space.planes_size(), 1);
  ASSERT_EQ(space.planes(0).lines_size(), 1);
  EXPECT_EQ(space.planes(0).lines(0).events_size(), 1);
}

TEST(HostTracerTest, CollectDataRejectsRecordingAndNull) {
  HostTracerOptions opts;
  opts.filter_mask = kSelectiveFilterMask;
  auto recording = CreateHostTracer(opts);
  ASSERT_THAT(recording->Start(), IsOk());
  tensorflow::profiler::XSpace space;
  EXPECT_THAT(recording->CollectData(&space),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("TraceMeRecorder not stopped")));
  recording.reset();

  auto stopped = CreateHostTracer(opts);
  ASSERT_THAT(stopped->Start(), IsOk());
  ASSERT_THAT(stopped->Stop(), IsOk());
  EXPECT_THAT(stopped->CollectData(nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("XSpace pointer cannot be null")));
}

}  // namespace
}  // namespace profiler
}  // namespace xla
