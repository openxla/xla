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

#include "xla/pjrt/abstract_tracked_device_buffer.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_device_event.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"

namespace xla {
namespace {

using ::testing::IsEmpty;
using ::testing::UnorderedElementsAre;

// Fake C-API device event with controllable state and definition stream info.
// Because `parent` is null, `PjRtDeviceEventPtr::async_value()` returns null,
// also exercising external C-API event handling.
class FakeDeviceEvent : public tsl::ReferenceCounted<FakeDeviceEvent> {
 public:
  explicit FakeDeviceEvent(
      PJRT_DeviceEvent_State state = PJRT_DeviceEvent_State_Unavailable,
      intptr_t stream = 0, uint64_t sequence_number = 0,
      int* destroyed_count = nullptr)
      : state_(state),
        stream_(stream),
        sequence_number_(sequence_number),
        destroyed_count_(destroyed_count) {}

  ~FakeDeviceEvent() {
    if (destroyed_count_ != nullptr) {
      ++(*destroyed_count_);
    }
  }

  void SetState(PJRT_DeviceEvent_State state) { state_ = state; }

  void SetDefinitionStream(intptr_t stream, uint64_t sequence_number) {
    stream_ = stream;
    sequence_number_ = sequence_number;
  }

  PJRT_DeviceEvent_State state() const { return state_; }
  intptr_t stream() const { return stream_; }
  uint64_t sequence_number() const { return sequence_number_; }

  PjRtDeviceEventRef MakeEventRef() {
    AddRef();
    return PjRtDeviceEventRef::TakeRef(
        PjRtDeviceEventPtr(PJRT_DeviceEvent{GetVtable(), this}));
  }

 private:
  static const PJRT_DeviceEvent_FunctionTable* GetVtable() {
    static const PJRT_DeviceEvent_FunctionTable kVtable = {
        /*struct_size=*/sizeof(PJRT_DeviceEvent_FunctionTable),
        /*extension_start=*/nullptr,
        /*inc_ref=*/
        +[](void* device_event) {
          static_cast<FakeDeviceEvent*>(device_event)->AddRef();
        },
        /*dec_ref=*/
        +[](void* device_event) {
          static_cast<FakeDeviceEvent*>(device_event)->DropRef();
        },
        /*and_then=*/
        +[](void* device_event, PJRT_DeviceEvent_AndThen callback,
            void* user_arg) { callback(user_arg); },
        /*get_error_if_present=*/
        +[](void* device_event, PJRT_Error_Code* code, const char** message,
            size_t* message_size) -> int { return 0; },
        /*parent=*/nullptr,
        /*get_state=*/
        +[](void* device_event) -> PJRT_DeviceEvent_State {
          return static_cast<FakeDeviceEvent*>(device_event)->state();
        },
        /*get_definition_stream=*/
        +[](void* device_event, uint64_t* sequence_number) -> intptr_t {
          auto* ev = static_cast<FakeDeviceEvent*>(device_event);
          *sequence_number = ev->sequence_number();
          return ev->stream();
        },
    };
    return &kVtable;
  }

  PJRT_DeviceEvent_State state_;
  intptr_t stream_;
  uint64_t sequence_number_;
  int* destroyed_count_;
};

TEST(AbstractTrackedDeviceBufferTest,
     StreamCompactionTrimsCompletedEventsWithoutStreamInfo) {
  AbstractTrackedDeviceBuffer buffer(PjRtRawBufferRef(),
                                     /*definition_events=*/{},
                                     /*use_stream_based_compaction=*/true);

  int destroyed_count = 0;
  constexpr int kNumEvents = 100;
  for (int i = 0; i < kNumEvents; ++i) {
    tsl::RCReference<FakeDeviceEvent> event = tsl::MakeRef<FakeDeviceEvent>(
        PJRT_DeviceEvent_State_Unavailable, /*stream=*/0,
        /*sequence_number=*/0, &destroyed_count);
    buffer.AddUsageEvent(event->MakeEventRef());
    event->SetState(i % 2 == 0 ? PJRT_DeviceEvent_State_Ready
                               : PJRT_DeviceEvent_State_Error);
  }

  // Completed events must be reclaimed on capacity growth instead of leaking.
  EXPECT_LE(buffer.usage_events().size(), 4);
  EXPECT_GE(destroyed_count, kNumEvents - 4);
}

TEST(AbstractTrackedDeviceBufferTest,
     StreamCompactionDeduplicatesDeferredStreamEvents) {
  AbstractTrackedDeviceBuffer buffer(PjRtRawBufferRef(),
                                     /*definition_events=*/{},
                                     /*use_stream_based_compaction=*/true);

  constexpr intptr_t kStream1 = 0x1001;
  constexpr intptr_t kStream2 = 0x2002;
  int destroyed_count = 0;
  constexpr int kNumEventsPerStream = 20;

  size_t max_usage_events_size = 0;
  for (int i = 1; i <= kNumEventsPerStream; ++i) {
    // Simulate async dispatch: events arrive without stream info, then resolve
    // their stream and sequence number while still unavailable on device.
    tsl::RCReference<FakeDeviceEvent> ev1 = tsl::MakeRef<FakeDeviceEvent>(
        PJRT_DeviceEvent_State_Unavailable, /*stream=*/0,
        /*sequence_number=*/0, &destroyed_count);
    buffer.AddUsageEvent(ev1->MakeEventRef());
    max_usage_events_size =
        std::max(max_usage_events_size, buffer.usage_events().size());
    ev1->SetDefinitionStream(kStream1, static_cast<uint64_t>(i));

    tsl::RCReference<FakeDeviceEvent> ev2 = tsl::MakeRef<FakeDeviceEvent>(
        PJRT_DeviceEvent_State_Unavailable, /*stream=*/0,
        /*sequence_number=*/0, &destroyed_count);
    buffer.AddUsageEvent(ev2->MakeEventRef());
    max_usage_events_size =
        std::max(max_usage_events_size, buffer.usage_events().size());
    ev2->SetDefinitionStream(kStream2, static_cast<uint64_t>(100 + i));
  }

  // Enqueue one more undispatched event to trigger compaction at inline
  // capacity.
  tsl::RCReference<FakeDeviceEvent> final_ev = tsl::MakeRef<FakeDeviceEvent>(
      PJRT_DeviceEvent_State_Unavailable, /*stream=*/0,
      /*sequence_number=*/0, &destroyed_count);
  buffer.AddUsageEvent(final_ev->MakeEventRef());

  // Usage events never grew past inline capacity (4), and only the latest
  // event per stream plus the newly added undispatched event remain.
  EXPECT_LE(max_usage_events_size, 4);
  EXPECT_EQ(buffer.usage_events().size(), 3);
  EXPECT_EQ(destroyed_count, 2 * kNumEventsPerStream - 2);

  std::vector<std::pair<intptr_t, uint64_t>> retained_streams;
  for (const PjRtDeviceEventRef& ev : buffer.usage_events()) {
    std::optional<PjRtDeviceEventPtr::DefinitionStreamInfo> info =
        ev.ptr().GetDefinitionStream();
    if (info.has_value()) {
      retained_streams.emplace_back(info->stream, info->sequence_id);
    }
  }
  EXPECT_THAT(
      retained_streams,
      UnorderedElementsAre(
          std::make_pair(kStream1, static_cast<uint64_t>(kNumEventsPerStream)),
          std::make_pair(kStream2,
                         static_cast<uint64_t>(100 + kNumEventsPerStream))));
}

TEST(AbstractTrackedDeviceBufferTest,
     StreamCompactionKeepsLatestEventPerStream) {
  AbstractTrackedDeviceBuffer buffer(PjRtRawBufferRef(),
                                     /*definition_events=*/{},
                                     /*use_stream_based_compaction=*/true);

  constexpr intptr_t kStream1 = 0x1001;
  constexpr intptr_t kStream2 = 0x2002;
  int destroyed_count = 0;

  tsl::RCReference<FakeDeviceEvent> ev1 = tsl::MakeRef<FakeDeviceEvent>(
      PJRT_DeviceEvent_State_Unavailable, kStream1, 5, &destroyed_count);
  tsl::RCReference<FakeDeviceEvent> ev2 = tsl::MakeRef<FakeDeviceEvent>(
      PJRT_DeviceEvent_State_Unavailable, kStream1, 10, &destroyed_count);
  tsl::RCReference<FakeDeviceEvent> ev3 = tsl::MakeRef<FakeDeviceEvent>(
      PJRT_DeviceEvent_State_Unavailable, kStream1, 7, &destroyed_count);
  tsl::RCReference<FakeDeviceEvent> ev4 = tsl::MakeRef<FakeDeviceEvent>(
      PJRT_DeviceEvent_State_Unavailable, kStream2, 3, &destroyed_count);

  buffer.AddUsageEvent(ev1->MakeEventRef());
  buffer.AddUsageEvent(ev2->MakeEventRef());
  buffer.AddUsageEvent(ev3->MakeEventRef());
  buffer.AddUsageEvent(ev4->MakeEventRef());

  ev1.reset();
  ev3.reset();
  EXPECT_EQ(destroyed_count, 2);

  std::vector<std::pair<intptr_t, uint64_t>> retained;
  for (const PjRtDeviceEventRef& ev : buffer.usage_events()) {
    std::optional<PjRtDeviceEventPtr::DefinitionStreamInfo> info =
        ev.ptr().GetDefinitionStream();
    ASSERT_TRUE(info.has_value());
    retained.emplace_back(info->stream, info->sequence_id);
  }
  EXPECT_THAT(retained,
              UnorderedElementsAre(std::make_pair(kStream1, uint64_t{10}),
                                   std::make_pair(kStream2, uint64_t{3})));
}

TEST(AbstractTrackedDeviceBufferTest,
     AddUsageEventIgnoresAlreadyCompletedOrErrorEvents) {
  for (bool use_stream_based_compaction : {false, true}) {
    SCOPED_TRACE(use_stream_based_compaction);
    AbstractTrackedDeviceBuffer buffer(PjRtRawBufferRef(),
                                       /*definition_events=*/{},
                                       use_stream_based_compaction);

    int destroyed_count = 0;
    {
      tsl::RCReference<FakeDeviceEvent> ready_ev =
          tsl::MakeRef<FakeDeviceEvent>(PJRT_DeviceEvent_State_Ready,
                                        /*stream=*/0x1001,
                                        /*sequence_number=*/1,
                                        &destroyed_count);
      tsl::RCReference<FakeDeviceEvent> error_ev =
          tsl::MakeRef<FakeDeviceEvent>(PJRT_DeviceEvent_State_Error,
                                        /*stream=*/0x1001,
                                        /*sequence_number=*/2,
                                        &destroyed_count);
      buffer.AddUsageEvent(ready_ev->MakeEventRef());
      buffer.AddUsageEvent(error_ev->MakeEventRef());
    }

    EXPECT_THAT(buffer.usage_events(), IsEmpty());
    EXPECT_EQ(destroyed_count, 2);
  }
}

TEST(AbstractTrackedDeviceBufferTest,
     NonStreamCompactionTrimsCompletedExternalCApiEvents) {
  AbstractTrackedDeviceBuffer buffer(PjRtRawBufferRef(),
                                     /*definition_events=*/{},
                                     /*use_stream_based_compaction=*/false);

  int destroyed_count = 0;
  constexpr int kNumEvents = 20;
  for (int i = 0; i < kNumEvents; ++i) {
    tsl::RCReference<FakeDeviceEvent> event = tsl::MakeRef<FakeDeviceEvent>(
        PJRT_DeviceEvent_State_Unavailable, /*stream=*/0,
        /*sequence_number=*/0, &destroyed_count);
    buffer.AddUsageEvent(event->MakeEventRef());
    event->SetState(PJRT_DeviceEvent_State_Ready);
  }

  EXPECT_LE(buffer.usage_events().size(), 4);
  EXPECT_GE(destroyed_count, kNumEvents - 4);
}

TEST(AbstractTrackedDeviceBufferTest,
     NonStreamCompactionTrimsCompletedLocalAsyncValues) {
  AbstractTrackedDeviceBuffer buffer(PjRtRawBufferRef(),
                                     /*definition_events=*/{},
                                     /*use_stream_based_compaction=*/false);

  constexpr int kNumEvents = 20;
  for (int i = 0; i < kNumEvents; ++i) {
    tsl::AsyncValueRef<int> av = tsl::MakeConstructedAsyncValueRef<int>(i);
    buffer.AddUsageEvent(PjRtDeviceEventRef(av));
    av.SetStateConcrete();
  }

  EXPECT_LE(buffer.usage_events().size(), 4);
}

}  // namespace
}  // namespace xla
