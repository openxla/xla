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

#include "xla/pjrt/se/local_device_state.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/se/buffer_sequencing_event.h"
#include "xla/pjrt/se/event_pool.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_id.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_common.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_common.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/platform/env.h"

namespace xla {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

// Short timeout for checks that complete immediately after the fix and block on
// unpatched mutex holds.
constexpr absl::Duration kNonBlockingTimeout = absl::Milliseconds(250);
// Generous timeout for barrier entry notifications that must always fire.
constexpr absl::Duration kBarrierTimeout = absl::Seconds(10);

constexpr stream_executor::PlatformIdInfo kFakePlatformIdInfo(
    [](const stream_executor::PlatformIdInfo&) -> absl::string_view {
      return "FakeLocalDeviceStatePlatform";
    });

class FakePlatform final : public stream_executor::Platform {
 public:
  stream_executor::PlatformId id() const override {
    return &kFakePlatformIdInfo;
  }
  const std::string& Name() const override { return name_; }
  int VisibleDeviceCount() const override { return 1; }
  absl::StatusOr<std::unique_ptr<stream_executor::DeviceDescription>>
  DescriptionForDevice(int /*ordinal*/) const override {
    return std::make_unique<stream_executor::DeviceDescription>();
  }
  absl::StatusOr<stream_executor::StreamExecutor*> ExecutorForDevice(
      int /*ordinal*/) override {
    return absl::UnimplementedError("ExecutorForDevice is unused in test.");
  }

 private:
  std::string name_ = "FakeLocalDeviceStatePlatform";
};

class FakeEvent final : public stream_executor::Event {
 public:
  Status PollForStatus() override { return Status::kComplete; }

  void set_last_record_order(uint64_t order) {
    last_record_order_.store(order, std::memory_order_relaxed);
  }
  uint64_t last_record_order() const {
    return last_record_order_.load(std::memory_order_relaxed);
  }

 private:
  std::atomic<uint64_t> last_record_order_{0};
};

class FakeStreamExecutor;

class FakeStream final : public stream_executor::StreamCommon {
 public:
  using HostCallback = absl::AnyInvocable<absl::Status() &&>;
  using ErrorCallback = absl::AnyInvocable<void(absl::Status) &&>;
  using RecordHook =
      absl::AnyInvocable<absl::Status(stream_executor::Event*) const>;
  using CallbackHook =
      absl::AnyInvocable<absl::Status(HostCallback&, ErrorCallback&) const>;

  struct PendingCallback {
    HostCallback callback;
    ErrorCallback error_cb;
  };

  FakeStream(
      FakeStreamExecutor* executor,
      std::optional<std::variant<stream_executor::StreamPriority, int>> prio);
  ~FakeStream() override;

  absl::Status RefreshStatus() override { return absl::OkStatus(); }
  absl::Status WaitFor(stream_executor::Stream* other) override;
  absl::Status WaitFor(stream_executor::Event* /*event*/) override {
    return absl::OkStatus();
  }

  absl::Status RecordEvent(stream_executor::Event* event) override {
    std::shared_ptr<RecordHook> hook;
    {
      absl::MutexLock lock(fake_mu_);
      hook = record_hook_;
    }
    if (hook != nullptr) {
      absl::Status status = (*hook)(event);
      if (!status.ok()) {
        return status;
      }
    }
    absl::MutexLock lock(fake_mu_);
    static_cast<FakeEvent*>(event)->set_last_record_order(++next_record_order_);
    return absl::OkStatus();
  }

  absl::Status Memcpy(void* /*host_dst*/,
                      const stream_executor::DeviceAddressBase& /*gpu_src*/,
                      uint64_t /*size*/) override {
    return absl::OkStatus();
  }
  absl::Status Memcpy(stream_executor::DeviceAddressBase* /*gpu_dst*/,
                      const void* /*host_src*/, uint64_t /*size*/) override {
    return absl::OkStatus();
  }

  absl::Status BlockHostUntilDone() override {
    block_host_calls_.fetch_add(1, std::memory_order_acq_rel);
    RunAllPendingCallbacks();
    return absl::OkStatus();
  }

  absl::Status DoHostCallbackWithStatus(HostCallback callback) override {
    return DoHostCallbackWithStatus(std::move(callback), nullptr);
  }

  absl::Status DoHostCallbackWithStatus(HostCallback callback,
                                        ErrorCallback error_cb) override;

  void SetRecordHook(RecordHook hook) {
    absl::MutexLock lock(fake_mu_);
    if (hook) {
      record_hook_ = std::make_shared<RecordHook>(std::move(hook));
    } else {
      record_hook_.reset();
    }
  }

  void SetCallbackHook(CallbackHook hook) {
    absl::MutexLock lock(fake_mu_);
    if (hook) {
      callback_hook_ = std::make_shared<CallbackHook>(std::move(hook));
    } else {
      callback_hook_.reset();
    }
  }

  void SetDeferCallbacks(bool defer) {
    absl::MutexLock lock(fake_mu_);
    defer_callbacks_ = defer;
  }

  void EnqueueCallback(HostCallback callback, ErrorCallback error_cb) {
    absl::MutexLock lock(fake_mu_);
    pending_callbacks_.push_back(
        PendingCallback{std::move(callback), std::move(error_cb)});
  }

  bool PopAndRunNextCallback() {
    std::optional<PendingCallback> item;
    {
      absl::MutexLock lock(fake_mu_);
      if (!pending_callbacks_.empty()) {
        item = std::move(pending_callbacks_.front());
        pending_callbacks_.pop_front();
      }
    }
    if (!item.has_value()) {
      return false;
    }
    if (item->callback) {
      std::move(item->callback)().IgnoreError();
    }
    return true;
  }

  bool PopAndFailNextCallback(absl::Status error) {
    std::optional<PendingCallback> item;
    {
      absl::MutexLock lock(fake_mu_);
      if (!pending_callbacks_.empty()) {
        item = std::move(pending_callbacks_.front());
        pending_callbacks_.pop_front();
      }
    }
    if (!item.has_value()) {
      return false;
    }
    if (item->error_cb) {
      std::move(item->error_cb)(std::move(error));
    }
    return true;
  }

  void RunAllPendingCallbacks() {
    std::deque<PendingCallback> items;
    {
      absl::MutexLock lock(fake_mu_);
      items.swap(pending_callbacks_);
    }
    for (PendingCallback& item : items) {
      if (item.callback) {
        std::move(item.callback)().IgnoreError();
      }
    }
  }

  int block_host_calls() const {
    return block_host_calls_.load(std::memory_order_acquire);
  }

 private:
  FakeStreamExecutor* const executor_;
  std::atomic<int> block_host_calls_{0};

  absl::Mutex fake_mu_;
  uint64_t next_record_order_ ABSL_GUARDED_BY(fake_mu_) = 0;
  bool defer_callbacks_ ABSL_GUARDED_BY(fake_mu_) = false;
  std::shared_ptr<RecordHook> record_hook_ ABSL_GUARDED_BY(fake_mu_);
  std::shared_ptr<CallbackHook> callback_hook_ ABSL_GUARDED_BY(fake_mu_);
  std::deque<PendingCallback> pending_callbacks_ ABSL_GUARDED_BY(fake_mu_);
};

class FakeStreamExecutor final : public stream_executor::StreamExecutorCommon {
 public:
  using CreateEventHook = absl::AnyInvocable<absl::Status() const>;
  using WaitForStreamHook = absl::AnyInvocable<absl::Status(
      FakeStream* waiter, stream_executor::Stream* target) const>;
  using ExecutorCallbackHook = absl::AnyInvocable<absl::Status(
      FakeStream* stream, FakeStream::HostCallback&, FakeStream::ErrorCallback&)
                                                      const>;

  explicit FakeStreamExecutor(const stream_executor::Platform* platform)
      : stream_executor::StreamExecutorCommon(platform) {}

  using stream_executor::StreamExecutorCommon::CreateStream;

  absl::Status Init() override { return absl::OkStatus(); }
  int device_ordinal() const override { return 0; }

  absl::StatusOr<std::unique_ptr<stream_executor::Stream>> CreateStream(
      std::optional<std::variant<stream_executor::StreamPriority, int>>
          priority) override {
    return std::make_unique<FakeStream>(this, priority);
  }

  absl::StatusOr<std::unique_ptr<stream_executor::Event>> CreateEvent()
      override {
    std::shared_ptr<CreateEventHook> hook;
    {
      absl::MutexLock lock(mu_);
      hook = create_event_hook_;
    }
    if (hook != nullptr) {
      absl::Status status = (*hook)();
      if (!status.ok()) {
        return status;
      }
    }
    created_events_.fetch_add(1, std::memory_order_relaxed);
    return std::make_unique<FakeEvent>();
  }

  stream_executor::DeviceAddressBase Allocate(
      uint64_t /*size*/, int64_t /*memory_space*/) override {
    return stream_executor::DeviceAddressBase();
  }
  void Deallocate(stream_executor::DeviceAddressBase* /*mem*/) override {}
  absl::StatusOr<std::unique_ptr<stream_executor::MemoryAllocation>>
  HostMemoryAllocate(uint64_t /*size*/) override {
    return absl::UnimplementedError("HostMemoryAllocate is unused in test.");
  }

  bool SynchronizeAllActivity() override {
    RunAllPendingCallbacks();
    return true;
  }

  absl::Status SynchronousMemcpy(
      stream_executor::DeviceAddressBase* /*device_dst*/,
      const void* /*host_src*/, uint64_t /*size*/) override {
    return absl::OkStatus();
  }
  absl::Status SynchronousMemcpy(
      void* /*host_dst*/,
      const stream_executor::DeviceAddressBase& /*device_src*/,
      uint64_t /*size*/) override {
    return absl::OkStatus();
  }
  void DeallocateStream(stream_executor::Stream* /*stream*/) override {}
  absl::Status EnablePeerAccessTo(
      stream_executor::StreamExecutor* /*other*/) override {
    return absl::OkStatus();
  }
  bool CanEnablePeerAccessTo(
      stream_executor::StreamExecutor* /*other*/) override {
    return false;
  }
  absl::StatusOr<std::unique_ptr<stream_executor::DeviceDescription>>
  CreateDeviceDescription() const override {
    return std::make_unique<stream_executor::DeviceDescription>();
  }

  void SetCreateEventHook(CreateEventHook hook) {
    absl::MutexLock lock(mu_);
    if (hook) {
      create_event_hook_ = std::make_shared<CreateEventHook>(std::move(hook));
    } else {
      create_event_hook_.reset();
    }
  }

  void SetWaitForStreamHook(WaitForStreamHook hook) {
    absl::MutexLock lock(mu_);
    if (hook) {
      wait_for_stream_hook_ =
          std::make_shared<WaitForStreamHook>(std::move(hook));
    } else {
      wait_for_stream_hook_.reset();
    }
  }

  void SetCallbackHook(ExecutorCallbackHook hook) {
    absl::MutexLock lock(mu_);
    if (hook) {
      callback_hook_ = std::make_shared<ExecutorCallbackHook>(std::move(hook));
    } else {
      callback_hook_.reset();
    }
  }

  std::shared_ptr<WaitForStreamHook> GetWaitForStreamHook() {
    absl::MutexLock lock(mu_);
    return wait_for_stream_hook_;
  }

  std::shared_ptr<ExecutorCallbackHook> GetCallbackHook() {
    absl::MutexLock lock(mu_);
    return callback_hook_;
  }

  void RegisterStream(FakeStream* stream) {
    absl::MutexLock lock(mu_);
    live_streams_.insert(stream);
  }

  void UnregisterStream(FakeStream* stream) {
    absl::MutexLock lock(mu_);
    live_streams_.erase(stream);
  }

  void RunAllPendingCallbacks() {
    std::vector<FakeStream*> streams;
    {
      absl::MutexLock lock(mu_);
      streams.assign(live_streams_.begin(), live_streams_.end());
    }
    for (FakeStream* stream : streams) {
      stream->RunAllPendingCallbacks();
    }
  }

  int created_events() const {
    return created_events_.load(std::memory_order_relaxed);
  }

 private:
  std::atomic<int> created_events_{0};

  absl::Mutex mu_;
  std::shared_ptr<CreateEventHook> create_event_hook_ ABSL_GUARDED_BY(mu_);
  std::shared_ptr<WaitForStreamHook> wait_for_stream_hook_ ABSL_GUARDED_BY(mu_);
  std::shared_ptr<ExecutorCallbackHook> callback_hook_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_set<FakeStream*> live_streams_ ABSL_GUARDED_BY(mu_);
};

FakeStream::FakeStream(
    FakeStreamExecutor* executor,
    std::optional<std::variant<stream_executor::StreamPriority, int>> prio)
    : stream_executor::StreamCommon(executor, prio), executor_(executor) {
  executor_->RegisterStream(this);
}

FakeStream::~FakeStream() { executor_->UnregisterStream(this); }

absl::Status FakeStream::WaitFor(stream_executor::Stream* other) {
  std::shared_ptr<FakeStreamExecutor::WaitForStreamHook> hook =
      executor_->GetWaitForStreamHook();
  if (hook != nullptr) {
    return (*hook)(this, other);
  }
  return absl::OkStatus();
}

absl::Status FakeStream::DoHostCallbackWithStatus(HostCallback callback,
                                                  ErrorCallback error_cb) {
  std::shared_ptr<CallbackHook> stream_hook;
  bool defer = false;
  {
    absl::MutexLock lock(fake_mu_);
    stream_hook = callback_hook_;
    defer = defer_callbacks_;
  }
  if (stream_hook != nullptr) {
    return (*stream_hook)(callback, error_cb);
  }
  std::shared_ptr<FakeStreamExecutor::ExecutorCallbackHook> exec_hook =
      executor_->GetCallbackHook();
  if (exec_hook != nullptr) {
    return (*exec_hook)(this, callback, error_cb);
  }
  if (defer) {
    EnqueueCallback(std::move(callback), std::move(error_cb));
    return absl::OkStatus();
  }
  if (callback) {
    std::move(callback)().IgnoreError();
  }
  return absl::OkStatus();
}

class InlineAsyncWorkRunner final : public AsyncWorkRunner {
 public:
  void Execute(absl::AnyInvocable<void() &&> task) override {
    std::move(task)();
  }
};

std::unique_ptr<tsl::Thread> StartThread(absl::string_view name,
                                         absl::AnyInvocable<void()> fn) {
  return std::unique_ptr<tsl::Thread>(tsl::Env::Default()->StartThread(
      tsl::ThreadOptions(), std::string(name), std::move(fn)));
}

absl::Status DrainCallbackThread(LocalDeviceState& device) {
  absl::Notification drained;
  absl::Status status = device.ThenExecuteCallback(
      device.host_to_device_stream(), [&drained]() { drained.Notify(); });
  if (status.ok()) {
    drained.WaitForNotification();
  }
  return status;
}

// Exercises all five stream getters and verifies non-null results.
void ExerciseStreamGetters(LocalDeviceState& device, size_t expected_d2h,
                           size_t expected_d2d) {
  absl::flat_hash_set<stream_executor::Stream*> d2h;
  for (size_t i = 0; i < expected_d2h; ++i) {
    stream_executor::Stream* s = device.GetDeviceToHostStream();
    EXPECT_NE(s, nullptr);
    d2h.insert(s);
  }
  EXPECT_EQ(d2h.size(), expected_d2h);

  absl::flat_hash_set<stream_executor::Stream*> d2d;
  for (size_t i = 0; i < expected_d2d; ++i) {
    stream_executor::Stream* s = device.GetDeviceToDeviceStream();
    EXPECT_NE(s, nullptr);
    d2d.insert(s);
  }
  EXPECT_EQ(d2d.size(), expected_d2d);

  std::vector<stream_executor::Stream*> all_d2d =
      device.GetDeviceToDeviceStreams();
  EXPECT_EQ(all_d2d.size(), expected_d2d);

  absl::flat_hash_set<stream_executor::Stream*> usage;
  absl::flat_hash_set<stream_executor::Stream*> external;
  for (int i = 0; i < 4; ++i) {
    usage.insert(device.GetFixedSizePoolUsageStream());
    external.insert(device.GetExternalReadyEventStream());
  }
  EXPECT_EQ(usage.size(), 4);
  EXPECT_EQ(external.size(), 4);
}

TEST(EventPoolTest, UnrecordedHandleHasZeroSequenceNumber) {
  FakePlatform platform;
  FakeStreamExecutor executor(&platform);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<stream_executor::Stream> stream,
                       executor.CreateStream());
  EventPool pool(/*allow_reuse=*/true);

  {
    ASSERT_OK_AND_ASSIGN(EventPool::Handle first,
                         pool.AllocateEvent(&executor));
    EXPECT_EQ(first.sequence_number(), 0);
    EXPECT_EQ(executor.created_events(), 1);
    pool.ThenRecordEvent(stream.get(), first);
    EXPECT_EQ(first.sequence_number(), 1);
  }

  ASSERT_OK_AND_ASSIGN(EventPool::Handle reused, pool.AllocateEvent(&executor));
  EXPECT_EQ(executor.created_events(), 1);
  EXPECT_EQ(reused.sequence_number(), 0);
  pool.ThenRecordEvent(stream.get(), reused);
  EXPECT_EQ(reused.sequence_number(), 2);

  EventPool non_reusing_pool(/*allow_reuse=*/false);
  {
    ASSERT_OK_AND_ASSIGN(EventPool::Handle h1,
                         non_reusing_pool.AllocateEvent(&executor));
    EXPECT_EQ(h1.sequence_number(), 0);
    EXPECT_EQ(executor.created_events(), 2);
    non_reusing_pool.ThenRecordEvent(stream.get(), h1);
    EXPECT_EQ(h1.sequence_number(), 1);
  }
  ASSERT_OK_AND_ASSIGN(EventPool::Handle h2,
                       non_reusing_pool.AllocateEvent(&executor));
  EXPECT_EQ(executor.created_events(), 3);
  EXPECT_EQ(h2.sequence_number(), 0);
}

TEST(EventPoolTest, CrossStreamThenRecordEventDoesNotBlock) {
  FakePlatform platform;
  FakeStreamExecutor executor(&platform);
  InlineAsyncWorkRunner runner;
  LocalDeviceState device(&executor, /*client=*/nullptr,
                          LocalDeviceState::kComputeSynchronized,
                          /*max_inflight_computations=*/std::nullopt,
                          /*allow_event_reuse=*/true,
                          /*use_callback_stream=*/false);

  auto* h2d = static_cast<FakeStream*>(device.host_to_device_stream());
  auto* d2h = static_cast<FakeStream*>(device.GetDeviceToHostStream());
  absl::Notification h2d_entered;
  absl::Notification h2d_release;
  h2d->SetRecordHook([&](stream_executor::Event*) {
    h2d_entered.Notify();
    h2d_release.WaitForNotification();
    return absl::OkStatus();
  });

  absl::StatusOr<EventPool::Handle> h2d_handle;
  std::unique_ptr<tsl::Thread> h2d_thread = StartThread("h2d_record", [&]() {
    h2d_handle = device.event_pool().ThenAllocateAndRecordEvent(h2d);
  });
  ASSERT_TRUE(h2d_entered.WaitForNotificationWithTimeout(kBarrierTimeout));

  absl::StatusOr<EventPool::Handle> d2h_handle;
  absl::StatusOr<BufferSequencingEventRef> compute_event;
  absl::Notification cross_stream_done;
  std::unique_ptr<tsl::Thread> other_thread =
      StartThread("cross_stream", [&]() {
        d2h_handle = device.event_pool().ThenAllocateAndRecordEvent(d2h);
        size_t sp = device.GetNextComputeStreamSyncPoint();
        compute_event = device.GetEventForComputeStreamSyncPoint(sp, &runner);
        cross_stream_done.Notify();
      });

  bool finished_while_blocked =
      cross_stream_done.WaitForNotificationWithTimeout(kNonBlockingTimeout);
  EXPECT_TRUE(finished_while_blocked);

  h2d_release.Notify();
  other_thread.reset();
  h2d_thread.reset();
  ASSERT_OK(DrainCallbackThread(device));

  ASSERT_OK(h2d_handle);
  ASSERT_OK(d2h_handle);
  ASSERT_OK(compute_event);
  EXPECT_GT(h2d_handle->sequence_number(), 0);
  EXPECT_GT(d2h_handle->sequence_number(), 0);
  EXPECT_GT((*compute_event)->sequence_number(), 0);
  EXPECT_NE(h2d_handle->sequence_number(), d2h_handle->sequence_number());
  EXPECT_NE(h2d_handle->sequence_number(), (*compute_event)->sequence_number());
  EXPECT_NE(d2h_handle->sequence_number(), (*compute_event)->sequence_number());
}

TEST(EventPoolTest, SameStreamThenRecordEventSerializesAndCleansUp) {
  FakePlatform platform;
  FakeStreamExecutor executor(&platform);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<stream_executor::Stream> raw_stream,
                       executor.CreateStream());
  auto* stream = static_cast<FakeStream*>(raw_stream.get());
  EventPool pool(/*allow_reuse=*/true);

  ASSERT_OK_AND_ASSIGN(EventPool::Handle h1, pool.AllocateEvent(&executor));
  ASSERT_OK_AND_ASSIGN(EventPool::Handle h2, pool.AllocateEvent(&executor));

  absl::Notification first_entered;
  absl::Notification first_release;
  absl::Notification second_entered;
  absl::Mutex order_mu;
  std::vector<stream_executor::Event*> record_order;
  std::atomic<int> call_index{0};

  stream->SetRecordHook([&](stream_executor::Event* ev) {
    int idx = call_index.fetch_add(1, std::memory_order_relaxed);
    if (idx == 0) {
      first_entered.Notify();
      first_release.WaitForNotification();
    } else {
      second_entered.Notify();
    }
    absl::MutexLock lock(order_mu);
    record_order.push_back(ev);
    return absl::OkStatus();
  });

  std::unique_ptr<tsl::Thread> t1 =
      StartThread("same_stream_1", [&]() { pool.ThenRecordEvent(stream, h1); });
  ASSERT_TRUE(first_entered.WaitForNotificationWithTimeout(kBarrierTimeout));

  std::unique_ptr<tsl::Thread> t2 =
      StartThread("same_stream_2", [&]() { pool.ThenRecordEvent(stream, h2); });
  EXPECT_FALSE(
      second_entered.WaitForNotificationWithTimeout(absl::Milliseconds(30)));

  first_release.Notify();
  t1.reset();
  t2.reset();

  EXPECT_TRUE(second_entered.HasBeenNotified());
  {
    absl::MutexLock lock(order_mu);
    ASSERT_EQ(record_order.size(), 2);
    EXPECT_EQ(record_order[0], h1.event());
    EXPECT_EQ(record_order[1], h2.event());
  }
  EXPECT_GT(h1.sequence_number(), 0);
  EXPECT_LT(h1.sequence_number(), h2.sequence_number());
  EXPECT_LT(h1, h2);
  EXPECT_LE(h1, h2);
  EXPECT_GT(h2, h1);
  EXPECT_GE(h2, h1);

  // Verify error return from RecordEvent still releases the per-stream lock.
  stream->SetRecordHook([](stream_executor::Event*) {
    return absl::InternalError("record error");
  });
  ASSERT_OK_AND_ASSIGN(EventPool::Handle h3, pool.AllocateEvent(&executor));
  pool.ThenRecordEvent(stream, h3);
  stream->SetRecordHook(nullptr);
  ASSERT_OK_AND_ASSIGN(EventPool::Handle h4, pool.AllocateEvent(&executor));
  pool.ThenRecordEvent(stream, h4);
  EXPECT_LT(h2, h3);
  EXPECT_LT(h3, h4);

  // Record across many ephemeral destroyed streams to exercise per-stream lock
  // erasure and recycled stream addresses.
  uint64_t prev_seq = h4.sequence_number();
  for (int i = 0; i < 256; ++i) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<stream_executor::Stream> ephemeral,
                         executor.CreateStream());
    ASSERT_OK_AND_ASSIGN(EventPool::Handle h,
                         pool.ThenAllocateAndRecordEvent(ephemeral.get()));
    EXPECT_GT(h.sequence_number(), prev_seq);
    prev_seq = h.sequence_number();
  }
}

TEST(LocalDeviceStateTest,
     BlockedCreateEventDoesNotBlockCachedLookupOrStreams) {
  FakePlatform platform;
  FakeStreamExecutor executor(&platform);
  InlineAsyncWorkRunner runner;
  LocalDeviceState::StreamOptions stream_options;
  stream_options.num_device_to_host_streams = 3;
  stream_options.num_device_to_device_streams = 3;
  LocalDeviceState device(
      &executor, /*client=*/nullptr, LocalDeviceState::kComputeSynchronized,
      /*max_inflight_computations=*/std::nullopt,
      /*allow_event_reuse=*/true,
      /*use_callback_stream=*/false, /*device_ordinal=*/0, stream_options);

  auto* compute = static_cast<FakeStream*>(device.compute_stream());
  compute->SetDeferCallbacks(true);

  size_t sp0 = device.GetNextComputeStreamSyncPoint();
  ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef event0,
                       device.GetEventForComputeStreamSyncPoint(sp0, &runner));
  ASSERT_EQ(executor.created_events(), 1);

  size_t sp1 = device.GetNextComputeStreamSyncPoint();
  ASSERT_EQ(sp1, sp0 + 1);

  absl::Notification create_entered;
  absl::Notification create_release;
  std::atomic<int> hook_calls{0};
  executor.SetCreateEventHook([&]() {
    if (hook_calls.fetch_add(1, std::memory_order_relaxed) == 0) {
      create_entered.Notify();
      create_release.WaitForNotification();
    }
    return absl::OkStatus();
  });

  absl::StatusOr<BufferSequencingEventRef> event1;
  std::unique_ptr<tsl::Thread> miss_thread = StartThread("create_miss", [&]() {
    event1 = device.GetEventForComputeStreamSyncPoint(sp1, &runner);
  });
  ASSERT_TRUE(create_entered.WaitForNotificationWithTimeout(kBarrierTimeout));

  absl::StatusOr<BufferSequencingEventRef> cached_event0;
  absl::Notification probe_done;
  std::unique_ptr<tsl::Thread> probe_thread = StartThread("probe", [&]() {
    cached_event0 = device.GetEventForComputeStreamSyncPoint(sp0, &runner);
    ExerciseStreamGetters(device, /*expected_d2h=*/3, /*expected_d2d=*/3);
    EXPECT_EQ(device.GetNextComputeStreamSyncPoint(), sp1);
    probe_done.Notify();
  });

  bool finished_while_blocked =
      probe_done.WaitForNotificationWithTimeout(kNonBlockingTimeout);
  EXPECT_TRUE(finished_while_blocked);
  if (finished_while_blocked) {
    EXPECT_EQ(hook_calls.load(std::memory_order_relaxed), 1);
  }

  create_release.Notify();
  probe_thread.reset();
  miss_thread.reset();
  executor.SetCreateEventHook(nullptr);

  ASSERT_OK(cached_event0);
  ASSERT_OK(event1);
  EXPECT_EQ(&**cached_event0, &*event0);
  EXPECT_NE(&**event1, &*event0);

  // Failed AllocateEvent must not advance next_compute_stream_sync_point_.
  size_t sp2 = device.GetNextComputeStreamSyncPoint();
  executor.SetCreateEventHook(
      []() { return absl::ResourceExhaustedError("event alloc failed"); });
  EXPECT_THAT(
      device.GetEventForComputeStreamSyncPoint(sp2, &runner),
      StatusIs(absl::StatusCode::kResourceExhausted, HasSubstr("event alloc")));
  EXPECT_EQ(device.GetNextComputeStreamSyncPoint(), sp2);

  executor.SetCreateEventHook(nullptr);
  ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef event2,
                       device.GetEventForComputeStreamSyncPoint(sp2, &runner));
  EXPECT_EQ(device.GetNextComputeStreamSyncPoint(), sp2 + 1);

  compute->RunAllPendingCallbacks();
  ASSERT_OK(DrainCallbackThread(device));
  EXPECT_TRUE(event0.IsConcrete());
  EXPECT_TRUE(event1->IsConcrete());
  EXPECT_TRUE(event2.IsConcrete());
}

TEST(LocalDeviceStateTest, BlockedHostCallbackAndWaitForDoNotBlockDeviceState) {
  FakePlatform platform;
  InlineAsyncWorkRunner runner;

  // Part 1: Blocked DoHostCallback (without callback stream) + out-of-order
  // callback enqueue and completion.
  {
    FakeStreamExecutor executor(&platform);
    LocalDeviceState device(&executor, /*client=*/nullptr,
                            LocalDeviceState::kComputeSynchronized,
                            /*max_inflight_computations=*/std::nullopt,
                            /*allow_event_reuse=*/true,
                            /*use_callback_stream=*/false);
    auto* compute = static_cast<FakeStream*>(device.compute_stream());

    absl::Notification cb_entered;
    absl::Notification cb_release;
    std::atomic<int> cb_calls{0};
    compute->SetCallbackHook(
        [&](FakeStream::HostCallback& cb, FakeStream::ErrorCallback& err_cb) {
          if (cb_calls.fetch_add(1, std::memory_order_relaxed) == 0) {
            cb_entered.Notify();
            cb_release.WaitForNotification();
          }
          compute->EnqueueCallback(std::move(cb), std::move(err_cb));
          return absl::OkStatus();
        });

    size_t sp0 = device.GetNextComputeStreamSyncPoint();
    absl::StatusOr<BufferSequencingEventRef> event0;
    std::unique_ptr<tsl::Thread> t0 = StartThread("cb_block", [&]() {
      event0 = device.GetEventForComputeStreamSyncPoint(sp0, &runner);
    });
    ASSERT_TRUE(cb_entered.WaitForNotificationWithTimeout(kBarrierTimeout));

    absl::StatusOr<BufferSequencingEventRef> cached0;
    absl::StatusOr<BufferSequencingEventRef> event1;
    size_t sp1 = 0;
    absl::Notification probe_done;
    std::unique_ptr<tsl::Thread> probe = StartThread("cb_probe", [&]() {
      cached0 = device.GetEventForComputeStreamSyncPoint(sp0, &runner);
      ExerciseStreamGetters(device, /*expected_d2h=*/4, /*expected_d2d=*/4);
      sp1 = device.GetNextComputeStreamSyncPoint();
      event1 = device.GetEventForComputeStreamSyncPoint(sp1, &runner);
      probe_done.Notify();
    });

    bool finished =
        probe_done.WaitForNotificationWithTimeout(kNonBlockingTimeout);
    EXPECT_TRUE(finished);

    cb_release.Notify();
    probe.reset();
    t0.reset();
    compute->SetCallbackHook(nullptr);

    ASSERT_OK(event0);
    ASSERT_OK(cached0);
    ASSERT_OK(event1);
    EXPECT_EQ(&**event0, &**cached0);
    EXPECT_TRUE((*cached0)->IsDefined());
    EXPECT_EQ((*cached0)->definition_stream(), device.compute_stream());
    EXPECT_NE(&**event0, &**event1);
    EXPECT_LT((*event0)->sequence_number(), (*event1)->sequence_number());

    if (finished) {
      // event1 enqueued its callback before event0; completing event1 first
      // prunes sp0, and completing event0 later is a safe no-op.
      ASSERT_TRUE(compute->PopAndRunNextCallback());
      ASSERT_OK(DrainCallbackThread(device));
      EXPECT_TRUE(event1->IsConcrete());
      EXPECT_FALSE(event0->IsAvailable());

      ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef past_null,
                           device.GetEventForComputeStreamSyncPoint(
                               sp0, &runner, /*nullptr_if_past=*/true));
      EXPECT_FALSE(static_cast<bool>(past_null));
      ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef past_front,
                           device.GetEventForComputeStreamSyncPoint(
                               sp0, &runner, /*nullptr_if_past=*/false));
      EXPECT_EQ(&*past_front, &**event1);

      ASSERT_TRUE(compute->PopAndRunNextCallback());
      ASSERT_OK(DrainCallbackThread(device));
      EXPECT_TRUE(event0->IsConcrete());
      ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef sp1_ev,
                           device.GetEventForComputeStreamSyncPoint(
                               sp1, &runner, /*nullptr_if_past=*/true));
      EXPECT_EQ(&*sp1_ev, &**event1);
    } else {
      compute->RunAllPendingCallbacks();
      ASSERT_OK(DrainCallbackThread(device));
    }
  }

  // Part 2: Blocked callback-stream WaitFor(compute_stream()).
  {
    FakeStreamExecutor executor(&platform);
    LocalDeviceState device(&executor, /*client=*/nullptr,
                            LocalDeviceState::kComputeSynchronized,
                            /*max_inflight_computations=*/std::nullopt,
                            /*allow_event_reuse=*/true,
                            /*use_callback_stream=*/true);

    absl::Notification wait_entered;
    absl::Notification wait_release;
    std::atomic<int> wait_calls{0};
    executor.SetWaitForStreamHook(
        [&](FakeStream*, stream_executor::Stream* target) {
          if (target == device.compute_stream() &&
              wait_calls.fetch_add(1, std::memory_order_relaxed) == 0) {
            wait_entered.Notify();
            wait_release.WaitForNotification();
          }
          return absl::OkStatus();
        });

    size_t sp0 = device.GetNextComputeStreamSyncPoint();
    absl::StatusOr<BufferSequencingEventRef> event0;
    std::unique_ptr<tsl::Thread> t0 = StartThread("wait_block", [&]() {
      event0 = device.GetEventForComputeStreamSyncPoint(sp0, &runner);
    });
    ASSERT_TRUE(wait_entered.WaitForNotificationWithTimeout(kBarrierTimeout));

    absl::StatusOr<BufferSequencingEventRef> cached0;
    absl::Notification probe_done;
    std::unique_ptr<tsl::Thread> probe = StartThread("wait_probe", [&]() {
      cached0 = device.GetEventForComputeStreamSyncPoint(sp0, &runner);
      ExerciseStreamGetters(device, /*expected_d2h=*/4, /*expected_d2d=*/4);
      probe_done.Notify();
    });

    EXPECT_TRUE(probe_done.WaitForNotificationWithTimeout(kNonBlockingTimeout));

    wait_release.Notify();
    probe.reset();
    t0.reset();
    executor.SetWaitForStreamHook(nullptr);
    ASSERT_OK(DrainCallbackThread(device));

    ASSERT_OK(event0);
    ASSERT_OK(cached0);
    EXPECT_EQ(&**event0, &**cached0);
    EXPECT_TRUE(event0->IsConcrete());
  }
}

TEST(LocalDeviceStateTest, RacedSyncPointMissRecyclesSpareEventHandle) {
  FakePlatform platform;
  FakeStreamExecutor executor(&platform);
  InlineAsyncWorkRunner runner;
  LocalDeviceState device(&executor, /*client=*/nullptr,
                          LocalDeviceState::kComputeSynchronized,
                          /*max_inflight_computations=*/std::nullopt,
                          /*allow_event_reuse=*/true,
                          /*use_callback_stream=*/false);

  auto* compute = static_cast<FakeStream*>(device.compute_stream());
  compute->SetDeferCallbacks(true);

  absl::Mutex start_mu;
  int ready_threads = 0;

  absl::Mutex barrier_mu;
  int in_flight = 0;
  int max_in_flight = 0;

  executor.SetCreateEventHook([&]() {
    absl::MutexLock lock(barrier_mu);
    ++in_flight;
    if (in_flight > max_in_flight) {
      max_in_flight = in_flight;
    }
    auto both_in_create = [&]() { return max_in_flight >= 2; };
    barrier_mu.AwaitWithTimeout(absl::Condition(&both_in_create),
                                kNonBlockingTimeout);
    --in_flight;
    return absl::OkStatus();
  });

  size_t sp0 = device.GetNextComputeStreamSyncPoint();
  absl::StatusOr<BufferSequencingEventRef> res_a;
  absl::StatusOr<BufferSequencingEventRef> res_b;
  auto race_fn = [&](absl::StatusOr<BufferSequencingEventRef>& out) {
    {
      absl::MutexLock lock(start_mu);
      ++ready_threads;
      auto both_ready = [&]() { return ready_threads == 2; };
      start_mu.AwaitWithTimeout(absl::Condition(&both_ready), kBarrierTimeout);
    }
    out = device.GetEventForComputeStreamSyncPoint(sp0, &runner);
  };

  std::unique_ptr<tsl::Thread> ta =
      StartThread("race_a", [&]() { race_fn(res_a); });
  std::unique_ptr<tsl::Thread> tb =
      StartThread("race_b", [&]() { race_fn(res_b); });
  ta.reset();
  tb.reset();
  executor.SetCreateEventHook(nullptr);

  int observed_max = 0;
  {
    absl::MutexLock lock(barrier_mu);
    observed_max = max_in_flight;
  }
  EXPECT_EQ(observed_max, 2);
  EXPECT_EQ(executor.created_events(), 2);

  ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef ev_a, std::move(res_a));
  ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef ev_b, std::move(res_b));
  EXPECT_EQ(&*ev_a, &*ev_b);
  EXPECT_EQ(device.GetNextComputeStreamSyncPoint(), sp0 + 1);

  // While ev_a is still live, materializing the next sync point must reuse the
  // loser's recycled handle without calling CreateEvent again.
  size_t sp1 = device.GetNextComputeStreamSyncPoint();
  ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef ev_next,
                       device.GetEventForComputeStreamSyncPoint(sp1, &runner));
  EXPECT_NE(&*ev_next, &*ev_a);
  EXPECT_EQ(executor.created_events(), 2);

  compute->RunAllPendingCallbacks();
  ASSERT_OK(DrainCallbackThread(device));
  EXPECT_TRUE(ev_a.IsConcrete());
  EXPECT_TRUE(ev_next.IsConcrete());
}

TEST(LocalDeviceStateTest, CallbackFailureEvictsEventAndPreservesGapPadding) {
  FakePlatform platform;
  FakeStreamExecutor executor(&platform);
  InlineAsyncWorkRunner runner;
  LocalDeviceState device(&executor, /*client=*/nullptr,
                          LocalDeviceState::kComputeSynchronized,
                          /*max_inflight_computations=*/std::nullopt,
                          /*allow_event_reuse=*/true,
                          /*use_callback_stream=*/false);

  auto* compute = static_cast<FakeStream*>(device.compute_stream());
  compute->SetDeferCallbacks(true);

  size_t sp0 = device.GetNextComputeStreamSyncPoint();
  ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef ev0,
                       device.GetEventForComputeStreamSyncPoint(sp0, &runner));

  // Trailing non-CUDA callback failure (returns non-OK without calling
  // error_cb) must evict the failed event and leave sp0 intact.
  size_t sp1 = device.GetNextComputeStreamSyncPoint();
  compute->SetCallbackHook(
      [](FakeStream::HostCallback&, FakeStream::ErrorCallback&) {
        return absl::InternalError("trailing callback failure");
      });
  EXPECT_THAT(
      device.GetEventForComputeStreamSyncPoint(sp1, &runner),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("trailing callback")));
  size_t sp2 = device.GetNextComputeStreamSyncPoint();
  EXPECT_EQ(sp2, sp1 + 1);

  compute->SetCallbackHook(nullptr);
  ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef cached_ev0,
                       device.GetEventForComputeStreamSyncPoint(sp0, &runner));
  EXPECT_EQ(&*cached_ev0, &*ev0);

  // Retrying sp1 must record a fresh healthy event that also gap-pads sp2.
  ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef ev2,
                       device.GetEventForComputeStreamSyncPoint(sp1, &runner));
  EXPECT_NE(&*ev2, &*ev0);
  EXPECT_FALSE(ev2.IsError());
  ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef ev2_at_sp2,
                       device.GetEventForComputeStreamSyncPoint(sp2, &runner));
  EXPECT_EQ(&*ev2_at_sp2, &*ev2);

  // Interior callback failure: pause sp3 in DoHostCallback while a concurrent
  // reader fetches ev3 and sp4 records a newer healthy ev4, then fail sp3.
  size_t sp3 = device.GetNextComputeStreamSyncPoint();
  absl::Notification sp3_entered;
  absl::Notification sp3_release;
  std::atomic<int> interior_calls{0};
  compute->SetCallbackHook(
      [&](FakeStream::HostCallback& cb, FakeStream::ErrorCallback& err_cb) {
        if (interior_calls.fetch_add(1, std::memory_order_relaxed) == 0) {
          sp3_entered.Notify();
          sp3_release.WaitForNotification();
          return absl::InternalError("interior callback failure");
        }
        compute->EnqueueCallback(std::move(cb), std::move(err_cb));
        return absl::OkStatus();
      });

  absl::StatusOr<BufferSequencingEventRef> res3;
  std::unique_ptr<tsl::Thread> t3 = StartThread("interior_fail", [&]() {
    res3 = device.GetEventForComputeStreamSyncPoint(sp3, &runner);
  });
  ASSERT_TRUE(sp3_entered.WaitForNotificationWithTimeout(kBarrierTimeout));

  absl::StatusOr<BufferSequencingEventRef> reader_ev3;
  absl::StatusOr<BufferSequencingEventRef> res4;
  size_t sp4 = 0;
  absl::Notification concurrent_done;
  std::unique_ptr<tsl::Thread> t4 = StartThread("newer_event", [&]() {
    reader_ev3 = device.GetEventForComputeStreamSyncPoint(sp3, &runner);
    sp4 = device.GetNextComputeStreamSyncPoint();
    res4 = device.GetEventForComputeStreamSyncPoint(sp4, &runner);
    concurrent_done.Notify();
  });

  bool concurrent_ok =
      concurrent_done.WaitForNotificationWithTimeout(kNonBlockingTimeout);
  EXPECT_TRUE(concurrent_ok);

  sp3_release.Notify();
  t4.reset();
  t3.reset();
  compute->SetCallbackHook(nullptr);

  EXPECT_THAT(res3, StatusIs(absl::StatusCode::kInternal,
                             HasSubstr("interior callback")));
  ASSERT_OK(reader_ev3);
  ASSERT_OK(res4);

  if (concurrent_ok) {
    tsl::BlockUntilReady(*reader_ev3);
    ASSERT_TRUE(reader_ev3->IsError());
    EXPECT_THAT(
        reader_ev3->GetError(),
        StatusIs(absl::StatusCode::kInternal, HasSubstr("interior callback")));
    EXPECT_TRUE((*reader_ev3)->IsDefined());

    // sp3's interior slot must now resolve to the surviving newer event (res4),
    // not the evicted failed event, without allocating another sync point.
    size_t next_after = device.GetNextComputeStreamSyncPoint();
    EXPECT_EQ(next_after, sp4 + 1);
    ASSERT_OK_AND_ASSIGN(
        BufferSequencingEventRef replaced_sp3,
        device.GetEventForComputeStreamSyncPoint(sp3, &runner));
    EXPECT_EQ(&*replaced_sp3, &**res4);
    EXPECT_EQ(device.GetNextComputeStreamSyncPoint(), next_after);
  }

  compute->RunAllPendingCallbacks();
  ASSERT_OK(DrainCallbackThread(device));
  EXPECT_TRUE(ev0.IsConcrete());
  EXPECT_TRUE(ev2.IsConcrete());
  EXPECT_TRUE(res4->IsConcrete());

  for (size_t past_sp : std::array<size_t, 4>{sp0, sp1, sp2, sp3}) {
    ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef past_null,
                         device.GetEventForComputeStreamSyncPoint(
                             past_sp, &runner, /*nullptr_if_past=*/true));
    EXPECT_FALSE(static_cast<bool>(past_null));
    ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef past_front,
                         device.GetEventForComputeStreamSyncPoint(
                             past_sp, &runner, /*nullptr_if_past=*/false));
    EXPECT_EQ(&*past_front, &**res4);
  }
  ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef current_sp4,
                       device.GetEventForComputeStreamSyncPoint(
                           sp4, &runner, /*nullptr_if_past=*/true));
  EXPECT_EQ(&*current_sp4, &**res4);
}

TEST(LocalDeviceStateTest, DualAndAsyncErrorCallbacksSetErrorOnce) {
  FakePlatform platform;
  FakeStreamExecutor executor(&platform);
  InlineAsyncWorkRunner runner;
  std::atomic<int> device_error_count{0};
  LocalDeviceState device(
      &executor, /*client=*/nullptr, LocalDeviceState::kComputeSynchronized,
      /*max_inflight_computations=*/std::nullopt,
      /*allow_event_reuse=*/true,
      /*use_callback_stream=*/false, /*device_ordinal=*/0,
      /*stream_options=*/std::nullopt, /*schedule_async=*/false,
      [&device_error_count](const absl::Status&) {
        device_error_count.fetch_add(1, std::memory_order_relaxed);
      });

  auto* compute = static_cast<FakeStream*>(device.compute_stream());

  // 1. CUDA-style dual error on GetEventForComputeStreamSyncPoint where
  // error_cb executes on callback_thread before DoHostCallback returns non-OK.
  size_t sp0 = device.GetNextComputeStreamSyncPoint();
  absl::Notification dual_entered;
  absl::Notification dual_release;
  absl::StatusOr<BufferSequencingEventRef> reader_ev;
  std::atomic<bool> reader_captured{false};
  compute->SetCallbackHook(
      [&](FakeStream::HostCallback&, FakeStream::ErrorCallback& err_cb) {
        dual_entered.Notify();
        dual_release.WaitForNotification();
        absl::Status err = absl::CancelledError("callback registry closed");
        if (err_cb) {
          std::move(err_cb)(err);
        }
        EXPECT_OK(DrainCallbackThread(device));
        if (reader_captured.load(std::memory_order_acquire) && reader_ev.ok()) {
          EXPECT_FALSE(reader_ev->IsAvailable());
        }
        return err;
      });

  absl::StatusOr<BufferSequencingEventRef> dual_res;
  std::unique_ptr<tsl::Thread> dual_thread = StartThread("dual_order1", [&]() {
    dual_res = device.GetEventForComputeStreamSyncPoint(sp0, &runner);
  });
  ASSERT_TRUE(dual_entered.WaitForNotificationWithTimeout(kBarrierTimeout));

  absl::Notification reader_done;
  std::unique_ptr<tsl::Thread> reader_thread =
      StartThread("dual_reader", [&]() {
        reader_ev = device.GetEventForComputeStreamSyncPoint(sp0, &runner);
        if (reader_ev.ok()) {
          reader_captured.store(true, std::memory_order_release);
        }
        reader_done.Notify();
      });
  bool reader_ok =
      reader_done.WaitForNotificationWithTimeout(kNonBlockingTimeout);
  EXPECT_TRUE(reader_ok);

  dual_release.Notify();
  reader_thread.reset();
  dual_thread.reset();
  compute->SetCallbackHook(nullptr);
  ASSERT_OK(DrainCallbackThread(device));

  EXPECT_THAT(dual_res, StatusIs(absl::StatusCode::kCancelled,
                                 HasSubstr("registry closed")));
  EXPECT_EQ(device_error_count.load(std::memory_order_relaxed), 0);
  ASSERT_OK(reader_ev);
  if (reader_ok) {
    tsl::BlockUntilReady(*reader_ev);
    ASSERT_TRUE(reader_ev->IsError());
    EXPECT_THAT(reader_ev->GetError(), StatusIs(absl::StatusCode::kCancelled,
                                                HasSubstr("registry closed")));
  }

  // 2. CUDA-style dual error on GetEventForComputeStreamSyncPoint where
  // DoHostCallback returns non-OK before callback_thread runs error_cb.
  absl::Notification hold_cb_thread;
  ASSERT_OK(device.ThenExecuteCallback(
      device.host_to_device_stream(),
      [&hold_cb_thread]() { hold_cb_thread.WaitForNotification(); }));
  compute->SetCallbackHook(
      [](FakeStream::HostCallback&, FakeStream::ErrorCallback& err_cb) {
        absl::Status err = absl::InternalError("host callback launch failed");
        if (err_cb) {
          std::move(err_cb)(err);
        }
        return err;
      });
  EXPECT_THAT(device.GetEventForComputeStreamSyncPoint(sp0, &runner),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("host callback launch failed")));
  hold_cb_thread.Notify();
  compute->SetCallbackHook(nullptr);
  ASSERT_OK(DrainCallbackThread(device));
  EXPECT_EQ(device_error_count.load(std::memory_order_relaxed), 1);

  // Subsequent call for sp0 must return a fresh healthy event, not either
  // failed event.
  ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef recovered,
                       device.GetEventForComputeStreamSyncPoint(sp0, &runner));
  ASSERT_OK(DrainCallbackThread(device));
  EXPECT_TRUE(recovered.IsConcrete());

  // 3. AllocateAndRecordEvent: CUDA dual error in both callback orders.
  std::atomic<int> cleanup_calls{0};
  compute->SetCallbackHook(
      [&](FakeStream::HostCallback&, FakeStream::ErrorCallback& err_cb) {
        absl::Status err = absl::InternalError("alloc dual order 1");
        if (err_cb) {
          std::move(err_cb)(err);
        }
        EXPECT_OK(DrainCallbackThread(device));
        return err;
      });
  BufferSequencingEventRef alloc_ev1 = BufferSequencingEvent::Create(&runner);
  EXPECT_THAT(
      device.AllocateAndRecordEvent(alloc_ev1, compute, "AllocDual1",
                                    [&cleanup_calls]() {
                                      cleanup_calls.fetch_add(
                                          1, std::memory_order_relaxed);
                                    }),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("alloc dual order 1")));
  ASSERT_TRUE(alloc_ev1.IsError());
  EXPECT_THAT(alloc_ev1.GetError(), StatusIs(absl::StatusCode::kInternal,
                                             HasSubstr("alloc dual order 1")));
  EXPECT_EQ(cleanup_calls.load(std::memory_order_relaxed), 0);
  EXPECT_EQ(device_error_count.load(std::memory_order_relaxed), 2);

  absl::Notification hold_cb_thread2;
  ASSERT_OK(device.ThenExecuteCallback(
      device.host_to_device_stream(),
      [&hold_cb_thread2]() { hold_cb_thread2.WaitForNotification(); }));
  compute->SetCallbackHook(
      [](FakeStream::HostCallback&, FakeStream::ErrorCallback& err_cb) {
        absl::Status err = absl::InternalError("alloc dual order 2");
        if (err_cb) {
          std::move(err_cb)(err);
        }
        return err;
      });
  BufferSequencingEventRef alloc_ev2 = BufferSequencingEvent::Create(&runner);
  EXPECT_THAT(
      device.AllocateAndRecordEvent(alloc_ev2, compute, "AllocDual2"),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("alloc dual order 2")));
  ASSERT_TRUE(alloc_ev2.IsError());
  hold_cb_thread2.Notify();
  compute->SetCallbackHook(nullptr);
  ASSERT_OK(DrainCallbackThread(device));
  EXPECT_THAT(alloc_ev2.GetError(), StatusIs(absl::StatusCode::kInternal,
                                             HasSubstr("alloc dual order 2")));
  EXPECT_EQ(device_error_count.load(std::memory_order_relaxed), 3);

  // 4. Asynchronous error_cb with OK DoHostCallback return: both immediate
  // (before ThenExecuteCallback returns) and deferred (after return).
  compute->SetCallbackHook(
      [&](FakeStream::HostCallback&, FakeStream::ErrorCallback& err_cb) {
        if (err_cb) {
          std::move(err_cb)(absl::InternalError("early async stream error"));
        }
        EXPECT_OK(DrainCallbackThread(device));
        return absl::OkStatus();
      });
  BufferSequencingEventRef async_ev1 = BufferSequencingEvent::Create(&runner);
  ASSERT_OK(device.AllocateAndRecordEvent(async_ev1, compute, "AsyncEarly"));
  tsl::BlockUntilReady(async_ev1);
  ASSERT_TRUE(async_ev1.IsError());
  EXPECT_THAT(async_ev1.GetError(),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("early async stream error")));

  compute->SetCallbackHook(nullptr);
  compute->SetDeferCallbacks(true);
  BufferSequencingEventRef async_ev2 = BufferSequencingEvent::Create(&runner);
  ASSERT_OK(device.AllocateAndRecordEvent(async_ev2, compute, "AsyncLate"));
  EXPECT_FALSE(async_ev2.IsAvailable());
  ASSERT_TRUE(compute->PopAndFailNextCallback(
      absl::InternalError("late async stream error")));
  ASSERT_OK(DrainCallbackThread(device));
  ASSERT_TRUE(async_ev2.IsError());
  EXPECT_THAT(async_ev2.GetError(),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("late async stream error")));
  EXPECT_EQ(device_error_count.load(std::memory_order_relaxed), 5);
}

TEST(LocalDeviceStateTest,
     SynchronousCallbackFailureStallsForConcurrentReaders) {
  FakePlatform platform;
  FakeStreamExecutor executor(&platform);
  InlineAsyncWorkRunner runner;
  LocalDeviceState device(&executor, /*client=*/nullptr,
                          LocalDeviceState::kSynchronous,
                          /*max_inflight_computations=*/std::nullopt,
                          /*allow_event_reuse=*/false,
                          /*use_callback_stream=*/false);

  auto* compute = static_cast<FakeStream*>(device.compute_stream());

  // 1. Without any concurrent reader, a non-CUDA callback failure does not call
  // BlockHostUntilDone inside GetEventForComputeStreamSyncPoint.
  size_t sp0 = device.GetNextComputeStreamSyncPoint();
  compute->SetCallbackHook(
      [](FakeStream::HostCallback&, FakeStream::ErrorCallback&) {
        return absl::InternalError("solo sync failure");
      });
  EXPECT_THAT(
      device.GetEventForComputeStreamSyncPoint(sp0, &runner),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("solo sync failure")));
  EXPECT_EQ(compute->block_host_calls(), 0);

  // 2. Concurrent reader holding BufferSequencingEventRef under dual error_cb
  // + non-OK return: BlockHostUntilDone must complete strictly before the
  // reader's AndThen runs, even when error_cb executes first on
  // callback_thread.
  absl::Notification entered1;
  absl::Notification release1;
  absl::Notification waiter1_done;
  std::atomic<int> block_calls_at_waiter1{0};
  compute->SetCallbackHook(
      [&](FakeStream::HostCallback&, FakeStream::ErrorCallback& err_cb) {
        entered1.Notify();
        release1.WaitForNotification();
        absl::Status err = absl::InternalError("sync dual reader failure");
        if (err_cb) {
          std::move(err_cb)(err);
        }
        EXPECT_OK(DrainCallbackThread(device));
        EXPECT_FALSE(waiter1_done.HasBeenNotified());
        return err;
      });

  absl::StatusOr<BufferSequencingEventRef> fail1;
  std::unique_ptr<tsl::Thread> t1 = StartThread("sync_fail_1", [&]() {
    fail1 = device.GetEventForComputeStreamSyncPoint(sp0, &runner);
  });
  ASSERT_TRUE(entered1.WaitForNotificationWithTimeout(kBarrierTimeout));

  absl::StatusOr<BufferSequencingEventRef> held_reader_ev;
  absl::Notification reader1_attached;
  std::unique_ptr<tsl::Thread> r1 = StartThread("sync_reader_1", [&]() {
    held_reader_ev = device.GetEventForComputeStreamSyncPoint(sp0, &runner);
    if (held_reader_ev.ok()) {
      held_reader_ev->AndThen([&]() {
        block_calls_at_waiter1.store(compute->block_host_calls(),
                                     std::memory_order_relaxed);
        waiter1_done.Notify();
      });
    }
    reader1_attached.Notify();
  });
  bool r1_ok =
      reader1_attached.WaitForNotificationWithTimeout(kNonBlockingTimeout);
  EXPECT_TRUE(r1_ok);

  release1.Notify();
  r1.reset();
  t1.reset();
  EXPECT_THAT(fail1, StatusIs(absl::StatusCode::kInternal,
                              HasSubstr("sync dual reader failure")));
  if (r1_ok) {
    ASSERT_TRUE(waiter1_done.WaitForNotificationWithTimeout(kBarrierTimeout));
    EXPECT_EQ(block_calls_at_waiter1.load(std::memory_order_relaxed), 1);
    ASSERT_OK(held_reader_ev);
    EXPECT_TRUE(held_reader_ev->IsError());
  }

  // 3. Concurrent reader that registers AndThen and immediately drops its
  // BufferSequencingEventRef (IsUnique() is true, HasWaiter() is true):
  // BlockHostUntilDone must still complete strictly before AndThen runs.
  int blocks_before = compute->block_host_calls();
  absl::Notification entered2;
  absl::Notification release2;
  absl::Notification waiter2_done;
  std::atomic<int> block_calls_at_waiter2{0};
  compute->SetCallbackHook(
      [&](FakeStream::HostCallback&, FakeStream::ErrorCallback&) {
        entered2.Notify();
        release2.WaitForNotification();
        return absl::InternalError("sync detached waiter failure");
      });

  absl::StatusOr<BufferSequencingEventRef> fail2;
  std::unique_ptr<tsl::Thread> t2 = StartThread("sync_fail_2", [&]() {
    fail2 = device.GetEventForComputeStreamSyncPoint(sp0, &runner);
  });
  ASSERT_TRUE(entered2.WaitForNotificationWithTimeout(kBarrierTimeout));

  absl::Notification reader2_detached;
  std::unique_ptr<tsl::Thread> r2 = StartThread("sync_reader_2", [&]() {
    absl::StatusOr<BufferSequencingEventRef> ev =
        device.GetEventForComputeStreamSyncPoint(sp0, &runner);
    if (ev.ok()) {
      ev->AndThen([&]() {
        block_calls_at_waiter2.store(compute->block_host_calls(),
                                     std::memory_order_relaxed);
        waiter2_done.Notify();
      });
      ev->reset();
    }
    reader2_detached.Notify();
  });
  bool r2_ok =
      reader2_detached.WaitForNotificationWithTimeout(kNonBlockingTimeout);
  EXPECT_TRUE(r2_ok);

  release2.Notify();
  r2.reset();
  t2.reset();
  compute->SetCallbackHook(nullptr);
  ASSERT_OK(DrainCallbackThread(device));

  EXPECT_THAT(fail2, StatusIs(absl::StatusCode::kInternal,
                              HasSubstr("sync detached waiter failure")));
  if (r2_ok) {
    ASSERT_TRUE(waiter2_done.WaitForNotificationWithTimeout(kBarrierTimeout));
    EXPECT_EQ(block_calls_at_waiter2.load(std::memory_order_relaxed),
              blocks_before + 1);
  }

  ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef healthy,
                       device.GetEventForComputeStreamSyncPoint(sp0, &runner));
  ASSERT_OK(DrainCallbackThread(device));
  EXPECT_TRUE(healthy.IsConcrete());
}

TEST(LocalDeviceStateTest, HighContentionConcurrencyStress) {
  constexpr int kNumWorkers = 16;
  constexpr int kItersPerWorker = 80;

  FakePlatform platform;
  FakeStreamExecutor executor(&platform);
  InlineAsyncWorkRunner runner;
  LocalDeviceState::StreamOptions stream_options;
  stream_options.num_device_to_host_streams = 4;
  stream_options.num_device_to_device_streams = 4;
  LocalDeviceState device(
      &executor, /*client=*/nullptr, LocalDeviceState::kComputeSynchronized,
      /*max_inflight_computations=*/std::nullopt,
      /*allow_event_reuse=*/true,
      /*use_callback_stream=*/true, /*device_ordinal=*/0, stream_options);

  // Collect the distinct fixed streams for round-robin and monotonicity checks.
  std::array<stream_executor::Stream*, 4> d2h_streams{};
  std::array<stream_executor::Stream*, 4> d2d_streams{};
  std::array<stream_executor::Stream*, 4> usage_streams{};
  std::array<stream_executor::Stream*, 4> ext_streams{};
  for (int i = 0; i < 4; ++i) {
    d2h_streams[i] = device.GetDeviceToHostStream();
    d2d_streams[i] = device.GetDeviceToDeviceStream();
    usage_streams[i] = device.GetFixedSizePoolUsageStream();
    ext_streams[i] = device.GetExternalReadyEventStream();
  }
  std::vector<stream_executor::Stream*> record_streams = {
      device.compute_stream(), d2h_streams[0],   d2h_streams[1], d2d_streams[0],
      d2d_streams[1],          usage_streams[0], ext_streams[0],
  };

  // Park H2D inside RecordEvent for the entire multi-threaded stress phase.
  auto* h2d = static_cast<FakeStream*>(device.host_to_device_stream());
  absl::Notification h2d_entered;
  absl::Notification h2d_release;
  h2d->SetRecordHook([&](stream_executor::Event*) {
    h2d_entered.Notify();
    h2d_release.WaitForNotification();
    return absl::OkStatus();
  });

  absl::StatusOr<EventPool::Handle> h2d_handle;
  std::unique_ptr<tsl::Thread> h2d_thread = StartThread("stress_h2d", [&]() {
    h2d_handle = device.event_pool().ThenAllocateAndRecordEvent(h2d);
  });
  ASSERT_TRUE(h2d_entered.WaitForNotificationWithTimeout(kBarrierTimeout));

  // Periodic injected CreateEvent and compute-callback failures, plus an async
  // callback completion queue driving concurrent pruning AndThen callbacks.
  std::atomic<int> create_seq{0};
  std::atomic<int> create_failures{0};
  executor.SetCreateEventHook([&]() {
    if (create_seq.fetch_add(1, std::memory_order_relaxed) % 11 == 5) {
      create_failures.fetch_add(1, std::memory_order_relaxed);
      return absl::ResourceExhaustedError("injected create failure");
    }
    return absl::OkStatus();
  });

  absl::Mutex async_cb_mu;
  std::deque<FakeStream::HostCallback> async_cbs;
  bool stop_completer = false;

  std::atomic<int> cb_seq{0};
  std::atomic<int> non_cuda_failures{0};
  std::atomic<int> dual_failures{0};
  executor.SetCallbackHook([&](FakeStream* stream, FakeStream::HostCallback& cb,
                               FakeStream::ErrorCallback& err_cb) {
    if (stream->GetName() == "Callback for Compute") {
      int n = cb_seq.fetch_add(1, std::memory_order_relaxed);
      if (n % 9 == 4) {
        non_cuda_failures.fetch_add(1, std::memory_order_relaxed);
        return absl::InternalError("injected callback failure");
      }
      if (n % 13 == 6) {
        dual_failures.fetch_add(1, std::memory_order_relaxed);
        absl::Status err = absl::CancelledError("injected dual failure");
        if (err_cb) {
          std::move(err_cb)(err);
        }
        return err;
      }
      if (n % 2 == 0) {
        absl::MutexLock lock(async_cb_mu);
        async_cbs.push_back(std::move(cb));
        return absl::OkStatus();
      }
    }
    if (cb) {
      std::move(cb)().IgnoreError();
    }
    return absl::OkStatus();
  });

  std::unique_ptr<tsl::Thread> completer =
      StartThread("stress_completer", [&]() {
        while (true) {
          FakeStream::HostCallback next;
          {
            absl::MutexLock lock(async_cb_mu);
            auto work_or_stop = [&]() {
              return !async_cbs.empty() || stop_completer;
            };
            async_cb_mu.Await(absl::Condition(&work_or_stop));
            if (async_cbs.empty()) {
              return;
            }
            next = std::move(async_cbs.front());
            async_cbs.pop_front();
          }
          if (next) {
            std::move(next)().IgnoreError();
          }
        }
      });

  std::array<std::atomic<int>, 4> d2h_counts{};
  std::array<std::atomic<int>, 4> d2d_counts{};
  std::array<std::atomic<int>, 4> usage_counts{};
  std::array<std::atomic<int>, 4> ext_counts{};
  auto count_stream = [](const std::array<stream_executor::Stream*, 4>& pool,
                         std::array<std::atomic<int>, 4>& counts,
                         stream_executor::Stream* picked) {
    for (size_t i = 0; i < pool.size(); ++i) {
      if (pool[i] == picked) {
        counts[i].fetch_add(1, std::memory_order_relaxed);
        return;
      }
    }
    ADD_FAILURE() << "Returned stream not in expected pool.";
  };

  using OrderAndSeq = std::pair<uint64_t, uint64_t>;
  absl::Mutex records_mu;
  std::vector<std::vector<OrderAndSeq>> per_stream_records(
      record_streams.size());
  std::vector<uint64_t> ephemeral_seqs;

  std::vector<std::vector<BufferSequencingEventRef>> observed_events(
      kNumWorkers);
  std::atomic<int> remaining_workers{kNumWorkers};
  absl::Notification workers_done;

  std::vector<std::unique_ptr<tsl::Thread>> workers;
  workers.reserve(kNumWorkers);
  for (int w = 0; w < kNumWorkers; ++w) {
    workers.push_back(StartThread(absl::StrCat("stress_worker_", w), [&, w]() {
      std::vector<BufferSequencingEventRef>& my_events = observed_events[w];
      for (int iter = 0; iter < kItersPerWorker; ++iter) {
        count_stream(d2h_streams, d2h_counts, device.GetDeviceToHostStream());
        count_stream(d2d_streams, d2d_counts, device.GetDeviceToDeviceStream());
        count_stream(usage_streams, usage_counts,
                     device.GetFixedSizePoolUsageStream());
        count_stream(ext_streams, ext_counts,
                     device.GetExternalReadyEventStream());
        if (iter % 8 == 0) {
          EXPECT_EQ(device.GetDeviceToDeviceStreams().size(), 4);
        }

        if (iter % 7 == 0) {
          absl::StatusOr<std::unique_ptr<stream_executor::Stream>> tmp =
              executor.CreateStream();
          EXPECT_OK(tmp);
          if (tmp.ok()) {
            absl::StatusOr<EventPool::Handle> h =
                device.event_pool().ThenAllocateAndRecordEvent(tmp->get());
            if (h.ok()) {
              absl::MutexLock lock(records_mu);
              ephemeral_seqs.push_back(h->sequence_number());
            } else {
              EXPECT_THAT(h, StatusIs(absl::StatusCode::kResourceExhausted));
            }
          }
        } else {
          size_t idx = static_cast<size_t>(w + iter) % record_streams.size();
          absl::StatusOr<EventPool::Handle> h =
              device.event_pool().ThenAllocateAndRecordEvent(
                  record_streams[idx]);
          if (h.ok()) {
            uint64_t order =
                static_cast<FakeEvent*>(h->event())->last_record_order();
            uint64_t seq = h->sequence_number();
            absl::MutexLock lock(records_mu);
            per_stream_records[idx].push_back({order, seq});
          } else {
            EXPECT_THAT(h, StatusIs(absl::StatusCode::kResourceExhausted));
          }
        }

        size_t sp = device.GetNextComputeStreamSyncPoint();
        absl::StatusOr<BufferSequencingEventRef> ev =
            device.GetEventForComputeStreamSyncPoint(sp, &runner);
        if (ev.ok()) {
          EXPECT_TRUE(static_cast<bool>(*ev));
          if (*ev) {
            my_events.push_back(*std::move(ev));
          }
        } else {
          EXPECT_TRUE(absl::IsResourceExhausted(ev.status()) ||
                      absl::IsInternal(ev.status()) ||
                      absl::IsCancelled(ev.status()))
              << ev.status();
        }

        if (sp > 0) {
          bool null_if_past = (iter % 2 == 0);
          absl::StatusOr<BufferSequencingEventRef> prev =
              device.GetEventForComputeStreamSyncPoint(sp - 1, &runner,
                                                       null_if_past);
          if (prev.ok()) {
            if (*prev) {
              my_events.push_back(*std::move(prev));
            }
          } else {
            EXPECT_TRUE(absl::IsResourceExhausted(prev.status()) ||
                        absl::IsInternal(prev.status()) ||
                        absl::IsCancelled(prev.status()))
                << prev.status();
          }
        }
      }
      if (remaining_workers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        workers_done.Notify();
      }
    }));
  }

  bool completed_while_h2d_blocked =
      workers_done.WaitForNotificationWithTimeout(kBarrierTimeout);
  EXPECT_TRUE(completed_while_h2d_blocked);

  h2d_release.Notify();
  workers.clear();
  h2d_thread.reset();
  {
    absl::MutexLock lock(async_cb_mu);
    stop_completer = true;
  }
  completer.reset();

  executor.SetCreateEventHook(nullptr);
  executor.SetCallbackHook(nullptr);
  h2d->SetRecordHook(nullptr);
  executor.RunAllPendingCallbacks();
  ASSERT_OK(DrainCallbackThread(device));

  // Verify every observed event settled without hanging, then release refs.
  for (std::vector<BufferSequencingEventRef>& worker_events : observed_events) {
    for (const BufferSequencingEventRef& ev : worker_events) {
      EXPECT_TRUE(ev.IsAvailable());
      EXPECT_TRUE(ev->IsDefined());
    }
    worker_events.clear();
  }

  // Verify exact round-robin counts across all 4 lock-free stream selectors.
  constexpr int kExpectedPerStream = (kNumWorkers * kItersPerWorker) / 4;
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(d2h_counts[i].load(std::memory_order_relaxed),
              kExpectedPerStream);
    EXPECT_EQ(d2d_counts[i].load(std::memory_order_relaxed),
              kExpectedPerStream);
    EXPECT_EQ(usage_counts[i].load(std::memory_order_relaxed),
              kExpectedPerStream);
    EXPECT_EQ(ext_counts[i].load(std::memory_order_relaxed),
              kExpectedPerStream);
  }

  // Verify strict intra-stream sequence monotonicity matching RecordEvent order
  // and globally unique positive sequence numbers across all streams.
  absl::flat_hash_set<uint64_t> all_seqs;
  if (h2d_handle.ok()) {
    EXPECT_GT(h2d_handle->sequence_number(), 0);
    EXPECT_TRUE(all_seqs.insert(h2d_handle->sequence_number()).second);
    h2d_handle = absl::InternalError("released");
  }
  {
    absl::MutexLock lock(records_mu);
    for (std::vector<OrderAndSeq>& recs : per_stream_records) {
      absl::c_sort(recs);
      for (size_t i = 0; i < recs.size(); ++i) {
        EXPECT_GT(recs[i].first, 0);
        EXPECT_GT(recs[i].second, 0);
        EXPECT_TRUE(all_seqs.insert(recs[i].second).second);
        if (i > 0) {
          EXPECT_LT(recs[i - 1].first, recs[i].first);
          EXPECT_LT(recs[i - 1].second, recs[i].second);
        }
      }
    }
    for (uint64_t seq : ephemeral_seqs) {
      EXPECT_GT(seq, 0);
      EXPECT_TRUE(all_seqs.insert(seq).second);
    }
  }

  EXPECT_GT(create_failures.load(std::memory_order_relaxed), 0);
  EXPECT_GT(non_cuda_failures.load(std::memory_order_relaxed), 0);
  EXPECT_GT(dual_failures.load(std::memory_order_relaxed), 0);

  // Verify post-stress sync point creation and full pruning remain consistent.
  size_t final_sp = device.GetNextComputeStreamSyncPoint();
  ASSERT_OK_AND_ASSIGN(
      BufferSequencingEventRef final_ev,
      device.GetEventForComputeStreamSyncPoint(final_sp, &runner));
  ASSERT_OK(DrainCallbackThread(device));
  EXPECT_TRUE(final_ev.IsConcrete());
  if (final_sp > 0) {
    ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef pruned,
                         device.GetEventForComputeStreamSyncPoint(
                             final_sp - 1, &runner, /*nullptr_if_past=*/true));
    EXPECT_FALSE(static_cast<bool>(pruned));
    ASSERT_OK_AND_ASSIGN(BufferSequencingEventRef front,
                         device.GetEventForComputeStreamSyncPoint(
                             0, &runner, /*nullptr_if_past=*/false));
    EXPECT_EQ(&*front, &*final_ev);
  }
}

}  // namespace
}  // namespace xla
