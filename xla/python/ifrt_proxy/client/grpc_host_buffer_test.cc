// Copyright 2026 The OpenXLA Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "xla/python/ifrt_proxy/client/grpc_host_buffer.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "grpcpp/server.h"
#include "grpcpp/server_builder.h"
#include "grpcpp/server_context.h"
#include "grpcpp/support/channel_arguments.h"
#include "grpcpp/support/status.h"
#include "grpcpp/support/sync_stream.h"
#include "xla/python/ifrt/serdes_version.h"
#include "xla/python/ifrt_proxy/client/global_flags.h"
#include "xla/python/ifrt_proxy/common/grpc_ifrt_service.grpc.pb.h"
#include "xla/python/ifrt_proxy/common/grpc_ifrt_service.pb.h"
#include "xla/python/ifrt_proxy/common/ifrt_service.pb.h"
#include "xla/python/ifrt_proxy/common/transfer_util.h"
#include "xla/python/ifrt_proxy/common/versions.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/env.h"

namespace xla {
namespace ifrt {
namespace proxy {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::Not;

constexpr uint64_t kSessionId = 1;

class RpcSlot {
 public:
  void set_hook(std::function<::grpc::Status()> hook) {
    hook_ = std::move(hook);
  }
  void ClearHook() { hook_ = nullptr; }

  int count() const { return count_.load(std::memory_order_acquire); }
  int max_active() const { return max_active_.load(std::memory_order_acquire); }

  void BlockFirst(int n, absl::Notification& saturated,
                  absl::Notification& release) {
    auto started = std::make_shared<std::atomic<int>>(0);
    hook_ = [n, started = std::move(started), &saturated, &release]() {
      if (started->fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
        saturated.Notify();
      }
      release.WaitForNotification();
      return ::grpc::Status::OK;
    };
  }

  template <typename Fn>
  ::grpc::Status Run(Fn fn) {
    int cur = active_.fetch_add(1, std::memory_order_acq_rel) + 1;
    int prev = max_active_.load(std::memory_order_relaxed);
    while (prev < cur && !max_active_.compare_exchange_weak(
                             prev, cur, std::memory_order_acq_rel,
                             std::memory_order_relaxed)) {
    }
    count_.fetch_add(1, std::memory_order_release);
    ::grpc::Status status = hook_ ? hook_() : ::grpc::Status::OK;
    if (status.ok()) {
      status = fn();
    }
    active_.fetch_sub(1, std::memory_order_acq_rel);
    return status;
  }

  ::grpc::Status Run() {
    return Run([] { return ::grpc::Status::OK; });
  }

 private:
  std::function<::grpc::Status()> hook_;
  std::atomic<int> count_{0};
  std::atomic<int> active_{0};
  std::atomic<int> max_active_{0};
};

class FakeHostBufferService final : public grpc::GrpcIfrtService::Service {
 public:
  void ResetHooks() {
    store_.ClearHook();
    lookup_.ClearHook();
    delete_.ClearHook();
    read_from_disk_.ClearHook();
  }

  RpcSlot& store() { return store_; }
  RpcSlot& lookup() { return lookup_; }
  RpcSlot& del() { return delete_; }
  RpcSlot& read_from_disk() { return read_from_disk_; }

  ::grpc::Status HostBufferStore(
      ::grpc::ServerContext*,
      ::grpc::ServerReader<GrpcHostBufferStoreRequest>* reader,
      GrpcHostBufferStoreResponse*) override {
    return store_.Run([&] {
      GrpcHostBufferStoreRequest req;
      while (reader->Read(&req)) {
      }
      return ::grpc::Status::OK;
    });
  }

  ::grpc::Status HostBufferLookup(
      ::grpc::ServerContext*, const GrpcHostBufferLookupRequest* request,
      ::grpc::ServerWriter<GrpcHostBufferLookupResponse>* writer) override {
    return lookup_.Run([&] {
      GrpcHostBufferLookupResponse resp;
      resp.set_data(absl::StrCat("val_", request->handle()));
      writer->Write(resp);
      return ::grpc::Status::OK;
    });
  }

  ::grpc::Status HostBufferDelete(::grpc::ServerContext*,
                                  const GrpcHostBufferDeleteRequest*,
                                  GrpcHostBufferDeleteResponse*) override {
    return delete_.Run();
  }

  ::grpc::Status HostBufferReadFromDisk(
      ::grpc::ServerContext*, const GrpcHostBufferReadFromDiskRequest*,
      GrpcHostBufferReadFromDiskResponse*) override {
    return read_from_disk_.Run();
  }

 private:
  RpcSlot store_;
  RpcSlot lookup_;
  RpcSlot delete_;
  RpcSlot read_from_disk_;
};

class GrpcHostBufferTest : public ::testing::Test {
 protected:
  GrpcHostBufferTest() : saved_flags_(*GetGlobalClientFlags()) {
    ::grpc::ServerBuilder builder;
    builder.RegisterService(&service_);
    server_ = builder.BuildAndStart();
    stub_ = grpc::GrpcIfrtService::NewStub(
        server_->InProcessChannel(::grpc::ChannelArguments()));
  }

  ~GrpcHostBufferTest() override {
    stub_.reset();
    server_->Shutdown();
    server_->Wait();
    service_.ResetHooks();
    *GetGlobalClientFlags() = saved_flags_;
  }

  std::shared_ptr<GrpcClientHostBufferStore> MakeStore() {
    IfrtProxyVersion version;
    version.set_protocol_version(protocol_version::kClientMax);
    version.set_ifrt_serdes_version_number(
        SerDesVersion::current().version_number().value());
    return std::make_shared<GrpcClientHostBufferStore>(stub_, version,
                                                       kSessionId);
  }

  template <typename Fn>
  bool BlocksUntilRelease(absl::Notification& release, Fn fn) {
    absl::Notification entered;
    absl::Notification returned;
    std::unique_ptr<tsl::Thread> caller(
        tsl::Env::Default()->StartThread({}, "test_caller", [&]() {
          entered.Notify();
          fn();
          returned.Notify();
        }));
    entered.WaitForNotification();
    bool blocked =
        !returned.WaitForNotificationWithTimeout(absl::Milliseconds(50));
    release.Notify();
    returned.WaitForNotification();
    return blocked;
  }

  template <typename StartFn>
  testing::AssertionResult DestroyInOnReady(RpcSlot& slot, StartFn start_rpc) {
    absl::Notification started;
    absl::Notification release;
    slot.BlockFirst(1, started, release);

    std::shared_ptr<GrpcClientHostBufferStore> store = MakeStore();
    std::weak_ptr<GrpcClientHostBufferStore> weak_store = store;
    absl::Notification done;
    absl::Status rpc_status;
    auto future = start_rpc(*store);
    started.WaitForNotification();
    future.OnReady(
        [store = std::move(store), &done, &rpc_status](auto result) mutable {
          if constexpr (std::is_same_v<decltype(result), absl::Status>) {
            rpc_status = std::move(result);
          } else {
            rpc_status = result.status();
          }
          store.reset();
          done.Notify();
        });
    release.Notify();
    done.WaitForNotification();
    slot.ClearHook();
    if (!rpc_status.ok()) {
      return testing::AssertionFailure() << "RPC failed: " << rpc_status;
    }
    if (!weak_store.expired()) {
      return testing::AssertionFailure()
             << "store was not destroyed inside OnReady";
    }
    return testing::AssertionSuccess();
  }

  GlobalClientFlags saved_flags_;
  FakeHostBufferService service_;
  std::unique_ptr<::grpc::Server> server_;
  std::shared_ptr<grpc::GrpcIfrtService::Stub> stub_;
};

TEST_F(GrpcHostBufferTest, NonBlockingLookupBeyondEigenRunQueue) {
  constexpr int kMaxLookups = 2;
  constexpr int kNumLookups = 2500;
  GetGlobalClientFlags()->grpc_max_ongoing_host_buffer_lookups = kMaxLookups;

  absl::Notification saturated;
  absl::Notification release;
  service_.lookup().BlockFirst(kMaxLookups, saturated, release);

  std::shared_ptr<GrpcClientHostBufferStore> store = MakeStore();
  std::vector<tsl::Future<absl::Cord>> futures;
  futures.reserve(kNumLookups);
  for (int i = 0; i < kMaxLookups; ++i) {
    futures.push_back(store->Lookup(i));
  }
  saturated.WaitForNotification();

  // Enqueue > 2 * 1024 lookups while all workers are blocked; none may block
  // the caller or run inline.
  for (int i = kMaxLookups; i < kNumLookups; ++i) {
    futures.push_back(store->Lookup(i));
  }
  EXPECT_EQ(service_.lookup().max_active(), kMaxLookups);

  release.Notify();
  for (int i = 0; i < kNumLookups; ++i) {
    EXPECT_THAT(futures[i].Await(), IsOkAndHolds(absl::StrCat("val_", i)));
  }
  EXPECT_LE(service_.lookup().max_active(), kMaxLookups);
}

TEST_F(GrpcHostBufferTest, PoolIsolationDeleteNotStarvedByLookups) {
  GetGlobalClientFlags()->grpc_max_ongoing_host_buffer_lookups = 1;
  GetGlobalClientFlags()->grpc_max_ongoing_host_buffer_stores = 1;

  absl::Notification lookup_started;
  absl::Notification release_lookup;
  service_.lookup().BlockFirst(1, lookup_started, release_lookup);

  std::shared_ptr<GrpcClientHostBufferStore> store = MakeStore();
  tsl::Future<absl::Cord> lookup = store->Lookup(0);
  lookup_started.WaitForNotification();

  EXPECT_THAT(store->Delete(42).Await(), IsOk());
  EXPECT_EQ(service_.del().count(), 1);
  EXPECT_THAT(store->Store(43, absl::string_view("payload")).Await(), IsOk());
  EXPECT_EQ(service_.store().count(), 1);

  release_lookup.Notify();
  EXPECT_THAT(lookup.Await(), IsOkAndHolds("val_0"));
}

TEST_F(GrpcHostBufferTest, StoreBlocksCallerWhenAtCapacity) {
  constexpr int kMaxStores = 2;
  GetGlobalClientFlags()->grpc_max_ongoing_host_buffer_stores = kMaxStores;

  absl::Notification saturated;
  absl::Notification release;
  service_.store().BlockFirst(kMaxStores, saturated, release);

  constexpr absl::string_view kPayload = "abc";
  std::shared_ptr<GrpcClientHostBufferStore> store = MakeStore();
  tsl::Future<> s0 = store->Store(0, kPayload);
  tsl::Future<> s1 = store->Store(1, kPayload);
  saturated.WaitForNotification();

  tsl::Future<> s2;
  EXPECT_TRUE(
      BlocksUntilRelease(release, [&]() { s2 = store->Store(2, kPayload); }));
  EXPECT_THAT(s0.Await(), IsOk());
  EXPECT_THAT(s1.Await(), IsOk());
  EXPECT_THAT(s2.Await(), IsOk());
  EXPECT_LE(service_.store().max_active(), kMaxStores);
}

TEST_F(GrpcHostBufferTest, StoreReleasesPermitBeforeOnReadyAndOnError) {
  GetGlobalClientFlags()->grpc_max_ongoing_host_buffer_stores = 1;

  absl::Notification first_started;
  absl::Notification release_first;
  service_.store().BlockFirst(1, first_started, release_first);

  constexpr absl::string_view kPayload = "small";
  std::shared_ptr<GrpcClientHostBufferStore> store = MakeStore();
  absl::Notification chained_done;
  absl::Status chained_status;
  tsl::Future<> s0 = store->Store(10, kPayload);
  first_started.WaitForNotification();
  s0.OnReady([&](absl::Status status) {
    EXPECT_THAT(status, IsOk());
    chained_status = store->Store(11, kPayload).Await();
    chained_done.Notify();
  });
  release_first.Notify();
  chained_done.WaitForNotification();
  EXPECT_THAT(chained_status, IsOk());

  // Multi-chunk error path must also release the store permit.
  service_.store().set_hook([]() {
    return ::grpc::Status(::grpc::StatusCode::INTERNAL, "injected");
  });
  const std::string large_payload(2 * 1024 * 1024 + 1, 'x');
  EXPECT_THAT(store->Store(12, absl::string_view(large_payload)).Await(),
              Not(IsOk()));

  service_.ResetHooks();
  EXPECT_THAT(store->Store(13, kPayload).Await(), IsOk());
}

TEST_F(GrpcHostBufferTest, StoreToDiskRespectsStoreThrottler) {
  GetGlobalClientFlags()->grpc_max_ongoing_host_buffer_stores = 1;
  GetGlobalClientFlags()->grpc_large_transfer_optimization_threshold_bytes = 1;

  absl::Notification first_started;
  absl::Notification release_first;
  service_.read_from_disk().BlockFirst(1, first_started, release_first);

  constexpr absl::string_view kPayload = "disk_payload";
  std::shared_ptr<GrpcClientHostBufferStore> store = MakeStore();

  // Backpressure via store_throttler_.
  tsl::Future<> s0 = store->Store(100, kPayload);
  first_started.WaitForNotification();
  tsl::Future<> s1;
  EXPECT_TRUE(BlocksUntilRelease(release_first,
                                 [&]() { s1 = store->Store(101, kPayload); }));
  EXPECT_THAT(s0.Await(), IsOk());
  EXPECT_THAT(s1.Await(), IsOk());

  // Write failure releases store_throttler_.
  service_.ResetHooks();
  constexpr int kWriteFailHandle = 102;
  std::optional<std::string> dir_path = LargeTransferFilePath(kWriteFailHandle);
  ASSERT_TRUE(dir_path.has_value());
  ASSERT_THAT(tsl::Env::Default()->CreateDir(*dir_path), IsOk());
  EXPECT_THAT(store->Store(kWriteFailHandle, kPayload).Await(), Not(IsOk()));
  EXPECT_THAT(tsl::Env::Default()->DeleteDir(*dir_path), IsOk());

  // RPC error releases store_throttler_.
  service_.read_from_disk().set_hook([]() {
    return ::grpc::Status(::grpc::StatusCode::INTERNAL, "disk rpc error");
  });
  EXPECT_THAT(store->Store(103, kPayload).Await(), Not(IsOk()));

  service_.ResetHooks();
  EXPECT_THAT(store->Store(104, kPayload).Await(), IsOk());
}

TEST_F(GrpcHostBufferTest, DestroyingStoreInsideOnReadyDoesNotSelfJoin) {
  GetGlobalClientFlags()->grpc_max_ongoing_host_buffer_stores = 1;
  GetGlobalClientFlags()->grpc_max_ongoing_host_buffer_lookups = 1;

  EXPECT_TRUE(DestroyInOnReady(
      service_.lookup(),
      [](GrpcClientHostBufferStore& store) { return store.Lookup(1); }));
  EXPECT_TRUE(
      DestroyInOnReady(service_.store(), [](GrpcClientHostBufferStore& store) {
        return store.Store(2, absl::string_view("payload"));
      }));
  EXPECT_TRUE(DestroyInOnReady(
      service_.del(),
      [](GrpcClientHostBufferStore& store) { return store.Delete(3); }));
}

TEST_F(GrpcHostBufferTest, NonPositiveFlagsFallBackToDefault) {
  for (int configured : {0, -1}) {
    GetGlobalClientFlags()->grpc_max_ongoing_host_buffer_stores = configured;
    GetGlobalClientFlags()->grpc_max_ongoing_host_buffer_lookups = configured;

    std::shared_ptr<GrpcClientHostBufferStore> store = MakeStore();
    EXPECT_THAT(store->Store(1, absl::string_view("a")).Await(), IsOk());
    EXPECT_THAT(store->Store(2, absl::Cord("b")).Await(), IsOk());
    EXPECT_THAT(store->Lookup(1).Await(), IsOkAndHolds("val_1"));
    EXPECT_THAT(store->Delete(1).Await(), IsOk());
  }
}

}  // namespace
}  // namespace proxy
}  // namespace ifrt
}  // namespace xla
