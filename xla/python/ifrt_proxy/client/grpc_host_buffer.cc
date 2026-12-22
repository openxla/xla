// Copyright 2023 The OpenXLA Authors.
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

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "grpcpp/client_context.h"
#include "grpcpp/support/sync_stream.h"
#include "tsl/platform/unbounded_work_queue.h"
#include "tsl/profiler/lib/traceme.h"
#include "xla/pjrt/distributed/util.h"
#include "xla/pjrt/semaphore.h"
#include "xla/python/ifrt_proxy/client/global_flags.h"
#include "xla/python/ifrt_proxy/common/grpc_ifrt_service.grpc.pb.h"
#include "xla/python/ifrt_proxy/common/grpc_ifrt_service.pb.h"
#include "xla/python/ifrt_proxy/common/prof_util.h"
#include "xla/python/ifrt_proxy/common/transfer_util.h"
#include "xla/python/ifrt_proxy/common/versions.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/env.h"

namespace xla {
namespace ifrt {
namespace proxy {

namespace {

constexpr int64_t kChunkSize = 1024 * 1024;

int EffectiveMaxOngoing(int configured, int default_value) {
  return configured > 0 ? configured : default_value;
}

void SetDataFromStringView(GrpcHostBufferStoreRequest& req,
                           absl::string_view data) {
#if defined(PLATFORM_GOOGLE)
  req.set_alias_data(data);
#else
  // TODO(b/325306748): Find a way to not do a memory-copy.
  req.set_data(std::string(data));
#endif
}

// Dispatches Future callbacks off the RPC worker pools so destroying the store
// inside OnReady cannot self-join and callbacks do not occupy RPC slots.
class HostBufferCallbackExecutor final : public tsl::Executor {
 public:
  static HostBufferCallbackExecutor& Instance() {
    static absl::NoDestructor<HostBufferCallbackExecutor> executor;
    return *executor;
  }

  void Execute(Task task) final {
    auto shared_task = std::make_shared<Task>(std::move(task));
    work_queue_.Schedule([shared_task = std::move(shared_task)]() {
      Task local_task = std::move(*shared_task);
      std::move(local_task)();
    });
  }

 private:
  tsl::UnboundedWorkQueue work_queue_{tsl::Env::Default(), "ifrt_hb_cb"};
};

}  // namespace

// FIFO work queue backed by a lazily-spawned, bounded thread pool.
// Unlike tsl::thread::ThreadPool (Eigen::ThreadPoolTempl), it never drops back
// to inline execution on queue overflow and never spin-waits idle I/O workers.
class GrpcClientHostBufferStore::BoundedWorkQueue {
 public:
  BoundedWorkQueue(tsl::Env* env, std::string thread_name, int max_threads)
      : env_(env),
        thread_name_(std::move(thread_name)),
        max_threads_(static_cast<size_t>(max_threads)) {
    CHECK_GT(max_threads, 0);
  }

  ~BoundedWorkQueue() {
    std::vector<std::unique_ptr<tsl::Thread>> threads_to_join;
    {
      absl::MutexLock lock(mu_);
      auto is_idle = [this]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
        return queue_.empty() && num_running_ == 0;
      };
      mu_.Await(absl::Condition(&is_idle));
      shutdown_ = true;
      threads_to_join.swap(threads_);
    }
  }

  void Schedule(absl::AnyInvocable<void() &&> fn) {
    absl::MutexLock lock(mu_);
    DCHECK(!shutdown_);
    queue_.push_back(std::move(fn));
    if (threads_.size() < max_threads_ &&
        num_running_ + queue_.size() > threads_.size()) {
      threads_.emplace_back(
          env_->StartThread({}, thread_name_, [this]() { WorkerLoop(); }));
    }
  }

 private:
  void WorkerLoop() {
    while (true) {
      absl::AnyInvocable<void() &&> fn;
      {
        absl::MutexLock lock(mu_);
        auto has_work_or_shutdown = [this]()
                                        ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
                                          return !queue_.empty() || shutdown_;
                                        };
        mu_.Await(absl::Condition(&has_work_or_shutdown));
        if (queue_.empty()) {
          DCHECK(shutdown_);
          return;
        }
        fn = std::move(queue_.front());
        queue_.pop_front();
        ++num_running_;
      }

      std::move(fn)();
      // Destroy `fn` and its captures outside `mu_` before decrementing
      // `num_running_`.
      fn = nullptr;

      {
        absl::MutexLock lock(mu_);
        --num_running_;
      }
    }
  }

  tsl::Env* const env_;
  const std::string thread_name_;
  const size_t max_threads_;

  absl::Mutex mu_;
  bool shutdown_ ABSL_GUARDED_BY(mu_) = false;
  size_t num_running_ ABSL_GUARDED_BY(mu_) = 0;
  std::deque<absl::AnyInvocable<void() &&>> queue_ ABSL_GUARDED_BY(mu_);
  std::vector<std::unique_ptr<tsl::Thread>> threads_ ABSL_GUARDED_BY(mu_);
};

GrpcClientHostBufferStore::GrpcClientHostBufferStore(
    std::shared_ptr<grpc::GrpcIfrtService::StubInterface> stub,
    IfrtProxyVersion version, uint64_t session_id)
    : stub_(std::move(stub)),
      version_(std::move(version)),
      session_id_(session_id),
      store_throttler_(EffectiveMaxOngoing(
          GetGlobalClientFlags()->grpc_max_ongoing_host_buffer_stores,
          kDefaultGrpcMaxOngoingHostBufferStores)) {
  const int max_stores = static_cast<int>(store_throttler_.capacity());
  const int max_lookups = EffectiveMaxOngoing(
      GetGlobalClientFlags()->grpc_max_ongoing_host_buffer_lookups,
      kDefaultGrpcMaxOngoingHostBufferLookups);
  store_pool_ = std::make_unique<BoundedWorkQueue>(tsl::Env::Default(),
                                                   "ifrt_hb_store", max_stores);
  lookup_pool_ = std::make_unique<BoundedWorkQueue>(
      tsl::Env::Default(), "ifrt_hb_lookup", max_lookups);
  delete_pool_ = std::make_unique<BoundedWorkQueue>(
      tsl::Env::Default(), "ifrt_hb_delete", max_lookups);
}

GrpcClientHostBufferStore::~GrpcClientHostBufferStore() {
  LOG(INFO) << "Waiting for destruction of HostBufferStore work queues...";
  store_pool_.reset();
  lookup_pool_.reset();
  delete_pool_.reset();
  LOG(INFO) << "Destructed HostBufferStore work queues.";
}

tsl::Future<> GrpcClientHostBufferStore::StoreToDisk(uint64_t handle,
                                                     absl::string_view data) {
  auto [promise, future] =
      tsl::MakePromise<>(HostBufferCallbackExecutor::Instance());

  XFlowHelper flow("GrpcClientHostBufferStore::StoreToDisk");
  flow.InstantActivity<XFlowHelper::kSend>();

  std::optional<xla::Semaphore::ScopedReservation> reservation(
      store_throttler_.ScopedAcquire(1));
  store_pool_->Schedule([this, reservation = std::move(reservation), handle,
                         promise = std::move(promise), data,
                         flow]() mutable -> void {
    auto span = flow.Span<XFlowHelper::kRecv>();
    auto finish = [&](absl::Status status) {
      // Release the permit before promise.Set() so OnReady can start another
      // Store without deadlocking.
      reservation.reset();
      promise.Set(std::move(status));
    };

    GrpcHostBufferReadFromDiskRequest request;
    request.mutable_metadata()->set_session_id(session_id_);
    request.mutable_metadata()->set_handle(handle);
    request.mutable_metadata()->set_buffer_size(data.size());
    VLOG(3) << "GrpcClientHostBufferStore::StoreToDisk start "
            << request.ShortDebugString();

    auto file_path = LargeTransferFilePath(handle);
    if (file_path == std::nullopt) {
      finish(absl::FailedPreconditionError(
          "IFRT proxy: cannot retrieve file path for StoreToDisk()."));
      return;
    }
    if (auto s = tsl::WriteStringToFile(tsl::Env::Default(), *file_path, data);
        !s.ok()) {
      LOG(WARNING) << "Failed to write to file " << *file_path << ": " << s;
      finish(std::move(s));
      return;
    }

    ::grpc::ClientContext context;
    GrpcHostBufferReadFromDiskResponse response;
    absl::Status status = xla::FromGrpcStatus(
        stub_->HostBufferReadFromDisk(&context, request, &response));
    VLOG(3) << "GrpcClientHostBufferStore::StoreToDisk done "
            << request.ShortDebugString();
    finish(std::move(status));
  });
  return std::move(future);
}

tsl::Future<> GrpcClientHostBufferStore::Store(uint64_t handle,
                                               absl::string_view data) {
  if (version_.protocol_version() >=
      protocol_version::kGrpcAllowLargeTransferOptimizationViaSharedDirectory) {
    int64_t threshold = GetGlobalClientFlags()
                            ->grpc_large_transfer_optimization_threshold_bytes;
    if (data.size() >= threshold) {
      return StoreToDisk(handle, data);
    }
  }

  auto [promise, future] =
      tsl::MakePromise<>(HostBufferCallbackExecutor::Instance());

  XFlowHelper flow("GrpcClientHostBufferStore::StoreAsync");
  flow.InstantActivity<XFlowHelper::kSend>();

  std::optional<xla::Semaphore::ScopedReservation> reservation(
      store_throttler_.ScopedAcquire(1));
  store_pool_->Schedule([this, reservation = std::move(reservation), handle,
                         promise = std::move(promise), data,
                         flow]() mutable -> void {
    auto span = flow.Span<XFlowHelper::kRecv>();
    auto finish = [&](absl::Status status) {
      reservation.reset();
      promise.Set(std::move(status));
    };

    GrpcHostBufferStoreMetadata metadata;
    metadata.set_session_id(session_id_);
    metadata.set_handle(handle);
    metadata.set_buffer_size(data.size());
    VLOG(3) << "GrpcClientHostBufferStore::Store start "
            << metadata.ShortDebugString();

    ::grpc::ClientContext context;
    context.AddMetadata("ifrt-proxy-grpc-host-buffer-store-metadata-bin",
                        metadata.SerializeAsString());

    GrpcHostBufferStoreResponse response;
    auto writer = stub_->HostBufferStore(&context, &response);

    {
      tsl::profiler::TraceMe trace_me_send_data([size = data.size()]() {
        return tsl::profiler::TraceMeEncode(
            "GrpcClientHostBufferStore::StoreAsync_Send", {{"size", size}});
      });
      for (int64_t offset = 0; offset < data.size(); offset += kChunkSize) {
        GrpcHostBufferStoreRequest request;
        SetDataFromStringView(request, data.substr(offset, kChunkSize));
        writer->Write(request);
      }

      if (!writer->WritesDone()) {
        absl::Status s = xla::FromGrpcStatus(writer->Finish());
        finish(absl::InternalError(absl::StrCat(
            "Failed to write all host buffer chunks, Finish() returned: ",
            s.ToString())));
        return;
      }
    }

    absl::Status status = xla::FromGrpcStatus(writer->Finish());
    VLOG(3) << "GrpcClientHostBufferStore::Store done "
            << metadata.ShortDebugString();
    finish(std::move(status));
  });
  return std::move(future);
}

tsl::Future<> GrpcClientHostBufferStore::Store(uint64_t handle,
                                               const absl::Cord& data) {
  // The current implementation synchronously sends host buffer chunks. We may
  // consider making it asynchronous if the caller can leverage such asynchrony.
  tsl::profiler::TraceMe traceme("GrpcClientHostBufferStore::StoreSync");

  GrpcHostBufferStoreMetadata metadata;
  metadata.set_session_id(session_id_);
  metadata.set_handle(handle);
  metadata.set_buffer_size(data.size());
  VLOG(3) << "GrpcClientHostBufferStore::Store start "
          << metadata.ShortDebugString();

  ::grpc::ClientContext context;
  context.AddMetadata("ifrt-proxy-grpc-host-buffer-store-metadata-bin",
                      metadata.SerializeAsString());

  xla::Semaphore::ScopedReservation reservation =
      store_throttler_.ScopedAcquire(1);

  GrpcHostBufferStoreResponse response;
  auto writer = stub_->HostBufferStore(&context, &response);

  {
    tsl::profiler::TraceMe trace_me_send_data([size = data.size()]() {
      return tsl::profiler::TraceMeEncode(
          "GrpcClientHostBufferStore::StoreAsync_Send", {{"size", size}});
    });
    for (absl::string_view chunk : data.Chunks()) {
      for (int64_t offset = 0; offset < chunk.size(); offset += kChunkSize) {
        GrpcHostBufferStoreRequest request;
        SetDataFromStringView(request, chunk.substr(offset, kChunkSize));
        writer->Write(request);
      }
    }
    if (!writer->WritesDone()) {
      absl::Status s = xla::FromGrpcStatus(writer->Finish());
      return tsl::Future<>(absl::InternalError(absl::StrCat(
          "Failed to write all host buffer chunks, Finish() returned: ",
          s.ToString())));
    }
  }
  VLOG(3) << "GrpcClientHostBufferStore::Store done "
          << metadata.ShortDebugString();

  return tsl::Future<>(xla::FromGrpcStatus(writer->Finish()));
}

tsl::Future<absl::Cord> GrpcClientHostBufferStore::Lookup(uint64_t handle) {
  auto [promise, future] =
      tsl::MakePromise<absl::Cord>(HostBufferCallbackExecutor::Instance());

  XFlowHelper flow("GrpcClientHostBufferStore::Lookup");
  flow.InstantActivity<XFlowHelper::kSend>();

  lookup_pool_->Schedule([this, handle, promise = std::move(promise),
                          flow]() mutable -> void {
    auto span = flow.Span<XFlowHelper::kRecv>();
    GrpcHostBufferLookupRequest request;
    request.set_handle(handle);
    request.set_session_id(session_id_);
    VLOG(3) << "GrpcClientHostBufferStore::Lookup start "
            << request.ShortDebugString();

    ::grpc::ClientContext context;

    std::unique_ptr<::grpc::ClientReaderInterface<GrpcHostBufferLookupResponse>>
        stream = stub_->HostBufferLookup(&context, request);

    absl::Cord data;
    GrpcHostBufferLookupResponse response;
    while (stream->Read(&response)) {
      data.Append(response.data());
    }

    absl::Status status = xla::FromGrpcStatus(stream->Finish());
    VLOG(3) << "GrpcClientHostBufferStore::Lookup done "
            << request.ShortDebugString();
    if (status.ok()) {
      promise.Set(std::move(data));
    } else {
      promise.Set(std::move(status));
    }
  });

  return std::move(future);
}

tsl::Future<> GrpcClientHostBufferStore::Delete(uint64_t handle) {
  auto [promise, future] =
      tsl::MakePromise<>(HostBufferCallbackExecutor::Instance());

  XFlowHelper flow("GrpcClientHostBufferStore::Delete");
  flow.InstantActivity<XFlowHelper::kSend>();

  delete_pool_->Schedule(
      [this, handle, promise = std::move(promise), flow]() mutable -> void {
        auto span = flow.Span<XFlowHelper::kRecv>();
        GrpcHostBufferDeleteRequest request;
        request.set_session_id(session_id_);
        request.set_handle(handle);
        VLOG(3) << "GrpcClientHostBufferStore::Delete start "
                << request.ShortDebugString();

        ::grpc::ClientContext context;
        GrpcHostBufferDeleteResponse response;
        absl::Status result = xla::FromGrpcStatus(
            stub_->HostBufferDelete(&context, request, &response));
        VLOG(3) << "GrpcClientHostBufferStore::Delete done "
                << request.ShortDebugString();
        promise.Set(std::move(result));
      });

  return std::move(future);
}

}  // namespace proxy
}  // namespace ifrt
}  // namespace xla
