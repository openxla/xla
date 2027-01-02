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

#include "xla/tsl/profiler/rpc/profiler_service_impl.h"

#include <any>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "grpcpp/server_context.h"
#include "riegeli/bytes/fd_reader.h"
#include "riegeli/records/record_reader.h"
#include "tsl/platform/path.h"
#include "tsl/profiler/lib/profiler_factory.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/lib/profiler_session.h"
#include "tsl/profiler/protobuf/profiler_options.pb.h"
#include "tsl/profiler/protobuf/profiler_service.grpc.pb.h"
#include "tsl/profiler/protobuf/profiler_service.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"

namespace tsl {
namespace profiler {
namespace {

using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Property;

class FakeProfiler : public ProfilerInterface {
 public:
  FakeProfiler(absl::Status stop_status, bool emit_chunk,
               absl::Status start_status = absl::OkStatus(),
               int* stop_calls = nullptr, bool emit_earlier_error_chunk = false)
      : start_status_(std::move(start_status)),
        stop_status_(std::move(stop_status)),
        emit_chunk_(emit_chunk),
        stop_calls_(stop_calls),
        emit_earlier_error_chunk_(emit_earlier_error_chunk) {}

  absl::Status Start() override { return start_status_; }
  absl::Status Stop() override {
    if (stop_calls_ != nullptr) {
      ++(*stop_calls_);
    }
    stopped_.store(true);
    return stop_status_;
  }
  absl::Status CollectData(tensorflow::profiler::XSpace* space) override {
    return absl::OkStatus();
  }
  absl::StatusOr<ConsumeResult> Consume() override {
    if (emit_earlier_error_chunk_) {
      if (!emitted_early_.exchange(true)) {
        return ConsumeResult{std::any(1), 64};
      }
      if (stopped_.load() && !emitted_late_.exchange(true)) {
        return ConsumeResult{std::any(2), 64};
      }
      return ConsumeResult{};
    }
    if (!emit_chunk_) {
      return ConsumeResult{};
    }
    return ConsumeResult{std::any(0), 64};
  }
  absl::Status Serialize(std::any data,
                         tensorflow::profiler::XSpace* space) override {
    const int kind = std::any_cast<int>(data);
    if (kind == 1) {
      space->add_errors("earlier chunk error");
      space->add_warnings("earlier chunk warning");
      return absl::OkStatus();
    }
    tensorflow::profiler::XPlane* plane = space->add_planes();
    plane->set_name("fake_plane");
    plane->add_lines()->add_events();
    return absl::OkStatus();
  }

 private:
  absl::Status start_status_;
  absl::Status stop_status_;
  bool emit_chunk_;
  int* stop_calls_;
  bool emit_earlier_error_chunk_;
  std::atomic<bool> emitted_early_{false};
  std::atomic<bool> emitted_late_{false};
  std::atomic<bool> stopped_{false};
};

// Registers a profiler factory that records the options of every profiler
// session created while the test runs.
class ProfilerServiceImplTest : public ::testing::Test {
 protected:
  void SetUp() override {
    RegisterProfilerFactory([this](const tensorflow::ProfileOptions& options)
                                -> std::unique_ptr<ProfilerInterface> {
      std::function<std::unique_ptr<ProfilerInterface>()> factory;
      {
        absl::MutexLock lock(mu_);
        session_options_.push_back(options);
        factory = factory_;
      }
      return factory ? factory() : nullptr;
    });
    RegisterProfilerFactory([this](const tensorflow::ProfileOptions& options)
                                -> std::unique_ptr<ProfilerInterface> {
      std::function<std::unique_ptr<ProfilerInterface>()> factory;
      {
        absl::MutexLock lock(mu_);
        factory = sibling_factory_;
      }
      return factory ? factory() : nullptr;
    });
  }

  void TearDown() override { ClearRegisteredProfilersForTest(); }

  void SetFactories(
      std::function<std::unique_ptr<ProfilerInterface>()> factory,
      std::function<std::unique_ptr<ProfilerInterface>()> sibling = nullptr) {
    absl::MutexLock lock(mu_);
    factory_ = std::move(factory);
    sibling_factory_ = std::move(sibling);
  }

  std::vector<tensorflow::ProfileOptions> session_options() {
    absl::MutexLock lock(mu_);
    return session_options_;
  }

 private:
  absl::Mutex mu_;
  std::vector<tensorflow::ProfileOptions> session_options_ ABSL_GUARDED_BY(mu_);
  std::function<std::unique_ptr<ProfilerInterface>()> factory_
      ABSL_GUARDED_BY(mu_);
  std::function<std::unique_ptr<ProfilerInterface>()> sibling_factory_
      ABSL_GUARDED_BY(mu_);
};

// Returns a request that is served immediately (`opts.duration_ms` is 0) and
// whose profile data is returned in the response instead of being saved.
tensorflow::ProfileRequest MakeProfileRequest(absl::string_view session_id) {
  tensorflow::ProfileRequest request;
  *request.mutable_opts() = ProfilerSession::DefaultOptions();
  request.mutable_opts()->set_duration_ms(0);
  request.set_session_id(session_id);
  request.set_emit_xspace(true);
  return request;
}

TEST_F(ProfilerServiceImplTest, ProfilePropagatesSessionIdToProfilers) {
  std::unique_ptr<tensorflow::grpc::ProfilerService::Service> service =
      CreateProfilerService();
  ::grpc::ServerContext context;
  tensorflow::ProfileRequest request = MakeProfileRequest("request_session");
  tensorflow::ProfileResponse response;

  EXPECT_TRUE(service->Profile(&context, &request, &response).ok());

  EXPECT_THAT(session_options(),
              ElementsAre(Property(&tensorflow::ProfileOptions::session_id,
                                   "request_session")));
}

TEST_F(ProfilerServiceImplTest, ProfileKeepsSessionIdOfOptions) {
  std::unique_ptr<tensorflow::grpc::ProfilerService::Service> service =
      CreateProfilerService();
  ::grpc::ServerContext context;
  tensorflow::ProfileRequest request = MakeProfileRequest("request_session");
  request.mutable_opts()->set_session_id("options_session");
  tensorflow::ProfileResponse response;

  EXPECT_TRUE(service->Profile(&context, &request, &response).ok());

  EXPECT_THAT(session_options(),
              ElementsAre(Property(&tensorflow::ProfileOptions::session_id,
                                   "options_session")));
}

TEST_F(ProfilerServiceImplTest,
       StartContinuousProfilingPropagatesSessionIdToProfilers) {
  std::unique_ptr<tensorflow::grpc::ProfilerService::Service> service =
      CreateProfilerService();
  ::grpc::ServerContext start_context;
  tensorflow::ProfileRequest request = MakeProfileRequest("request_session");
  tensorflow::ContinuousProfilingResponse start_response;

  EXPECT_TRUE(
      service
          ->StartContinuousProfiling(&start_context, &request, &start_response)
          .ok());

  EXPECT_THAT(session_options(),
              ElementsAre(Property(&tensorflow::ProfileOptions::session_id,
                                   "request_session")));

  ::grpc::ServerContext stop_context;
  tensorflow::StopContinuousProfilingRequest stop_request;
  tensorflow::StopContinuousProfilingResponse stop_response;
  EXPECT_TRUE(service
                  ->StopContinuousProfiling(&stop_context, &stop_request,
                                            &stop_response)
                  .ok());
}

TEST_F(ProfilerServiceImplTest, ContinuousProfilePreservesChunksOnStopFailure) {
  const absl::Status stop_error = absl::InternalError("stop boom");
  int stop_calls = 0;
  SetFactories(
      [stop_error, &stop_calls] {
        return std::make_unique<FakeProfiler>(stop_error, /*emit_chunk=*/false,
                                              absl::OkStatus(), &stop_calls);
      },
      [] {
        return std::make_unique<FakeProfiler>(absl::OkStatus(),
                                              /*emit_chunk=*/true);
      });

  const std::string repo_dir =
      io::JoinPath(tsl::testing::TmpDir(), "cont_stop_err_repo");
  int64_t undeleted_files = 0;
  int64_t undeleted_dirs = 0;
  Env::Default()
      ->DeleteRecursively(repo_dir, &undeleted_files, &undeleted_dirs)
      .IgnoreError();

  std::unique_ptr<tensorflow::grpc::ProfilerService::Service> service =
      CreateProfilerService();
  ::grpc::ServerContext context;
  tensorflow::ProfileRequest request = MakeProfileRequest("cont_stop_err");
  request.mutable_opts()->set_host_tracer_level(0);
  request.mutable_opts()->set_device_tracer_level(0);
  (*request.mutable_opts()
        ->mutable_advanced_configuration())["enable_continuous_profiling"]
      .set_bool_value(true);
  request.set_emit_xspace(false);
  request.set_repository_root(repo_dir);
  request.set_host_name("test_host");

  tensorflow::ProfileResponse response;
  ASSERT_TRUE(service->Profile(&context, &request, &response).ok());
  EXPECT_EQ(stop_calls, 1);
  EXPECT_FALSE(response.empty_trace());

  std::vector<tensorflow::profiler::XSpace> chunks;
  riegeli::RecordReader<riegeli::FdReader<>> reader{riegeli::FdReader<>(
      io::JoinPath(repo_dir, "cont_stop_err", "test_host.xplane.riegeli"))};
  tensorflow::profiler::XSpace record;
  while (reader.ReadRecord(record)) {
    chunks.push_back(std::move(record));
    record.Clear();
  }
  ASSERT_TRUE(reader.Close()) << reader.status();
  ASSERT_FALSE(chunks.empty());
  bool found_plane = false;
  bool found_stop_error = false;
  for (const tensorflow::profiler::XSpace& chunk : chunks) {
    for (const tensorflow::profiler::XPlane& plane : chunk.planes()) {
      if (plane.name() == "fake_plane") {
        found_plane = true;
      }
    }
    for (const std::string& error : chunk.errors()) {
      if (error.find("stop boom") != std::string::npos) {
        found_stop_error = true;
      }
    }
  }
  EXPECT_TRUE(found_plane);
  EXPECT_TRUE(found_stop_error);
}

TEST_F(ProfilerServiceImplTest, ContinuousProfileAbortsOnStartFailure) {
  tensorflow::ProfileOptions options = ProfilerSession::DefaultOptions();
  options.set_host_tracer_level(0);
  options.set_device_tracer_level(0);
  std::unique_ptr<ProfilerSession> active = ProfilerSession::Create(options);
  ASSERT_TRUE(active->Status().ok());

  std::unique_ptr<tensorflow::grpc::ProfilerService::Service> service =
      CreateProfilerService();
  ::grpc::ServerContext context;
  tensorflow::ProfileRequest request = MakeProfileRequest("cont_start_err");
  request.mutable_opts()->set_host_tracer_level(0);
  request.mutable_opts()->set_device_tracer_level(0);
  (*request.mutable_opts()
        ->mutable_advanced_configuration())["enable_continuous_profiling"]
      .set_bool_value(true);
  request.set_emit_xspace(true);

  tensorflow::ProfileResponse response;
  ::grpc::Status status = service->Profile(&context, &request, &response);
  EXPECT_FALSE(status.ok());
  EXPECT_THAT(status.error_message(), HasSubstr("session"));
}

TEST_F(ProfilerServiceImplTest,
       ContinuousProfileEmitXSpacePreservesEarlierDiagnostics) {
  SetFactories([] {
    return std::make_unique<FakeProfiler>(
        absl::InternalError("stop boom"), /*emit_chunk=*/false,
        absl::OkStatus(), /*stop_calls=*/nullptr,
        /*emit_earlier_error_chunk=*/true);
  });
  std::unique_ptr<tensorflow::grpc::ProfilerService::Service> service =
      CreateProfilerService();
  ::grpc::ServerContext context;
  tensorflow::ProfileRequest request = MakeProfileRequest("cont_emit_diag");
  request.mutable_opts()->set_duration_ms(200);
  request.mutable_opts()->set_host_tracer_level(0);
  request.mutable_opts()->set_device_tracer_level(0);
  (*request.mutable_opts()
        ->mutable_advanced_configuration())["enable_continuous_profiling"]
      .set_bool_value(true);
  request.set_emit_xspace(true);

  tensorflow::ProfileResponse response;
  ASSERT_TRUE(service->Profile(&context, &request, &response).ok());
  EXPECT_FALSE(response.empty_trace());
  EXPECT_THAT(response.xspace().errors(), Contains("earlier chunk error"));
  EXPECT_THAT(response.xspace().errors(), Contains(HasSubstr("stop boom")));
  EXPECT_THAT(response.xspace().warnings(), Contains("earlier chunk warning"));
}

}  // namespace
}  // namespace profiler
}  // namespace tsl
