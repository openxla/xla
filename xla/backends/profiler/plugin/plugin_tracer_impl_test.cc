/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/profiler/plugin/plugin_tracer_impl.h"

#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "tsl/profiler/lib/profiler_factory.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/lib/profiler_lock.h"
#include "tsl/profiler/protobuf/profiler_options.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xla/backends/profiler/plugin/plugin_tracer.h"
#include "xla/backends/profiler/plugin/profiler_c_api.h"
#include "xla/backends/profiler/plugin/profiler_error.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/profiler/utils/xplane_builder.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"

namespace xla {
namespace profiler {
using tensorflow::ProfileOptions;
using tsl::profiler::ProfilerInterface;
using tsl::profiler::XPlaneBuilder;

namespace {
constexpr char kTestEstimatedSizeBytesKey[] = "test_estimated_size_bytes";
}  // namespace

class PluginTracerImpl : public ProfilerInterface {
 public:
  explicit PluginTracerImpl(const ProfileOptions& options)
      : options_(options) {}

  // Starts profiling.
  absl::Status Start() override {
    LOG(INFO) << "Starting Tracer";
    return absl::OkStatus();
  }

  // Stops profiling.
  absl::Status Stop() override {
    LOG(INFO) << "Stopping Tracer";
    return absl::OkStatus();
  }

  // Saves collected profile data into XSpace.
  absl::Status CollectData(tensorflow::profiler::XSpace* space) override {
    LOG(INFO) << "Collecting data";
    tensorflow::profiler::XPlane* plane = space->add_planes();
    XPlaneBuilder builder(plane);
    builder.SetName("GpuBackendTracer");
    tensorflow::profiler::XStatMetadata* metadata =
        builder.GetOrCreateStatMetadata((int64_t)0);
    metadata->set_name("ProfileOptions");

    builder.AddStatValue(*metadata, options_.SerializeAsString());
    space->add_errors("plugin error");
    space->add_warnings("plugin warning");
    return absl::OkStatus();
  }

  // The data is a placeholder; Serialize does not read it.
  absl::StatusOr<tsl::profiler::ConsumeResult> Consume() override {
    size_t estimated_size_bytes = 0;
    const auto& config = options_.advanced_configuration();
    if (auto it = config.find(kTestEstimatedSizeBytesKey); it != config.end()) {
      estimated_size_bytes = static_cast<size_t>(it->second.int64_value());
    }
    return tsl::profiler::ConsumeResult{std::any(true), estimated_size_bytes};
  }

  absl::Status Serialize(std::any data,
                         tensorflow::profiler::XSpace* space) override {
    space->add_errors("plugin error");
    space->add_warnings("plugin warning");
    return absl::OkStatus();
  }

 private:
  ProfileOptions options_;
};

std::unique_ptr<ProfilerInterface> CreatePluginTracer(
    const ProfileOptions& options) {
  return std::make_unique<PluginTracerImpl>(options);
}

static auto register_test_tracer = [] {
  RegisterProfilerFactory(&CreatePluginTracer);
  return 0;
}();

static PLUGIN_Profiler_Api CreateProfilerApi() {
  PLUGIN_Profiler_Api api{};
  api.create = &PLUGIN_Profiler_Create;
  api.start = &PLUGIN_Profiler_Start;
  api.stop = &PLUGIN_Profiler_Stop;
  api.collect_data = &PLUGIN_Profiler_CollectData;
  api.consume = &PLUGIN_Profiler_Consume;
  api.consume_result_destroy = &PLUGIN_Profiler_ConsumeResult_Destroy;
  api.serialize = &PLUGIN_Profiler_Serialize;
  api.destroy = &PLUGIN_Profiler_Destroy;
  api.error_destroy = &PLUGIN_Profiler_Error_Destroy;
  api.error_message = &PLUGIN_Profiler_Error_Message;
  api.error_get_code = &PLUGIN_Profiler_Error_GetCode;
  api.struct_size = PLUGIN_Profiler_Api_STRUCT_SIZE;
  return api;
}

TEST(PluginTracerTest, TestPluginWithPluginTracer) {
  PLUGIN_Profiler_Api api = CreateProfilerApi();

  // The options would be emmited by the tracer in the XPlane Stat which can be
  // checked to see if they are the same. This ensures that the tracer is
  // correctly passing the options to the PluginTracer implementations.
  ProfileOptions options;
  options.set_repository_path("TestRepositoryPath");
  options.set_device_tracer_level(2);

  PluginTracer tracer(&api, options);

  tensorflow::profiler::XSpace xspace;
  xspace.add_errors("host error");
  xspace.add_warnings("host warning");
  EXPECT_TRUE(tracer.Start().ok());
  EXPECT_TRUE(tracer.Stop().ok());

  EXPECT_TRUE(tracer.CollectData(&xspace).ok());

  int num_expected_planes = 1;

  ASSERT_THAT(xspace.planes(), testing::SizeIs(num_expected_planes));

  const tensorflow::profiler::XPlane* plane =
      tsl::profiler::FindPlaneWithName(xspace, "GpuBackendTracer");
  ASSERT_NE(plane, nullptr);
  ASSERT_THAT(plane->stats(), testing::SizeIs(1));

  tsl::profiler::XPlaneVisitor visitor(plane);
  std::optional<tsl::profiler::XStatVisitor> stat =
      visitor.GetStat(0, *visitor.GetStatMetadata(0));

  ASSERT_TRUE(stat.has_value());
  EXPECT_EQ(stat->Name(), "ProfileOptions");
  EXPECT_EQ(stat->StrOrRefValue(), options.SerializeAsString());

  EXPECT_THAT(xspace.errors(),
              testing::ElementsAre("host error", "plugin error"));
  EXPECT_THAT(xspace.warnings(),
              testing::ElementsAre("host warning", "plugin warning"));
}

TEST(PluginTracerTest, SerializeKeepsPluginErrorsAndWarnings) {
  PLUGIN_Profiler_Api api = CreateProfilerApi();
  PluginTracer tracer(&api, ProfileOptions());
  ASSERT_OK(tracer.Start());

  ASSERT_OK_AND_ASSIGN(tsl::profiler::ConsumeResult result, tracer.Consume());
  tensorflow::profiler::XSpace xspace;
  xspace.add_errors("host error");
  xspace.add_warnings("host warning");
  ASSERT_OK(tracer.Serialize(std::move(result.data), &xspace));
  ASSERT_OK(tracer.Stop());

  EXPECT_THAT(xspace.errors(),
              testing::ElementsAre("host error", "plugin error"));
  EXPECT_THAT(xspace.warnings(),
              testing::ElementsAre("host warning", "plugin warning"));
}

TEST(PluginTracerTest, StartHoldsProfilerLockUntilStop) {
  PLUGIN_Profiler_Api api = CreateProfilerApi();
  PluginTracer tracer(&api, ProfileOptions());

  EXPECT_FALSE(tsl::profiler::ProfilerLock::HasActiveSession());
  ASSERT_TRUE(tracer.Start().ok());
  EXPECT_TRUE(tsl::profiler::ProfilerLock::HasActiveSession());
  ASSERT_TRUE(tracer.Stop().ok());
  EXPECT_FALSE(tsl::profiler::ProfilerLock::HasActiveSession());
}

TEST(PluginTracerTest, DestroyReleasesProfilerLock) {
  PLUGIN_Profiler_Api api = CreateProfilerApi();
  {
    PluginTracer tracer(&api, ProfileOptions());
    ASSERT_TRUE(tracer.Start().ok());
    EXPECT_TRUE(tsl::profiler::ProfilerLock::HasActiveSession());
  }
  EXPECT_FALSE(tsl::profiler::ProfilerLock::HasActiveSession());
}

TEST(PluginTracerTest, StartWorksWhileAnotherSessionHoldsTheLock) {
  absl::StatusOr<tsl::profiler::ProfilerLock> lock =
      tsl::profiler::ProfilerLock::Acquire();
  ASSERT_TRUE(lock.ok());
  PLUGIN_Profiler_Api api = CreateProfilerApi();
  PluginTracer tracer(&api, ProfileOptions());

  ASSERT_TRUE(tracer.Start().ok());
  EXPECT_TRUE(tsl::profiler::ProfilerLock::HasActiveSession());
  ASSERT_TRUE(tracer.Stop().ok());
  // Stop must not release a lock the tracer does not own.
  EXPECT_TRUE(tsl::profiler::ProfilerLock::HasActiveSession());

  // A profiler cannot be restarted (ProfilerController), so use a new one.
  lock->ReleaseIfActive();
  EXPECT_FALSE(tsl::profiler::ProfilerLock::HasActiveSession());
  PluginTracer second_tracer(&api, ProfileOptions());
  ASSERT_TRUE(second_tracer.Start().ok());
  EXPECT_TRUE(tsl::profiler::ProfilerLock::HasActiveSession());
  ASSERT_TRUE(second_tracer.Stop().ok());
  EXPECT_FALSE(tsl::profiler::ProfilerLock::HasActiveSession());
}

namespace {

ProfileOptions MakeOptionsWithEstimatedSize(int64_t estimated_size_bytes) {
  ProfileOptions options;
  (*options.mutable_advanced_configuration())[kTestEstimatedSizeBytesKey]
      .set_int64_value(estimated_size_bytes);
  return options;
}

class FailingConsumeProfiler : public ProfilerInterface {
 public:
  absl::Status Start() override { return absl::OkStatus(); }
  absl::Status Stop() override { return absl::OkStatus(); }
  absl::Status CollectData(tensorflow::profiler::XSpace* space) override {
    return absl::OkStatus();
  }
  absl::StatusOr<tsl::profiler::ConsumeResult> Consume() override {
    return absl::InternalError("consume failure");
  }
};

void DestroyConsumeResult(PLUGIN_Profiler_ConsumeResult* result) {
  PLUGIN_Profiler_ConsumeResult_Destroy_Args args{};
  args.struct_size = PLUGIN_Profiler_ConsumeResult_Destroy_Args_STRUCT_SIZE;
  args.consume_result = result;
  PLUGIN_Profiler_ConsumeResult_Destroy(&args);
}

TEST(PluginTracerTest, ConsumeForwardsEstimatedSizeBytes) {
  constexpr size_t kExpectedSizeBytes =
      sizeof(size_t) > 4 ? static_cast<size_t>((uint64_t{1} << 33) + 123456)
                         : size_t{123456};
  PLUGIN_Profiler_Api api = CreateProfilerApi();
  PluginTracer tracer(&api, MakeOptionsWithEstimatedSize(
                                static_cast<int64_t>(kExpectedSizeBytes)));
  ASSERT_OK(tracer.Start());

  ASSERT_OK_AND_ASSIGN(tsl::profiler::ConsumeResult result, tracer.Consume());
  EXPECT_EQ(result.estimated_size_bytes, kExpectedSizeBytes);
  EXPECT_OK(tracer.Stop());
}

TEST(PluginTracerTest, ConsumeHandlesExtendedStructSize) {
  constexpr size_t kCanary = 0x5A5A5A5AU;
  struct ExtendedConsumeArgs {
    PLUGIN_Profiler_Consume_Args base;
    size_t trailing_field;
  };

  PLUGIN_Profiler profiler{};
  profiler.impl =
      std::make_unique<PluginTracerImpl>(MakeOptionsWithEstimatedSize(123456));

  ExtendedConsumeArgs extended_args{};
  extended_args.base.struct_size = sizeof(extended_args);
  extended_args.base.profiler = &profiler;
  extended_args.trailing_field = kCanary;

  EXPECT_EQ(PLUGIN_Profiler_Consume(&extended_args.base), nullptr);
  EXPECT_NE(extended_args.base.result, nullptr);
  EXPECT_EQ(extended_args.base.estimated_size_bytes, 123456);
  EXPECT_EQ(extended_args.trailing_field, kCanary);
  DestroyConsumeResult(extended_args.base.result);
}

TEST(PluginTracerTest, ConsumeDefaultsEstimatedSizeBytesToZeroForLegacyPlugin) {
  static size_t observed_struct_size = 0;
  static size_t observed_initial_size = 0;
  observed_struct_size = 0;
  observed_initial_size = 999;

  PLUGIN_Profiler_Api api = CreateProfilerApi();
  api.consume =
      [](PLUGIN_Profiler_Consume_Args* args) -> PLUGIN_Profiler_Error* {
    observed_struct_size = args->struct_size;
    observed_initial_size = args->estimated_size_bytes;
    return nullptr;
  };

  PluginTracer tracer(&api, MakeOptionsWithEstimatedSize(123456));
  ASSERT_OK(tracer.Start());

  ASSERT_OK_AND_ASSIGN(tsl::profiler::ConsumeResult result, tracer.Consume());
  EXPECT_EQ(observed_struct_size, PLUGIN_Profiler_Consume_Args_STRUCT_SIZE);
  EXPECT_EQ(observed_initial_size, 0);
  EXPECT_EQ(result.estimated_size_bytes, 0);
  EXPECT_OK(tracer.Stop());
}

class EmptyConsumeProfiler : public ProfilerInterface {
 public:
  absl::Status Start() override { return absl::OkStatus(); }
  absl::Status Stop() override { return absl::OkStatus(); }
  absl::Status CollectData(tensorflow::profiler::XSpace* space) override {
    return absl::OkStatus();
  }
  absl::StatusOr<tsl::profiler::ConsumeResult> Consume() override {
    return tsl::profiler::ConsumeResult{};
  }
};

TEST(PluginTracerTest, ConsumeReturnsEmptyWithoutDestroyWhenInnerEmpty) {
  static int destroy_calls = 0;
  destroy_calls = 0;
  PLUGIN_Profiler_Api api = CreateProfilerApi();
  api.create = [](PLUGIN_Profiler_Create_Args* args) -> PLUGIN_Profiler_Error* {
    auto profiler = std::make_unique<PLUGIN_Profiler>();
    profiler->stopped = true;
    profiler->impl = std::make_unique<EmptyConsumeProfiler>();
    args->profiler = profiler.release();
    return nullptr;
  };
  api.consume_result_destroy =
      [](PLUGIN_Profiler_ConsumeResult_Destroy_Args* args) {
        ++destroy_calls;
        PLUGIN_Profiler_ConsumeResult_Destroy(args);
      };

  PluginTracer tracer(&api, ProfileOptions());
  ASSERT_OK(tracer.Start());
  ASSERT_OK_AND_ASSIGN(tsl::profiler::ConsumeResult result, tracer.Consume());
  EXPECT_FALSE(result.data.has_value());
  EXPECT_EQ(result.estimated_size_bytes, 0);
  EXPECT_OK(tracer.Stop());
  EXPECT_EQ(destroy_calls, 0);

  constexpr size_t kCanary = 0x5A5A5A5AU;
  PLUGIN_Profiler legacy_profiler{};
  legacy_profiler.impl = std::make_unique<EmptyConsumeProfiler>();
  PLUGIN_Profiler_Consume_Args legacy_args{};
  legacy_args.struct_size =
      PROFILER_STRUCT_SIZE(PLUGIN_Profiler_Consume_Args, result);
  legacy_args.profiler = &legacy_profiler;
  legacy_args.result =
      reinterpret_cast<PLUGIN_Profiler_ConsumeResult*>(kCanary);
  legacy_args.estimated_size_bytes = kCanary;
  EXPECT_EQ(PLUGIN_Profiler_Consume(&legacy_args), nullptr);
  EXPECT_EQ(legacy_args.result, nullptr);
  EXPECT_EQ(legacy_args.estimated_size_bytes, kCanary);
}

TEST(PluginTracerTest, ConsumeRespectsStructSizeAndClearsOnNullOrError) {
  constexpr size_t kCanary = 0x5A5A5A5AU;
  EXPECT_EQ(PLUGIN_Profiler_Consume(nullptr), nullptr);

  PLUGIN_Profiler profiler{};
  profiler.impl =
      std::make_unique<PluginTracerImpl>(MakeOptionsWithEstimatedSize(123456));

  for (size_t legacy_size :
       {static_cast<size_t>(
            PROFILER_STRUCT_SIZE(PLUGIN_Profiler_Consume_Args, result)),
        static_cast<size_t>(PLUGIN_Profiler_Consume_Args_STRUCT_SIZE) - 1}) {
    SCOPED_TRACE(legacy_size);
    PLUGIN_Profiler_Consume_Args args{};
    args.struct_size = legacy_size;
    args.profiler = &profiler;
    args.estimated_size_bytes = kCanary;
    EXPECT_EQ(PLUGIN_Profiler_Consume(&args), nullptr);
    EXPECT_NE(args.result, nullptr);
    EXPECT_EQ(args.estimated_size_bytes, kCanary);
    DestroyConsumeResult(args.result);
  }

  PLUGIN_Profiler_Consume_Args null_args{};
  null_args.struct_size = PLUGIN_Profiler_Consume_Args_STRUCT_SIZE;
  null_args.estimated_size_bytes = kCanary;
  EXPECT_EQ(PLUGIN_Profiler_Consume(&null_args), nullptr);
  EXPECT_EQ(null_args.estimated_size_bytes, 0);

  PLUGIN_Profiler failing_profiler{};
  failing_profiler.impl = std::make_unique<FailingConsumeProfiler>();
  PLUGIN_Profiler_Consume_Args error_args{};
  error_args.struct_size = PLUGIN_Profiler_Consume_Args_STRUCT_SIZE;
  error_args.profiler = &failing_profiler;
  error_args.estimated_size_bytes = kCanary;
  PLUGIN_Profiler_Error* error = PLUGIN_Profiler_Consume(&error_args);
  ASSERT_NE(error, nullptr);
  EXPECT_EQ(error->status.code(), absl::StatusCode::kInternal);
  EXPECT_EQ(error_args.result, nullptr);
  EXPECT_EQ(error_args.estimated_size_bytes, 0);

  PLUGIN_Profiler_Error_Destroy_Args destroy_err{};
  destroy_err.struct_size = PLUGIN_Profiler_Error_Destroy_Args_STRUCT_SIZE;
  destroy_err.error = error;
  PLUGIN_Profiler_Error_Destroy(&destroy_err);
}

TEST(PluginTracerTest, SerializeReleasesConsumeHandleAndClearsConsumedData) {
  static int destroy_calls = 0;
  static bool cleared_before_serialize = false;
  destroy_calls = 0;
  cleared_before_serialize = false;

  PLUGIN_Profiler_ConsumeResult consume_result;
  consume_result.consume_result.data = std::make_any<int>(42);
  consume_result.consume_result.estimated_size_bytes = 64;

  struct CheckingProfiler : public ProfilerInterface {
    explicit CheckingProfiler(PLUGIN_Profiler_ConsumeResult* result)
        : result_(result) {}
    absl::Status Start() override { return absl::OkStatus(); }
    absl::Status Stop() override { return absl::OkStatus(); }
    absl::Status CollectData(tensorflow::profiler::XSpace*) override {
      return absl::OkStatus();
    }
    absl::Status Serialize(std::any data,
                           tensorflow::profiler::XSpace* space) override {
      cleared_before_serialize = !result_->consume_result.data.has_value();
      EXPECT_EQ(std::any_cast<int>(data), 42);
      space->add_planes()->set_name("p");
      return absl::OkStatus();
    }
    PLUGIN_Profiler_ConsumeResult* result_;
  };

  PLUGIN_Profiler profiler{};
  profiler.impl = std::make_unique<CheckingProfiler>(&consume_result);
  PLUGIN_Profiler_Serialize_Args ser_args{};
  ser_args.struct_size = PLUGIN_Profiler_Serialize_Args_STRUCT_SIZE;
  ser_args.profiler = &profiler;
  ser_args.consume_result = &consume_result;
  ASSERT_EQ(PLUGIN_Profiler_Serialize(&ser_args), nullptr);
  EXPECT_TRUE(cleared_before_serialize);
  EXPECT_FALSE(consume_result.consume_result.data.has_value());
  EXPECT_EQ(consume_result.consume_result.estimated_size_bytes, 0);

  PLUGIN_Profiler_Api api = CreateProfilerApi();
  api.consume_result_destroy =
      [](PLUGIN_Profiler_ConsumeResult_Destroy_Args* args) {
        ++destroy_calls;
        PLUGIN_Profiler_ConsumeResult_Destroy(args);
      };
  PluginTracer tracer(&api, MakeOptionsWithEstimatedSize(128));
  ASSERT_OK(tracer.Start());
  ASSERT_OK_AND_ASSIGN(tsl::profiler::ConsumeResult consumed, tracer.Consume());
  std::any data = std::move(consumed.data);
  tensorflow::profiler::XSpace space;
  ASSERT_OK(tracer.Serialize(std::move(data), &space));
  EXPECT_EQ(destroy_calls, 1);
  EXPECT_OK(tracer.Stop());
}

}  // namespace

}  // namespace profiler
}  // namespace xla
