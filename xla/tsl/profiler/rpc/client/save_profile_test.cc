/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include "xla/tsl/profiler/rpc/client/save_profile.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status_matchers.h"
#include "riegeli/bytes/fd_reader.h"
#include "riegeli/bytes/string_reader.h"
#include "riegeli/records/record_reader.h"
#include "tsl/platform/path.h"
#include "tsl/profiler/protobuf/profiler_service.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/status_matchers.h"  // IWYU pragma: keep
#include "xla/tsl/platform/test.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/tsl/util/proto/proto_matchers.h"

namespace tsl {
namespace profiler {
namespace {

using ::absl_testing::IsOk;
using ::tensorflow::profiler::XSpace;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Not;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::ParseTextProtoOrDie;
using ::tsl::proto_testing::Partially;

TEST(SaveProfileTest, SaveXSpaceChunksVectorSuccessAndPadding) {
  std::string temp_dir = testing::TmpDir();
  std::string run = "test_run_batch_vector";
  std::string host = "test_host_batch_vector";

  XSpace space1 = ParseTextProtoOrDie<XSpace>(R"pb(
    hostnames: "host1"
    planes { name: "plane1" }
  )pb");

  XSpace space2 = ParseTextProtoOrDie<XSpace>(R"pb(
    hostnames: "host2"
    planes { name: "plane2" }
  )pb");

  std::vector<XSpace> spaces = {space1, space2};
  ASSERT_OK(SaveXSpaceChunks(temp_dir, run, host, spaces));
  EXPECT_EQ(spaces.size(), 2);
  EXPECT_EQ(spaces[0].hostnames(0), "host1");
  EXPECT_EQ(spaces[1].hostnames(0), "host2");

  std::string file_path =
      io::JoinPath(temp_dir, run, "test_host_batch_vector.xplane.riegeli");
  EXPECT_OK(Env::Default()->FileExists(file_path));

  uint64_t file_size = 0;
  ASSERT_OK(Env::Default()->GetFileSize(file_path, &file_size));
  EXPECT_EQ(file_size % (64 * 1024), 0);

  std::vector<XSpace> read_spaces;
  riegeli::RecordReader<riegeli::FdReader<>> reader{
      riegeli::FdReader<>(file_path)};
  XSpace read_space;
  while (reader.ReadRecord(read_space)) {
    read_spaces.push_back(read_space);
    read_space.Clear();
  }
  ASSERT_OK(reader.status());
  EXPECT_TRUE(reader.Close());

  EXPECT_THAT(read_spaces, ElementsAre(Partially(EqualsProto(R"pb(
                                         hostnames: "host1"
                                         planes { name: "plane1" }
                                       )pb")),
                                       Partially(EqualsProto(R"pb(
                                         hostnames: "host2"
                                         planes { name: "plane2" }
                                       )pb"))));
}

TEST(SaveProfileTest, SaveXSpaceChunksRemoteFileSystemCopySuccess) {
  std::string repo_root = "ram://test_remote_repo";
  absl::Cleanup cleanup = [&repo_root] {
    int64_t undeleted_files = 0;
    int64_t undeleted_dirs = 0;
    Env::Default()
        ->DeleteRecursively(repo_root, &undeleted_files, &undeleted_dirs)
        .IgnoreError();
  };
  std::string run = "test_run_remote";
  std::string host = "test_host_remote";

  XSpace space1 = ParseTextProtoOrDie<XSpace>(R"pb(
    hostnames: "host1"
    planes { name: "plane1" }
  )pb");

  XSpace space2 = ParseTextProtoOrDie<XSpace>(R"pb(
    hostnames: "host2"
    planes { name: "plane2" }
  )pb");

  std::vector<XSpace> spaces = {space1, space2};

  ASSERT_OK(SaveXSpaceChunks(repo_root, run, host, spaces));
  EXPECT_EQ(spaces.size(), 2);
  EXPECT_EQ(spaces[0].hostnames(0), "host1");
  EXPECT_EQ(spaces[1].hostnames(0), "host2");

  std::string file_path =
      io::JoinPath(repo_root, run, "test_host_remote.xplane.riegeli");
  EXPECT_OK(Env::Default()->FileExists(file_path));

  uint64_t file_size = 0;
  ASSERT_OK(Env::Default()->GetFileSize(file_path, &file_size));
  EXPECT_GT(file_size, 0);
  EXPECT_EQ(file_size % (64 * 1024), 0);

  std::string contents;
  ASSERT_OK(tsl::ReadFileToString(Env::Default(), file_path, &contents));
  riegeli::RecordReader<riegeli::StringReader<>> reader{
      riegeli::StringReader<>(std::move(contents))};
  std::vector<XSpace> read_spaces;
  XSpace read_space;
  while (reader.ReadRecord(read_space)) {
    read_spaces.push_back(std::move(read_space));
    read_space.Clear();
  }
  ASSERT_OK(reader.status());
  EXPECT_TRUE(reader.Close());

  EXPECT_THAT(read_spaces, ElementsAre(Partially(EqualsProto(R"pb(
                                         hostnames: "host1"
                                         planes { name: "plane1" }
                                       )pb")),
                                       Partially(EqualsProto(R"pb(
                                         hostnames: "host2"
                                         planes { name: "plane2" }
                                       )pb"))));
}

TEST(SaveProfileTest, SaveXSpaceChunksEmptyVectorReturnsOkWithoutCreatingDir) {
  std::string temp_dir = testing::TmpDir();
  std::string run = "test_run_empty_vector";
  std::string log_dir = io::JoinPath(temp_dir, run);
  std::vector<XSpace> empty_spaces;
  EXPECT_OK(SaveXSpaceChunks(temp_dir, run, "host", empty_spaces));
  EXPECT_THAT(Env::Default()->FileExists(log_dir), Not(IsOk()));
}

TEST(SaveProfileTest, SaveXSpaceChunksFailurePropagation) {
  std::string invalid_dir = "/proc/invalid_nonexistent_dir_for_test";
  std::string run = "test_run";
  std::string host = "test_host";

  XSpace space = ParseTextProtoOrDie<XSpace>(R"pb(
    hostnames: "host1"
  )pb");
  std::vector<XSpace> spaces = {space};

  EXPECT_THAT(SaveXSpaceChunks(invalid_dir, run, host, spaces), Not(IsOk()));
}

TEST(SaveProfileTest,
     SaveXSpaceChunksSplitsOversizedXSpaceAndDropsOversizedPlane) {
  std::string temp_dir = testing::TmpDir();
  std::string run = "test_run_oversized_split";
  std::string host = "test_host_oversized_split";

  XSpace oversized;
  oversized.add_hostnames("host1");
  oversized.add_warnings("kept_warning");
  auto add_plane = [&](const std::string& name, size_t payload_bytes) {
    tensorflow::profiler::XPlane* plane = oversized.add_planes();
    plane->set_name(name);
    (*plane->mutable_event_metadata())[1].set_name(
        std::string(payload_bytes, 'x'));
  };
  add_plane("plane_a", 260);
  add_plane("plane_huge", 700);
  add_plane("plane_b", 260);

  ASSERT_OK(SaveXSpaceChunks(temp_dir, run, host, {oversized},
                             /*max_chunk_bytes=*/512));

  std::string file_path =
      io::JoinPath(temp_dir, run, "test_host_oversized_split.xplane.riegeli");
  riegeli::RecordReader<riegeli::FdReader<>> reader{
      riegeli::FdReader<>(file_path)};
  std::vector<XSpace> records;
  XSpace record;
  while (reader.ReadRecord(record)) {
    records.push_back(std::move(record));
    record.Clear();
  }
  ASSERT_OK(reader.status());
  EXPECT_TRUE(reader.Close());

  ASSERT_EQ(records.size(), 4);
  EXPECT_TRUE(records[0].planes().empty());
  EXPECT_THAT(records[0].hostnames(), ElementsAre("host1"));
  EXPECT_THAT(records[0].warnings(), ElementsAre("kept_warning"));
  EXPECT_TRUE(records[0].errors().empty());
  ASSERT_EQ(records[1].planes_size(), 1);
  EXPECT_EQ(records[1].planes(0).name(), "plane_a");
  ASSERT_EQ(records[2].planes_size(), 1);
  EXPECT_EQ(records[2].planes(0).name(), "plane_b");
  EXPECT_TRUE(records[3].planes().empty());
  EXPECT_THAT(records[3].hostnames(), ElementsAre("host1"));
  EXPECT_THAT(records[3].errors(), ElementsAre(HasSubstr("plane_huge")));
}

TEST(SaveProfileTest, SaveXSpaceChunksTruncatesOversizedMetadataAndKeepsPlane) {
  std::string temp_dir = testing::TmpDir();
  std::string run = "test_run_oversized_meta";
  std::string host = "test_host_oversized_meta";

  XSpace oversized;
  oversized.add_hostnames("host1");
  oversized.add_errors(std::string(600, 'e'));
  oversized.add_warnings(std::string(600, 'w'));
  oversized.add_planes()->set_name("kept_plane");

  constexpr size_t kLimit = 256;
  ASSERT_OK(SaveXSpaceChunks(temp_dir, run, host, {oversized}, kLimit));

  std::string file_path =
      io::JoinPath(temp_dir, run, "test_host_oversized_meta.xplane.riegeli");
  riegeli::RecordReader<riegeli::FdReader<>> reader{
      riegeli::FdReader<>(file_path)};
  std::vector<XSpace> records;
  XSpace record;
  while (reader.ReadRecord(record)) {
    EXPECT_LE(record.ByteSizeLong(), kLimit);
    records.push_back(std::move(record));
    record.Clear();
  }
  ASSERT_OK(reader.status());
  EXPECT_TRUE(reader.Close());

  ASSERT_EQ(records.size(), 2);
  EXPECT_THAT(records[0].hostnames(), ElementsAre("host1"));
  EXPECT_THAT(records[0].errors(), ElementsAre(HasSubstr("truncated")));
  ASSERT_EQ(records[1].planes_size(), 1);
  EXPECT_EQ(records[1].planes(0).name(), "kept_plane");
}

TEST(SaveProfileTest, SaveXSpaceChunksDropsPlaneOverLimitAfterWrapperOverhead) {
  std::string temp_dir = testing::TmpDir();
  std::string run = "test_run_wrapper_overhead";
  std::string host = "test_host_wrapper_overhead";

  XSpace oversized;
  oversized.add_hostnames("host1");
  tensorflow::profiler::XPlane* borderline = oversized.add_planes();
  borderline->set_name("borderline_plane");
  (*borderline->mutable_event_metadata())[1].set_name(std::string(200, 'b'));
  const size_t raw_bytes = borderline->ByteSizeLong();
  oversized.add_planes()->set_name("small_plane");

  // Raw plane fits, while wrapping it in an XSpace exceeds `raw_bytes`.
  ASSERT_OK(SaveXSpaceChunks(temp_dir, run, host, {oversized}, raw_bytes));

  std::string file_path =
      io::JoinPath(temp_dir, run, "test_host_wrapper_overhead.xplane.riegeli");
  riegeli::RecordReader<riegeli::FdReader<>> reader{
      riegeli::FdReader<>(file_path)};
  std::vector<XSpace> records;
  XSpace record;
  while (reader.ReadRecord(record)) {
    records.push_back(std::move(record));
    record.Clear();
  }
  ASSERT_OK(reader.status());
  EXPECT_TRUE(reader.Close());

  ASSERT_EQ(records.size(), 3);
  EXPECT_THAT(records[0].hostnames(), ElementsAre("host1"));
  ASSERT_EQ(records[1].planes_size(), 1);
  EXPECT_EQ(records[1].planes(0).name(), "small_plane");
  EXPECT_THAT(records[2].errors(), ElementsAre(HasSubstr("borderline_plane")));
}

TEST(SaveProfileTest, SaveXSpaceChunksHandlesTinyLimitAndOversizedMaxBytes) {
  std::string temp_dir = testing::TmpDir();
  std::string run = "test_run_tiny_limit";
  std::string host = "test_host_tiny_limit";

  XSpace oversized;
  oversized.add_hostnames("very-long-hostname");
  oversized.add_errors("an error that cannot fit");
  ASSERT_OK(SaveXSpaceChunks(temp_dir, run, host, {oversized},
                             /*max_chunk_bytes=*/8));

  XSpace small;
  small.add_planes()->set_name("ok_plane");
  ASSERT_OK(SaveXSpaceChunks(
      temp_dir, "test_run_clamped_limit", host, {small},
      static_cast<size_t>(std::numeric_limits<int32_t>::max()) + 100));
}
}  // namespace
}  // namespace profiler
}  // namespace tsl
