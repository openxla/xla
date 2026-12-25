/* Copyright 2016 The TensorFlow Authors. All Rights Reserved.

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

#include "tsl/platform/snappy.h"

#include <gmock/gmock.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/platform/tstring.h"
#include "xla/tsl/lib/io/random_inputstream.h"
#include "xla/tsl/lib/io/snappy/snappy_inputbuffer.h"
#include "xla/tsl/lib/io/snappy/snappy_inputstream.h"
#include "xla/tsl/lib/io/snappy/snappy_outputbuffer.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/test.h"

namespace tsl {

static void CheckPrefixSuffix(absl::string_view str, const std::string& prefix,
                              const std::string& suffix) {
  CHECK_GE(str.size(), prefix.size());
  CHECK_GE(str.size(), suffix.size());
  CHECK_EQ(str.substr(0, prefix.length()), prefix);
  CHECK_EQ(str.substr(str.length() - suffix.length()), suffix);
}

static std::string GetRecord() {
  static const std::string lorem_ipsum =
      "Lorem ipsum dolor sit amet, consectetur adipiscing elit."
      " Fusce vehicula tincidunt libero sit amet ultrices. Vestibulum non "
      "felis augue. Duis vitae augue id lectus lacinia congue et ut purus. "
      "Donec auctor, nisl at dapibus volutpat, diam ante lacinia dolor, vel"
      "dignissim lacus nisi sed purus. Duis fringilla nunc ac lacus sagittis"
      " efficitur. Praesent tincidunt egestas eros, eu vehicula urna ultrices"
      " et. Aliquam erat volutpat. Maecenas vehicula risus consequat risus"
      " dictum, luctus tincidunt nibh imperdiet. Aenean bibendum ac erat"
      " cursus scelerisque. Cras lacinia in enim dapibus iaculis. Nunc porta"
      " felis lectus, ac tincidunt massa pharetra quis. Fusce feugiat dolor"
      " vel ligula rutrum egestas. Donec vulputate quam eros, et commodo"
      " purus lobortis sed.";
  return lorem_ipsum;
}

static std::string GenTestString(int copies = 1) {
  std::string result = "";
  for (int i = 0; i < copies; i++) {
    result += GetRecord();
  }
  return result;
}

absl::Status TestMultipleWritesWriteFile(size_t compress_input_buf_size,
                                         size_t compress_output_buf_size,
                                         int num_writes, bool with_flush,
                                         int num_copies,
                                         bool corrupt_compressed_file,
                                         std::string& fname, std::string& data,
                                         std::string& expected_result) {
  Env* env = Env::Default();

  fname = testing::TmpDir() + "/snappy_buffers_test";
  data = GenTestString(num_copies);
  std::unique_ptr<WritableFile> file_writer;

  ABSL_RETURN_IF_ERROR(env->NewWritableFile(fname, &file_writer));
  io::SnappyOutputBuffer out(file_writer.get(), compress_input_buf_size,
                             compress_output_buf_size);

  for (int i = 0; i < num_writes; i++) {
    ABSL_RETURN_IF_ERROR(out.Write(absl::string_view(data)));
    if (with_flush) {
      ABSL_RETURN_IF_ERROR(out.Flush());
    }
    absl::StrAppend(&expected_result, data);
  }
  ABSL_RETURN_IF_ERROR(out.Flush());
  ABSL_RETURN_IF_ERROR(file_writer->Flush());
  ABSL_RETURN_IF_ERROR(file_writer->Close());

  if (corrupt_compressed_file) {
    std::string corrupt_fname =
        testing::TmpDir() + "/snappy_buffers_test_corrupt";
    std::unique_ptr<WritableFile> corrupt_file_writer;
    ABSL_RETURN_IF_ERROR(
        env->NewWritableFile(corrupt_fname, &corrupt_file_writer));

    std::unique_ptr<RandomAccessFile> file_reader;
    ABSL_RETURN_IF_ERROR(env->NewRandomAccessFile(fname, &file_reader));

    absl::string_view data;
    size_t file_pos = 0;
    size_t bytes_to_read = 256;
    char* scratch = new char[bytes_to_read];
    char* buffer = new char[bytes_to_read];
    size_t buffer_size = 0;

    while ((file_reader->Read(file_pos, data,
                              absl::MakeSpan(scratch, bytes_to_read)))
               .ok()) {
      file_pos += data.size();
      CHECK_OK(
          corrupt_file_writer->Append(absl::string_view(buffer, buffer_size)));
      memcpy(buffer, data.data(), data.size());
      buffer_size = data.size();
    }

    // Drop the last byte. File is now corrupt.
    CHECK_OK(corrupt_file_writer->Append(
        absl::string_view(buffer, buffer_size - 1)));
    CHECK_OK(corrupt_file_writer->Flush());
    CHECK_OK(corrupt_file_writer->Close());
    delete[] scratch;
    delete[] buffer;
    fname = corrupt_fname;
  }

  return absl::OkStatus();
}

absl::Status TestMultipleWrites(size_t compress_input_buf_size,
                                size_t compress_output_buf_size,
                                size_t uncompress_input_buf_size,
                                size_t uncompress_output_buf_size,
                                int num_writes = 1, bool with_flush = false,
                                int num_copies = 1,
                                bool corrupt_compressed_file = false) {
  Env* env = Env::Default();

  std::string expected_result;
  std::string fname;
  std::string data;

  ABSL_RETURN_IF_ERROR(TestMultipleWritesWriteFile(
      compress_input_buf_size, compress_output_buf_size, num_writes, with_flush,
      num_copies, corrupt_compressed_file, fname, data, expected_result));

  std::unique_ptr<RandomAccessFile> file_reader;
  ABSL_RETURN_IF_ERROR(env->NewRandomAccessFile(fname, &file_reader));
  io::SnappyInputBuffer in(file_reader.get(), uncompress_input_buf_size,
                           uncompress_output_buf_size);

  // Run the test twice, resetting the stream after the first attempt.
  for (int attempt = 0; attempt < 2; ++attempt) {
    std::string actual_result;
    for (int i = 0; i < num_writes; i++) {
      tstring decompressed_output;
      ABSL_RETURN_IF_ERROR(in.ReadNBytes(data.size(), &decompressed_output));
      absl::StrAppend(&actual_result, decompressed_output);
    }

    if (actual_result != expected_result) {
      return absl::DataLossError("Actual and expected results don't match.");
    }
    ABSL_RETURN_IF_ERROR(in.Reset());
  }

  return absl::OkStatus();
}

absl::Status TestMultipleWritesInputStream(
    size_t compress_input_buf_size, size_t compress_output_buf_size,
    size_t uncompress_input_buf_size, size_t uncompress_output_buf_size,
    int num_writes = 1, bool with_flush = false, int num_copies = 1,
    bool corrupt_compressed_file = false) {
  Env* env = Env::Default();

  std::string expected_result;
  std::string fname;
  std::string data;

  ABSL_RETURN_IF_ERROR(TestMultipleWritesWriteFile(
      compress_input_buf_size, compress_output_buf_size, num_writes, with_flush,
      num_copies, corrupt_compressed_file, fname, data, expected_result));

  std::unique_ptr<RandomAccessFile> file_reader;
  ABSL_RETURN_IF_ERROR(env->NewRandomAccessFile(fname, &file_reader));
  io::RandomAccessInputStream random_input_stream(file_reader.get(), false);
  io::SnappyInputStream snappy_input_stream(&random_input_stream,
                                            uncompress_output_buf_size);

  for (int attempt = 0; attempt < 2; ++attempt) {
    std::string actual_result;
    for (int i = 0; i < num_writes; ++i) {
      tstring decompressed_output;
      ABSL_RETURN_IF_ERROR(
          snappy_input_stream.ReadNBytes(data.size(), &decompressed_output));
      absl::StrAppend(&actual_result, decompressed_output);
    }

    if (actual_result != expected_result) {
      return absl::DataLossError("Actual and expected results don't match.");
    }
    ABSL_RETURN_IF_ERROR(snappy_input_stream.Reset());
  }
  return absl::OkStatus();
}

void TestTellWriteFile(size_t compress_input_buf_size,
                       size_t compress_output_buf_size,
                       size_t uncompress_input_buf_size,
                       size_t uncompress_output_buf_size, int num_copies,
                       std::string& fname, std::string& data) {
  Env* env = Env::Default();
  fname = testing::TmpDir() + "/snappy_buffers_test";
  data = GenTestString(num_copies);

  // Write the compressed file.
  std::unique_ptr<WritableFile> file_writer;
  CHECK_OK(env->NewWritableFile(fname, &file_writer));
  io::SnappyOutputBuffer out(file_writer.get(), compress_input_buf_size,
                             compress_output_buf_size);
  CHECK_OK(out.Write(absl::string_view(data)));
  CHECK_OK(out.Flush());
  CHECK_OK(file_writer->Flush());
  CHECK_OK(file_writer->Close());
}

void TestTell(size_t compress_input_buf_size, size_t compress_output_buf_size,
              size_t uncompress_input_buf_size,
              size_t uncompress_output_buf_size, int num_copies = 1) {
  Env* env = Env::Default();
  std::string data;
  std::string fname;

  TestTellWriteFile(compress_input_buf_size, compress_output_buf_size,
                    uncompress_input_buf_size, uncompress_output_buf_size,
                    num_copies, fname, data);

  tstring first_half(std::string(data, 0, data.size() / 2));
  tstring bytes_read;
  std::unique_ptr<RandomAccessFile> file_reader;
  CHECK_OK(env->NewRandomAccessFile(fname, &file_reader));
  io::SnappyInputBuffer in(file_reader.get(), uncompress_input_buf_size,
                           uncompress_output_buf_size);

  // Read the first half of the uncompressed file and expect that Tell()
  // returns half the uncompressed length of the file.
  CHECK_OK(in.ReadNBytes(first_half.size(), &bytes_read));
  EXPECT_EQ(in.Tell(), first_half.size());
  EXPECT_EQ(bytes_read, first_half);

  // Read the remaining half of the uncompressed file and expect that
  // Tell() points past the end of file.
  tstring second_half;
  CHECK_OK(in.ReadNBytes(data.size() - first_half.size(), &second_half));
  EXPECT_EQ(in.Tell(), data.size());
  bytes_read.append(second_half);

  // Expect that the file is correctly read.
  EXPECT_EQ(bytes_read, data);
}

void TestTellInputStream(size_t compress_input_buf_size,
                         size_t compress_output_buf_size,
                         size_t uncompress_input_buf_size,
                         size_t uncompress_output_buf_size,
                         int num_copies = 1) {
  Env* env = Env::Default();
  std::string data;
  std::string fname;

  TestTellWriteFile(compress_input_buf_size, compress_output_buf_size,
                    uncompress_input_buf_size, uncompress_output_buf_size,
                    num_copies, fname, data);

  tstring first_half(std::string(data, 0, data.size() / 2));
  tstring bytes_read;
  std::unique_ptr<RandomAccessFile> file_reader;
  CHECK_OK(env->NewRandomAccessFile(fname, &file_reader));
  io::RandomAccessInputStream random_input_stream(file_reader.get(), false);
  io::SnappyInputStream in(&random_input_stream, uncompress_output_buf_size);

  // Read the first half of the uncompressed file and expect that Tell()
  // returns half the uncompressed length of the file.
  CHECK_OK(in.ReadNBytes(first_half.size(), &bytes_read));
  EXPECT_EQ(in.Tell(), first_half.size());
  EXPECT_EQ(bytes_read, first_half);

  // Read the remaining half of the uncompressed file and expect that
  // Tell() points past the end of file.
  tstring second_half;
  CHECK_OK(in.ReadNBytes(data.size() - first_half.size(), &second_half));
  EXPECT_EQ(in.Tell(), data.size());
  bytes_read.append(second_half);

  // Expect that the file is correctly read.
  EXPECT_EQ(bytes_read, data);
}

static bool SnappyCompressionSupported() {
  std::string out;
  absl::string_view in = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  return port::Snappy_Compress(in.data(), in.size(), &out);
}

TEST(SnappyBuffers, MultipleWritesWithoutFlush) {
  if (!SnappyCompressionSupported()) {
    fprintf(stderr, "Snappy disabled. Skipping test\n");
    return;
  }
  CHECK_OK(TestMultipleWrites(10000, 10000, 10000, 10000, 2));
  CHECK_OK(TestMultipleWritesInputStream(10000, 10000, 10000, 10000, 2));
}

TEST(SnappyBuffers, MultipleWriteCallsWithFlush) {
  if (!SnappyCompressionSupported()) {
    fprintf(stderr, "skipping compression tests\n");
    return;
  }
  CHECK_OK(TestMultipleWrites(10000, 10000, 10000, 10000, 2, true));
  CHECK_OK(TestMultipleWritesInputStream(10000, 10000, 10000, 10000, 2, true));
}

TEST(SnappyBuffers, SmallUncompressInputBuffer) {
  if (!SnappyCompressionSupported()) {
    fprintf(stderr, "skipping compression tests\n");
    return;
  }
  absl::Status status = TestMultipleWrites(10000, 10000, 10, 10000, 2, true);
  CHECK_EQ(status.code(), error::Code::RESOURCE_EXHAUSTED);
  CheckPrefixSuffix(
      status.message(),
      "Input buffer(size: 10 bytes) too small. Should be larger than ",
      " bytes.");
}

TEST(SnappyBuffers, SmallUncompressInputStream) {
  if (!SnappyCompressionSupported()) {
    fprintf(stderr, "skipping compression tests\n");
    return;
  }
  CHECK_EQ(TestMultipleWritesInputStream(10000, 10000, 10000, 10, 2, true),
           absl::ResourceExhaustedError(absl::StrCat(
               "Output buffer(size: 10 bytes) too small. ",
               "Should be larger than ", GetRecord().size(), " bytes.")));
}

TEST(SnappyBuffers, CorruptBlock) {
  if (!SnappyCompressionSupported()) {
    fprintf(stderr, "skipping compression tests\n");
    return;
  }
  absl::Status status =
      TestMultipleWrites(10000, 10000, 700, 10000, 2, true, 1, true);
  CHECK_EQ(status.code(), error::Code::DATA_LOSS);
  CheckPrefixSuffix(status.message(), "Failed to read ",
                    " bytes from file. Possible data corruption.");
}

TEST(SnappyBuffers, CorruptBlockInputStream) {
  if (!SnappyCompressionSupported()) {
    fprintf(stderr, "skipping compression tests\n");
    return;
  }
  absl::Status status =
      TestMultipleWritesInputStream(10000, 10000, 700, 10000, 2, true, 1, true);
  CHECK_EQ(status.code(), error::Code::DATA_LOSS);
  CheckPrefixSuffix(status.message(), "Failed to read ",
                    " bytes from file. Possible data corruption.");
}

TEST(SnappyBuffers, CorruptBlockLargeInputBuffer) {
  if (!SnappyCompressionSupported()) {
    fprintf(stderr, "skipping compression tests\n");
    return;
  }
  CHECK_EQ(TestMultipleWrites(10000, 10000, 2000, 10000, 2, true, 1, true),
           absl::OutOfRangeError("EOF reached"));
}

TEST(SnappyBuffers, CorruptBlockLargeInputStream) {
  if (!SnappyCompressionSupported()) {
    fprintf(stderr, "skipping compression tests\n");
    return;
  }
  absl::Status status = TestMultipleWritesInputStream(10000, 10000, 2000, 10000,
                                                      2, true, 1, true);
  CHECK_EQ(status.code(), error::Code::DATA_LOSS);
  CheckPrefixSuffix(status.message(), "Failed to read ",
                    " bytes from file. Possible data corruption.");
}

TEST(SnappyBuffers, Tell) {
  if (!SnappyCompressionSupported()) {
    fprintf(stderr, "skipping compression tests\n");
    return;
  }
  TestTell(10000, 10000, 2000, 10000, 2);
}

TEST(SnappyBuffers, TellInputStream) {
  if (!SnappyCompressionSupported()) {
    fprintf(stderr, "skipping compression tests\n");
    return;
  }
  TestTellInputStream(10000, 10000, 2000, 10000, 2);
}

namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(SnappyBuffers, UncompressedBlockFitsOutputBufferSucceeds) {
  if (!SnappyCompressionSupported()) {
    GTEST_SKIP() << "Snappy compression is unavailable";
  }
  const size_t block_size = GetRecord().size();
  for (size_t capacity : {block_size, block_size + 1}) {
    SCOPED_TRACE(capacity);
    EXPECT_THAT(TestMultipleWrites(10000, 10000, 10000, capacity, 2, true),
                IsOk());
  }
}

TEST(SnappyBuffers, UncompressedBlockExceedsOutputBuffer) {
  if (!SnappyCompressionSupported()) {
    GTEST_SKIP() << "Snappy compression is unavailable";
  }
  const size_t capacity = GetRecord().size() - 1;
  EXPECT_THAT(
      TestMultipleWrites(10000, 10000, 10000, capacity),
      StatusIs(absl::StatusCode::kResourceExhausted,
               HasSubstr(absl::StrCat("Output buffer(size: ", capacity,
                                      " bytes) too small. Should be larger "
                                      "than ",
                                      GetRecord().size(), " bytes."))));
}

TEST(SnappyBuffers, InputStreamRejectsNegativeBytesToRead) {
  if (!SnappyCompressionSupported()) {
    GTEST_SKIP() << "Snappy compression is unavailable";
  }
  Env* env = Env::Default();
  std::string data;
  std::string fname;
  TestTellWriteFile(10000, 10000, 10000, 10000, 2, fname, data);

  std::unique_ptr<RandomAccessFile> file_reader;
  ASSERT_THAT(env->NewRandomAccessFile(fname, &file_reader), IsOk());
  io::RandomAccessInputStream random_input_stream(file_reader.get(), false);
  io::SnappyInputStream in(&random_input_stream, 10000);

  tstring bytes;
  EXPECT_THAT(in.ReadNBytes(-1, &bytes),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

std::string FrameSnappyBlock(absl::string_view compressed) {
  const uint32_t len = static_cast<uint32_t>(compressed.size());
  const char header[4] = {
      static_cast<char>((len >> 24) & 0xff),
      static_cast<char>((len >> 16) & 0xff),
      static_cast<char>((len >> 8) & 0xff),
      static_cast<char>(len & 0xff),
  };
  return absl::StrCat(absl::string_view(header, 4), compressed);
}

absl::Status CompressFramedBlock(absl::string_view uncompressed,
                                 std::string* framed) {
  std::string compressed;
  const char* src = uncompressed.empty() ? "" : uncompressed.data();
  if (!port::Snappy_Compress(src, uncompressed.size(), &compressed)) {
    return absl::UnavailableError("Snappy compression is unavailable.");
  }
  *framed = FrameSnappyBlock(compressed);
  return absl::OkStatus();
}

bool ContainsByte(const tstring& value, unsigned char needle) {
  for (size_t i = 0; i < value.size(); ++i) {
    if (static_cast<unsigned char>(std::as_const(value)[i]) == needle) {
      return true;
    }
  }
  return false;
}

enum class SliceFileMode {
  kStandard,
  kNullEof,
  kShortOk,
  kExternalView,
  kOffsetInScratch,
  kZeroOk,
  kOversizedOk,
  kOversizedOutOfRange,
};

class SliceRandomAccessFile : public RandomAccessFile {
 public:
  explicit SliceRandomAccessFile(std::string data,
                                 SliceFileMode mode = SliceFileMode::kStandard)
      : data_(std::move(data)), mode_(mode), oversized_(256, 'Z') {}

  absl::Status Read(uint64_t offset, absl::string_view& result,
                    absl::Span<char> scratch) const override {
    max_requested_bytes_ = std::max(max_requested_bytes_, scratch.size());
    const absl::string_view scratch_view(scratch.data(), scratch.size());
    if (fail_next_oversized_) {
      fail_next_oversized_ = false;
      std::fill(scratch.begin(), scratch.end(), static_cast<char>(0xee));
      const size_t over = std::min(oversized_.size(), scratch.size() + 8);
      result = absl::string_view(oversized_).substr(0, over);
      return absl::UnavailableError("transient read error");
    }
    if (mode_ == SliceFileMode::kOversizedOk ||
        mode_ == SliceFileMode::kOversizedOutOfRange) {
      const size_t over = std::min(oversized_.size(), scratch.size() + 8);
      result = absl::string_view(oversized_).substr(0, over);
      return mode_ == SliceFileMode::kOversizedOk
                 ? absl::OkStatus()
                 : absl::OutOfRangeError("eof");
    }
    if (mode_ == SliceFileMode::kZeroOk) {
      result = absl::string_view();
      return absl::OkStatus();
    }
    if (offset >= data_.size()) {
      if (mode_ == SliceFileMode::kStandard && !scratch.empty()) {
        result = scratch_view.substr(0, 0);
      } else {
        result = absl::string_view();
      }
      return absl::OutOfRangeError("eof");
    }

    const uint64_t avail = data_.size() - offset;
    if (mode_ == SliceFileMode::kOffsetInScratch && scratch.size() >= 2) {
      const size_t count =
          static_cast<size_t>(std::min<uint64_t>(scratch.size() - 1, avail));
      memcpy(scratch.data() + 1, data_.data() + offset, count);
      result = scratch_view.substr(1, count);
      return count < avail ? absl::OkStatus() : absl::OutOfRangeError("eof");
    }

    const size_t count =
        static_cast<size_t>(std::min<uint64_t>(scratch.size(), avail));
    if (mode_ == SliceFileMode::kShortOk ||
        mode_ == SliceFileMode::kExternalView) {
      result =
          absl::string_view(data_).substr(static_cast<size_t>(offset), count);
      if (mode_ == SliceFileMode::kShortOk) {
        return absl::OkStatus();
      }
      return count < scratch.size() ? absl::OutOfRangeError("eof")
                                    : absl::OkStatus();
    }

    if (count > 0) {
      memcpy(scratch.data(), data_.data() + offset, count);
    }
    result = count > 0 ? scratch_view.substr(0, count) : absl::string_view();
    return count < scratch.size() ? absl::OutOfRangeError("eof")
                                  : absl::OkStatus();
  }

  void ArmTransientOversizedError() { fail_next_oversized_ = true; }
  size_t max_requested_bytes() const { return max_requested_bytes_; }

 private:
  std::string data_;
  SliceFileMode mode_;
  std::string oversized_;
  mutable bool fail_next_oversized_ = false;
  mutable size_t max_requested_bytes_ = 0;
};

#if defined(TF_CORD_SUPPORT)
using CordType = decltype(absl::OkStatus().GetPayload(""))::value_type;

TEST(SnappySafetyTest, InputStreamCordPreservesEmbeddedAndAllNulBytes) {
  if (!SnappyCompressionSupported()) {
    GTEST_SKIP() << "Snappy compression is unavailable";
  }
  const std::string block1("ab\0cd\0\0ef", 9);
  const std::string block2("\0gh\xff\0", 5);
  const std::string full = absl::StrCat(block1, block2);
  std::string framed1;
  std::string framed2;
  ASSERT_THAT(CompressFramedBlock(block1, &framed1), IsOk());
  ASSERT_THAT(CompressFramedBlock(block2, &framed2), IsOk());

  SliceRandomAccessFile file(absl::StrCat(framed1, framed2));
  io::RandomAccessInputStream raw(&file, false);
  io::SnappyInputStream in(&raw, /*output_buffer_bytes=*/64);

  CordType cord("stale");
  ASSERT_THAT(in.ReadNBytes(full.size(), &cord), IsOk());
  EXPECT_EQ(cord.size(), full.size());
  EXPECT_EQ(std::string(cord), full);
  EXPECT_EQ(in.Tell(), static_cast<int64_t>(full.size()));

  ASSERT_THAT(in.Reset(), IsOk());
  EXPECT_EQ(in.Tell(), 0);
  cord = "stale";
  ASSERT_THAT(in.ReadNBytes(0, &cord), IsOk());
  EXPECT_TRUE(cord.empty());
  EXPECT_EQ(in.Tell(), 0);

  CordType first;
  CordType second;
  ASSERT_THAT(in.ReadNBytes(6, &first), IsOk());
  ASSERT_THAT(in.ReadNBytes(8, &second), IsOk());
  EXPECT_EQ(absl::StrCat(std::string(first), std::string(second)), full);
  EXPECT_EQ(in.Tell(), static_cast<int64_t>(full.size()));

  const std::string all_nul(17, '\0');
  std::string framed_nul;
  ASSERT_THAT(CompressFramedBlock(all_nul, &framed_nul), IsOk());
  SliceRandomAccessFile nul_file(framed_nul);
  io::RandomAccessInputStream nul_raw(&nul_file, false);
  io::SnappyInputStream nul_in(&nul_raw, /*output_buffer_bytes=*/64);
  cord = "stale";
  ASSERT_THAT(nul_in.ReadNBytes(all_nul.size(), &cord), IsOk());
  EXPECT_EQ(cord.size(), all_nul.size());
  EXPECT_EQ(std::string(cord), all_nul);
}

TEST(SnappySafetyTest, InputStreamCordPartialAndEmptyEofPreservePrefix) {
  if (!SnappyCompressionSupported()) {
    GTEST_SKIP() << "Snappy compression is unavailable";
  }
  const std::string payload("xy\0z\0!", 6);
  std::string framed;
  ASSERT_THAT(CompressFramedBlock(payload, &framed), IsOk());

  SliceRandomAccessFile file(framed);
  io::RandomAccessInputStream raw(&file, false);
  io::SnappyInputStream in(&raw, /*output_buffer_bytes=*/64);

  CordType cord("stale_value");
  EXPECT_THAT(in.ReadNBytes(20, &cord),
              StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("eof")));
  EXPECT_EQ(cord.size(), payload.size());
  EXPECT_EQ(std::string(cord), payload);
  EXPECT_EQ(in.Tell(), static_cast<int64_t>(payload.size()));

  cord = "stale_after_eof";
  EXPECT_THAT(in.ReadNBytes(5, &cord),
              StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("eof")));
  EXPECT_TRUE(cord.empty());
  EXPECT_EQ(in.Tell(), static_cast<int64_t>(payload.size()));

  SliceRandomAccessFile corrupt_tail(
      absl::StrCat(framed, absl::string_view("\0\0\0\0", 4)));
  io::RandomAccessInputStream corrupt_raw(&corrupt_tail, false);
  io::SnappyInputStream corrupt_in(&corrupt_raw, /*output_buffer_bytes=*/64);
  cord = "stale_before_error";
  EXPECT_THAT(corrupt_in.ReadNBytes(20, &cord),
              StatusIs(absl::StatusCode::kDataLoss, HasSubstr("zero-length")));
  EXPECT_EQ(std::string(cord), payload);
  EXPECT_EQ(corrupt_in.Tell(), static_cast<int64_t>(payload.size()));
}
#endif  // defined(TF_CORD_SUPPORT)

TEST(SnappySafetyTest, PartialAndEmptyEofTrimTStringWithoutUninitTail) {
  if (!SnappyCompressionSupported()) {
    GTEST_SKIP() << "Snappy compression is unavailable";
  }
  const std::string payload("ab\0cd\0\0ef", 9);
  std::string framed;
  ASSERT_THAT(CompressFramedBlock(payload, &framed), IsOk());

  auto check_eof_and_reset = [&](auto* reader) {
    tstring out = "stale";
    EXPECT_THAT(reader->ReadNBytes(4096, &out),
                StatusIs(absl::StatusCode::kOutOfRange));
    EXPECT_FALSE(ContainsByte(out, 0x5au));
    EXPECT_EQ(out.size(), payload.size());
    EXPECT_EQ(absl::string_view(out), absl::string_view(payload));
    EXPECT_EQ(std::as_const(out).c_str()[out.size()], '\0');
    EXPECT_EQ(reader->Tell(), static_cast<int64_t>(payload.size()));

    out = "stale";
    EXPECT_THAT(reader->ReadNBytes(4096, &out),
                StatusIs(absl::StatusCode::kOutOfRange));
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(reader->Tell(), static_cast<int64_t>(payload.size()));

    ASSERT_THAT(reader->Reset(), IsOk());
    EXPECT_EQ(reader->Tell(), 0);
    ASSERT_THAT(reader->SkipNBytes(3), IsOk());
    EXPECT_EQ(reader->Tell(), 3);
    ASSERT_THAT(reader->ReadNBytes(6, &out), IsOk());
    EXPECT_EQ(absl::string_view(out), absl::string_view(payload).substr(3));
    EXPECT_EQ(reader->Tell(), static_cast<int64_t>(payload.size()));
    EXPECT_THAT(reader->SkipNBytes(4), StatusIs(absl::StatusCode::kOutOfRange));
    EXPECT_EQ(reader->Tell(), static_cast<int64_t>(payload.size()));
  };

  SliceRandomAccessFile stream_file(framed);
  io::RandomAccessInputStream raw(&stream_file, false);
  io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/64);
  check_eof_and_reset(&stream_in);

  SliceRandomAccessFile buf_file(framed);
  io::SnappyInputBuffer buf_in(&buf_file, /*input_buffer_bytes=*/64,
                               /*output_buffer_bytes=*/64);
  check_eof_and_reset(&buf_in);

  const std::string bad_second =
      absl::StrCat(framed, FrameSnappyBlock(absl::string_view("\x05\xff", 2)));
  SliceRandomAccessFile bad_stream_file(bad_second);
  io::RandomAccessInputStream bad_raw(&bad_stream_file, false);
  io::SnappyInputStream bad_stream(&bad_raw, /*output_buffer_bytes=*/64);
  tstring out = "stale";
  EXPECT_THAT(
      bad_stream.ReadNBytes(256, &out),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("Snappy_Uncompress")));
  EXPECT_FALSE(ContainsByte(out, 0x5au));
  EXPECT_EQ(absl::string_view(out), absl::string_view(payload));
  EXPECT_EQ(bad_stream.Tell(), static_cast<int64_t>(payload.size()));
  ASSERT_THAT(bad_stream.Reset(), IsOk());
  ASSERT_THAT(bad_stream.ReadNBytes(payload.size(), &out), IsOk());
  EXPECT_EQ(absl::string_view(out), absl::string_view(payload));

  SliceRandomAccessFile bad_buf_file(bad_second);
  io::SnappyInputBuffer bad_buf(&bad_buf_file, /*input_buffer_bytes=*/64,
                                /*output_buffer_bytes=*/64);
  out = "stale";
  EXPECT_THAT(
      bad_buf.ReadNBytes(256, &out),
      StatusIs(absl::StatusCode::kDataLoss, HasSubstr("Snappy_Uncompress")));
  EXPECT_FALSE(ContainsByte(out, 0x5au));
  EXPECT_EQ(absl::string_view(out), absl::string_view(payload));
  EXPECT_EQ(bad_buf.Tell(), static_cast<int64_t>(payload.size()));
  ASSERT_THAT(bad_buf.Reset(), IsOk());
  ASSERT_THAT(bad_buf.ReadNBytes(payload.size(), &out), IsOk());
  EXPECT_EQ(absl::string_view(out), absl::string_view(payload));
}

TEST(SnappySafetyTest, ReadNBytesInt64MaxReturnsExactBytesWithBoundedAlloc) {
  if (!SnappyCompressionSupported()) {
    GTEST_SKIP() << "Snappy compression is unavailable";
  }
  constexpr int64_t kMaxInt64 = std::numeric_limits<int64_t>::max();
  const std::string part1("block\0one!", 10);
  const std::string part2("\0blocktwo", 9);
  const std::string expected = absl::StrCat(part1, part2);
  std::string framed1;
  std::string framed2;
  ASSERT_THAT(CompressFramedBlock(part1, &framed1), IsOk());
  ASSERT_THAT(CompressFramedBlock(part2, &framed2), IsOk());
  const std::string wire = absl::StrCat(framed1, framed2);

  SliceRandomAccessFile stream_file(wire);
  io::RandomAccessInputStream raw(&stream_file, false);
  io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/64);
  tstring out = "stale";
  EXPECT_THAT(stream_in.ReadNBytes(kMaxInt64, &out),
              StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("eof")));
  EXPECT_EQ(absl::string_view(out), absl::string_view(expected));
  EXPECT_LT(out.capacity(), 1024u);
  EXPECT_EQ(stream_in.Tell(), static_cast<int64_t>(expected.size()));

  // Empty EOF with INT64_MAX performs no large allocation.
  out = "stale";
  EXPECT_THAT(stream_in.ReadNBytes(kMaxInt64, &out),
              StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("eof")));
  EXPECT_TRUE(out.empty());
  EXPECT_LT(out.capacity(), 64u);

#if defined(TF_CORD_SUPPORT)
  ASSERT_THAT(stream_in.Reset(), IsOk());
  CordType cord("stale");
  EXPECT_THAT(stream_in.ReadNBytes(kMaxInt64, &cord),
              StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("eof")));
  EXPECT_EQ(std::string(cord), expected);
  EXPECT_EQ(stream_in.Tell(), static_cast<int64_t>(expected.size()));
#endif  // defined(TF_CORD_SUPPORT)

  SliceRandomAccessFile buf_file(wire);
  io::SnappyInputBuffer buf_in(&buf_file, /*input_buffer_bytes=*/64,
                               /*output_buffer_bytes=*/64);
  out = "stale";
  EXPECT_THAT(
      buf_in.ReadNBytes(kMaxInt64, &out),
      StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("EOF reached")));
  EXPECT_EQ(absl::string_view(out), absl::string_view(expected));
  EXPECT_LT(out.capacity(), 1024u);
  EXPECT_EQ(buf_in.Tell(), static_cast<int64_t>(expected.size()));

  out = "stale";
  EXPECT_THAT(
      buf_in.ReadNBytes(kMaxInt64, &out),
      StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("EOF reached")));
  EXPECT_TRUE(out.empty());
  EXPECT_LT(out.capacity(), 64u);
}

TEST(SnappySafetyTest, MultiBlockReadAbove8MiBBoundsGrowth) {
  if (!SnappyCompressionSupported()) {
    GTEST_SKIP() << "Snappy compression is unavailable";
  }
  constexpr size_t kBlockBytes = 256 * 1024;
  constexpr size_t kNumBlocks = 35;  // 8.75 MiB total (> 8 MiB chunk cap).
  constexpr size_t kTotalBytes = kBlockBytes * kNumBlocks;
  constexpr int64_t kOverReadBytes = 20 * 1024 * 1024;

  std::string block(kBlockBytes, '\0');
  for (size_t i = 0; i < kBlockBytes; ++i) {
    block[i] = static_cast<char>((i * 37 + (i >> 8)) & 0xff);
  }
  std::string framed_block;
  ASSERT_THAT(CompressFramedBlock(block, &framed_block), IsOk());
  std::string wire;
  wire.reserve(framed_block.size() * kNumBlocks);
  for (size_t i = 0; i < kNumBlocks; ++i) {
    wire.append(framed_block);
  }

  auto verify_all_blocks = [&](const tstring& out) {
    ASSERT_EQ(out.size(), kTotalBytes);
    const absl::string_view view(out);
    for (size_t i = 0; i < kNumBlocks; ++i) {
      ASSERT_EQ(view.substr(i * kBlockBytes, kBlockBytes), block) << i;
    }
  };

  SliceRandomAccessFile stream_file(wire);
  io::RandomAccessInputStream raw(&stream_file, false);
  io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/kBlockBytes);
  tstring out;
  ASSERT_THAT(stream_in.ReadNBytes(kTotalBytes, &out), IsOk());
  verify_all_blocks(out);
  EXPECT_EQ(stream_in.Tell(), static_cast<int64_t>(kTotalBytes));

  ASSERT_THAT(stream_in.Reset(), IsOk());
  EXPECT_THAT(stream_in.ReadNBytes(kOverReadBytes, &out),
              StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("eof")));
  EXPECT_LE(out.capacity(), 2 * kTotalBytes);
  verify_all_blocks(out);
  EXPECT_EQ(stream_in.Tell(), static_cast<int64_t>(kTotalBytes));

  SliceRandomAccessFile buf_file(wire);
  io::SnappyInputBuffer buf_in(&buf_file,
                               /*input_buffer_bytes=*/framed_block.size(),
                               /*output_buffer_bytes=*/kBlockBytes);
  ASSERT_THAT(buf_in.ReadNBytes(kTotalBytes, &out), IsOk());
  verify_all_blocks(out);
  EXPECT_EQ(buf_in.Tell(), static_cast<int64_t>(kTotalBytes));

  ASSERT_THAT(buf_in.Reset(), IsOk());
  EXPECT_THAT(
      buf_in.ReadNBytes(kOverReadBytes, &out),
      StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("EOF reached")));
  EXPECT_LE(out.capacity(), 2 * kTotalBytes);
  verify_all_blocks(out);
  EXPECT_EQ(buf_in.Tell(), static_cast<int64_t>(kTotalBytes));

  ASSERT_THAT(buf_in.Reset(), IsOk());
  ASSERT_THAT(buf_in.SkipNBytes(kTotalBytes - 17), IsOk());
  ASSERT_THAT(buf_in.ReadNBytes(17, &out), IsOk());
  EXPECT_EQ(absl::string_view(out),
            absl::string_view(block).substr(kBlockBytes - 17));
  EXPECT_EQ(buf_in.Tell(), static_cast<int64_t>(kTotalBytes));
}

TEST(SnappySafetyTest, SingleCompressedBlockAbove8MiBStreamsInChunks) {
  if (!SnappyCompressionSupported()) {
    GTEST_SKIP() << "Snappy compression is unavailable";
  }
  constexpr size_t kMaxChunk = 8 * 1024 * 1024;
  constexpr size_t kPayloadBytes = kMaxChunk + 512 * 1024;  // 8.5 MiB.
  constexpr int64_t kOverReadBytes = 20 * 1024 * 1024;

  // Deterministic xorshift64 payload keeps the single compressed block > 8 MiB.
  std::string plain(kPayloadBytes, '\0');
  uint64_t state = 0x9e3779b97f4a7c15ULL;
  for (size_t i = 0; i < kPayloadBytes; i += 8) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    memcpy(&plain[i], &state, sizeof(state));
  }
  std::string framed;
  ASSERT_THAT(CompressFramedBlock(plain, &framed), IsOk());
  ASSERT_GT(framed.size() - 4, kMaxChunk);

  SliceRandomAccessFile file(framed);
  io::RandomAccessInputStream raw(&file, false);
  io::SnappyInputStream in(&raw, /*output_buffer_bytes=*/kPayloadBytes);
  tstring out;
  ASSERT_THAT(in.ReadNBytes(kPayloadBytes, &out), IsOk());
  EXPECT_LE(file.max_requested_bytes(), kMaxChunk);
  EXPECT_EQ(out.size(), kPayloadBytes);
  EXPECT_EQ(absl::string_view(out), absl::string_view(plain));
  EXPECT_EQ(in.Tell(), static_cast<int64_t>(kPayloadBytes));

  ASSERT_THAT(in.Reset(), IsOk());
  EXPECT_THAT(in.ReadNBytes(kOverReadBytes, &out),
              StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("eof")));
  EXPECT_LE(out.capacity(), 2 * kPayloadBytes);
  EXPECT_EQ(absl::string_view(out), absl::string_view(plain));

  SliceRandomAccessFile buf_file(framed);
  io::SnappyInputBuffer buf_in(&buf_file, /*input_buffer_bytes=*/framed.size(),
                               /*output_buffer_bytes=*/kPayloadBytes);
  EXPECT_THAT(
      buf_in.ReadNBytes(kOverReadBytes, &out),
      StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("EOF reached")));
  EXPECT_LE(out.capacity(), 2 * kPayloadBytes);
  EXPECT_EQ(absl::string_view(out), absl::string_view(plain));
}

TEST(SnappySafetyTest, CorruptMaxUint32BlockHeaderAvoidsOom) {
  const std::string corrupt = "\xff\xff\xff\xfftiny";

  SliceRandomAccessFile stream_file(corrupt);
  io::RandomAccessInputStream raw(&stream_file, false);
  io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/1024);
  tstring out = "stale";
  EXPECT_THAT(
      stream_in.ReadNBytes(16, &out),
      StatusIs(absl::StatusCode::kDataLoss,
               HasSubstr("Failed to read 4294967295 bytes from file. Possible "
                         "data corruption.")));
  EXPECT_TRUE(out.empty());
  EXPECT_EQ(stream_in.Tell(), 0);
  EXPECT_LE(stream_file.max_requested_bytes(), 64u * 1024u);

  SliceRandomAccessFile buf_file(corrupt);
  io::SnappyInputBuffer buf_in(&buf_file, /*input_buffer_bytes=*/64,
                               /*output_buffer_bytes=*/64);
  out = "stale";
  EXPECT_THAT(
      buf_in.ReadNBytes(16, &out),
      StatusIs(absl::StatusCode::kResourceExhausted,
               HasSubstr("Input buffer(size: 64 bytes) too small. Should be "
                         "larger than 4294967295 bytes.")));
  EXPECT_TRUE(out.empty());
  EXPECT_EQ(buf_in.Tell(), 0);
}

TEST(SnappySafetyTest,
     TruncatedAndZeroBlockHeadersVsCleanEofAndEmptySnappyBlock) {
  // Clean 0-byte EOF returns OutOfRange.
  {
    SliceRandomAccessFile empty_file("");
    io::RandomAccessInputStream raw(&empty_file, false);
    io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/64);
    tstring out = "stale";
    EXPECT_THAT(stream_in.ReadNBytes(8, &out),
                StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("eof")));
    EXPECT_TRUE(out.empty());

    io::SnappyInputBuffer buf_in(&empty_file, /*input_buffer_bytes=*/64,
                                 /*output_buffer_bytes=*/64);
    out = "stale";
    EXPECT_THAT(
        buf_in.ReadNBytes(8, &out),
        StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("EOF reached")));
    EXPECT_TRUE(out.empty());
  }

  // Zero-length block header (\0\0\0\0) returns DataLoss.
  {
    const std::string zero_hdr(4, '\0');
    SliceRandomAccessFile file(zero_hdr);
    io::RandomAccessInputStream raw(&file, false);
    io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/64);
    tstring out = "stale";
    EXPECT_THAT(
        stream_in.ReadNBytes(1, &out),
        StatusIs(absl::StatusCode::kDataLoss, HasSubstr("zero-length")));
    EXPECT_TRUE(out.empty());

    io::SnappyInputBuffer buf_in(&file, /*input_buffer_bytes=*/64,
                                 /*output_buffer_bytes=*/64);
    out = "stale";
    EXPECT_THAT(
        buf_in.ReadNBytes(1, &out),
        StatusIs(absl::StatusCode::kDataLoss, HasSubstr("zero-length")));
    EXPECT_TRUE(out.empty());
  }

  // 1..3-byte truncated block headers return DataLoss.
  for (size_t trunc_len : {size_t{1}, size_t{2}, size_t{3}}) {
    SCOPED_TRACE(trunc_len);
    const std::string trunc_hdr(trunc_len, '\0');
    SliceRandomAccessFile file(trunc_hdr);
    io::RandomAccessInputStream raw(&file, false);
    io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/64);
    tstring out = "stale";
    EXPECT_THAT(stream_in.ReadNBytes(1, &out),
                StatusIs(absl::StatusCode::kDataLoss,
                         HasSubstr("Failed to read compressed block length")));
    EXPECT_TRUE(out.empty());

    for (size_t in_cap : {size_t{2}, size_t{64}}) {
      io::SnappyInputBuffer buf_in(&file, /*input_buffer_bytes=*/in_cap,
                                   /*output_buffer_bytes=*/64);
      out = "stale";
      EXPECT_THAT(
          buf_in.ReadNBytes(1, &out),
          StatusIs(absl::StatusCode::kDataLoss,
                   HasSubstr("Failed to read compressed block length")));
      EXPECT_TRUE(out.empty());
    }
  }

  if (!SnappyCompressionSupported()) {
    return;
  }

  const std::string payload("ok\0data", 7);
  std::string framed;
  ASSERT_THAT(CompressFramedBlock(payload, &framed), IsOk());

  // Truncated trailing header after a valid block returns DataLoss and keeps
  // the already decompressed bytes.
  for (size_t trunc_len : {size_t{1}, size_t{2}, size_t{3}}) {
    SCOPED_TRACE(trunc_len);
    SliceRandomAccessFile file(
        absl::StrCat(framed, std::string(trunc_len, '\0')));
    io::RandomAccessInputStream raw(&file, false);
    io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/64);
    tstring out;
    EXPECT_THAT(stream_in.ReadNBytes(16, &out),
                StatusIs(absl::StatusCode::kDataLoss,
                         HasSubstr("Failed to read compressed block length")));
    EXPECT_EQ(absl::string_view(out), absl::string_view(payload));

    io::SnappyInputBuffer buf_in(&file, /*input_buffer_bytes=*/64,
                                 /*output_buffer_bytes=*/64);
    EXPECT_THAT(buf_in.ReadNBytes(16, &out),
                StatusIs(absl::StatusCode::kDataLoss,
                         HasSubstr("Failed to read compressed block length")));
    EXPECT_EQ(absl::string_view(out), absl::string_view(payload));
  }

  // Valid 1-byte "\x00" empty Snappy block works standalone (even with
  // 0-byte output buffer) and when followed by a non-empty block.
  const std::string empty_block =
      FrameSnappyBlock(absl::string_view("\x00", 1));
  {
    SliceRandomAccessFile file(empty_block);
    io::RandomAccessInputStream raw(&file, false);
    io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/0);
    tstring out = "stale";
    EXPECT_THAT(stream_in.ReadNBytes(1, &out),
                StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("eof")));
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(stream_in.Tell(), 0);

    io::SnappyInputBuffer buf_in(&file, /*input_buffer_bytes=*/8,
                                 /*output_buffer_bytes=*/0);
    out = "stale";
    EXPECT_THAT(
        buf_in.ReadNBytes(1, &out),
        StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("EOF reached")));
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(buf_in.Tell(), 0);
  }
  {
    SliceRandomAccessFile file(
        absl::StrCat(empty_block, framed, empty_block, framed));
    io::RandomAccessInputStream raw(&file, false);
    io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/64);
    const std::string doubled = absl::StrCat(payload, payload);
    tstring out;
    ASSERT_THAT(stream_in.ReadNBytes(doubled.size(), &out), IsOk());
    EXPECT_EQ(absl::string_view(out), absl::string_view(doubled));
    EXPECT_THAT(stream_in.ReadNBytes(1, &out),
                StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("eof")));
    EXPECT_TRUE(out.empty());

#if defined(TF_CORD_SUPPORT)
    ASSERT_THAT(stream_in.Reset(), IsOk());
    CordType cord;
    ASSERT_THAT(stream_in.ReadNBytes(doubled.size(), &cord), IsOk());
    EXPECT_EQ(std::string(cord), doubled);
#endif  // defined(TF_CORD_SUPPORT)

    io::SnappyInputBuffer buf_in(&file, /*input_buffer_bytes=*/64,
                                 /*output_buffer_bytes=*/64);
    ASSERT_THAT(buf_in.ReadNBytes(doubled.size(), &out), IsOk());
    EXPECT_EQ(absl::string_view(out), absl::string_view(doubled));
    EXPECT_THAT(
        buf_in.ReadNBytes(1, &out),
        StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("EOF reached")));
    EXPECT_TRUE(out.empty());
  }

  // Corrupt block claiming 0 uncompressed bytes followed by literal data is
  // rejected even when output_buffer_bytes is 0.
  {
    const char kBadEmptyRaw[3] = {0, 0, 'A'};
    const std::string bad_empty =
        FrameSnappyBlock(absl::string_view(kBadEmptyRaw, sizeof(kBadEmptyRaw)));
    SliceRandomAccessFile file(bad_empty);
    io::RandomAccessInputStream raw(&file, false);
    io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/0);
    tstring out;
    EXPECT_THAT(
        stream_in.ReadNBytes(1, &out),
        StatusIs(absl::StatusCode::kDataLoss, HasSubstr("Snappy_Uncompress")));

    io::SnappyInputBuffer buf_in(&file, /*input_buffer_bytes=*/16,
                                 /*output_buffer_bytes=*/0);
    EXPECT_THAT(
        buf_in.ReadNBytes(1, &out),
        StatusIs(absl::StatusCode::kDataLoss, HasSubstr("Snappy_Uncompress")));
  }
}

TEST(SnappySafetyTest, ShortOkStreamAndZeroOrTinyInputBufferCapacities) {
  // Short-OK 2-byte truncated header: no OOB/uninitialized read.
  {
    SliceRandomAccessFile short_hdr(std::string("\x00\x05", 2),
                                    SliceFileMode::kShortOk);
    io::RandomAccessInputStream raw(&short_hdr, false);
    io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/64);
    tstring out = "stale";
    EXPECT_THAT(stream_in.ReadNBytes(8, &out),
                StatusIs(absl::StatusCode::kDataLoss,
                         HasSubstr("Failed to read compressed block length")));
    EXPECT_TRUE(out.empty());

    io::SnappyInputBuffer buf_in(&short_hdr, /*input_buffer_bytes=*/64,
                                 /*output_buffer_bytes=*/64);
    out = "stale";
    EXPECT_THAT(buf_in.ReadNBytes(8, &out),
                StatusIs(absl::StatusCode::kDataLoss,
                         HasSubstr("Failed to read compressed block length")));
    EXPECT_TRUE(out.empty());
  }

  // Short-OK body (header claims 100 bytes, stream returns 5 bytes with OK):
  // returns DataLoss without reading past the 5-byte buffer.
  {
    const std::string short_body(
        "\x00\x00\x00\x64"
        "12345",
        9);
    SliceRandomAccessFile short_file(short_body, SliceFileMode::kShortOk);
    io::RandomAccessInputStream raw(&short_file, false);
    io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/1024);
    tstring out = "stale";
    EXPECT_THAT(stream_in.ReadNBytes(10, &out),
                StatusIs(absl::StatusCode::kDataLoss,
                         HasSubstr("Failed to read 100 bytes from file. "
                                   "Possible data corruption.")));
    EXPECT_TRUE(out.empty());

    // Matches CorruptBlockLargeInputBuffer when the initial fill buffered all
    // file bytes, and CorruptBlock when the refill returns a short-OK tail.
    io::SnappyInputBuffer large_buf(&short_file, /*input_buffer_bytes=*/128,
                                    /*output_buffer_bytes=*/1024);
    out = "stale";
    EXPECT_THAT(
        large_buf.ReadNBytes(10, &out),
        StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("EOF reached")));
    EXPECT_TRUE(out.empty());

    const std::string split_short_body(
        "\x00\x00\x00\x0a"
        "12345678",
        12);
    SliceRandomAccessFile split_file(split_short_body, SliceFileMode::kShortOk);
    io::SnappyInputBuffer split_buf(&split_file, /*input_buffer_bytes=*/10,
                                    /*output_buffer_bytes=*/1024);
    out = "stale";
    EXPECT_THAT(split_buf.ReadNBytes(10, &out),
                StatusIs(absl::StatusCode::kDataLoss,
                         HasSubstr("Failed to read 10 bytes from file. "
                                   "Possible data corruption.")));
    EXPECT_TRUE(out.empty());
  }

  // Zero-byte OK reads terminate without looping.
  {
    SliceRandomAccessFile zero_ok("ignored", SliceFileMode::kZeroOk);
    io::RandomAccessInputStream raw(&zero_ok, false);
    io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/64);
    tstring out;
    EXPECT_THAT(stream_in.ReadNBytes(4, &out),
                StatusIs(absl::StatusCode::kDataLoss,
                         HasSubstr("Failed to read compressed block length")));

    io::SnappyInputBuffer buf_in(&zero_ok, /*input_buffer_bytes=*/64,
                                 /*output_buffer_bytes=*/64);
    EXPECT_THAT(
        buf_in.ReadNBytes(4, &out),
        StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("EOF reached")));
  }

  // 0-capacity input_buffer_bytes returns ResourceExhausted on non-zero read,
  // and 1..2-byte capacities reject a 3-byte block even on truncated files.
  {
    const std::string three_byte_hdr("\x00\x00\x00\x03X", 5);
    SliceRandomAccessFile file(three_byte_hdr);
    io::SnappyInputBuffer zero_cap(&file, /*input_buffer_bytes=*/0,
                                   /*output_buffer_bytes=*/64);
    tstring out = "stale";
    ASSERT_THAT(zero_cap.ReadNBytes(0, &out), IsOk());
    EXPECT_TRUE(out.empty());
    EXPECT_THAT(zero_cap.ReadNBytes(1, &out),
                StatusIs(absl::StatusCode::kResourceExhausted,
                         HasSubstr("Input buffer(size: 0 bytes) too small.")));
    EXPECT_TRUE(out.empty());

    for (size_t tiny_cap : {size_t{1}, size_t{2}}) {
      io::SnappyInputBuffer tiny_in(&file, /*input_buffer_bytes=*/tiny_cap,
                                    /*output_buffer_bytes=*/64);
      EXPECT_THAT(tiny_in.ReadNBytes(1, &out),
                  StatusIs(absl::StatusCode::kResourceExhausted,
                           HasSubstr("Should be larger than 3 bytes.")));
    }
  }

  if (!SnappyCompressionSupported()) {
    return;
  }

  // 3-byte input_buffer_bytes (< 4-byte header) succeeds when the compressed
  // block itself is 3 bytes, and 0-byte output_buffer_bytes rejects 1-byte
  // output cleanly.
  std::string tiny_framed;
  ASSERT_THAT(CompressFramedBlock("Q", &tiny_framed), IsOk());
  const size_t tiny_compressed_len = tiny_framed.size() - 4;
  ASSERT_EQ(tiny_compressed_len, 3u);
  SliceRandomAccessFile tiny_file(tiny_framed);
  io::SnappyInputBuffer tiny_ok(&tiny_file, /*input_buffer_bytes=*/3,
                                /*output_buffer_bytes=*/1);
  tstring out;
  ASSERT_THAT(tiny_ok.ReadNBytes(1, &out), IsOk());
  EXPECT_EQ(out, "Q");
  EXPECT_EQ(tiny_ok.Tell(), 1);
  ASSERT_THAT(tiny_ok.Reset(), IsOk());
  ASSERT_THAT(tiny_ok.ReadNBytes(1, &out), IsOk());
  EXPECT_EQ(out, "Q");

  io::SnappyInputBuffer zero_out(&tiny_file, /*input_buffer_bytes=*/8,
                                 /*output_buffer_bytes=*/0);
  EXPECT_THAT(zero_out.ReadNBytes(1, &out),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("Output buffer(size: 0 bytes) too small. "
                                 "Should be larger than 1 bytes.")));
}

TEST(SnappySafetyTest, RamFileSystemEofAndNonScratchSlicesAreSafe) {
  Env* env = Env::Default();
  const std::string empty_ram = "ram://snappy_safety_empty.snappy";
  ASSERT_THAT(WriteStringToFile(env, empty_ram, ""), IsOk());
  std::unique_ptr<RandomAccessFile> empty_file;
  ASSERT_THAT(env->NewRandomAccessFile(empty_ram, &empty_file), IsOk());

  // RamRandomAccessFile leaves the output string_view as (nullptr, 0) at EOF.
  io::SnappyInputBuffer empty_in(empty_file.get(), /*input_buffer_bytes=*/64,
                                 /*output_buffer_bytes=*/64);
  tstring out = "stale";
  EXPECT_THAT(
      empty_in.ReadNBytes(8, &out),
      StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("EOF reached")));
  EXPECT_TRUE(out.empty());
  EXPECT_EQ(empty_in.Tell(), 0);
  EXPECT_THAT(env->DeleteFile(empty_ram), IsOk());

  if (!SnappyCompressionSupported()) {
    return;
  }

  const std::string payload("ram\0payload\xff!", 13);
  std::string framed;
  ASSERT_THAT(CompressFramedBlock(payload, &framed), IsOk());

  const std::string valid_ram = "ram://snappy_safety_valid.snappy";
  ASSERT_THAT(WriteStringToFile(env, valid_ram, framed), IsOk());
  std::unique_ptr<RandomAccessFile> valid_file;
  ASSERT_THAT(env->NewRandomAccessFile(valid_ram, &valid_file), IsOk());
  io::SnappyInputBuffer ram_in(valid_file.get(), /*input_buffer_bytes=*/64,
                               /*output_buffer_bytes=*/64);
  EXPECT_THAT(
      ram_in.ReadNBytes(32, &out),
      StatusIs(absl::StatusCode::kOutOfRange, HasSubstr("EOF reached")));
  EXPECT_EQ(absl::string_view(out), absl::string_view(payload));
  EXPECT_EQ(ram_in.Tell(), static_cast<int64_t>(payload.size()));
  EXPECT_THAT(env->DeleteFile(valid_ram), IsOk());

  // External non-scratch slices, overlapping offset-in-scratch slices, and
  // null-data empty EOF slices all round-trip safely.
  for (SliceFileMode mode :
       {SliceFileMode::kNullEof, SliceFileMode::kExternalView,
        SliceFileMode::kOffsetInScratch}) {
    SliceRandomAccessFile slice_file(framed, mode);
    io::SnappyInputBuffer in(&slice_file, /*input_buffer_bytes=*/64,
                             /*output_buffer_bytes=*/64);
    EXPECT_THAT(in.ReadNBytes(32, &out), StatusIs(absl::StatusCode::kOutOfRange,
                                                  HasSubstr("EOF reached")));
    EXPECT_EQ(absl::string_view(out), absl::string_view(payload));
    EXPECT_THAT(in.ReadNBytes(4, &out), StatusIs(absl::StatusCode::kOutOfRange,
                                                 HasSubstr("EOF reached")));
    EXPECT_TRUE(out.empty());
  }
}

TEST(SnappySafetyTest, InputBufferRejectsOversizedSliceAndCompactsNextIn) {
  for (SliceFileMode mode :
       {SliceFileMode::kOversizedOk, SliceFileMode::kOversizedOutOfRange}) {
    SliceRandomAccessFile over_file("unused", mode);
    io::SnappyInputBuffer in(&over_file, /*input_buffer_bytes=*/64,
                             /*output_buffer_bytes=*/64);
    tstring out = "stale";
    EXPECT_THAT(in.ReadNBytes(8, &out),
                StatusIs(absl::StatusCode::kInternal,
                         HasSubstr("Invalid RandomAccessFile::Read slice.")));
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(in.Tell(), 0);
  }

  if (!SnappyCompressionSupported()) {
    return;
  }

  // Verify next_in_ is updated immediately after compaction in ReadFromFile
  // even when Read returns a transient error with an oversized slice.
  std::string block1;
  ASSERT_THAT(CompressFramedBlock("hello", &block1), IsOk());
  std::string world_compressed;
  ASSERT_TRUE(port::Snappy_Compress("world!", 6, &world_compressed));
  ASSERT_LT(world_compressed.size(), 256u);

  const char partial_hdr_and_prefix[6] = {0, 0, 0, 8, 0, 0};
  const char world_len_low[2] = {
      0, static_cast<char>(world_compressed.size() & 0xff)};
  const std::string wire =
      absl::StrCat(block1, absl::string_view(partial_hdr_and_prefix, 6),
                   absl::string_view(world_len_low, 2), world_compressed);

  const size_t in_cap = block1.size() + sizeof(partial_hdr_and_prefix);
  ASSERT_GE(in_cap, world_compressed.size());
  SliceRandomAccessFile file(wire);
  io::SnappyInputBuffer in(&file, /*input_buffer_bytes=*/in_cap,
                           /*output_buffer_bytes=*/64);

  tstring out;
  ASSERT_THAT(in.ReadNBytes(5, &out), IsOk());
  EXPECT_EQ(out, "hello");
  EXPECT_EQ(in.Tell(), 5);

  file.ArmTransientOversizedError();
  out = "stale";
  EXPECT_THAT(in.ReadNBytes(6, &out),
              StatusIs(absl::StatusCode::kUnavailable,
                       HasSubstr("transient read error")));
  EXPECT_TRUE(out.empty());
  EXPECT_EQ(in.Tell(), 5);

  // Retry consumes the 2 compacted zero bytes at input_buffer_[0..2) plus the
  // 2 low length bytes at wire[in_cap..in_cap+2), not the 0xee-poisoned tail.
  ASSERT_THAT(in.ReadNBytes(6, &out), IsOk());
  EXPECT_EQ(out, "world!");
  EXPECT_EQ(in.Tell(), 11);

  ASSERT_THAT(in.Reset(), IsOk());
  EXPECT_EQ(in.Tell(), 0);
  ASSERT_THAT(in.ReadNBytes(5, &out), IsOk());
  EXPECT_EQ(out, "hello");
}

TEST(SnappySafetyTest, RejectsNullPointersAndNegativeReadsWithoutMutation) {
  constexpr int64_t kMinInt64 = std::numeric_limits<int64_t>::min();
  SliceRandomAccessFile file("");
  io::RandomAccessInputStream raw(&file, false);
  io::SnappyInputStream stream_in(&raw, /*output_buffer_bytes=*/64);

  tstring out = "keep";
  EXPECT_THAT(stream_in.ReadNBytes(-1, &out),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Can't read a negative number of bytes: -1")));
  EXPECT_THAT(stream_in.ReadNBytes(kMinInt64, &out),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Can't read a negative number of bytes: ")));
  EXPECT_EQ(out, "keep");
  EXPECT_EQ(stream_in.Tell(), 0);

  EXPECT_THAT(stream_in.ReadNBytes(-5, static_cast<tstring*>(nullptr)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Can't read a negative number of bytes: -5")));
  EXPECT_THAT(stream_in.ReadNBytes(0, static_cast<tstring*>(nullptr)),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));
  EXPECT_THAT(stream_in.ReadNBytes(4, static_cast<tstring*>(nullptr)),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));
  EXPECT_THAT(stream_in.SkipNBytes(-1),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("negative number of bytes")));

  io::SnappyInputStream null_stream(nullptr, /*output_buffer_bytes=*/64,
                                    /*owns_input_stream=*/true);
  out = "stale";
  EXPECT_THAT(null_stream.ReadNBytes(4, &out),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));
  EXPECT_TRUE(out.empty());
  out = "stale";
  EXPECT_THAT(null_stream.ReadNBytes(0, &out),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));
  EXPECT_TRUE(out.empty());
  EXPECT_THAT(null_stream.SkipNBytes(4),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));
  EXPECT_THAT(null_stream.Reset(),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));

#if defined(TF_CORD_SUPPORT)
  CordType cord("keep_cord");
  EXPECT_THAT(stream_in.ReadNBytes(-1, &cord),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Can't read a negative number of bytes: -1")));
  EXPECT_THAT(stream_in.ReadNBytes(kMinInt64, &cord),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Can't read a negative number of bytes: ")));
  EXPECT_EQ(cord, "keep_cord");
  EXPECT_THAT(stream_in.ReadNBytes(0, static_cast<CordType*>(nullptr)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid ReadNBytes")));
  EXPECT_THAT(stream_in.ReadNBytes(4, static_cast<CordType*>(nullptr)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid ReadNBytes")));
  EXPECT_THAT(null_stream.ReadNBytes(0, &cord),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid ReadNBytes")));
  EXPECT_THAT(null_stream.ReadNBytes(4, &cord),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid ReadNBytes")));
  EXPECT_EQ(cord, "keep_cord");
#endif  // defined(TF_CORD_SUPPORT)

  io::SnappyInputBuffer buf_in(&file, /*input_buffer_bytes=*/64,
                               /*output_buffer_bytes=*/64);
  out = "keep";
  EXPECT_THAT(buf_in.ReadNBytes(-1, &out),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Can't read a negative number of bytes: -1")));
  EXPECT_THAT(buf_in.ReadNBytes(kMinInt64, &out),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Can't read a negative number of bytes: ")));
  EXPECT_EQ(out, "keep");
  EXPECT_EQ(buf_in.Tell(), 0);
  EXPECT_THAT(buf_in.ReadNBytes(0, static_cast<tstring*>(nullptr)),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));
  EXPECT_THAT(buf_in.ReadNBytes(4, static_cast<tstring*>(nullptr)),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));
  EXPECT_THAT(buf_in.SkipNBytes(-1),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("negative number of bytes")));

  io::SnappyInputBuffer null_buf(nullptr, /*input_buffer_bytes=*/64,
                                 /*output_buffer_bytes=*/64);
  out = "stale";
  EXPECT_THAT(null_buf.ReadNBytes(4, &out),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));
  EXPECT_TRUE(out.empty());
  out = "stale";
  EXPECT_THAT(null_buf.ReadNBytes(0, &out),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));
  EXPECT_TRUE(out.empty());
  EXPECT_THAT(null_buf.SkipNBytes(4),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("null")));
  ASSERT_THAT(null_buf.Reset(), IsOk());
  EXPECT_EQ(null_buf.Tell(), 0);
}

}  // namespace
}  // namespace tsl
