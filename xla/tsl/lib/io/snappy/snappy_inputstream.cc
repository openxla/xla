/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#include "xla/tsl/lib/io/snappy/snappy_inputstream.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "tsl/platform/snappy.h"
#include "tsl/platform/tstring.h"
#include "xla/tsl/lib/io/inputstream_interface.h"
#include "xla/tsl/platform/errors.h"

namespace tsl {
namespace io {
namespace {
constexpr size_t kInitChunkBytes = 64 * 1024;
constexpr size_t kMaxChunkBytes = 8 * 1024 * 1024;
constexpr size_t kMaxTStringSize = std::numeric_limits<size_t>::max() >> 2;
}  // namespace

SnappyInputStream::SnappyInputStream(InputStreamInterface* input_stream,
                                     size_t output_buffer_bytes,
                                     bool owns_input_stream)
    : input_stream_(input_stream),
      output_buffer_bytes_(output_buffer_bytes),
      owns_input_stream_(owns_input_stream),
      bytes_read_(0),
      output_buffer_(new char[output_buffer_bytes]),
      next_out_(nullptr),
      avail_out_(0) {}

SnappyInputStream::SnappyInputStream(InputStreamInterface* input_stream,
                                     size_t output_buffer_bytes)
    : SnappyInputStream(input_stream, output_buffer_bytes, false) {}

SnappyInputStream::~SnappyInputStream() {
  if (owns_input_stream_) {
    delete input_stream_;
  }
}

absl::Status SnappyInputStream::ReadNBytes(int64_t bytes_to_read,
                                           tstring* result) {
  if (bytes_to_read < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Can't read a negative number of bytes: ", bytes_to_read));
  }
  if (result == nullptr) {
    return absl::InvalidArgumentError("ReadNBytes() result is null.");
  }
  result->clear();
  if (input_stream_ == nullptr) {
    return absl::InvalidArgumentError("Input stream is null.");
  }

  const uint64_t target = static_cast<uint64_t>(bytes_to_read);
  const size_t cap =
      static_cast<size_t>(std::min<uint64_t>(target, kMaxTStringSize));
  size_t total = 0;
  absl::Status s;
  while (bytes_to_read > 0 && s.ok()) {
    if (avail_out_ == 0) {
      s = Inflate();
      continue;
    }
    const size_t n =
        static_cast<size_t>(std::min<uint64_t>(bytes_to_read, avail_out_));
    if (n > kMaxTStringSize - total) {
      s = absl::ResourceExhaustedError("Read exceeds maximum string size.");
      break;
    }
    if (const size_t cur = result->size(); total + n > cur) {
      result->resize_uninitialized(
          target <= kMaxChunkBytes
              ? cap
              : std::max(total + n, cur <= cap / 2 ? cur * 2 : cap));
    }
    const size_t copied = ReadBytesFromCache(n, result->mdata() + total);
    bytes_to_read -= static_cast<int64_t>(copied);
    total += copied;
  }
  result->resize(total);
  return s;
}

#if defined(TF_CORD_SUPPORT)
absl::Status SnappyInputStream::ReadNBytes(int64_t bytes_to_read,
                                           absl::Cord* result) {
  if (bytes_to_read < 0 || result == nullptr || input_stream_ == nullptr) {
    return bytes_to_read < 0
               ? absl::InvalidArgumentError(absl::StrCat(
                     "Can't read a negative number of bytes: ", bytes_to_read))
               : absl::InvalidArgumentError("Invalid ReadNBytes() arguments.");
  }
  result->Clear();
  tstring buf;
  absl::Status s = ReadNBytes(bytes_to_read, &buf);
  if (!buf.empty()) {
    result->Append(std::as_const(buf));
  }
  return s;
}
#endif

absl::Status SnappyInputStream::Inflate() {
  if (input_stream_ == nullptr) {
    return absl::InvalidArgumentError("Input stream is null.");
  }
  tstring compressed_block_length_ts;
  uint32_t compressed_block_length = 0;

  absl::Status s =
      input_stream_->ReadNBytes(sizeof(uint32_t), &compressed_block_length_ts);
  if ((absl::IsOutOfRange(s) && !compressed_block_length_ts.empty()) ||
      (s.ok() && compressed_block_length_ts.size() != sizeof(uint32_t))) {
    return absl::DataLossError(
        "Failed to read compressed block length. Possible data corruption.");
  }
  ABSL_RETURN_IF_ERROR(s);
  for (size_t i = 0; i < sizeof(uint32_t); ++i) {
    compressed_block_length = (compressed_block_length << 8) |
                              static_cast<unsigned char>(
                                  std::as_const(compressed_block_length_ts)[i]);
  }
  if (compressed_block_length == 0) {
    return absl::DataLossError("Invalid zero-length compressed block.");
  }

  tstring compressed_block;
  tstring chunk;
  size_t step = compressed_block_length <= kMaxChunkBytes ? kMaxChunkBytes
                                                          : kInitChunkBytes;
  for (uint32_t rem = compressed_block_length; rem > 0;) {
    const size_t n = std::min<size_t>(rem, step);
    tstring* dst = compressed_block.empty() ? &compressed_block : &chunk;
    s = input_stream_->ReadNBytes(static_cast<int64_t>(n), dst);
    if (absl::IsOutOfRange(s) || (s.ok() && dst->size() != n)) {
      return absl::DataLossError(
          absl::StrCat("Failed to read ", compressed_block_length,
                       " bytes from file. Possible data corruption."));
    }
    ABSL_RETURN_IF_ERROR(s);
    if (dst == &chunk) {
      if (n > kMaxTStringSize - compressed_block.size()) {
        return absl::ResourceExhaustedError("Compressed block too large.");
      }
      compressed_block.append(std::as_const(chunk).data(), n);
    }
    rem -= static_cast<uint32_t>(n);
    step = std::min(step * 2, kMaxChunkBytes);
  }

  size_t uncompressed_length = 0;
  if (!port::Snappy_GetUncompressedLength(
          std::as_const(compressed_block).data(), compressed_block_length,
          &uncompressed_length)) {
    return absl::DataLossError("Parsing error in Snappy_GetUncompressedLength");
  }

  DCHECK_EQ(avail_out_, 0);
  if (output_buffer_bytes_ < uncompressed_length) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Output buffer(size: ", output_buffer_bytes_,
                     " bytes) too small. Should be larger than ",
                     uncompressed_length, " bytes."));
  }

  next_out_ = output_buffer_.get();
  if (!port::Snappy_Uncompress(std::as_const(compressed_block).data(),
                               compressed_block_length, output_buffer_.get())) {
    return absl::DataLossError("Snappy_Uncompress failed.");
  }
  avail_out_ += uncompressed_length;

  return absl::OkStatus();
}

size_t SnappyInputStream::ReadBytesFromCache(size_t bytes_to_read,
                                             char* result) {
  size_t can_read_bytes = std::min(bytes_to_read, avail_out_);
  if (can_read_bytes) {
    memcpy(result, next_out_, can_read_bytes);
    next_out_ += can_read_bytes;
    avail_out_ -= can_read_bytes;
  }
  const uint64_t room = std::numeric_limits<int64_t>::max() - bytes_read_;
  bytes_read_ = can_read_bytes <= room
                    ? bytes_read_ + static_cast<int64_t>(can_read_bytes)
                    : std::numeric_limits<int64_t>::max();
  return can_read_bytes;
}

int64_t SnappyInputStream::Tell() const { return bytes_read_; }

absl::Status SnappyInputStream::Reset() {
  if (input_stream_ == nullptr) {
    return absl::InvalidArgumentError("Input stream is null.");
  }
  ABSL_RETURN_IF_ERROR(input_stream_->Reset());
  next_out_ = nullptr;
  avail_out_ = 0;
  bytes_read_ = 0;
  return absl::OkStatus();
}

}  // namespace io
}  // namespace tsl
