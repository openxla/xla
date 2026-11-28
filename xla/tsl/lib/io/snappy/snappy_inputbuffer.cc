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

#include "xla/tsl/lib/io/snappy/snappy_inputbuffer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/platform/snappy.h"
#include "tsl/platform/tstring.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/file_system.h"

namespace tsl {
namespace io {
namespace {
constexpr size_t kMaxChunkBytes = 8 * 1024 * 1024;
constexpr size_t kMaxTStringSize = std::numeric_limits<size_t>::max() >> 2;
}  // namespace

SnappyInputBuffer::SnappyInputBuffer(
    RandomAccessFile* file,
    size_t input_buffer_bytes,  // size of input_buffer_
    size_t output_buffer_bytes  // size of output_buffer_
    )
    : file_(file),
      input_buffer_capacity_(input_buffer_bytes),
      output_buffer_capacity_(output_buffer_bytes),
      input_buffer_(new char[input_buffer_capacity_]),
      output_buffer_(new char[output_buffer_capacity_]),
      next_in_(input_buffer_.get()),
      next_out_(output_buffer_.get()),
      bytes_read_(0) {}

absl::Status SnappyInputBuffer::ReadNBytes(int64_t bytes_to_read,
                                           tstring* result) {
  if (bytes_to_read < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Can't read a negative number of bytes: ", bytes_to_read));
  }
  if (result == nullptr) {
    return absl::InvalidArgumentError("ReadNBytes() result is null.");
  }
  result->clear();
  if (file_ == nullptr) {
    return absl::InvalidArgumentError("File is null.");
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

int64_t SnappyInputBuffer::Tell() const { return bytes_read_; }

absl::Status SnappyInputBuffer::Reset() {
  file_pos_ = 0;
  avail_in_ = 0;
  avail_out_ = 0;
  next_in_ = input_buffer_.get();
  next_out_ = output_buffer_.get();
  bytes_read_ = 0;
  return absl::OkStatus();
}

size_t SnappyInputBuffer::ReadBytesFromCache(size_t bytes_to_read,
                                             char* result_ptr) {
  size_t can_read_bytes = std::min(bytes_to_read, avail_out_);
  if (can_read_bytes > 0) {
    memcpy(result_ptr, next_out_, can_read_bytes);
    next_out_ += can_read_bytes;
    avail_out_ -= can_read_bytes;
  }
  const uint64_t room = std::numeric_limits<int64_t>::max() - bytes_read_;
  bytes_read_ = can_read_bytes <= room
                    ? bytes_read_ + static_cast<int64_t>(can_read_bytes)
                    : std::numeric_limits<int64_t>::max();
  return can_read_bytes;
}

absl::Status SnappyInputBuffer::Inflate() {
  // Read length of compressed block.
  uint32_t compressed_block_length = 0;
  ABSL_RETURN_IF_ERROR(ReadCompressedBlockLength(&compressed_block_length));
  if (compressed_block_length == 0) {
    return absl::DataLossError("Invalid zero-length compressed block.");
  }
  if (compressed_block_length > input_buffer_capacity_) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Input buffer(size: ", input_buffer_capacity_,
                     " bytes) too small. Should be larger than ",
                     compressed_block_length, " bytes."));
  }

  // If the entire block is not in cache do a read from file.
  if (avail_in_ < compressed_block_length) {
    ABSL_RETURN_IF_ERROR(ReadFromFile());
    if (avail_in_ < compressed_block_length) {
      return absl::DataLossError(
          absl::StrCat("Failed to read ", compressed_block_length,
                       " bytes from file. Possible data corruption."));
    }
  }

  size_t uncompressed_length = 0;
  if (!port::Snappy_GetUncompressedLength(next_in_, compressed_block_length,
                                          &uncompressed_length)) {
    return absl::DataLossError("Parsing error in Snappy_GetUncompressedLength");
  }

  // Output buffer must have been cleared before uncompressing more input.
  DCHECK_EQ(avail_out_, 0);

  // Output buffer must be large enough to fit the uncompressed block.
  if (uncompressed_length > output_buffer_capacity_) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Output buffer(size: ", output_buffer_capacity_,
                     " bytes) too small. Should be larger than ",
                     uncompressed_length, " bytes."));
  }
  next_out_ = output_buffer_.get();

  bool status = port::Snappy_Uncompress(next_in_, compressed_block_length,
                                        output_buffer_.get());
  if (!status) {
    return absl::DataLossError("Snappy_Uncompress failed");
  }
  next_in_ += compressed_block_length;
  avail_in_ -= compressed_block_length;
  avail_out_ += uncompressed_length;
  return absl::OkStatus();
}

absl::Status SnappyInputBuffer::ReadCompressedBlockLength(uint32_t* length) {
  *length = 0;
  if (input_buffer_capacity_ == 0) {
    return absl::ResourceExhaustedError(
        "Input buffer(size: 0 bytes) too small.");
  }
  size_t bytes_to_read = 4;
  while (bytes_to_read > 0) {
    if (avail_in_ == 0) {
      absl::Status s = ReadFromFile();
      if (bytes_to_read < 4 && absl::IsOutOfRange(s)) {
        return absl::DataLossError(
            "Failed to read compressed block length. Possible data "
            "corruption.");
      }
      ABSL_RETURN_IF_ERROR(s);
    }
    size_t readable = std::min(bytes_to_read, avail_in_);

    for (size_t i = 0; i < readable; i++) {
      // The "unsigned char" type cast is intentional to avoid implicit type
      // casting of the signed char to unsigned int during bitwise OR which
      // causes weird overflow errors.
      *length = (*length << 8) | static_cast<unsigned char>(next_in_[0]);
      bytes_to_read--;
      next_in_++;
      avail_in_--;
    }
  }
  return absl::OkStatus();
}

absl::Status SnappyInputBuffer::ReadFromFile() {
  if (file_ == nullptr || avail_in_ >= input_buffer_capacity_) {
    return file_ == nullptr ? absl::InvalidArgumentError("File is null.")
                            : absl::ResourceExhaustedError(
                                  "Input buffer has no free space.");
  }
  size_t bytes_to_read = input_buffer_capacity_;
  char* read_location = input_buffer_.get();

  // If there are unread bytes in the input stream we move them to the head
  // of the stream to maximize the space available to read new data into.
  // TODO(srbs): A circular buffer would be useful here.
  if (avail_in_ > 0) {
    size_t read_bytes = next_in_ - input_buffer_.get();
    // Remove `read_bytes` from the head of the input stream.
    // Move unread bytes to the head of the input stream.
    if (read_bytes > 0) {
      memmove(input_buffer_.get(), next_in_, avail_in_);
    }

    bytes_to_read -= avail_in_;
    read_location += avail_in_;
  }
  next_in_ = input_buffer_.get();
  const uint64_t room = std::numeric_limits<int64_t>::max() - file_pos_;
  if (room == 0) {
    return absl::OutOfRangeError("EOF reached");
  }
  bytes_to_read = static_cast<size_t>(std::min<uint64_t>(bytes_to_read, room));
  absl::string_view data;
  // Try to read enough data to fill up input_buffer_.
  absl::Status s = file_->Read(file_pos_, data,
                               absl::MakeSpan(read_location, bytes_to_read));
  if (data.size() > bytes_to_read ||
      (!data.empty() && data.data() == nullptr)) {
    return (!s.ok() && !absl::IsOutOfRange(s))
               ? s
               : absl::InternalError("Invalid RandomAccessFile::Read slice.");
  }
  if (!data.empty() && data.data() != read_location) {
    memmove(read_location, data.data(), data.size());
  }

  // Note: data.size() could be different from bytes_to_read.
  avail_in_ += data.size();
  file_pos_ += static_cast<int64_t>(data.size());

  if (!s.ok() && !absl::IsOutOfRange(s)) {
    return s;
  }

  // We throw OutOfRange error iff no new data has been read from file.
  // Since we never check how much data is remaining in the file, it is
  // possible that on the last read there isn't enough data in the file to
  // fill up the buffer in which case file_->ReadNBytes would return an
  // OutOfRange error.
  if (data.empty()) {
    return absl::OutOfRangeError("EOF reached");
  }
  if (absl::IsOutOfRange(s)) {
    return absl::OkStatus();
  }

  return s;
}

}  // namespace io
}  // namespace tsl
