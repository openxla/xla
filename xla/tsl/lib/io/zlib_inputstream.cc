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

#include "xla/tsl/lib/io/zlib_inputstream.h"

#include <zlib.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/platform/strcat.h"
#include "tsl/platform/tstring.h"
#include "xla/tsl/platform/logging.h"

namespace tsl {
namespace io {

struct ZStreamDef {
  ZStreamDef(size_t input_buffer_capacity, size_t output_buffer_capacity)
      : input(new Bytef[input_buffer_capacity]),
        output(new Bytef[output_buffer_capacity]),
        stream(new z_stream) {}

  // Buffer for storing contents read from compressed stream.
  // TODO(srbs): Consider using circular buffers. That would greatly simplify
  // the implementation.
  std::unique_ptr<Bytef[]> input;

  // Buffer for storing inflated contents of `input_stream_`.
  std::unique_ptr<Bytef[]> output;

  // Configuration passed to `inflate`.
  //
  // z_stream_def_->stream->next_in:
  //   Next byte to de-compress. Points to some byte in
  //   z_stream_def_->streamdef_.input buffer.
  // z_stream_def_->stream->avail_in:
  //   Number of bytes available to be decompressed at this time.
  // z_stream_def_->stream->next_out:
  //   Next byte to write de-compressed data to. Points to some byte in
  //   z_stream_def_->streamdef_.output buffer.
  // z_stream_def_->stream->avail_out:
  //   Number of free bytes available at write location.
  std::unique_ptr<z_stream> stream;
};

ZlibInputStream::ZlibInputStream(
    InputStreamInterface* input_stream,
    size_t input_buffer_bytes,   // size of z_stream.next_in buffer
    size_t output_buffer_bytes,  // size of z_stream.next_out buffer
    const ZlibCompressionOptions& zlib_options, bool owns_input_stream)
    : owns_input_stream_(owns_input_stream),
      input_stream_(input_stream),
      input_buffer_capacity_(input_buffer_bytes),
      output_buffer_capacity_(output_buffer_bytes),
      zlib_options_(zlib_options),
      z_stream_def_(
          new ZStreamDef(input_buffer_capacity_, output_buffer_capacity_)),
      bytes_read_(0) {
  InitZlibBuffer();
}

ZlibInputStream::ZlibInputStream(InputStreamInterface* input_stream,
                                 size_t input_buffer_bytes,
                                 size_t output_buffer_bytes,
                                 const ZlibCompressionOptions& zlib_options)
    : ZlibInputStream(input_stream, input_buffer_bytes, output_buffer_bytes,
                      zlib_options, false) {}

ZlibInputStream::~ZlibInputStream() {
  if (z_stream_def_->stream && !init_error_) {
    inflateEnd(z_stream_def_->stream.get());
  }
  if (owns_input_stream_) {
    delete input_stream_;
  }
}

absl::Status ZlibInputStream::Reset() {
  if (init_error_) {
    return absl::DataLossError("unable to reset stream, cannot decompress.");
  }
  ABSL_RETURN_IF_ERROR(input_stream_->Reset());
  inflateEnd(z_stream_def_->stream.get());
  InitZlibBuffer();
  bytes_read_ = 0;
  return absl::OkStatus();
}

void ZlibInputStream::InitZlibBuffer() {
  memset(z_stream_def_->stream.get(), 0, sizeof(z_stream));

  z_stream_def_->stream->zalloc = Z_NULL;
  z_stream_def_->stream->zfree = Z_NULL;
  z_stream_def_->stream->opaque = Z_NULL;
  z_stream_def_->stream->next_in = Z_NULL;
  z_stream_def_->stream->avail_in = 0;

  int status =
      inflateInit2(z_stream_def_->stream.get(), zlib_options_.window_bits);

  if (zlib_options_.soft_fail_on_error && status != Z_OK) {
    init_error_ = true;
    return;
  }
  CHECK_EQ(status, Z_OK) << "inflateInit failed with status " << status;

  z_stream_def_->stream->next_in = z_stream_def_->input.get();
  z_stream_def_->stream->next_out = z_stream_def_->output.get();
  output_bytes_read_ = 0;
  z_stream_def_->stream->avail_in = 0;
  z_stream_def_->stream->avail_out = output_buffer_capacity_;
}

absl::Status ZlibInputStream::ReadFromStream() {
  z_stream& stream = *z_stream_def_->stream;
  const absl::Span<Bytef> buffer =
      absl::MakeSpan(z_stream_def_->input.get(), input_buffer_capacity_);
  // If there are unread bytes in the input stream we move them to the head
  // of the stream to maximize the space available to read new data into.
  if (stream.avail_in != 0 && stream.next_in != buffer.data()) {
    const absl::Span<const Bytef> unread =
        buffer.subspan(stream.next_in - buffer.data()).first(stream.avail_in);
    // Move unread bytes to the head of the input stream.
    memmove(buffer.data(), unread.data(), unread.size());
  }
  const absl::Span<Bytef> tail = buffer.subspan(stream.avail_in);
  // zlib's avail_in is a 32-bit uInt, so cap each read at UINT_MAX - avail_in
  // to avoid wrapping stream.avail_in when input_buffer_capacity_ > 4 GiB.
  using AvailIn = decltype(stream.avail_in);
  const size_t max_readable =
      std::numeric_limits<AvailIn>::max() - stream.avail_in;
  const absl::Span<Bytef> writable =
      tail.first(std::min(tail.size(), max_readable));
  tstring data;
  // Try to read enough data to fill up z_stream_def_->input.
  // TODO(rohanj): Add a char* version of ReadNBytes to InputStreamInterface
  // and use that instead to make this more efficient.
  absl::Status s = input_stream_->ReadNBytes(writable.size(), &data);
  const absl::string_view incoming = data;
  const absl::Span<Bytef> filled = writable.first(incoming.size());
  if (!filled.empty()) {
    memcpy(filled.data(), incoming.data(), filled.size());
  }

  // Since we moved unread data to the head of the input stream we can point
  // next_in to the head of the input stream.
  stream.next_in = buffer.data();

  // Note: data.size() could be different from the requested byte count.
  stream.avail_in += static_cast<AvailIn>(filled.size());

  if (!s.ok() && !absl::IsOutOfRange(s)) {
    return s;
  }

  // We throw OutOfRange error iff no new data has been read from stream.
  // Since we never check how much data is remaining in the stream, it is
  // possible that on the last read there isn't enough data in the stream to
  // fill up the buffer in which case input_stream_->ReadNBytes would return an
  // OutOfRange error.
  if (data.empty()) {
    return absl::OutOfRangeError("EOF reached");
  }
  if (absl::IsOutOfRange(s)) {
    return absl::OkStatus();
  }

  return s;
}

size_t ZlibInputStream::ReadBytesFromCache(size_t bytes_to_read,
                                           tstring* result) {
  const Bytef* output = z_stream_def_->output.get();
  const size_t written = z_stream_def_->stream->next_out - output;
  const absl::string_view data =
      absl::string_view(reinterpret_cast<const char*>(output), written)
          .substr(output_bytes_read_, bytes_to_read);
  if (!data.empty()) {
    result->append(data.data(), data.size());
    output_bytes_read_ += data.size();
  }
  bytes_read_ += data.size();
  return data.size();
}

size_t ZlibInputStream::NumUnreadBytes() const {
  return output_buffer_capacity_ - z_stream_def_->stream->avail_out -
         output_bytes_read_;
}

absl::Status ZlibInputStream::ReadNBytes(int64_t bytes_to_read,
                                         tstring* result) {
  if (init_error_) {
    return absl::DataLossError("Unable to decompress Zlib file.");
  }

  result->clear();
  // Read as many bytes as possible from cache.
  bytes_to_read -= ReadBytesFromCache(bytes_to_read, result);

  while (bytes_to_read > 0) {
    // At this point we can be sure that cache has been emptied.
    DCHECK_EQ(NumUnreadBytes(), 0);

    // Now that the cache is empty we need to inflate more data.

    // Step 1. Setup output stream.
    z_stream_def_->stream->next_out = z_stream_def_->output.get();
    output_bytes_read_ = 0;
    z_stream_def_->stream->avail_out = output_buffer_capacity_;

    // Step 2. Try to inflate some input data.
    ABSL_RETURN_IF_ERROR(Inflate());

    // Step 3. Read any data produced by inflate. If no progress was made by
    // inflate, read more compressed data from the input stream.
    if (NumUnreadBytes() == 0) {
      ABSL_RETURN_IF_ERROR(ReadFromStream());
    } else {
      bytes_to_read -= ReadBytesFromCache(bytes_to_read, result);
    }
  }

  return absl::OkStatus();
}

#if defined(TF_CORD_SUPPORT)
absl::Status ZlibInputStream::ReadNBytes(int64_t bytes_to_read,
                                         absl::Cord* result) {
  // TODO(frankchn): Optimize this instead of bouncing through the buffer.
  tstring buf;
  ABSL_RETURN_IF_ERROR(ReadNBytes(bytes_to_read, &buf));
  result->Clear();
  result->Append(absl::string_view(buf.data(), buf.size()));
  return absl::OkStatus();
}
#endif

int64_t ZlibInputStream::Tell() const { return bytes_read_; }

absl::Status ZlibInputStream::Inflate() {
  int error = inflate(z_stream_def_->stream.get(), zlib_options_.flush_mode);
  // Source: http://zlib.net/manual.html
  // Z_BUF_ERROR: `inflate` returns Z_BUF_ERROR if no progress was made. This is
  // not fatal and `inflate` can be called again with more input and output
  // space to continue inflating.
  if (error != Z_OK && error != Z_STREAM_END && error != Z_BUF_ERROR) {
    std::string error_string =
        absl::StrCat("inflate() failed with error ", error);
    if (z_stream_def_->stream->msg != nullptr) {
      absl::StrAppend(&error_string, ": ", z_stream_def_->stream->msg);
    }
    return absl::DataLossError(error_string);
  }
  if (error == Z_STREAM_END && zlib_options_.window_bits == MAX_WBITS + 16) {
    inflateReset(z_stream_def_->stream.get());
  }
  return absl::OkStatus();
}

}  // namespace io
}  // namespace tsl
