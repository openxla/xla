/* Copyright 2024 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_CPU_RUNTIME_RAGGED_ALL_TO_ALL_PLAN_H_
#define XLA_BACKENDS_CPU_RUNTIME_RAGGED_ALL_TO_ALL_PLAN_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "absl/types/span.h"

namespace xla::cpu {

enum class RaggedCopyError {
  kNone,
  kInvalidBuffer,
  kInvalidRange,
  kMismatchedCounts,
  kOverlappingOutput,
};

struct RaggedStreamRange {
  size_t offset;
  size_t length;
};

struct RaggedStream {
  std::vector<RaggedStreamRange> ranges;
  size_t bytes = 0;
};

struct RaggedExchangePlan {
  std::vector<RaggedStream> sends;
  std::vector<RaggedStream> receives;
  size_t max_peer_bytes = 0;
};

inline constexpr size_t kRaggedMetadataFields = 4;

// The metadata is rank-major, then field-major (input offset, send count,
// output offset, receive count), then peer-major within each field.
RaggedCopyError PlanRaggedExchange(
    absl::Span<const int64_t> metadata, size_t ranks, size_t rank,
    size_t input_rows, size_t output_rows, size_t row_bytes,
    RaggedExchangePlan& plan);

// A cursor advances monotonically across discontiguous ranges, so transfers
// spanning many chunks do not rescan their metadata.
class RaggedStreamCursor {
 public:
  size_t Pack(const RaggedStream& stream, const std::byte* input,
              std::byte* packet, size_t capacity) {
    return Copy(stream, input, packet, capacity, /*pack=*/true);
  }

  size_t Unpack(const RaggedStream& stream, const std::byte* packet,
                std::byte* output, size_t capacity) {
    return Copy(stream, packet, output, capacity, /*pack=*/false);
  }

 private:
  size_t Copy(const RaggedStream& stream, const std::byte* src, std::byte* dst,
              size_t capacity, bool pack) {
    size_t copied = 0;
    while (range_ < stream.ranges.size() && copied < capacity) {
      const auto& range = stream.ranges[range_];
      const size_t count = std::min(capacity - copied, range.length - offset_);
      const size_t position = range.offset + offset_;
      std::memcpy(dst + (pack ? copied : position),
                  src + (pack ? position : copied), count);
      copied += count;
      offset_ += count;
      if (offset_ == range.length) {
        ++range_;
        offset_ = 0;
      }
    }
    return copied;
  }

  size_t range_ = 0;
  size_t offset_ = 0;
};

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_RUNTIME_RAGGED_ALL_TO_ALL_PLAN_H_
