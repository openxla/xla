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

#include "xla/backends/cpu/runtime/ragged_all_to_all_plan.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "absl/types/span.h"

namespace xla::cpu {
namespace {

bool Fits(int64_t offset, int64_t count, size_t rows) {
  return offset >= 0 && count >= 0 && static_cast<uint64_t>(offset) <= rows &&
         static_cast<uint64_t>(count) <= rows - static_cast<uint64_t>(offset);
}

}  // namespace

RaggedCopyError PlanRaggedExchange(
    absl::Span<const int64_t> metadata, size_t ranks, size_t rank,
    size_t input_rows, size_t output_rows, size_t row_bytes,
    RaggedExchangePlan& plan) {
  constexpr size_t max = std::numeric_limits<size_t>::max();
  if (ranks == 0 || rank >= ranks || metadata.size() % ranks != 0 ||
      (row_bytes != 0 &&
       (input_rows > max / row_bytes || output_rows > max / row_bytes))) {
    return RaggedCopyError::kInvalidBuffer;
  }
  const size_t rank_stride = metadata.size() / ranks;
  if (rank_stride % kRaggedMetadataFields != 0) {
    return RaggedCopyError::kInvalidBuffer;
  }
  const size_t updates = rank_stride / kRaggedMetadataFields;
  if (updates % ranks != 0) {
    return RaggedCopyError::kInvalidBuffer;
  }
  const size_t per_peer = updates / ranks;
  RaggedExchangePlan staged;
  staged.sends.resize(ranks);
  staged.receives.resize(ranks);
  std::vector<std::pair<size_t, size_t>> windows;
  windows.reserve(updates);
  auto field = [&](size_t owner, size_t field, size_t peer, size_t update) {
    return metadata[owner * rank_stride + field * updates + peer * per_peer +
                    update];
  };
  // All ranks see the same metadata and validate the full communication plan
  // before anyone enters a payload collective.
  for (size_t receiver = 0; receiver < ranks; ++receiver) {
    windows.clear();
    for (size_t sender = 0; sender < ranks; ++sender) {
      size_t peer_bytes = 0;
      for (size_t i = 0; i < per_peer; ++i) {
        const int64_t input = field(sender, 0, receiver, i);
        const int64_t count = field(sender, 1, receiver, i);
        const int64_t output = field(sender, 2, receiver, i);
        if (count != field(receiver, 3, sender, i)) {
          return RaggedCopyError::kMismatchedCounts;
        }
        if (!Fits(input, count, input_rows) ||
            !Fits(output, count, output_rows)) {
          return RaggedCopyError::kInvalidRange;
        }
        if (count == 0) {
          continue;
        }
        const size_t begin = output;
        windows.emplace_back(begin, begin + static_cast<size_t>(count));
        const size_t bytes = static_cast<size_t>(count) * row_bytes;
        if (bytes > max - peer_bytes) {
          return RaggedCopyError::kInvalidBuffer;
        }
        peer_bytes += bytes;
        if (bytes != 0 && sender == rank) {
          staged.sends[receiver].ranges.push_back(
              {static_cast<size_t>(input) * row_bytes, bytes});
        }
        if (bytes != 0 && receiver == rank) {
          staged.receives[sender].ranges.push_back({begin * row_bytes, bytes});
        }
      }
      staged.max_peer_bytes = std::max(staged.max_peer_bytes, peer_bytes);
      if (sender == rank) {
        staged.sends[receiver].bytes = peer_bytes;
      }
      if (receiver == rank) {
        staged.receives[sender].bytes = peer_bytes;
      }
    }
    std::sort(windows.begin(), windows.end());
    for (size_t i = 1; i < windows.size(); ++i) {
      if (windows[i - 1].second > windows[i].first) {
        return RaggedCopyError::kOverlappingOutput;
      }
    }
  }
  plan = std::move(staged);
  return RaggedCopyError::kNone;
}

}  // namespace xla::cpu
