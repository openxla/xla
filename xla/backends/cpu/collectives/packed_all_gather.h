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

#ifndef XLA_BACKENDS_CPU_COLLECTIVES_PACKED_ALL_GATHER_H_
#define XLA_BACKENDS_CPU_COLLECTIVES_PACKED_ALL_GATHER_H_

#include <cstddef>
#include <optional>
#include <vector>

#include "absl/types/span.h"

namespace xla::cpu {

// Every rank sends one contiguous packet. Each original result must be
// restored in rank order, with the other operands removed.
class PackedAllGather {
 public:
  struct Buffer {
    const void* input;
    void* output;
    size_t bytes;
  };

  static std::optional<PackedAllGather> Create(absl::Span<const Buffer> buffers,
                                               size_t ranks,
                                               size_t scratch_limit);

  size_t packet_bytes() const { return packet_bytes_; }
  size_t receive_bytes() const { return packet_bytes_ * ranks_; }
  void Pack(absl::Span<const Buffer> buffers, char* packet) const;
  void Unpack(absl::Span<const Buffer> buffers, const char* received) const;

 private:
  std::vector<size_t> offsets_;
  size_t packet_bytes_ = 0;
  size_t ranks_ = 0;
};

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_COLLECTIVES_PACKED_ALL_GATHER_H_
