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

#ifndef XLA_BACKENDS_GPU_CODEGEN_TRITON_TRITON_TOPK_CONFIG_H_
#define XLA_BACKENDS_GPU_CODEGEN_TRITON_TRITON_TOPK_CONFIG_H_

#include <cstdint>

namespace xla::gpu {

struct TritonTopKConfig {
  // The HLO splitter and XTile lowering must agree on which padded K tiles
  // use bitonic selection. Lowering has no device-specific split policy.
  static constexpr int64_t kMinBitonicTileK = 16;

  // Chunk bounds are performance heuristics, independent of tile legality.
  int64_t initial_chunk_bound;
  int64_t max_bitonic_row_length;
  int64_t max_bitonic_candidate_row_length;
  uint64_t large_tile_k;
  int64_t small_k_chunk_bound;
  int64_t large_k_chunk_bound;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_TRITON_TRITON_TOPK_CONFIG_H_
