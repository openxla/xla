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

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/pjrt/tiled_linearizer.h"
#include "xla/pjrt/transpose.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"

namespace xla {
namespace {

struct ChunkedPlanCache {
  ChunkedPlanCache() : cache(1024) {}
  absl::Mutex mu;
  TransposePlanCache cache ABSL_GUARDED_BY(mu);
};

absl::NoDestructor<ChunkedPlanCache> chunked_plan_cache;

}  // namespace

/*static*/ std::shared_ptr<TransposePlan>
TiledLinearizer::CreateChunkedTransposePlan(
    bool is_h2d, const Shape& host_shape,
    std::optional<absl::Span<int64_t const>> host_byte_strides,
    const Shape& device_shape, int64_t target_chunk_bytes,
    int64_t offset_alignment, int64_t size_alignment) {
  if (target_chunk_bytes <= 0 || !device_shape.IsArray() ||
      !device_shape.is_static() || !device_shape.has_layout() ||
      !host_shape.IsArray() || !host_shape.is_static() ||
      host_shape.element_type() != device_shape.element_type() ||
      host_shape.dimensions() != device_shape.dimensions()) {
    return nullptr;
  }
  const Layout& device_layout = device_shape.layout();
  if (device_layout.tail_padding_alignment_in_elements() != 1 ||
      !device_layout.split_configs().empty() ||
      device_layout.dynamic_shape_metadata_prefix_bytes() != 0 ||
      device_layout.has_physical_shape()) {
    return nullptr;
  }
  absl::Span<int64_t const> dims = device_shape.dimensions();
  absl::Span<int64_t const> minor_to_major = device_layout.minor_to_major();
  if (dims.empty() || minor_to_major.size() != dims.size()) {
    return nullptr;
  }
  absl::Span<const Tile> tiles = device_layout.tiles();
  absl::InlinedVector<int64_t, 4> effective_dims(dims.begin(), dims.end());
  absl::InlinedVector<int64_t, 4> effective_m2m(minor_to_major.begin(),
                                                minor_to_major.end());
  absl::InlinedVector<int64_t, 2> top_tile;
  int64_t packing_factor = 1;
  int64_t reshaped_1d_lane_tile = 0;

  if (dims.size() == 1) {
    if (minor_to_major[0] != 0) {
      return nullptr;
    }
    if (tiles.size() == 1 && tiles[0].dimensions().size() == 1 &&
        tiles[0].dimension(0) > 0) {
      top_tile.push_back(tiles[0].dimension(0));
    } else if (tiles.size() == 3 && tiles[0].dimensions().size() == 1 &&
               tiles[1].dimensions().size() == 1 &&
               tiles[2].dimensions().size() == 2 && tiles[0].dimension(0) > 0 &&
               tiles[1].dimension(0) > 0 && tiles[2].dimension(0) >= 1 &&
               tiles[2].dimension(1) == 1) {
      // 1D sub-32-bit packed layouts `T(outer)(lane)(packing_factor, 1)` (e.g.
      // `T(1024)(128)(2, 1)`) are equivalent to 2D `[N / lane, lane]` with
      // `T(outer / lane, lane)(packing_factor, 1)` when `lane` divides `N`.
      const int64_t outer_tile = tiles[0].dimension(0);
      const int64_t lane_tile = tiles[1].dimension(0);
      packing_factor = tiles[2].dimension(0);
      if (outer_tile % lane_tile != 0 ||
          (outer_tile / lane_tile) % packing_factor != 0 ||
          dims[0] % lane_tile != 0) {
        return nullptr;
      }
      top_tile = {outer_tile / lane_tile, lane_tile};
      effective_dims = {dims[0] / lane_tile, lane_tile};
      effective_m2m = {1, 0};
      reshaped_1d_lane_tile = lane_tile;
    } else {
      return nullptr;
    }
  } else {
    if (tiles.empty() || tiles.size() > 2 ||
        tiles[0].dimensions().size() != 2 || tiles[0].dimension(0) <= 0 ||
        tiles[0].dimension(1) <= 0) {
      return nullptr;
    }
    // Second-level tiling `tiles[1] = (packing_factor, 1)` packs `< 32`-bit
    // elements along the 2nd-minor dimension into 32-bit words.
    if (tiles.size() == 2) {
      if (tiles[1].dimensions().size() != 2 || tiles[1].dimension(0) < 1 ||
          tiles[1].dimension(1) != 1) {
        return nullptr;
      }
      packing_factor = tiles[1].dimension(0);
    }
    if (tiles[0].dimension(0) % packing_factor != 0) {
      return nullptr;
    }
    top_tile = {tiles[0].dimension(0), tiles[0].dimension(1)};
  }

  const int64_t total_device_bytes = ShapeUtil::ArraySize(device_shape);
  if (total_device_bytes <= target_chunk_bytes) {
    return nullptr;
  }
  const int64_t elem_bits = ShapeUtil::ElementSizeInBits(device_shape);
  const int64_t host_bits =
      primitive_util::ByteWidth(device_shape.element_type()) * 8;
  const bool is_64bit = elem_bits == 64;
  if (is_64bit) {
    // TPU splits 64-bit elements into separate low/high 32-bit halves in
    // little-endian order. F64 is excluded because its ef57 conversion couples
    // both 32-bit halves and cannot be split across independent chunks.
    if constexpr (std::endian::native != std::endian::little) {
      return nullptr;
    }
    if (device_shape.element_type() == F64 || host_bits != 64 ||
        elem_bits !=
            primitive_util::StorageBitWidth(device_shape.element_type()) ||
        tiles.size() != 1 || packing_factor != 1) {
      return nullptr;
    }
  } else if ((elem_bits != 1 && elem_bits != 2 && elem_bits != 4 &&
              elem_bits != 8 && elem_bits != 16 && elem_bits != 32) ||
             (elem_bits != primitive_util::StorageBitWidth(
                               device_shape.element_type()) &&
              elem_bits != host_bits) ||
             elem_bits * packing_factor != 32) {
    // Rejects:
    // - On-device element bit widths that match neither the primitive storage
    //   width nor the unpacked host byte width (e.g., `E(16)` or `E(32)`
    //   padding on 8/16-bit types).
    // - `> 64`-bit types (e.g., `C128`).
    // - Any `< 64`-bit width where `packing_factor` elements do not make a
    //   32-bit word.
    return nullptr;
  }

  constexpr int64_t kMaxChunks = 1024;
  TransposePlan::Options options;
  options.elem_size_in_bytes =
      is_64bit ? 4 : std::max<int64_t>(1, elem_bits / 8);
  options.num_threads = static_cast<int>(
      std::min(kMaxChunks,
               CeilOfRatio<int64_t>(total_device_bytes, target_chunk_bytes)));
  absl::InlinedVector<int64_t, 5> plan_dims;
  absl::InlinedVector<int64_t, 5> permutation;
  absl::InlinedVector<int64_t, 5> input_strides;
  const int64_t sub_tile[2] = {packing_factor, 1};
  std::vector<TransposePlan::Tiling> device_tilings = {
      TransposePlan::Tiling{top_tile}};
  if (packing_factor > 1) {
    device_tilings.push_back(TransposePlan::Tiling{sub_tile});
  }
  auto has_unpacked_host_layout = [&](const Shape& s) {
    if (!s.has_layout()) {
      return false;
    }
    const Layout& l = s.layout();
    return l.minor_to_major().size() == dims.size() && l.tiles().empty() &&
           l.element_size_in_bits() == 0 &&
           l.tail_padding_alignment_in_elements() == 1 &&
           l.split_configs().empty() &&
           l.dynamic_shape_metadata_prefix_bytes() == 0 &&
           !l.has_physical_shape();
  };

  if (is_h2d) {
    absl::InlinedVector<int64_t, 4> raw_strides(dims.size());
    if (host_byte_strides && !host_byte_strides->empty()) {
      if (host_byte_strides->size() != dims.size()) {
        return nullptr;
      }
      absl::c_copy(*host_byte_strides, raw_strides.begin());
    } else if (!has_unpacked_host_layout(host_shape) ||
               !ShapeUtil::UnpackedByteStrides(host_shape,
                                               absl::MakeSpan(raw_strides))
                    .ok()) {
      return nullptr;
    }
    if (reshaped_1d_lane_tile > 0) {
      DCHECK(!is_64bit);
      const int64_t s0 = raw_strides[0];
      if (s0 > std::numeric_limits<int64_t>::max() / reshaped_1d_lane_tile ||
          s0 < std::numeric_limits<int64_t>::min() / reshaped_1d_lane_tile) {
        return nullptr;
      }
      input_strides = {reshaped_1d_lane_tile * s0, s0};
      plan_dims.assign(effective_dims.begin(), effective_dims.end());
      permutation.assign(effective_m2m.rbegin(), effective_m2m.rend());
    } else if (is_64bit) {
      // Represent each 8-byte host element as a trailing `[..., 2]` axis of
      // 4-byte words and transpose that axis to the outermost output dimension.
      input_strides.assign(raw_strides.begin(), raw_strides.end());
      input_strides.push_back(4);
      plan_dims.assign(effective_dims.begin(), effective_dims.end());
      plan_dims.push_back(2);
      permutation.push_back(static_cast<int64_t>(effective_dims.size()));
      permutation.insert(permutation.end(), effective_m2m.rbegin(),
                         effective_m2m.rend());
    } else {
      input_strides.assign(raw_strides.begin(), raw_strides.end());
      plan_dims.assign(effective_dims.begin(), effective_dims.end());
      permutation.assign(effective_m2m.rbegin(), effective_m2m.rend());
    }
    options.input_striding = TransposePlan::Striding{input_strides};
    options.output_tiling = std::move(device_tilings);
    if (elem_bits < 8) {
      options.dest_bits_per_element = static_cast<int>(elem_bits);
    }
    options.chunk_contiguity = TransposePlan::ChunkContiguity::kOutput;
    options.tile_padding = uint8_t{0};
  } else {
    DCHECK(!host_byte_strides.has_value());
    if (!has_unpacked_host_layout(host_shape)) {
      return nullptr;
    }
    if (reshaped_1d_lane_tile > 0) {
      DCHECK(!is_64bit);
      plan_dims.assign(effective_dims.begin(), effective_dims.end());
      permutation = {0, 1};
    } else if (is_64bit) {
      // Device layout stores the low/high 32-bit halves as the outermost `[2]`
      // axis; transpose it back to the minormost host dimension.
      plan_dims.push_back(2);
      absl::InlinedVector<int64_t, 4> logical_to_phys(effective_dims.size());
      for (auto it = effective_m2m.rbegin(); it != effective_m2m.rend(); ++it) {
        logical_to_phys[*it] = static_cast<int64_t>(plan_dims.size());
        plan_dims.push_back(effective_dims[*it]);
      }
      absl::Span<int64_t const> host_m2m = host_shape.layout().minor_to_major();
      for (auto it = host_m2m.rbegin(); it != host_m2m.rend(); ++it) {
        permutation.push_back(logical_to_phys[*it]);
      }
      permutation.push_back(0);
    } else {
      absl::InlinedVector<int64_t, 4> logical_to_phys(effective_dims.size());
      for (auto it = effective_m2m.rbegin(); it != effective_m2m.rend(); ++it) {
        logical_to_phys[*it] = static_cast<int64_t>(plan_dims.size());
        plan_dims.push_back(effective_dims[*it]);
      }
      absl::Span<int64_t const> host_m2m = host_shape.layout().minor_to_major();
      for (auto it = host_m2m.rbegin(); it != host_m2m.rend(); ++it) {
        permutation.push_back(logical_to_phys[*it]);
      }
    }
    options.input_tiling = std::move(device_tilings);
    if (elem_bits < 8) {
      options.src_bits_per_element = static_cast<int>(elem_bits);
    }
    options.chunk_contiguity = TransposePlan::ChunkContiguity::kInput;
  }
  options.dims = plan_dims;
  options.permutation = permutation;

  std::shared_ptr<TransposePlan> plan;
  {
    absl::MutexLock lock(chunked_plan_cache->mu);
    absl::StatusOr<std::shared_ptr<TransposePlan>> cached =
        chunked_plan_cache->cache.GetOrCreate(options);
    if (!cached.ok() || (*cached)->Parallelism() <= 1) {
      return nullptr;
    }
    plan = *std::move(cached);
  }
  offset_alignment = std::max<int64_t>(1, offset_alignment);
  size_alignment =
      std::max(offset_alignment, std::max<int64_t>(1, size_alignment));
  if (offset_alignment > 1 || size_alignment > 1) {
    for (int i = 0; i < plan->Parallelism(); ++i) {
      const int64_t offset = is_h2d ? plan->OutputChunkOffsetBytes(i)
                                    : plan->InputChunkOffsetBytes(i);
      const int64_t size =
          is_h2d ? plan->OutputChunkSizeBytes(i) : plan->InputChunkSizeBytes(i);
      if (offset % offset_alignment != 0 || size % size_alignment != 0) {
        return nullptr;
      }
    }
  }
  return plan;
}

}  // namespace xla
