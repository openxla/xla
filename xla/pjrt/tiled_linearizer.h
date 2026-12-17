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

#ifndef XLA_PJRT_TILED_LINEARIZER_H_
#define XLA_PJRT_TILED_LINEARIZER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/pjrt/transpose.h"
#include "xla/shape.h"

namespace xla {

class TiledLinearizer {
 public:
  struct ParallelismOptions {
    int max_parallelism = 1;
    absl::AnyInvocable<void(const TransposePlan& plan, const void* a, void* b)
                           const>
        run_plan;
  };

  struct PlanOptions {
    // Direction of the transfer: true for host-to-device (linearize), false for
    // device-to-host (delinearize).
    bool is_h2d = true;
    // Optional byte strides for the host buffer (H2D only). When unset or
    // empty, strides are derived from `host_shape`'s dense unpacked layout.
    std::optional<absl::Span<int64_t const>> host_byte_strides;
    // Target chunk byte size for multi-chunk DMA planning; 0 skips chunking and
    // builds an unchunked (`kNone`) plan directly.
    int64_t target_chunk_bytes = 0;
    // Required byte alignment for chunk start offsets (and H2D dynamic-shape
    // metadata prefixes) when chunking is enabled.
    int64_t offset_alignment = 1;
    // Required byte alignment for chunk DMA transfer sizes (clamped to at least
    // `offset_alignment`) when chunking is enabled.
    int64_t size_alignment = 1;
    // When true (TPU), splits 64-bit and `C128` elements into 2 or 4 contiguous
    // 32-bit planes (with EF57 conversion for `F64` and `C128`); when false,
    // elements up to 128 bits are kept contiguous.
    bool split_wide_elements_into_32bit_planes = false;
    // Maximum number of CPU threads for unchunked (`kNone`) plans. Ignored when
    // chunking is active (where chunk count is derived from
    // `target_chunk_bytes`).
    int max_cpu_parallelism = 1;
    // Byte value written into H2D tile padding (for example `0xff` for NaN
    // padding); ignored on D2H.
    uint8_t tile_padding = 0;
  };

  TiledLinearizer() = delete;
  TiledLinearizer(const TiledLinearizer&) = delete;
  TiledLinearizer& operator=(const TiledLinearizer&) = delete;

  // Returns a cached TransposePlan for transferring between `host_shape` and
  // `device_shape` according to `options`. Supports tiled and untiled array
  // layouts with power-of-two element bit widths from 1 through 128 bits
  // (including sub-byte packing/unpacking).
  static absl::StatusOr<std::shared_ptr<TransposePlan>> CreateTransposePlan(
      const Shape& host_shape, const Shape& device_shape,
      const PlanOptions& options);

  // Linearizes `data` (with shape `host_shape` and `byte_strides`) into the
  // pre-allocated `dest` buffer according to the resolved `device_layout`.
  // `dest` must be 4-byte aligned and sized to match the linearized layout.
  static absl::Status LinearizeUsingTransposeInto(
      absl::Span<uint8_t> dest, const void* data, const Shape& host_shape,
      absl::Span<int64_t const> byte_strides, const Layout& device_layout,
      bool set_padding_to_nan, absl::Span<const uint32_t> dynamic_sizes,
      const ParallelismOptions& parallelism_options);

  // De-linearizes the provided sequence of bytes into a literal with the
  // given shape, where `device_layout` already has its tiles and
  // `element_size_in_bits` populated.
  static absl::Status Delinearize(
      const Shape& literal_shape, absl::Span<const uint8_t> data,
      const Layout& device_layout, MutableLiteralBase* literal,
      const ParallelismOptions& parallelism_options);

 private:
  // Resolves `device_layout.tiles()` into `TransposePlan::Tiling` spans in
  // `tilings`: expands `Tile::kMatchDimension` (`*`, rounding up to the next
  // finer tile size so sub-tiles still divide it -- e.g.
  // `bf16[5, 128]{1,0}:T(*,128)(2,1)` becomes `{(6, 128), (2, 1)}`), infers an
  // omitted `(packing_factor, 1)` subtile on packed layouts, checks that
  // `TransposePlan` supports the element bit width and sub-byte word packing,
  // and strips stray `(k, 1)` subtiles on 32-bit layouts. Concrete tiles borrow
  // directly from `device_layout`; rewritten tiles and any inferred subtile are
  // backed by caller-owned `storage`.
  static absl::Status ResolveDeviceTilings(
      absl::Span<int64_t const> host_dims, int plan_rank,
      int64_t elem_byte_width, const Layout& device_layout, int bits_per_pack,
      absl::InlinedVector<int64_t, 6>& storage,
      std::vector<TransposePlan::Tiling>& tilings);
};

}  // namespace xla

#endif  // XLA_PJRT_TILED_LINEARIZER_H_
