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
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/pjrt/tiled_linearizer.h"
#include "xla/pjrt/transpose.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

absl::NoDestructor<ThreadSafeTransposePlanCache> plan_cache(1024);

}  // namespace

/*static*/ absl::StatusOr<std::shared_ptr<TransposePlan>>
TiledLinearizer::CreateTransposePlan(const Shape& host_shape,
                                     const Shape& device_shape,
                                     const PlanOptions& plan_options) {
  const bool is_h2d = plan_options.is_h2d;
  if (!device_shape.IsArray() || !device_shape.has_layout() ||
      !host_shape.IsArray() || !host_shape.is_static() ||
      host_shape.element_type() != device_shape.element_type() ||
      host_shape.dimensions() != device_shape.dimensions()) {
    return absl::InvalidArgumentError(
        "Unsupported or mismatched host/device shapes for TransposePlan");
  }
  const Layout& device_layout = device_shape.layout();
  if (!device_layout.split_configs().empty() ||
      device_layout.has_physical_shape()) {
    return absl::UnimplementedError(
        "Split configs and physical shapes are not supported");
  }
  absl::Span<int64_t const> dims = device_shape.dimensions();
  absl::Span<int64_t const> minor_to_major = device_layout.minor_to_major();
  if (minor_to_major.size() != dims.size()) {
    return absl::InvalidArgumentError(
        "device_shape minor_to_major rank mismatch");
  }
  const int64_t offset_alignment =
      std::max<int64_t>(1, plan_options.offset_alignment);
  const int64_t size_alignment =
      std::max(offset_alignment, plan_options.size_alignment);
  // On H2D, `prefix_bytes` is prepended to chunk 0's first-plane DMA and shifts
  // all subsequent chunk/plane offsets.
  const int64_t prefix_bytes =
      device_layout.dynamic_shape_metadata_prefix_bytes();
  CHECK_GE(prefix_bytes, 0);
  if (is_h2d && plan_options.target_chunk_bytes > 0 &&
      (prefix_bytes % offset_alignment != 0 ||
       prefix_bytes % size_alignment != 0)) {
    return absl::InvalidArgumentError(
        "Dynamic shape metadata prefix is not DMA-aligned");
  }
  const PrimitiveType element_type = device_shape.element_type();
  const int64_t host_bits = primitive_util::ByteWidth(element_type) * 8;
  const int64_t elem_bits = ShapeUtil::ElementSizeInBits(device_shape);
  const int64_t total_device_bytes = ShapeUtil::ArraySize(device_shape);
  // Rejects:
  // - On-device element bit widths that match neither the primitive bit width
  //   nor the unpacked host byte width (e.g., `E(16)` or `E(32)` padding on
  //   8/16-bit types).
  // - Non-power-of-two bit widths or widths above 128 bits.
  if (elem_bits <= 0 || elem_bits > 128 || 128 % elem_bits != 0 ||
      (elem_bits != primitive_util::BitWidth(element_type) &&
       elem_bits != host_bits)) {
    return absl::UnimplementedError("Unsupported element bit width");
  }
  const bool has_planes =
      plan_options.split_wide_elements_into_32bit_planes && elem_bits > 32;
  const int num_planes = has_planes ? static_cast<int>(elem_bits / 32) : 1;
  const int64_t elem_byte_width =
      has_planes ? 4 : std::max<int64_t>(1, elem_bits / 8);
  const int bits_per_pack = static_cast<int>(std::min<int64_t>(elem_bits, 32));
  const int ndim = static_cast<int>(dims.size());
  // For a 0D scalar split into 32-bit planes, treat it as a 1-element 1D array
  // so device tiles (e.g. `T(1024)`) apply to the element axis, not the planes.
  static constexpr int64_t kScalarDims[1] = {1};
  static constexpr int64_t kScalarM2m[1] = {0};
  const bool add_scalar_dim = ndim == 0 && has_planes;
  if (add_scalar_dim) {
    dims = kScalarDims;
    minor_to_major = kScalarM2m;
  }
  if (has_planes) {
    for (const Tile& tile : device_layout.tiles()) {
      if (tile.dimensions().size() > dims.size()) {
        return absl::UnimplementedError(
            "Multi-plane layouts do not support tiles wider than the array "
            "rank");
      }
    }
  }
  absl::InlinedVector<int64_t, 6> tiling_storage;
  std::vector<TransposePlan::Tiling> device_tilings;
  ABSL_RETURN_IF_ERROR(TiledLinearizer::ResolveDeviceTilings(
      device_shape.dimensions(), dims.size() + (has_planes ? 1 : 0),
      elem_byte_width, device_layout, bits_per_pack, tiling_storage,
      device_tilings));

  TransposePlan::Options options;
  options.elem_size_in_bytes = elem_byte_width;
  if (has_planes && (element_type == F64 || element_type == C128)) {
    options.transformation = is_h2d ? TransposePlan::Transformation::kF64ToEf57
                                    : TransposePlan::Transformation::kEf57ToF64;
  }
  absl::InlinedVector<int64_t, 4> plan_dims;
  absl::InlinedVector<int64_t, 4> permutation;
  absl::InlinedVector<int64_t, 4> input_strides;
  auto has_unpacked_host_layout = [&](const Shape& s) {
    if (!s.has_layout()) {
      return false;
    }
    const Layout& l = s.layout();
    return l.minor_to_major().size() == ndim && l.tiles().empty() &&
           l.element_size_in_bits() == 0 &&
           l.tail_padding_alignment_in_elements() == 1 &&
           l.split_configs().empty() &&
           l.dynamic_shape_metadata_prefix_bytes() == 0 &&
           !l.has_physical_shape();
  };

  if (is_h2d) {
    if (plan_options.host_byte_strides &&
        !plan_options.host_byte_strides->empty()) {
      if (plan_options.host_byte_strides->size() != ndim) {
        return absl::InvalidArgumentError("host_byte_strides rank mismatch");
      }
      input_strides.assign(plan_options.host_byte_strides->begin(),
                           plan_options.host_byte_strides->end());
    } else if (add_scalar_dim) {
      input_strides = {elem_bits / 8};
    } else if (ndim > 0) {
      if (!has_unpacked_host_layout(host_shape)) {
        return absl::InvalidArgumentError(
            "Host shape must have an unpacked dense layout");
      }
      input_strides.resize(dims.size());
      ABSL_RETURN_IF_ERROR(ShapeUtil::UnpackedByteStrides(
          host_shape, absl::MakeSpan(input_strides)));
    }
    plan_dims.assign(dims.begin(), dims.end());
    if (has_planes) {
      input_strides.push_back(4);
      plan_dims.push_back(num_planes);
      permutation.push_back(plan_dims.size() - 1);
    }
    permutation.insert(permutation.end(), minor_to_major.rbegin(),
                       minor_to_major.rend());
    options.input_striding = TransposePlan::Striding{input_strides};
    options.output_tiling = std::move(device_tilings);
    if (elem_bits < 8) {
      options.dest_bits_per_element = static_cast<int>(elem_bits);
    }
    options.tile_padding = plan_options.tile_padding;
  } else {
    DCHECK(!plan_options.host_byte_strides.has_value());
    if (ndim > 0 && !has_unpacked_host_layout(host_shape)) {
      return absl::InvalidArgumentError(
          "Host shape must have an unpacked dense layout");
    }
    if (has_planes) {
      plan_dims.push_back(num_planes);
    }
    absl::InlinedVector<int64_t, 4> logical_to_phys(dims.size());
    for (auto it = minor_to_major.rbegin(); it != minor_to_major.rend(); ++it) {
      logical_to_phys[*it] = plan_dims.size();
      plan_dims.push_back(dims[*it]);
    }
    absl::Span<int64_t const> host_m2m =
        add_scalar_dim ? absl::MakeConstSpan(kScalarM2m)
                       : (ndim > 0 ? host_shape.layout().minor_to_major()
                                   : absl::Span<int64_t const>());
    for (auto it = host_m2m.rbegin(); it != host_m2m.rend(); ++it) {
      permutation.push_back(logical_to_phys[*it]);
    }
    if (has_planes) {
      permutation.push_back(0);
    }
    options.input_tiling = std::move(device_tilings);
    if (elem_bits < 8) {
      options.src_bits_per_element = static_cast<int>(elem_bits);
    }
  }
  options.dims = plan_dims;
  options.permutation = permutation;

  if (plan_options.target_chunk_bytes > 0 &&
      total_device_bytes > plan_options.target_chunk_bytes) {
    constexpr int64_t kMaxChunks = 1024;
    options.chunk_contiguity = is_h2d ? TransposePlan::ChunkContiguity::kOutput
                                      : TransposePlan::ChunkContiguity::kInput;
    options.chunk_leading_dim_as_planes = has_planes;
    options.chunk_alignment_bytes = size_alignment;
    options.num_threads = static_cast<int>(std::min(
        kMaxChunks, CeilOfRatio<int64_t>(total_device_bytes,
                                         plan_options.target_chunk_bytes)));
  } else {
    options.chunk_contiguity = TransposePlan::ChunkContiguity::kNone;
    options.num_threads = std::max(1, plan_options.max_cpu_parallelism);
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<TransposePlan> plan,
                        plan_cache->GetOrCreate(options));
  const int64_t device_elems =
      is_h2d ? plan->OutputNumElems() : plan->InputNumElems();
  const int64_t tiled_bytes =
      elem_bits < 8 ? CeilOfRatio<int64_t>(device_elems * elem_bits, 8)
                    : device_elems * plan->ElemSizeInBytes();
  const int64_t tail_pad_bytes = total_device_bytes - tiled_bytes;
  CHECK_GE(tail_pad_bytes, 0);
  // Multi-plane layouts pack planes back-to-back without inter-plane padding.
  if (has_planes && tail_pad_bytes > 0) {
    return absl::InvalidArgumentError(
        "Multi-plane layouts do not support tail padding");
  }
  return plan;
}

}  // namespace xla
