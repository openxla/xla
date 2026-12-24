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

#include "xla/backends/gpu/hlo/transforms/topk_rewriter_triton.h"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "absl/numeric/bits.h"
#include "absl/status/status.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"
#include "xla/backends/gpu/hlo/utils/triton_topk.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/utils/sort_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace {

// A one-row tile needs one block per row. Both output roots share the
// grid. Check the product without overflowing, including the chunk dimension.
bool FitsOneRowTile(const Shape& input,
                    const se::DeviceDescription& device_info) {
  const auto dims = input.dimensions();
  const uint64_t grid_limit = device_info.block_dim_limit().x;
  uint64_t blocks = 1;
  for (int64_t dim : dims.first(dims.size() - 1)) {
    if (dim <= 0 || blocks > grid_limit / dim) {
      return false;
    }
    blocks *= dim;
  }
  // F32 and BF16 both cost one register per element in the model. The
  // full input row is at least as wide as either padded output tile.
  const int64_t width = absl::bit_ceil(static_cast<uint64_t>(dims.back()));
  return blocks <= grid_limit &&
         internal::DoesBoundaryTileFitInRegisters(width, device_info);
}

// Everything `IsTritonTopKCandidate` checks except the comparator.
bool IsTritonTopKCall(const HloInstruction& instr,
                      const se::DeviceDescription& device_info,
                      const Shape* planned_input = nullptr) {
  const auto* topk = DynCast<HloCustomCallInstruction>(&instr);
  if (topk == nullptr || topk->custom_call_target() != "TopK" ||
      !IsTritonTopKEnabled(device_info.gpu_compute_capability(),
                           topk->GetModule()) ||
      !EnsureTritonSupportsComputeCapability(
           device_info.gpu_compute_capability())
           .ok()) {
    return false;
  }
  if (!topk->has_to_apply() || !HasValidStaticTopKShapes(*topk)) {
    return false;
  }
  const Shape& values_shape = topk->shape().tuple_shapes(0);
  const Shape& input =
      planned_input != nullptr ? *planned_input : topk->operand(0)->shape();
  return hlo_instruction_utils::GetTopKOrder(topk) == ComparisonOrder::kTotal &&
         CanTritonHandleTopK(input, values_shape.dimensions().back(),
                             /*largest=*/true) &&
         FitsOneRowTile(input, device_info);
}

// The config does not encode the direction, so match the comparator.
bool HasDescendingComparator(const HloInstruction& instr) {
  const HloComputation* comparator = instr.to_apply();
  const PrimitiveType type = instr.operand(0)->shape().element_type();
  if (comparator->num_parameters() < 2 ||
      comparator->parameter_instruction(0)->shape().element_type() != type ||
      comparator->parameter_instruction(1)->shape().element_type() != type) {
    return false;
  }
  std::optional<NanSafeGtMatch> match = MatchNanSafeGt(comparator);
  return match.has_value() && match->order == ComparisonOrder::kTotal;
}

}  // namespace

bool HasValidStaticTopKShapes(const HloInstruction& instr) {
  if (instr.operand_count() != 1 || !instr.shape().IsTuple() ||
      instr.shape().is_dynamic() || instr.shape().tuple_shapes().size() != 2) {
    return false;
  }
  const Shape& input_shape = instr.operand(0)->shape();
  const Shape& values_shape = instr.shape().tuple_shapes(0);
  const Shape& indices_shape = instr.shape().tuple_shapes(1);
  if (!input_shape.IsArray() || input_shape.is_dynamic() ||
      ShapeUtil::IsZeroElementArray(input_shape) || !values_shape.IsArray() ||
      !indices_shape.IsArray() ||
      values_shape.element_type() != input_shape.element_type() ||
      indices_shape.element_type() != S32 ||
      values_shape.dimensions() != indices_shape.dimensions()) {
    return false;
  }
  // TopK preserves every dimension except the last, including chunk dimensions.
  const size_t rank = input_shape.dimensions().size();
  if (rank == 0 || values_shape.dimensions().size() != rank ||
      input_shape.dimensions().first(rank - 1) !=
          values_shape.dimensions().first(rank - 1)) {
    return false;
  }
  const int64_t k = values_shape.dimensions().back();
  return k > 0 && k <= input_shape.dimensions().back();
}

bool IsTritonTopKCandidate(const HloInstruction& instr,
                           const se::DeviceDescription& device_info,
                           const Shape* planned_input) {
  return IsTritonTopKCall(instr, device_info, planned_input) &&
         HasDescendingComparator(instr);
}

}  // namespace gpu
}  // namespace xla
