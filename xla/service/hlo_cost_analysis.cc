/* Copyright 2017 The OpenXLA Authors.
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

#include "xla/service/hlo_cost_analysis.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "tsl/platform/errors.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/window_util.h"

namespace xla {

HloCostAnalysis::HloCostAnalysis(const Options& options) : options_(options) {}
// TODO(mehrdadk): merge all constructors into HloCostAnalysis(const Options&
// options)
HloCostAnalysis::HloCostAnalysis(ShapeSizeFunction shape_size,
                                 const Properties& per_second_rates,
                                 const Properties& min_latencies_seconds)
    : HloCostAnalysis(
          Options{shape_size, per_second_rates, min_latencies_seconds}) {}

absl::Status HloCostAnalysis::Preprocess(const HloInstruction* hlo) {
  const HloComputation* parent = hlo->parent();
  if (parent != nullptr) {
    if (parent->parent() != current_module_) {
      current_module_ = parent->parent();
      subcomputation_properties_.clear();
      active_computation_tracker_ = ComputationVisitTracker{};
    }
    if (active_computation_tracker_.computation == nullptr) {
      if (subcomputation_properties_.contains(parent)) {
        // A direct Accept on an already cached computation signals caller
        // mutation or an explicit re-evaluation, so drop cached totals.
        subcomputation_properties_.clear();
      }
      active_computation_tracker_.computation = parent;
      active_computation_tracker_.visited_instruction_count = 0;
      active_computation_tracker_.properties_sum = Properties();
      active_computation_tracker_.valid = true;
    } else if (active_computation_tracker_.computation != parent) {
      active_computation_tracker_.valid = false;
    }
  }

  // Set current instruction cost values to reasonable default values. Each
  // handler can overwrite these values. In Postprocess, these values are
  // accumulated and written to the per-instruction maps.
  current_properties_ = Properties();
  current_should_compute_bottleneck_time_ = true;

  // The default number of bytes accessed for an instruction is the sum of the
  // sizes of the inputs and outputs. The default ShapeUtil::ByteSizeOf does not
  // handle opaque types.
  float bytes_accessed = 0;
  ShapeUtil::ForEachLeafShape(
      hlo->shape(), [&](const Shape& sub_shape, const ShapeIndex& index) {
        bytes_accessed += GetShapeSize(sub_shape);
      });
  current_properties_.set_output_bytes_accessed(bytes_accessed);
  for (int64_t i = 0; i < hlo->operand_count(); ++i) {
    const HloInstruction* operand = hlo->operand(i);
    auto [operand_shape_size_it, inserted] =
        instruction_shape_size_cache_.insert({operand, 0});
    if (inserted) {
      operand_shape_size_it->second = GetShapeSize(operand->shape());
    }
    bytes_accessed += operand_shape_size_it->second;
    current_properties_.set_operand_bytes_accessed(
        i, operand_shape_size_it->second);
    current_properties_.set_operand_utilization(i, 1.0);
  }
  current_properties_[kBytesAccessedKey] = bytes_accessed;

  return absl::OkStatus();
}

absl::Status HloCostAnalysis::Postprocess(const HloInstruction* hlo) {
  if (current_should_compute_bottleneck_time_) {
    // Compute the time as the time of the bottleneck, i.e. the slowest property
    // given the per-second rate of each property.
    current_properties_[kOptimalSecondsKey] =
        current_properties_.ComputeBottleneckTime(
            options_.per_second_rates, options_.min_latencies_seconds);
  }

  const bool track_active =
      active_computation_tracker_.valid &&
      active_computation_tracker_.computation != nullptr &&
      hlo->parent() == active_computation_tracker_.computation;
  properties_sum_.Add(current_properties_);
  if (track_active) {
    active_computation_tracker_.properties_sum.Add(current_properties_);
    ++active_computation_tracker_.visited_instruction_count;
  }

  // Move current_properties_ into hlo_properties_ and reset
  // current_properties_.
  auto [it_ignored, inserted] =
      hlo_properties_.emplace(hlo, std::move(current_properties_));
  current_properties_ = Properties();
  TF_RET_CHECK(inserted) << hlo->name() << " already exists in hlo_properties_";

  return absl::OkStatus();
}

absl::Status HloCostAnalysis::RemoveInstruction(
    const HloInstruction* instruction) {
  // Subtract the previously calculated properties of the instruction
  // from HLO graph's total properties_sum_ if instruction was analyzed before.
  auto it = hlo_properties_.find(instruction);
  if (it != hlo_properties_.end()) {
    properties_sum_.Subtract(it->second);
    current_properties_ = std::move(it->second);
    hlo_properties_.erase(it);
  }
  instruction_shape_size_cache_.erase(instruction);
  subcomputation_properties_.clear();
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::RevisitInstruction(
    const HloInstruction* instruction) {
  ABSL_RETURN_IF_ERROR(RemoveInstruction(instruction));
  // Isolate single instruction revisits from active_computation_tracker_ so
  // they do not leave an incomplete computation tracker behind.
  ComputationVisitTracker saved_tracker =
      std::move(active_computation_tracker_);
  active_computation_tracker_ = ComputationVisitTracker{};
  absl::Cleanup restore_tracker = [this, &saved_tracker] {
    active_computation_tracker_ = std::move(saved_tracker);
  };
  // Now do Preprocess() -> Visit() -> Postprocess() for the instruction same
  // way it is done during the complete analysis.
  ABSL_RETURN_IF_ERROR(Preprocess(instruction));
  ABSL_RETURN_IF_ERROR(instruction->Visit(this));
  ABSL_RETURN_IF_ERROR(Postprocess(instruction));
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleElementwiseOp(
    const HloInstruction* hlo_instruction) {
  const auto& shape = hlo_instruction->shape();
  // For element-wise operations, the number of computations is the same as the
  // number of elements in the output shape.
  auto computation_count = ShapeUtil::ElementsIn(shape);
  auto opcode = hlo_instruction->opcode();
  // We treat transcendental operations separately since one transcendental
  // operation can correspond to several floating point ops.
  // kLogistic is included in "trascendental" as it is implemented using
  // trascendental ops (tanh or exp).
  if (
      // clang-format off
      // go/keep-sorted start
      opcode == HloOpcode::kAcos ||
      opcode == HloOpcode::kAcosh ||
      opcode == HloOpcode::kAsin ||
      opcode == HloOpcode::kAsinh ||
      opcode == HloOpcode::kAtan2 ||
      opcode == HloOpcode::kAtanh ||
      opcode == HloOpcode::kCbrt ||
      opcode == HloOpcode::kCos ||
      opcode == HloOpcode::kCosh ||
      opcode == HloOpcode::kErf ||
      opcode == HloOpcode::kExp ||
      opcode == HloOpcode::kExp2 ||
      opcode == HloOpcode::kExpm1 ||
      opcode == HloOpcode::kLog ||
      opcode == HloOpcode::kLog1p ||
      opcode == HloOpcode::kLog2 ||
      opcode == HloOpcode::kLogistic ||
      opcode == HloOpcode::kPower ||
      opcode == HloOpcode::kRsqrt ||
      opcode == HloOpcode::kSin ||
      opcode == HloOpcode::kSinh ||
      opcode == HloOpcode::kSqrt ||
      opcode == HloOpcode::kTan ||
      opcode == HloOpcode::kTanh
      // go/keep-sorted end
      // clang-format on
  ) {
    current_properties_[kTranscendentalsKey] = computation_count;
  } else if (opcode == HloOpcode::kFma) {
    current_properties_[kFlopsKey] = kFmaFlops * computation_count;
  } else {
    // Note: transcendental operations are considered a separate category from
    // FLOPs.
    current_properties_[kFlopsKey] = computation_count;
  }
  return absl::OkStatus();
}

/*static*/ float HloCostAnalysis::GetPropertyForHlo(
    const HloInstruction& hlo, const PropertyKey& key,
    const HloToProperties& hlo_to_properties) {
  auto it = hlo_to_properties.find(&hlo);
  if (it == hlo_to_properties.end()) {
    return 0.0f;
  }
  return it->second[key];
}

/*static*/ float HloCostAnalysis::GetPropertyForHlo(
    const HloInstruction& hlo, absl::string_view key,
    const HloToProperties& hlo_to_properties) {
  auto it = hlo_to_properties.find(&hlo);
  if (it == hlo_to_properties.end()) {
    return 0.0f;
  }
  return it->second[key];
}

int64_t HloCostAnalysis::GetShapeSize(const Shape& shape) const {
  if (!LayoutUtil::HasLayout(shape)) {
    return 0;
  }
  return options_.shape_size(shape);
}

int64_t HloCostAnalysis::FusionParameterReadBytes(
    const HloInstruction* hlo) const {
  CHECK(hlo->IsFused() && (hlo->opcode() == HloOpcode::kParameter ||
                           hlo->opcode() == HloOpcode::kGetTupleElement));
  auto handle_slice = [this](const HloInstruction* hlo,
                             const HloInstruction* user) -> int64_t {
    return GetShapeSize(user->shape());
  };
  auto handle_dynamic_slice = [this](const HloInstruction* hlo,
                                     const HloInstruction* user,
                                     bool& seen_trivial_user) -> int64_t {
    if (hlo == user->operand(0)) {
      return GetShapeSize(user->shape());
    }
    if (!seen_trivial_user) {
      seen_trivial_user = true;
      return GetShapeSize(hlo->shape());
    }
    return 0;
  };
  auto handle_dynamic_update_slice =
      [this](const HloInstruction* hlo, const HloInstruction* user,
             bool& seen_trivial_user) -> int64_t {
    // Operand 0 is aliased to the output.
    if (hlo != user->operand(0) && !seen_trivial_user) {
      seen_trivial_user = true;
      return GetShapeSize(hlo->shape());
    }
    return 0;
  };
  auto handle_pad = [this](const HloInstruction* hlo, const HloInstruction* pad,
                           bool& seen_trivial_user) -> int64_t {
    if (hlo != pad->operand(0) || pad->IsRoot() || pad->users().empty() ||
        !hlo->shape().is_static()) {
      if (!seen_trivial_user) {
        seen_trivial_user = true;
        return GetShapeSize(hlo->shape());
      }
      return 0;
    }
    int64_t pad_read_bytes = 0;
    const PaddingConfig& config = pad->padding_config();
    const int64_t rank = hlo->shape().dimensions().size();
    const int64_t input_size = GetShapeSize(hlo->shape());
    for (const HloInstruction* pad_user : pad->users()) {
      if (pad_user->opcode() == HloOpcode::kSlice &&
          pad_user->shape().is_static()) {
        Shape read_shape = hlo->shape();
        if (read_shape.has_layout()) {
          read_shape.mutable_layout()->clear_split_configs();
        }
        bool empty_overlap = false;
        for (int64_t d = 0; d < rank; ++d) {
          const int64_t input_dim = hlo->shape().dimensions(d);
          const PaddingConfig::PaddingConfigDimension& dim_cfg =
              config.dimensions(d);
          const int64_t low = dim_cfg.edge_padding_low();
          const int64_t interior = dim_cfg.interior_padding();
          const int64_t interior_span =
              input_dim == 0 ? 0 : (input_dim - 1) * (interior + 1) + 1;
          const int64_t overlap_start =
              std::max<int64_t>(pad_user->slice_starts(d), low);
          const int64_t overlap_limit =
              std::min<int64_t>(pad_user->slice_limits(d), low + interior_span);
          if (overlap_start >= overlap_limit) {
            empty_overlap = true;
            break;
          }
          const int64_t overlap_len = overlap_limit - overlap_start;
          // Upper bound on elements read (ignores stride and interior phase
          // alignment).
          const int64_t read_dim = std::min({
              CeilOfRatio(overlap_len, pad_user->slice_strides(d)),
              CeilOfRatio(overlap_len, interior + 1),
              input_dim,
              pad_user->shape().dimensions(d),
          });
          read_shape.set_dimensions(d, read_dim);
        }
        if (!empty_overlap) {
          pad_read_bytes += std::min({GetShapeSize(read_shape), input_size,
                                      GetShapeSize(pad_user->shape())});
        }
      } else {
        if (!seen_trivial_user) {
          seen_trivial_user = true;
          return input_size;
        }
        return 0;
      }
    }
    return pad_read_bytes;
  };
  int64_t size = 0;
  bool seen_trivial_user = false;
  for (const HloInstruction* user : hlo->users()) {
    switch (user->opcode()) {
      case HloOpcode::kFusion: {
        for (int64_t idx : user->OperandIndices(hlo)) {
          bool nested_seen_trivial_user = false;
          const auto& fusion_users = user->users();
          const HloInstruction* root_instruction =
              user->fused_instructions_computation()->root_instruction();
          // We define the nested fusion as simple if the parameter is the root
          // or feeds directly into the root.
          const bool fusion_is_simple =
              root_instruction->operand_count() == 0 ||
              user->fused_parameter(idx) == root_instruction->operand(0);
          // TODO(b/332998529): deal with nested fusions more generally.
          for (const HloInstruction* fusion_user : fusion_users) {
            if (fusion_is_simple &&
                fusion_user->opcode() == HloOpcode::kSlice) {
              size += handle_slice(user, fusion_user);
            } else if (fusion_is_simple &&
                       fusion_user->opcode() == HloOpcode::kDynamicSlice) {
              size += handle_dynamic_slice(user, fusion_user,
                                           nested_seen_trivial_user);
            } else if (fusion_is_simple && fusion_user->opcode() ==
                                               HloOpcode::kDynamicUpdateSlice) {
              size += handle_dynamic_update_slice(user, fusion_user,
                                                  nested_seen_trivial_user);
            } else if (!nested_seen_trivial_user) {
              nested_seen_trivial_user = true;
              size += FusionParameterReadBytes(user->fused_parameter(idx));
            }
          }
        }
        break;
      }
      case HloOpcode::kSlice:
        size += handle_slice(hlo, user);
        break;
      case HloOpcode::kDynamicSlice:
        size += handle_dynamic_slice(hlo, user, seen_trivial_user);
        break;
      case HloOpcode::kDynamicUpdateSlice:
        size += handle_dynamic_update_slice(hlo, user, seen_trivial_user);
        break;
      case HloOpcode::kPad:
        size += handle_pad(hlo, user, seen_trivial_user);
        break;
      case HloOpcode::kBroadcast:
      case HloOpcode::kReshape:
        size += GetShapeSize(hlo->shape());
        break;
      default:
        // Other instructions reading this parameter are assumed to be able to
        // share the read from memory.
        if (!seen_trivial_user) {
          seen_trivial_user = true;
          size += GetShapeSize(hlo->shape());
        }
    }
  }
  return size;
}

absl::Status HloCostAnalysis::FusionCalculateUtilizations(
    const HloInstruction* fusion) {
  // Default trivial implementation: assume 100% utilization of every fusion
  // instruction.
  for (const HloInstruction* instr :
       fusion->fused_instructions_computation()->instructions()) {
    absl::StatusOr<bool> should_filter =
        ShouldFilterFusionInstruction(fusion, instr);
    if (should_filter.ok() && *should_filter) {
      hlo_properties_[instr][kUtilizationKey] = 0.f;
    } else {
      hlo_properties_[instr][kUtilizationKey] = 1.f;
    }
  }
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleElementwiseUnary(
    const HloInstruction* hlo) {
  return HandleElementwiseOp(hlo);
}

absl::Status HloCostAnalysis::HandleElementwiseBinary(
    const HloInstruction* hlo) {
  return HandleElementwiseOp(hlo);
}

absl::Status HloCostAnalysis::HandleCompare(const HloInstruction* compare) {
  return HandleElementwiseOp(compare);
}

absl::Status HloCostAnalysis::HandleClamp(const HloInstruction* clamp) {
  return HandleElementwiseOp(clamp);
}

absl::Status HloCostAnalysis::HandleFma(const HloInstruction* fma) {
  return HandleElementwiseOp(fma);
}

absl::Status HloCostAnalysis::HandleReducePrecision(const HloInstruction* hlo) {
  return HandleElementwiseOp(hlo);
}

absl::Status HloCostAnalysis::HandleParameter(const HloInstruction*) {
  current_should_compute_bottleneck_time_ = false;
  current_properties_[kBytesAccessedKey] = 0;
  current_properties_.set_output_bytes_accessed(0);
  current_properties_[kOptimalSecondsKey] = 0;
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleConstant(const HloInstruction*) {
  current_should_compute_bottleneck_time_ = false;
  current_properties_[kBytesAccessedKey] = 0;
  current_properties_.set_output_bytes_accessed(0);
  current_properties_[kOptimalSecondsKey] = 0;
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleIota(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleGetTupleElement(
    const HloInstruction* get_tuple_element) {
  // GetTupleElement forwards a pointer and does not touch each element in the
  // output.
  current_should_compute_bottleneck_time_ = false;
  current_properties_[kBytesAccessedKey] = 0;
  current_properties_.set_output_bytes_accessed(0);
  current_properties_.set_operand_bytes_accessed(0, 0);
  current_properties_[kOptimalSecondsKey] = 0;
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleSelect(const HloInstruction* hlo) {
  return HandleElementwiseOp(hlo);
}

absl::Status HloCostAnalysis::HandleReverse(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleShuffle(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleSlice(const HloInstruction* slice) {
  const int64_t output_shape_size = GetShapeSize(slice->shape());

  const int64_t num_input_elements =
      ShapeUtil::ElementsIn(slice->operand(0)->shape());
  const int64_t num_output_elements = ShapeUtil::ElementsIn(slice->shape());

  current_properties_[kBytesAccessedKey] = output_shape_size * 2;
  current_properties_.set_output_bytes_accessed(output_shape_size);
  current_properties_.set_operand_bytes_accessed(0, output_shape_size);
  current_properties_.set_operand_utilization(
      0, 1.0 * num_output_elements / num_input_elements);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleDynamicSlice(
    const HloInstruction* dynamic_slice) {
  const int64_t output_shape_size = GetShapeSize(dynamic_slice->shape());
  const int64_t start_indices_shape_size =
      GetShapeSize(dynamic_slice->operand(1)->shape());

  const int64_t num_input_elements =
      ShapeUtil::ElementsIn(dynamic_slice->operand(0)->shape());
  const int64_t num_output_elements =
      ShapeUtil::ElementsIn(dynamic_slice->shape());

  current_properties_[kBytesAccessedKey] =
      output_shape_size * 2 + start_indices_shape_size;
  current_properties_.set_output_bytes_accessed(output_shape_size);
  current_properties_.set_operand_bytes_accessed(0, output_shape_size);
  current_properties_.set_operand_bytes_accessed(1, start_indices_shape_size);
  current_properties_.set_operand_utilization(
      0, 1.0 * num_output_elements / num_input_elements);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleDynamicUpdateSlice(
    const HloInstruction* dynamic_update_slice) {
  const int64_t update_shape_size =
      GetShapeSize(dynamic_update_slice->operand(1)->shape());
  const int64_t start_indices_shape_size =
      GetShapeSize(dynamic_update_slice->operand(2)->shape());

  const int64_t num_update_elements =
      ShapeUtil::ElementsIn(dynamic_update_slice->operand(1)->shape());
  const int64_t num_output_elements =
      ShapeUtil::ElementsIn(dynamic_update_slice->shape());

  current_properties_[kBytesAccessedKey] =
      update_shape_size * 2 + start_indices_shape_size;
  // Operand 0 aliases with the output.
  current_properties_.set_output_bytes_accessed(update_shape_size);
  current_properties_.set_operand_bytes_accessed(0, 0);
  current_properties_.set_operand_bytes_accessed(1, update_shape_size);
  current_properties_.set_operand_bytes_accessed(2, start_indices_shape_size);
  // Part of operand 0 overwritten by operand 1 is not used by the users
  // of the output of this operation.
  current_properties_.set_operand_utilization(
      0,
      1.0 * (num_output_elements - num_update_elements) / num_output_elements);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleTuple(const HloInstruction* tuple) {
  // The tuple instruction only gathers pointers from inputs (it doesn't iterate
  // through them). The memory touched is then only the size of the output
  // index table of the tuple.

  current_properties_[kBytesAccessedKey] = GetShapeSize(tuple->shape());
  current_properties_.set_output_bytes_accessed(GetShapeSize(tuple->shape()));
  for (int i = 0; i < tuple->operand_count(); ++i) {
    current_properties_.set_operand_bytes_accessed(i, 0);
  }
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleConcatenate(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleConvert(const HloInstruction* convert) {
  return HandleElementwiseOp(convert);
}

absl::Status HloCostAnalysis::HandleCopy(const HloInstruction*) {
  return absl::OkStatus();
}

/* static */
int64_t HloCostAnalysis::GetDotFlops(const Shape& lhs_shape,
                                     const Shape& result_shape,
                                     const DotDimensionNumbers& dnums) {
  // Count of elements along the reduction dimensions.
  int64_t reduction_width = 1;
  for (auto dim : dnums.lhs_contracting_dimensions()) {
    reduction_width *= lhs_shape.dimensions(dim);
  }
  // Each output element requires reduction_width FMA operations.
  return kFmaFlops * ShapeUtil::ElementsIn(result_shape) * reduction_width;
}

absl::Status HloCostAnalysis::HandleDot(const HloInstruction* dot) {
  current_properties_[kFlopsKey] = GetDotFlops(
      dot->operand(0)->shape(), dot->shape(), dot->dot_dimension_numbers());
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleRaggedDot(
    const HloInstruction* ragged_dot) {
  RaggedDotDimensionNumbers ragged_dnum =
      ragged_dot->ragged_dot_dimension_numbers();
  Shape result_shape = ragged_dot->shape();

  // Get a new output shape with the group dimension(s) removed.
  for (int64_t i = 0; i < ragged_dnum.rhs_group_dimensions_size(); ++i) {
    result_shape = ShapeUtil::DeleteDimension(i, result_shape);
  }

  current_properties_[kFlopsKey] =
      GetDotFlops(ragged_dot->operand(0)->shape(), result_shape,
                  ragged_dnum.dot_dimension_numbers());
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleScaledDot(const HloInstruction* dot) {
  current_properties_[kFlopsKey] = GetDotFlops(
      dot->operand(0)->shape(), dot->shape(), dot->dot_dimension_numbers());
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleDotGeneral(const HloInstruction* dot) {
  // TODO: b/581447764 - Account for sparsity and block scaling. With a sparse
  // lhs this counts the compressed contracting size, with a sparse rhs the
  // dense one.
  current_properties_[kFlopsKey] = GetDotFlops(
      dot->operand(0)->shape(), dot->shape(), dot->dot_dimension_numbers());
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleInfeed(const HloInstruction* infeed) {
  // Count nested infeed output tuples.
  int64_t size = 0;
  ShapeUtil::ForEachLeafShape(
      infeed->shape(), [&](const Shape& sub_shape, const ShapeIndex& index) {
        size += GetShapeSize(sub_shape);
        current_properties_.set_output_bytes_accessed(index,
                                                      GetShapeSize(sub_shape));
      });
  current_properties_.set_output_bytes_accessed(size);
  current_properties_[kBytesAccessedKey] = size;
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleOutfeed(const HloInstruction* outfeed) {
  // Count nested outfeed operand tuples.
  current_properties_[kBytesAccessedKey] = 0;
  for (int64_t i = 0; i < outfeed->operand_count(); ++i) {
    const HloInstruction* operand = outfeed->operand(i);
    int64_t size = 0;

    ShapeUtil::ForEachLeafShape(
        operand->shape(), [&](const Shape& sub_shape, const ShapeIndex& index) {
          size += GetShapeSize(sub_shape);
          current_properties_.set_operand_bytes_accessed(
              i, index, GetShapeSize(sub_shape));
        });

    current_properties_.set_operand_bytes_accessed(i, size);
    current_properties_[kBytesAccessedKey] += size;
  }
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleMap(const HloInstruction* map) {
  // Compute properties of the mapped function.
  ABSL_ASSIGN_OR_RETURN(const Properties sub_properties,
                        ProcessSubcomputation(map->to_apply()));

  // Compute the cost of all elements for this Map operation.
  const int64_t element_count = ShapeUtil::ElementsIn(map->shape());
  CopySubcomputationProperties(sub_properties, element_count,
                               /*accumulate=*/false);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleReduce(const HloInstruction* reduce) {
  HloComputation* function = reduce->to_apply();
  // Compute the cost of the user function.
  ABSL_ASSIGN_OR_RETURN(const Properties sub_properties,
                        ProcessSubcomputation(function));

  // Compute the cost of all elements for this Reduce operation.
  // This counts the number of times the reduction function is applied, so it
  // does not need to be multiplied by the number of input tensors - that's
  // already "priced in" by the sub-computation doing more work.
  auto arg = reduce->operand(0);
  auto output_shape = reduce->shape().IsArray()
                          ? reduce->shape()
                          : reduce->shape().tuple_shapes(0);
  int64_t reduction_count =
      ShapeUtil::ElementsIn(arg->shape()) - ShapeUtil::ElementsIn(output_shape);
  CopySubcomputationProperties(sub_properties, reduction_count,
                               /*accumulate=*/false);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleScan(const HloInstruction* scan) {
  HloComputation* function = scan->to_apply();
  // Compute the cost of the user function.
  ABSL_ASSIGN_OR_RETURN(const Properties sub_properties,
                        ProcessSubcomputation(function));

  // Compute the cost of all elements for this Scan operation.
  auto input = scan->operand(1);
  int64_t element_count = ShapeUtil::ElementsIn(input->shape());
  CopySubcomputationProperties(sub_properties, element_count,
                               /*accumulate=*/false);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleReduceWindow(
    const HloInstruction* reduce_window) {
  const Window& window = reduce_window->window();
  auto function = reduce_window->to_apply();
  // Compute the properties of the reduction function.
  ABSL_ASSIGN_OR_RETURN(Properties sub_properties,
                        ProcessSubcomputation(function));

  // Compute the cost of all elements for this ReduceWindow operation. For each
  // output element there are window_size - 1 reductions to perform.
  int64_t window_element_count = 1;
  for (const auto& dimension : window.dimensions()) {
    window_element_count *= dimension.size();
  }

  const int64_t input_element_count =
      ShapeUtil::ElementsIn(reduce_window->operand(0)->shape());
  const int64_t output_element_count =
      ShapeUtil::ElementsIn(reduce_window->shape().IsArray()
                                ? reduce_window->shape()
                                : reduce_window->shape().tuple_shapes(0));
  int64_t reduction_count = (window_element_count - 1) * output_element_count;

  // To report FLOPs correctly, identify a reduce window that represents
  // a reduce followed by a broadcast of a single dimension, and update the
  // reduction_count appropriately.
  bool optimized_rw = false;
  int64_t logical_reduction_dim = -1;
  int64_t num_reduction_dimensions = absl::c_count_if(
      window.dimensions(),
      [](const WindowDimension& dim) { return (dim.size() != 1); });
  int64_t num_padded_dimensions =
      absl::c_count_if(window.dimensions(), [](const WindowDimension& dim) {
        return (dim.padding_low() != 0 || dim.padding_high() != 0);
      });
  if (num_reduction_dimensions == 1 && num_padded_dimensions == 1 &&
      reduce_window->shape().IsArray()) {
    // Determine the reduction dimension that is broadcasted back to the full
    // span, if such a dimension exists. To do so, two checks are needed: (a) if
    // the pad_low and pad_high are one less than the dimension span, and (b)
    // the reduction window size is one less than twice the dimension span.
    auto reduction_dim =
        absl::c_find_if(window.dimensions(), [](const WindowDimension& dim) {
          return (dim.size() != 1 && dim.padding_low() != 0 &&
                  dim.padding_high() != 0 &&
                  dim.padding_low() == dim.padding_high() &&
                  dim.size() == 2 * dim.padding_low() + 1);
        });
    if (reduction_dim != window.dimensions().end()) {
      logical_reduction_dim = reduction_dim - window.dimensions().begin();
      optimized_rw =
          reduction_dim->padding_low() ==
          reduce_window->shape().dimensions(logical_reduction_dim) - 1;
    }
  }

  if (optimized_rw) {
    window_element_count =
        reduce_window->shape().dimensions(logical_reduction_dim);
    reduction_count = (output_element_count / window_element_count) +
                      (window_element_count - 1);
    VLOG(3) << "Reduction count: " << reduction_count
            << " reported for reduce-window:\n"
            << reduce_window->ToString();
  }
  if (options_.count_multiple_input_accesses) {
    current_properties_.set_operand_utilization(0, 1.0 * output_element_count *
                                                       window_element_count /
                                                       input_element_count);
    current_properties_.set_operand_bytes_accessed(
        0, output_element_count * window_element_count *
               ShapeUtil::ByteSizeOfPrimitiveType(
                   reduce_window->operand(0)->shape().element_type()));
  }

  CopySubcomputationProperties(sub_properties, reduction_count,
                               /*accumulate=*/false);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleSelectAndScatter(
    const HloInstruction* instruction) {
  // Compute the properties of the select and scatter function.
  // Compute the properties of the reduction function.
  ABSL_ASSIGN_OR_RETURN(Properties select_properties,
                        ProcessSubcomputation(instruction->select()));
  ABSL_ASSIGN_OR_RETURN(Properties scatter_properties,
                        ProcessSubcomputation(instruction->scatter()));

  // Compute the cost of all elements for this operation. For each scatter
  // source element there are window_size - 1 select computations to perform and
  // 1 scatter computation to perform.
  const auto source = instruction->operand(1);
  const auto source_element_count = ShapeUtil::ElementsIn(source->shape());
  int64_t window_element_count = 1;
  for (const auto& dimension : instruction->window().dimensions()) {
    window_element_count *= dimension.size();
  }
  const int64_t select_count =
      source_element_count * (window_element_count - 1);
  CopySubcomputationProperties(select_properties, select_count,
                               /*accumulate=*/true);
  CopySubcomputationProperties(scatter_properties, source_element_count,
                               /*accumulate=*/true);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleBitcast(const HloInstruction*) {
  // A bitcast does no computation and touches no memory.
  current_properties_[kBytesAccessedKey] = 0;
  current_properties_.set_output_bytes_accessed(0);
  current_properties_.set_operand_bytes_accessed(0, 0);
  current_properties_[kOptimalSecondsKey] = 0;
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleBroadcast(const HloInstruction* broadcast) {
  if (options_.count_multiple_input_accesses) {
    current_properties_.set_operand_bytes_accessed(
        0, GetShapeSize(broadcast->shape()));
    current_properties_.set_operand_utilization(
        0, 1.0 * ShapeUtil::ElementsIn(broadcast->shape()) /
               ShapeUtil::ElementsIn(broadcast->operand(0)->shape()));
  }
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandlePad(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleAsyncStart(
    const HloInstruction* async_start) {
  ABSL_ASSIGN_OR_RETURN(
      current_properties_,
      ProcessSubcomputation(async_start->called_computations()[0]));
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleAsyncUpdate(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleAsyncDone(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleCopyStart(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleCopyDone(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleSend(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleSendDone(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleRecv(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleRecvDone(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleReshape(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleDynamicReshape(const HloInstruction*) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleBatchNormTraining(const HloInstruction*) {
  // TODO(b/62294698): Implement cost analysis for batch-norm-training.
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleBatchNormInference(const HloInstruction*) {
  // TODO(b/62294698): Implement cost analysis for batch-norm-inference.
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleBatchNormGrad(const HloInstruction*) {
  // TODO(b/62294698): Implement cost analysis for batch-norm-grad.
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleTranspose(const HloInstruction* transpose) {
  if (transpose->IsEffectiveBitcast()) {
    return HandleBitcast(transpose);
  }
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleAfterAll(const HloInstruction* token) {
  // This instruction is used to enforce ordering at compile time. No code is
  // emitted.
  current_should_compute_bottleneck_time_ = false;
  current_properties_[kBytesAccessedKey] = 0;
  current_properties_.set_output_bytes_accessed(0);
  for (int i = 0; i < token->operand_count(); ++i) {
    current_properties_.set_operand_bytes_accessed(i, 0);
  }
  current_properties_[kOptimalSecondsKey] = 0;
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleAddDependency(
    const HloInstruction* add_dependency) {
  // This instruction is used to enforce ordering at compile time. No code is
  // emitted.
  current_should_compute_bottleneck_time_ = false;
  current_properties_[kBytesAccessedKey] = 0;
  current_properties_.set_output_bytes_accessed(0);
  for (int i = 0; i < add_dependency->operand_count(); ++i) {
    current_properties_.set_operand_bytes_accessed(i, 0);
  }
  current_properties_[kOptimalSecondsKey] = 0;
  return absl::OkStatus();
}

int64_t HloCostAnalysis::GetConvolutionFlops(
    const HloInstruction* convolution) {
  auto lhs = convolution->operand(0);
  auto rhs = convolution->operand(1);
  const Shape& lhs_shape = lhs->shape();
  const Shape& rhs_shape = rhs->shape();
  const Shape& result_shape = convolution->shape();

  return GetConvolutionFlops(convolution, lhs_shape, rhs_shape, result_shape);
}

/* static */
int64_t HloCostAnalysis::GetConvolutionFlops(const HloInstruction* convolution,
                                             const Shape& lhs_shape,
                                             const Shape& rhs_shape,
                                             const Shape& result_shape) {
  Window window = convolution->window();
  const auto& dnums = convolution->convolution_dimension_numbers();
  const int64_t input_batch_dim = dnums.input_batch_dimension();
  const int64_t input_feature_dim = dnums.input_feature_dimension();
  const int64_t output_feature_dim = dnums.output_feature_dimension();
  const int64_t input_feature =
      ShapeUtil::GetDimension(lhs_shape, input_feature_dim);
  const int64_t output_feature =
      ShapeUtil::GetDimension(result_shape, output_feature_dim);
  const int64_t batch = ShapeUtil::GetDimension(lhs_shape, input_batch_dim);

  DimensionVector kernel_limits;
  DimensionVector output_limits;
  DimensionVector input_limits;
  if (window.dimensions().empty()) {
    window = window_util::MakeWindow({1});
    kernel_limits.push_back(1);
    output_limits.push_back(1);
    input_limits.push_back(1);
  } else {
    for (int64_t spatial_dimension = 0;
         spatial_dimension < window.dimensions_size(); ++spatial_dimension) {
      // Spatial dimension number for kernel (rhs).
      const int64_t kernel_spatial_dim =
          dnums.kernel_spatial_dimensions(spatial_dimension);
      const int64_t kernel_limit = rhs_shape.dimensions(kernel_spatial_dim);
      kernel_limits.push_back(kernel_limit);

      // Spatial dimension number for output.
      const int64_t output_spatial_dim =
          dnums.output_spatial_dimensions(spatial_dimension);
      const int64_t output_limit = result_shape.dimensions(output_spatial_dim);
      output_limits.push_back(output_limit);

      // Spatial dimension number for input (lhs).
      const int64_t input_spatial_dim =
          dnums.input_spatial_dimensions(spatial_dimension);
      const int64_t input_limit = lhs_shape.dimensions(input_spatial_dim);
      input_limits.push_back(input_limit);
    }
  }

  DimensionVector valid_position_counts;

  // Loop over each spatial dimension.
  for (int64_t spatial_dimension = 0;
       spatial_dimension < window.dimensions_size(); ++spatial_dimension) {
    const auto& window_dim = window.dimensions(spatial_dimension);
    // These two conditions will create an N^2 iteration pattern with only N
    // valid elements. This is a performance optimization and produces the same
    // result as the whole loop.
    if (input_limits[spatial_dimension] == output_limits[spatial_dimension] &&
        kernel_limits[spatial_dimension] == output_limits[spatial_dimension] &&
        input_limits[spatial_dimension] == window_dim.base_dilation() &&
        window_dim.window_dilation() == 1 &&
        std::max<int64_t>(1, input_limits[spatial_dimension] - 1) ==
            window_dim.stride() &&
        window_dim.padding_low() == 0 && window_dim.padding_high() == 0) {
      valid_position_counts.push_back(input_limits[spatial_dimension]);
      continue;
    }

    if (input_limits[spatial_dimension] == 1 &&
        kernel_limits[spatial_dimension] == output_limits[spatial_dimension] &&
        window_dim.window_dilation() == 1 && window_dim.base_dilation() == 1 &&
        window_dim.stride() == 1 &&
        window_dim.padding_high() == output_limits[spatial_dimension] - 1 &&
        window_dim.padding_low() == output_limits[spatial_dimension] - 1) {
      valid_position_counts.push_back(output_limits[spatial_dimension]);
      continue;
    }

    int64_t valid_position_count = 0;
    // Loop over each point in the kernel.
    for (int64_t kernel_idx = 0; kernel_idx < kernel_limits[spatial_dimension];
         ++kernel_idx) {
      // Skip loop for trivial stride() and base_dilation()
      if (window_dim.stride() == 1 && window_dim.base_dilation() == 1) {
        const int64_t undilated_index_base =
            window_dim.padding_low() -
            kernel_idx * window_dim.window_dilation();
        valid_position_count += std::max<int64_t>(
            std::min<int64_t>(
                input_limits[spatial_dimension] + undilated_index_base,
                output_limits[spatial_dimension]) -
                std::max<int64_t>(undilated_index_base, int64_t{0}),
            int64_t{0});
        continue;
      }
      // Loop over each point in the output.
      for (int64_t output_idx = 0;
           output_idx < output_limits[spatial_dimension]; ++output_idx) {
        // Calculate lhs (input) index without taking base dilation into
        // account.
        const int64_t undilated_index =
            output_idx * window_dim.stride() - window_dim.padding_low() +
            kernel_idx * window_dim.window_dilation();

        // Calculate the actual lhs (input) index after dilation. Avoid the
        // division as an optimization.
        const int64_t lhs_spatial_index =
            window_dim.base_dilation() > 1
                ? undilated_index / window_dim.base_dilation()
                : undilated_index;

        // Skip if the lhs (input) index is to be dilated.
        if (undilated_index != lhs_spatial_index * window_dim.base_dilation()) {
          continue;
        }

        // Skip if input index is not in bound.
        if (lhs_spatial_index < 0 ||
            lhs_spatial_index >= input_limits[spatial_dimension]) {
          continue;
        }

        valid_position_count += 1;
      }
    }
    valid_position_counts.push_back(valid_position_count);
  }

  const int64_t fma_count =
      (input_feature / convolution->feature_group_count()) * output_feature *
      (batch / convolution->batch_group_count()) *
      Product(valid_position_counts);
  return fma_count * kFmaFlops;
}

absl::Status HloCostAnalysis::HandleConvolution(
    const HloInstruction* convolution) {
  current_properties_[kFlopsKey] = GetConvolutionFlops(convolution);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleFft(const HloInstruction* fft) {
  auto real_shape =
      fft->operand(0)->shape().IsTuple()
          ? ShapeUtil::GetTupleElementShape(fft->operand(0)->shape(), 0)
          : fft->operand(0)->shape();
  constexpr int kFmaPerComplexMul = 4;
  int64_t log_factors = 1;
  for (int64_t dim : fft->fft_length()) {
    log_factors *= Log2Floor<uint64_t>(dim);
  }
  current_properties_[kFlopsKey] = kFmaFlops * kFmaPerComplexMul * log_factors *
                                   ShapeUtil::ElementsIn(real_shape);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleTriangularSolve(const HloInstruction* hlo) {
  // Half of operand 0 is read.
  float bytes_accessed = GetShapeSize(hlo->shape());
  current_properties_.set_output_bytes_accessed(GetShapeSize(hlo->shape()));
  bytes_accessed += GetShapeSize(hlo->operand(0)->shape()) / 2.0f;
  current_properties_.set_operand_bytes_accessed(
      0, GetShapeSize(hlo->operand(0)->shape()) / 2.0f);
  bytes_accessed += GetShapeSize(hlo->operand(1)->shape());
  current_properties_.set_operand_bytes_accessed(
      0, GetShapeSize(hlo->operand(1)->shape()));
  current_properties_[kBytesAccessedKey] = bytes_accessed;

  const Shape& a_shape = hlo->operand(0)->shape();
  const Shape& b_shape = hlo->operand(1)->shape();
  // Estimate as batch * mn^2 / 2 flops.
  int64_t elems =
      a_shape.dimensions(static_cast<int64_t>(a_shape.dimensions().size()) - 1);
  elems *= ShapeUtil::ElementsIn(b_shape);
  current_properties_[kFlopsKey] = kFmaFlops * elems;
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleCholesky(const HloInstruction* hlo) {
  // Half of operand 0 is read and half of the output will be written.
  float bytes_accessed = GetShapeSize(hlo->operand(0)->shape()) / 2.0f;
  current_properties_.set_output_bytes_accessed(
      GetShapeSize(hlo->operand(0)->shape()) / 2.0f);
  bytes_accessed += GetShapeSize(hlo->operand(0)->shape()) / 2.0f;
  current_properties_.set_operand_bytes_accessed(
      0, GetShapeSize(hlo->operand(0)->shape()) / 2.0f);
  current_properties_[kBytesAccessedKey] = bytes_accessed;

  const Shape& a_shape = hlo->operand(0)->shape();
  // Estimate as batch * n^3 / 3 flops.
  int64_t elems =
      a_shape.dimensions(static_cast<int64_t>(a_shape.dimensions().size()) - 1);
  elems *= ShapeUtil::ElementsIn(a_shape);
  current_properties_[kFlopsKey] = elems / 3;
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleOptimizationBarrier(
    const HloInstruction* /*hlo*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleAllGather(const HloInstruction* /*hlo*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleAllGatherStart(const HloInstruction* hlo) {
  return HandleAllGather(hlo);
}

absl::Status HloCostAnalysis::HandleAllGatherDone(
    const HloInstruction* /*hlo*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleAllReduce(const HloInstruction* crs) {
  // We assume 2 replicas, so that each output element is the sum of two input
  // elements.
  //
  // TODO(b/33004697): Compute correct cost here, taking the actual number of
  // replicas into account.
  double flops = 0.0;
  int64_t output_bytes_accessed = 0;
  ShapeUtil::ForEachSubshape(
      crs->shape(), [&](const Shape& subshape, const ShapeIndex&) {
        if (subshape.IsArray()) {
          flops += ShapeUtil::ElementsIn(subshape);
          output_bytes_accessed += GetShapeSize(subshape);
        }
      });
  int64_t bytes_accessed = output_bytes_accessed;
  for (const HloInstruction* operand : crs->operands()) {
    bytes_accessed += GetShapeSize(operand->shape());
  }
  current_properties_[kFlopsKey] = flops;
  current_properties_.set_output_bytes_accessed(output_bytes_accessed);
  current_properties_[kBytesAccessedKey] = bytes_accessed;
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleReduceScatter(const HloInstruction* hlo) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleAllReduceStart(const HloInstruction* hlo) {
  return HandleAllReduce(hlo);
}

absl::Status HloCostAnalysis::HandleAllReduceDone(
    const HloInstruction* /*hlo*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleAllToAll(const HloInstruction* hlo) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleRaggedAllToAll(const HloInstruction* hlo) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleCollectiveBroadcast(
    const HloInstruction* /*hlo*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleCollectiveReduce(
    const HloInstruction* /*hlo*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleCollectivePermute(
    const HloInstruction* /*hlo*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleCollectivePermuteStart(
    const HloInstruction* /*hlo*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleCollectivePermuteDone(
    const HloInstruction* /*hlo*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandlePartitionId(const HloInstruction* /*hlo*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleReplicaId(const HloInstruction* /*hlo*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleRng(const HloInstruction* random) {
  // TODO(b/26346211): Implement better estimates for the RNG cost, since the
  // cost changes with the implementation and the distribution. For now, assume
  // the cost of each RNG is same as a transcendental operation.
  current_properties_[kTranscendentalsKey] =
      ShapeUtil::ElementsIn(random->shape());
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleRngBitGenerator(
    const HloInstruction* random) {
  // TODO(b/26346211): Implement better estimates for the RNG cost, since the
  // cost changes with the implementation and the distribution. For now, assume
  // the cost of each RNG is same as a transcendental operation.
  current_properties_[kTranscendentalsKey] =
      ShapeUtil::ElementsInRecursive(random->shape());
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleRngGetAndUpdateState(
    const HloInstruction* random) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::FusionProcessOutputBytesAccessed(
    const HloInstruction* fusion) {
  // Fusion nodes that produce a tuple also produce the entries in the tuple.
  // Ignore the memory accessed inside fused ops, since fusion is supposed to
  // prevent intermediate data from touching slow memory.
  ShapeUtil::ForEachSubshape(
      fusion->shape(),
      [this, fusion](const Shape& subshape, const ShapeIndex& shape_index) {
        if (!subshape.IsArray()) {
          return;
        }

        const HloInstruction* root = fusion->fused_expression_root();

        auto further_examine_index =
            shape_index.size() == 1 && root->opcode() == HloOpcode::kTuple;
        if (further_examine_index) {
          auto status_or_filter =
              ShouldFilterFusionOutputIndex(fusion, shape_index);
          if (status_or_filter.ok() && *status_or_filter) {
            current_properties_.set_output_bytes_accessed(shape_index, 0);
            hlo_properties_[root->operand(shape_index[0])]
                           [GetOperandUtilizationKey(0)] = 0;
            return;
          }
        }
        if (further_examine_index) {
          root = root->operand(shape_index[0]);
        }

        if (root->opcode() == HloOpcode::kDynamicUpdateSlice) {
          int64_t size = GetShapeSize(root->operand(1)->shape());
          current_properties_[kBytesAccessedKey] += size;
          current_properties_.set_output_bytes_accessed(shape_index, size);
          hlo_properties_[root][GetOperandUtilizationKey(0)] = 0;
          return;
        }

        current_properties_[kBytesAccessedKey] += GetShapeSize(subshape);
        current_properties_.set_output_bytes_accessed(shape_index,
                                                      GetShapeSize(subshape));
      });

  if (fusion->shape().IsTuple()) {
    // Propagate and accumulate the output tuple bytes from the tuple subshapes.
    // This ensures we have the correct output bytes accessed for the shape
    // index
    // {}.
    std::function<absl::StatusOr<float>(const Shape&, const ShapeIndex&)>
        propagate_output_size_to_parent;
    propagate_output_size_to_parent =
        [&](const Shape& shape,
            const ShapeIndex& shape_index) -> absl::StatusOr<float> {
      float bytes_accessed =
          current_properties_.output_bytes_accessed(shape_index);
      if (bytes_accessed != 0) {
        return bytes_accessed;
      }
      if (!shape.IsTuple()) {
        return bytes_accessed;
      }
      for (int i = 0; i < shape.tuple_shapes().size(); ++i) {
        const Shape& subshape = shape.tuple_shapes(i);
        if (!subshape.IsTuple()) {
          absl::StatusOr<bool> should_filter =
              ShouldFilterFusionOutputIndex(fusion, {i});
          if (should_filter.ok() && *should_filter) {
            continue;
          }
        }
        ShapeIndex subshape_index(shape_index);
        subshape_index.push_back(i);
        ABSL_ASSIGN_OR_RETURN(float sub_bytes, propagate_output_size_to_parent(
                                                   subshape, subshape_index));
        bytes_accessed += sub_bytes;
      }
      current_properties_.set_output_bytes_accessed(shape_index,
                                                    bytes_accessed);
      return bytes_accessed;
    };
    current_properties_.set_output_bytes_accessed(0);
    ABSL_RETURN_IF_ERROR(
        propagate_output_size_to_parent(fusion->shape(), {}).status());
  }
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::FusionProcessOperandBytesRead(
    const HloInstruction* fusion) {
  for (int64_t i = 0; i < fusion->fused_parameters().size(); ++i) {
    const HloInstruction* operand = fusion->fused_parameter(i);
    int64_t operand_size = 0;
    if (!operand->shape().IsTuple()) {
      absl::StatusOr<bool> should_filter = ShouldFilterFusionInput(fusion, i);
      if (should_filter.ok() && *should_filter) {
        current_properties_.set_operand_bytes_accessed(i, operand_size);
        current_properties_.set_operand_utilization(
            i, hlo_properties_[operand][kUtilizationKey]);
        continue;
      }
    }
    if (!operand->shape().IsTuple()) {
      operand_size = FusionParameterReadBytes(operand);
    } else {
      // If the fusion parameter is a tuple type, find the gte for the leaf
      // shape and calculate the bytes accessed for those array types.
      ShapeUtil::ForEachLeafShape(
          operand->shape(),
          [&](const Shape& /*sub_shape*/, const ShapeIndex& index) {
            const HloInstruction* gte = operand;
            for (int64_t sub_index : index) {
              for (const HloInstruction* user : gte->users()) {
                if (user->opcode() == HloOpcode::kGetTupleElement &&
                    user->tuple_index() == sub_index) {
                  gte = user;
                  break;
                }
              }
            }
            int64_t size = FusionParameterReadBytes(gte);
            operand_size += size;
            current_properties_.set_operand_bytes_accessed(i, index, size);
          });
    }
    current_properties_[kBytesAccessedKey] += operand_size;
    current_properties_.set_operand_bytes_accessed(i, operand_size);
    current_properties_.set_operand_utilization(
        i, hlo_properties_[operand][kUtilizationKey]);
  }
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::FusionCountConstantsMemoryAccess(
    const HloInstruction* fusion) {
  // Count memory access to all large constants.
  for (const HloInstruction* instr :
       fusion->fused_instructions_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kConstant &&
        ShapeUtil::ElementsIn(instr->shape()) >
            immediate_constant_max_elements()) {
      float utilization = hlo_properties_[instr][kUtilizationKey];
      if (!options_.count_multiple_input_accesses) {
        utilization = fmin(utilization, 1.0);
      }
      current_properties_[kBytesAccessedKey] +=
          GetShapeSize(instr->shape()) * utilization;
    }
  }
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleFusion(const HloInstruction* fusion) {
  VLOG(8) << "Processing fusion " << fusion->ToString();

  if (fusion->IsCustomFusion()) {
    for (const HloInstruction* hlo :
         fusion->fused_instructions_computation()->instructions()) {
      if (hlo->opcode() == HloOpcode::kGather) {
        return HandleGather(hlo);
      }
      if (hlo->opcode() == HloOpcode::kScatter) {
        return HandleScatter(hlo);
      }
    }
  }
  ABSL_ASSIGN_OR_RETURN(
      current_properties_,
      ProcessSubcomputation(fusion->fused_instructions_computation()));

  current_properties_[kBytesAccessedKey] = 0;
  ABSL_RETURN_IF_ERROR(FusionProcessOutputBytesAccessed(fusion));
  ABSL_RETURN_IF_ERROR(FusionCalculateUtilizations(fusion));
  ABSL_RETURN_IF_ERROR(FusionCountConstantsMemoryAccess(fusion));
  ABSL_RETURN_IF_ERROR(FusionProcessOperandBytesRead(fusion));

  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleCall(const HloInstruction* call) {
  ABSL_ASSIGN_OR_RETURN(current_properties_,
                        ProcessSubcomputation(call->to_apply()));
  current_should_compute_bottleneck_time_ = false;
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleCustomCall(
    const HloInstruction* custom_call) {
  auto set_properties = [this, custom_call](float value) {
    current_properties_[kOptimalSecondsKey] = value;
    current_properties_[kBytesAccessedKey] = value;
    current_properties_.set_output_bytes_accessed(value);
    for (int i = 0; i < custom_call->operand_count(); ++i) {
      current_properties_.set_operand_bytes_accessed(i, value);
    }
    current_properties_[kFlopsKey] = value;
    current_should_compute_bottleneck_time_ = false;
  };

  // Call markers are transient metadata instructions used by the compiler
  // (e.g., to defer inlining during layout assignment). They have no runtime
  // cost, memory footprint, or execution time.
  if (custom_call->custom_call_target() == kCallMarkerBeforeTarget ||
      custom_call->custom_call_target() == kCallMarkerAfterTarget) {
    set_properties(0.0f);
    return absl::OkStatus();
  }

  // Mark applicable fields as "unknown", since we don't know what this
  // CustomCall does.  This is better than returning an error, which would stop
  // iteration, and therefore would prevent us from getting *any* stats for a
  // computation which contains a CustomCall.
  set_properties(-1.0f);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleSort(const HloInstruction* sort) {
  // This assumes a comparison based N*log(N) algorithm. As for all ops, the
  // actual properties of the op depend on the backend implementation.
  int64_t elements = ShapeUtil::ElementsIn(sort->operand(0)->shape());
  current_properties_[kFlopsKey] = elements * Log2Ceiling<uint64_t>(elements);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleTopK(const HloInstruction* topk) {
  // TODO(cheshire): Cost analysis for TopK.
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleWhile(const HloInstruction* xla_while) {
  // Since the number of iterations of the while node will not always be
  // something that we can statically analyze, we cannot precisely compute the
  // cost of a while node. For now compute the cost of a single iteration.
  ABSL_ASSIGN_OR_RETURN(const Properties body_properties,
                        ProcessSubcomputation(xla_while->while_body()));

  ABSL_ASSIGN_OR_RETURN(const Properties condition_properties,
                        ProcessSubcomputation(xla_while->while_condition()));

  current_properties_ = Properties();
  current_properties_.Add(body_properties);
  current_properties_.Add(condition_properties);
  current_should_compute_bottleneck_time_ = false;

  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleConditional(
    const HloInstruction* conditional) {
  // Compute the cost of the branch computations and take the maximum from those
  // for each property.
  ABSL_ASSIGN_OR_RETURN(
      Properties branch0_computation_properties,
      ProcessSubcomputation(conditional->branch_computation(0)));
  current_properties_ = std::move(branch0_computation_properties);
  for (int j = 1; j < conditional->branch_count(); ++j) {
    ABSL_ASSIGN_OR_RETURN(
        const Properties branch_computation_properties,
        ProcessSubcomputation(conditional->branch_computation(j)));
    current_properties_.TakeMax(branch_computation_properties);
  }
  current_should_compute_bottleneck_time_ = false;

  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleGather(const HloInstruction* gather) {
  // Gather doesn't read the whole input buffer, it's equivalent to a copy the
  // size of the output shape and a read of the gather indices.
  int64_t output_size = GetShapeSize(gather->shape());
  current_properties_[kBytesAccessedKey] =
      output_size * 2 + GetShapeSize(gather->operand(1)->shape());
  current_properties_.set_operand_bytes_accessed(0, output_size);
  current_properties_.set_operand_bytes_accessed(
      1, GetShapeSize(gather->operand(1)->shape()));
  current_properties_.set_operand_utilization(
      0, 1.0 * ShapeUtil::ElementsIn(gather->shape()) /
             ShapeUtil::ElementsIn(gather->operand(0)->shape()));
  current_properties_.set_output_bytes_accessed(output_size);
  // Gather does not issue any flops.
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleScatter(const HloInstruction* hlo) {
  auto* scatter = Cast<HloScatterInstruction>(hlo);
  // Scatter accesses the equivalent of 3N update shapes (input, output, and
  // updates), and the scatter indices.
  int64_t total_update_size = 0;
  for (int i = 0, n = scatter->scatter_operand_count(); i < n; ++i) {
    int64_t update_size = GetShapeSize(scatter->scatter_updates()[i]->shape());
    current_properties_.set_operand_bytes_accessed(i, update_size);
    current_properties_.set_operand_bytes_accessed(n + 1 + i, update_size);
    total_update_size += update_size;
  }
  int64_t scatter_indices_size =
      GetShapeSize(scatter->scatter_indices()->shape());
  current_properties_.set_operand_bytes_accessed(
      scatter->scatter_operand_count(), scatter_indices_size);
  current_properties_[kBytesAccessedKey] =
      total_update_size * 3 + scatter_indices_size;
  current_properties_.set_output_bytes_accessed(total_update_size);
  const int64_t element_count =
      ShapeUtil::ElementsIn(scatter->scatter_updates()[0]->shape());
  ABSL_ASSIGN_OR_RETURN(const Properties sub_properties,
                        ProcessSubcomputation(scatter->to_apply()));
  CopySubcomputationProperties(sub_properties, element_count,
                               /*accumulate=*/false);
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleGetDimensionSize(
    const HloInstruction* /*get_size*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::HandleSetDimensionSize(
    const HloInstruction* /*set_size*/) {
  return absl::OkStatus();
}

absl::Status HloCostAnalysis::FinishVisit(const HloInstruction* root) {
  const bool completed_full_computation_dfs =
      active_computation_tracker_.valid && root != nullptr &&
      active_computation_tracker_.computation != nullptr &&
      root->parent() == active_computation_tracker_.computation &&
      active_computation_tracker_.visited_instruction_count ==
          active_computation_tracker_.computation->instruction_count();
  if (completed_full_computation_dfs) {
    subcomputation_properties_[active_computation_tracker_.computation] =
        std::move(active_computation_tracker_.properties_sum);
  }
  active_computation_tracker_ = ComputationVisitTracker{};
  return absl::OkStatus();
}

float HloCostAnalysis::flop_count() const { return properties_sum_[kFlopsKey]; }

float HloCostAnalysis::transcendental_count() const {
  return properties_sum_[kTranscendentalsKey];
}

float HloCostAnalysis::bytes_accessed() const {
  return properties_sum_[kBytesAccessedKey];
}

float HloCostAnalysis::optimal_seconds() const {
  return properties_sum_[kOptimalSecondsKey];
}

HloCostAnalysis::Properties HloCostAnalysis::properties(
    const HloInstruction& hlo) const {
  auto it = hlo_properties_.find(&hlo);
  if (it == hlo_properties_.end()) {
    return Properties();
  }
  return it->second;
}

// A very simple implementation of the saturate cast to handle overflow of
// target type.
template <typename T, typename U>
constexpr T saturate_cast(U f) {
  if (std::isnan(f)) {
    return 0;
  }
  if (f >= static_cast<U>(std::numeric_limits<T>::max())) {
    return std::numeric_limits<T>::max();
  }
  if (f <= static_cast<U>(std::numeric_limits<T>::min())) {
    return std::numeric_limits<T>::min();
  }
  return static_cast<T>(f);
}

int64_t HloCostAnalysis::flop_count(const HloInstruction& hlo) const {
  return saturate_cast<int64_t>(
      GetPropertyForHlo(hlo, kFlopsKey, hlo_properties_));
}

int64_t HloCostAnalysis::transcendental_count(const HloInstruction& hlo) const {
  return saturate_cast<int64_t>(
      GetPropertyForHlo(hlo, kTranscendentalsKey, hlo_properties_));
}

int64_t HloCostAnalysis::bytes_accessed(const HloInstruction& hlo) const {
  return saturate_cast<int64_t>(
      GetPropertyForHlo(hlo, kBytesAccessedKey, hlo_properties_));
}

int64_t HloCostAnalysis::operand_bytes_accessed(const HloInstruction& hlo,
                                                int64_t operand_num,
                                                const ShapeIndex& index) const {
  auto it = hlo_properties_.find(&hlo);
  if (it == hlo_properties_.end()) {
    return 0;
  }
  return saturate_cast<int64_t>(
      it->second.operand_bytes_accessed(operand_num, index));
}

float HloCostAnalysis::operand_utilization(const HloInstruction& hlo,
                                           int64_t operand_num,
                                           const ShapeIndex& index) const {
  auto it = hlo_properties_.find(&hlo);
  if (it == hlo_properties_.end()) {
    return 0.0f;
  }
  return it->second.operand_utilization(operand_num, index);
}

int64_t HloCostAnalysis::output_bytes_accessed(const HloInstruction& hlo,
                                               const ShapeIndex& index) const {
  auto it = hlo_properties_.find(&hlo);
  if (it == hlo_properties_.end()) {
    return 0;
  }
  return saturate_cast<int64_t>(it->second.output_bytes_accessed(index));
}

float HloCostAnalysis::optimal_seconds(const HloInstruction& hlo) const {
  return GetPropertyForHlo(hlo, kOptimalSecondsKey, hlo_properties_);
}

int64_t HloCostAnalysis::GetBytesRead(
    const HloInstruction& hlo, std::optional<int64_t> memory_space) const {
  auto it = hlo_properties_.find(&hlo);
  if (it == hlo_properties_.end()) {
    return 0;
  }
  const Properties& props = it->second;
  int64_t bytes_read = 0;
  for (int operand_number = 0; operand_number < hlo.operand_count();
       ++operand_number) {
    const Shape& shape = hlo.operand(operand_number)->shape();
    ShapeUtil::ForEachSubshape(
        shape, [&](const Shape& sub_shape, const ShapeIndex& index) {
          if (ShapeUtil::IsLeafIndex(shape, index)) {
            std::optional<int64_t> index_memory_space;
            if (sub_shape.has_layout()) {
              index_memory_space = sub_shape.layout().memory_space();
            }
            if (!memory_space || memory_space == index_memory_space) {
              bytes_read += saturate_cast<int64_t>(
                  props.operand_bytes_accessed(operand_number, index));
            }
          }
        });
  }
  return bytes_read;
}

int64_t HloCostAnalysis::GetBytesWritten(
    const HloInstruction& hlo, std::optional<int64_t> memory_space) const {
  auto it = hlo_properties_.find(&hlo);
  if (it == hlo_properties_.end()) {
    return 0;
  }
  const Properties& props = it->second;
  int64_t bytes_written = 0;

  ShapeUtil::ForEachLeafShape(
      hlo.shape(), [&](const Shape& sub_shape, const ShapeIndex& index) {
        std::optional<int64_t> index_memory_space;
        if (sub_shape.has_layout()) {
          index_memory_space = sub_shape.layout().memory_space();
        }
        if (!memory_space || memory_space == index_memory_space) {
          bytes_written +=
              saturate_cast<int64_t>(props.output_bytes_accessed(index));
        }
      });

  return bytes_written;
}

class HloCostAnalysis::ScopedTraversalState {
 public:
  explicit ScopedTraversalState(HloCostAnalysis* analysis)
      : analysis_(analysis),
        saved_properties_sum_(std::move(analysis->properties_sum_)),
        saved_current_properties_(std::move(analysis->current_properties_)),
        saved_should_compute_bottleneck_time_(
            analysis->current_should_compute_bottleneck_time_),
        saved_tracker_(std::move(analysis->active_computation_tracker_)) {
    analysis_->properties_sum_ = Properties();
    analysis_->current_properties_ = Properties();
    analysis_->active_computation_tracker_ = ComputationVisitTracker{};
  }

  ScopedTraversalState(const ScopedTraversalState&) = delete;
  ScopedTraversalState& operator=(const ScopedTraversalState&) = delete;

  // Restores the enclosing computation's traversal accumulators after an
  // in place subcomputation Accept() returns (or fails), leaving
  // hlo_properties_ and subcomputation_properties_ populated.
  ~ScopedTraversalState() {
    analysis_->properties_sum_ = std::move(saved_properties_sum_);
    analysis_->current_properties_ = std::move(saved_current_properties_);
    analysis_->current_should_compute_bottleneck_time_ =
        saved_should_compute_bottleneck_time_;
    analysis_->active_computation_tracker_ = std::move(saved_tracker_);
  }

 private:
  HloCostAnalysis* analysis_;
  Properties saved_properties_sum_;
  Properties saved_current_properties_;
  bool saved_should_compute_bottleneck_time_;
  ComputationVisitTracker saved_tracker_;
};

absl::StatusOr<HloCostAnalysis::Properties>
HloCostAnalysis::ProcessSubcomputation(HloComputation* computation) {
  if (computation->parent() == nullptr || computation->unique_id() < 0 ||
      computation->parent() != current_module_) {
    std::unique_ptr<HloCostAnalysis> visitor = CreateNestedCostAnalysis();
    visitor->ReserveVisitStates(computation->instruction_count());
    ABSL_RETURN_IF_ERROR(computation->Accept(visitor.get()));
    // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
    for (auto& [inst, props] : visitor->hlo_properties_) {
      hlo_properties_[inst] = std::move(props);
    }
    return visitor->properties();
  }
  if (auto it = subcomputation_properties_.find(computation);
      it != subcomputation_properties_.end()) {
    return it->second;
  }

  for (const HloInstruction* instruction : computation->instructions()) {
    if (GetVisitState(instruction->unique_id()) != VisitState::kNotVisited) {
      SetVisitState(instruction->unique_id(), VisitState::kNotVisited);
    }
    hlo_properties_.erase(instruction);
    instruction_shape_size_cache_.erase(instruction);
  }

  ScopedTraversalState scoped_state(this);

  // Only reserve when capacity is actually insufficient; calling reserve()
  // unconditionally after erasing `computation`'s entries above forces Swiss
  // table rehashes when tombstones lowered `growth_left`.
  const size_t target_size =
      hlo_properties_.size() + computation->instruction_count();
  if (VisitStateCapacity() < target_size) {
    ReserveVisitStates(static_cast<int>(
        std::min<size_t>(target_size, std::numeric_limits<int>::max())));
  }
  if (hlo_properties_.capacity() < target_size) {
    hlo_properties_.reserve(target_size);
  }

  ABSL_RETURN_IF_ERROR(computation->Accept(this));
  Properties result = properties_sum_;
  subcomputation_properties_.try_emplace(computation, result);
  return result;
}

std::unique_ptr<HloCostAnalysis> HloCostAnalysis::CreateNestedCostAnalysis() {
  return std::make_unique<HloCostAnalysis>(options_);
}

namespace {

using PropertyKey = HloCostAnalysis::PropertyKey;
using PropertyKind = HloCostAnalysis::PropertyKind;

struct PropertyKeyView {
  PropertyKind kind;
  std::optional<int32_t> operand_num;
  ShapeIndexView shape_index;

  template <typename H>
  friend H AbslHashValue(H h, const PropertyKeyView& key) {
    h = H::combine(std::move(h), key.kind, key.operand_num,
                   key.shape_index.size());
    for (int64_t idx : key.shape_index) {
      h = H::combine(std::move(h), static_cast<int32_t>(idx));
    }
    return h;
  }
};

struct PropertyKeyHash {
  using is_transparent = void;
  size_t operator()(const PropertyKey& key) const {
    return absl::Hash<PropertyKey>{}(key);
  }
  size_t operator()(const PropertyKeyView& key) const {
    return absl::Hash<PropertyKeyView>{}(key);
  }
};

struct PropertyKeyEq {
  using is_transparent = void;
  bool operator()(const PropertyKey& lhs, const PropertyKey& rhs) const {
    return lhs == rhs;
  }
  bool operator()(const PropertyKey& lhs, const PropertyKeyView& rhs) const {
    return lhs.kind == rhs.kind && lhs.operand_num == rhs.operand_num &&
           absl::c_equal(lhs.shape_index, rhs.shape_index);
  }
  bool operator()(const PropertyKeyView& lhs, const PropertyKey& rhs) const {
    return (*this)(rhs, lhs);
  }
};

bool FitsInInt32(int64_t v) {
  return v >= std::numeric_limits<int32_t>::min() &&
         v <= std::numeric_limits<int32_t>::max();
}

std::optional<PropertyKeyView> MakeKeyView(PropertyKind kind,
                                           std::optional<int64_t> operand,
                                           ShapeIndexView shape_index) {
  std::optional<int32_t> op32;
  if (operand.has_value()) {
    if (!FitsInInt32(*operand)) {
      return std::nullopt;
    }
    op32 = static_cast<int32_t>(*operand);
  }
  if (!absl::c_all_of(shape_index, FitsInInt32)) {
    return std::nullopt;
  }
  return PropertyKeyView{kind, op32, shape_index};
}

PropertyKey MakeIndexedPropertyKey(PropertyKind kind,
                                   std::optional<int64_t> operand_num,
                                   ShapeIndexView index) {
  PropertyKey key{kind};
  if (operand_num.has_value()) {
    CHECK(FitsInInt32(*operand_num));
    key.operand_num = static_cast<int32_t>(*operand_num);
  }
  key.shape_index.reserve(index.size());
  for (int64_t val : index) {
    CHECK(FitsInInt32(val));
    key.shape_index.push_back(static_cast<int32_t>(val));
  }
  return key;
}

bool ParseCanonicalNonNegativeInt32(absl::string_view str, int32_t& out) {
  if (str.empty() || (str.size() > 1 && str[0] == '0')) {
    return false;
  }
  if (!absl::c_all_of(str, [](char c) { return c >= '0' && c <= '9'; })) {
    return false;
  }
  return absl::SimpleAtoi(str, &out);
}

bool ParseShapeIndex(absl::string_view str,
                     absl::InlinedVector<int32_t, 4>& index) {
  if (!absl::ConsumePrefix(&str, "{") || !absl::ConsumeSuffix(&str, "}")) {
    return false;
  }
  index.clear();
  if (str.empty()) {
    return true;
  }
  while (true) {
    size_t comma = str.find(',');
    int32_t val = 0;
    if (!ParseCanonicalNonNegativeInt32(str.substr(0, comma), val)) {
      return false;
    }
    index.push_back(val);
    if (comma == absl::string_view::npos) {
      return true;
    }
    str.remove_prefix(comma + 1);
  }
}

std::optional<PropertyKey> TryParseIndexedPropertyKey(
    absl::string_view property) {
  PropertyKind kind;
  if (absl::ConsumePrefix(&property, HloCostAnalysis::kBytesAccessedKey)) {
    if (absl::ConsumePrefix(&property, "out")) {
      PropertyKey key{PropertyKind::kOutputBytesAccessed};
      return ParseShapeIndex(property, key.shape_index)
                 ? std::optional(std::move(key))
                 : std::nullopt;
    }
    kind = PropertyKind::kOperandBytesAccessed;
  } else if (absl::ConsumePrefix(&property, HloCostAnalysis::kUtilizationKey)) {
    kind = PropertyKind::kOperandUtilization;
  } else {
    return std::nullopt;
  }
  size_t brace_pos = property.find('{');
  int32_t operand = 0;
  PropertyKey key{kind};
  if (brace_pos == absl::string_view::npos ||
      !ParseCanonicalNonNegativeInt32(property.substr(0, brace_pos), operand) ||
      !ParseShapeIndex(property.substr(brace_pos), key.shape_index)) {
    return std::nullopt;
  }
  key.operand_num = operand;
  return key;
}

}  // namespace

struct HloCostAnalysis::Properties::ExtraProperties {
  absl::flat_hash_map<PropertyKey, float, PropertyKeyHash, PropertyKeyEq>
      indexed_props;
  absl::flat_hash_map<std::string, float> custom_props;
};

void HloCostAnalysis::Properties::ExtraPropertiesDeleter::operator()(
    ExtraProperties* p) const {
  delete p;
}

/*static*/ HloCostAnalysis::PropertyKey
HloCostAnalysis::GetOperandBytesAccessedKey(int64_t operand_num,
                                            const ShapeIndex& index) {
  return MakeIndexedPropertyKey(PropertyKind::kOperandBytesAccessed,
                                operand_num, index);
}

/*static*/ HloCostAnalysis::PropertyKey
HloCostAnalysis::GetOperandUtilizationKey(int64_t operand_num,
                                          const ShapeIndex& index) {
  return MakeIndexedPropertyKey(PropertyKind::kOperandUtilization, operand_num,
                                index);
}

/*static*/ HloCostAnalysis::PropertyKey
HloCostAnalysis::GetOutputBytesAccessedKey(const ShapeIndex& index) {
  return MakeIndexedPropertyKey(PropertyKind::kOutputBytesAccessed,
                                std::nullopt, index);
}

std::string HloCostAnalysis::PropertyKey::ToString() const {
  switch (kind) {
    case PropertyKind::kFlops:
      return std::string(kFlopsKey);
    case PropertyKind::kTranscendentals:
      return std::string(kTranscendentalsKey);
    case PropertyKind::kBytesAccessed:
      return std::string(kBytesAccessedKey);
    case PropertyKind::kOptimalSeconds:
      return std::string(kOptimalSecondsKey);
    case PropertyKind::kUtilization:
      return std::string(kUtilizationKey);
    case PropertyKind::kOperandUtilization:
      return absl::StrCat(kUtilizationKey, operand_num.value_or(0), "{",
                          absl::StrJoin(shape_index, ","), "}");
    case PropertyKind::kOperandBytesAccessed:
      return absl::StrCat(kBytesAccessedKey, operand_num.value_or(0), "{",
                          absl::StrJoin(shape_index, ","), "}");
    case PropertyKind::kOutputBytesAccessed:
      return absl::StrCat(kBytesAccessedKey, "out{",
                          absl::StrJoin(shape_index, ","), "}");
    case PropertyKind::kReserved0:
      return std::string(kReserved0Key);
  }
  return "";
}

HloCostAnalysis::Properties::ExtraProperties&
HloCostAnalysis::Properties::EnsureExtraProps() {
  if (extra_props_ == nullptr) {
    extra_props_.reset(new ExtraProperties());
  }
  return *extra_props_;
}

void HloCostAnalysis::Properties::CopyExtraPropsFrom(const Properties& other) {
  if (extra_props_ != nullptr) {
    *extra_props_ = *other.extra_props_;
  } else {
    extra_props_.reset(new ExtraProperties(*other.extra_props_));
  }
}

void HloCostAnalysis::Properties::UpdateFlagsForKey(const PropertyKey& key) {
  switch (key.kind) {
    case PropertyKind::kOperandUtilization:
      flags_ |= key.shape_index.empty() ? kHasExtraRootOperandUtilization
                                        : kHasNonRootOperandUtilization;
      break;
    case PropertyKind::kOperandBytesAccessed:
      flags_ |= key.shape_index.empty() ? kHasExtraRootOperandBytesAccessed
                                        : kHasNonRootOperandBytesAccessed;
      break;
    case PropertyKind::kOutputBytesAccessed:
      if (!key.shape_index.empty()) {
        flags_ |= kHasNonRootOutputBytesAccessed;
      }
      break;
    default:
      break;
  }
}

/*static*/ std::optional<size_t>
HloCostAnalysis::Properties::GetInlinePropIndex(const PropertyKey& key) {
  if (!key.shape_index.empty()) {
    return std::nullopt;
  }
  if (!key.operand_num.has_value()) {
    switch (key.kind) {
      case PropertyKind::kFlops:
        return kInlineFlops;
      case PropertyKind::kTranscendentals:
        return kInlineTranscendentals;
      case PropertyKind::kBytesAccessed:
        return kInlineBytesAccessed;
      case PropertyKind::kOptimalSeconds:
        return kInlineOptimalSeconds;
      case PropertyKind::kUtilization:
        return kInlineUtilization;
      case PropertyKind::kOutputBytesAccessed:
        return kInlineOutputRootBytesAccessed;
      case PropertyKind::kReserved0:
        return kInlineReserved0;
      default:
        return std::nullopt;
    }
  }
  if (*key.operand_num == 0 || *key.operand_num == 1) {
    if (key.kind == PropertyKind::kOperandUtilization) {
      return *key.operand_num == 0 ? kInlineOperand0Utilization
                                   : kInlineOperand1Utilization;
    }
    if (key.kind == PropertyKind::kOperandBytesAccessed) {
      return *key.operand_num == 0 ? kInlineOperand0BytesAccessed
                                   : kInlineOperand1BytesAccessed;
    }
  }
  return std::nullopt;
}

float HloCostAnalysis::Properties::LookupIndexedProperty(
    PropertyKind kind, std::optional<int64_t> operand,
    ShapeIndexView shape_index) const {
  if (extra_props_ == nullptr) {
    return 0.0f;
  }
  std::optional<PropertyKeyView> key = MakeKeyView(kind, operand, shape_index);
  if (!key) {
    return 0.0f;
  }
  auto it = extra_props_->indexed_props.find(*key);
  return it != extra_props_->indexed_props.end() ? it->second : 0.0f;
}

void HloCostAnalysis::Properties::SetIndexedProperty(
    PropertyKind kind, std::optional<int64_t> operand,
    ShapeIndexView shape_index, float value) {
  if (value == 0.0f) {
    if (extra_props_ == nullptr) {
      return;
    }
    if (std::optional<PropertyKeyView> key =
            MakeKeyView(kind, operand, shape_index)) {
      extra_props_->indexed_props.erase(*key);
    }
    return;
  }
  PropertyKey key = MakeIndexedPropertyKey(kind, operand, shape_index);
  UpdateFlagsForKey(key);
  EnsureExtraProps().indexed_props[std::move(key)] = value;
}

void HloCostAnalysis::Properties::ForEachExtraProp(
    absl::FunctionRef<void(absl::string_view, float)> fn) const {
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [k, v] : extra_props_->indexed_props) {
    if (v != 0) {
      fn(k.ToString(), v);
    }
  }
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [k, v] : extra_props_->custom_props) {
    if (v != 0) {
      fn(k, v);
    }
  }
}

float& HloCostAnalysis::Properties::operator[](const PropertyKey& key) {
  if (std::optional<size_t> idx = GetInlinePropIndex(key)) {
    return inline_props_[*idx];
  }
  UpdateFlagsForKey(key);
  return EnsureExtraProps().indexed_props[key];
}

float HloCostAnalysis::Properties::operator[](const PropertyKey& key) const {
  if (std::optional<size_t> idx = GetInlinePropIndex(key)) {
    return inline_props_[*idx];
  }
  if (extra_props_ == nullptr) {
    return 0.0f;
  }
  auto it = extra_props_->indexed_props.find(key);
  return it != extra_props_->indexed_props.end() ? it->second : 0.0f;
}

float& HloCostAnalysis::Properties::GetPropertyFallbackSlow(
    absl::string_view property) {
  if (std::optional<PropertyKey> key = TryParseIndexedPropertyKey(property)) {
    return (*this)[*key];
  }
  return EnsureExtraProps().custom_props[property];
}

float HloCostAnalysis::Properties::GetPropertyFallbackSlow(
    absl::string_view property) const {
  if (extra_props_ == nullptr) {
    return 0.0f;
  }
  if (!extra_props_->indexed_props.empty()) {
    if (std::optional<PropertyKey> key = TryParseIndexedPropertyKey(property)) {
      return (*this)[*key];
    }
  }
  if (!extra_props_->custom_props.empty()) {
    auto it = extra_props_->custom_props.find(property);
    if (it != extra_props_->custom_props.end()) {
      return it->second;
    }
  }
  return 0.0f;
}

std::string HloCostAnalysis::Properties::ToString(
    bool print_named_properties) const {
  std::string string = absl::StrFormat(
      "HloCostAnalysis::Properties{\n"
      " flops: %f,\n"
      " transcendentals: %f\n"
      " bytes_accessed: %f\n"
      " optimal_seconds: %f\n"
      " utilization: %f\n"
      " operand0_utilization: %f\n"
      " operand1_utilization: %f\n"
      " operand0_bytes_accessed: %f\n"
      " operand1_bytes_accessed: %f\n"
      " output_root_bytes_accessed: %f\n"
      " reserved0: %f\n",
      inline_props_[kInlineFlops], inline_props_[kInlineTranscendentals],
      inline_props_[kInlineBytesAccessed], inline_props_[kInlineOptimalSeconds],
      inline_props_[kInlineUtilization],
      inline_props_[kInlineOperand0Utilization],
      inline_props_[kInlineOperand1Utilization],
      inline_props_[kInlineOperand0BytesAccessed],
      inline_props_[kInlineOperand1BytesAccessed],
      inline_props_[kInlineOutputRootBytesAccessed],
      inline_props_[kInlineReserved0]);
  if (print_named_properties && extra_props_ != nullptr) {
    ForEachExtraProp([&](absl::string_view k, float v) {
      absl::StrAppend(&string, absl::StrFormat(" %s: %f\n", k, v));
    });
  }
  absl::StrAppend(&string, "}");
  return string;
}

void HloCostAnalysis::Properties::Add(const Properties& other) {
  DCHECK_NE(this, &other);
  for (size_t i = 0; i < kNumInlineProps; ++i) {
    inline_props_[i] += other.inline_props_[i];
  }
  if (other.extra_props_ == nullptr) {
    return;
  }
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [k, v] : other.extra_props_->indexed_props) {
    if (v != 0) {
      (*this)[k] += v;
    }
  }
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [k, v] : other.extra_props_->custom_props) {
    if (v != 0) {
      EnsureExtraProps().custom_props[k] += v;
    }
  }
}

void HloCostAnalysis::Properties::Subtract(const Properties& other) {
  DCHECK_NE(this, &other);
  for (size_t i = 0; i < kNumInlineProps; ++i) {
    inline_props_[i] -= other.inline_props_[i];
  }
  if (other.extra_props_ == nullptr) {
    return;
  }
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [k, v] : other.extra_props_->indexed_props) {
    if (v != 0) {
      (*this)[k] -= v;
    }
  }
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [k, v] : other.extra_props_->custom_props) {
    if (v != 0) {
      EnsureExtraProps().custom_props[k] -= v;
    }
  }
}

void HloCostAnalysis::Properties::TakeMax(const Properties& other) {
  if (this == &other) {
    return;
  }
  for (size_t i = 0; i < kNumInlineProps; ++i) {
    if (other.inline_props_[i] != 0) {
      inline_props_[i] = std::max(inline_props_[i], other.inline_props_[i]);
    }
  }
  if (other.extra_props_ == nullptr) {
    return;
  }
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [k, v] : other.extra_props_->indexed_props) {
    if (v != 0) {
      float& dst = (*this)[k];
      dst = std::max(dst, v);
    }
  }
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [k, v] : other.extra_props_->custom_props) {
    if (v != 0) {
      float& dst = EnsureExtraProps().custom_props[k];
      dst = std::max(dst, v);
    }
  }
}

float HloCostAnalysis::Properties::ComputeBottleneckTime(
    const Properties& per_second_rates,
    const Properties& min_latencies_seconds) const {
  float optimal_seconds = 0.0f;
  auto update = [&](float val, float rate, float min_latency) {
    if (val != 0 && rate != 0) {
      optimal_seconds =
          std::max(optimal_seconds, std::max(val / rate, min_latency));
    }
  };
  for (size_t i = 0; i < kNumInlineProps; ++i) {
    if (i == kInlineOptimalSeconds) {
      continue;
    }
    update(inline_props_[i], per_second_rates.inline_props_[i],
           min_latencies_seconds.inline_props_[i]);
  }
  if (extra_props_ == nullptr || per_second_rates.extra_props_ == nullptr) {
    return optimal_seconds;
  }
  auto update_map = [&](const auto& vals, const auto& rates, const auto* mins) {
    if (rates.empty()) {
      return;
    }
    // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
    for (const auto& [k, v] : vals) {
      if (v == 0) {
        continue;
      }
      if (auto it = rates.find(k); it != rates.end() && it->second != 0) {
        float min_lat = 0.0f;
        if (mins != nullptr) {
          if (auto min_it = mins->find(k); min_it != mins->end()) {
            min_lat = min_it->second;
          }
        }
        update(v, it->second, min_lat);
      }
    }
  };
  update_map(extra_props_->indexed_props,
             per_second_rates.extra_props_->indexed_props,
             min_latencies_seconds.extra_props_
                 ? &min_latencies_seconds.extra_props_->indexed_props
                 : nullptr);
  update_map(extra_props_->custom_props,
             per_second_rates.extra_props_->custom_props,
             min_latencies_seconds.extra_props_
                 ? &min_latencies_seconds.extra_props_->custom_props
                 : nullptr);
  return optimal_seconds;
}

void HloCostAnalysis::CopySubcomputationProperties(
    const Properties& sub_properties, int64_t scale, bool accumulate) {
  auto apply = [scale, accumulate](float& dst, float val) {
    dst = accumulate ? (dst + val * scale) : (val * scale);
  };
  for (size_t i = 0; i < Properties::kNumInlineProps; ++i) {
    float val = sub_properties.inline_props_[i];
    if (val != 0 &&
        KeyToCopyFromSubcomputation(Properties::kInlinePropKeys[i])) {
      apply(current_properties_.inline_props_[i], val);
    }
  }
  if (sub_properties.extra_props_ == nullptr) {
    return;
  }
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [k, v] : sub_properties.extra_props_->indexed_props) {
    if (v != 0 && KeyToCopyFromSubcomputation(k.ToString())) {
      apply(current_properties_[k], v);
    }
  }
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [k, v] : sub_properties.extra_props_->custom_props) {
    if (v != 0 && KeyToCopyFromSubcomputation(k)) {
      apply(current_properties_.EnsureExtraProps().custom_props[k], v);
    }
  }
}

bool HloCostAnalysis::KeyToCopyFromSubcomputation(absl::string_view key) const {
  return !absl::StartsWith(key, kBytesAccessedKey) &&
         !absl::StartsWith(key, kUtilizationKey);
}

int64_t HloCostAnalysis::DefaultShapeSize(const Shape& shape) {
  return ShapeUtil::ByteSizeOf(shape, kDefaultPointerSize);
}

}  // namespace xla
