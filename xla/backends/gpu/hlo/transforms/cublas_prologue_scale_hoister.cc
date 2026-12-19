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

#include "xla/backends/gpu/hlo/transforms/cublas_prologue_scale_hoister.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

bool IsSupportedFloatType(PrimitiveType type,
                          const DebugOptions& debug_options) {
  if (type == BF16) {
    return true;
  }
  // Exclude F16 (5-bit exponent risks overflow to inf/NaN or subnormal flush
  // before K-accumulation), and gate F32 on explicit fast-math (TF32 truncates
  // the 23-bit scale to 10 bits and F32 dots should not silently reassociate).
  if (type == F32) {
    return debug_options.xla_enable_fast_math() &&
           !debug_options.xla_gpu_default_to_alg_dot_bf16_bf16_f32();
  }
  return false;
}

bool HasPlainStaticDefaultMemoryLayout(const Shape& shape) {
  if (!shape.is_static() || !shape.has_layout()) {
    return false;
  }
  const Layout& layout = shape.layout();
  return layout.tiles().empty() &&
         layout.memory_space() == Layout::kDefaultMemorySpace &&
         layout.element_size_in_bits() == 0 &&
         layout.tail_padding_alignment_in_elements() == 1 &&
         layout.split_configs().empty() &&
         layout.dynamic_shape_metadata_prefix_bytes() == 0;
}

bool HasPlainLoopFusionBackendConfig(const HloInstruction* fusion) {
  if (!fusion->has_backend_config()) {
    return true;
  }
  auto gpu_config = fusion->backend_config<GpuBackendConfig>();
  if (!gpu_config.ok()) {
    return false;
  }
  const FusionBackendConfig& fbc = gpu_config->fusion_backend_config();
  return (fbc.kind().empty() || fbc.kind() == "kLoop") &&
         !fbc.has_triton_gemm_config() &&
         !fbc.has_block_level_fusion_config() &&
         !fbc.has_custom_fusion_config() && !fbc.has_cudnn_fusion_config() &&
         !fbc.has_tensor_ir_fusion_config() &&
         !fbc.has_collective_peer_ops_config();
}

// Strips a chain of single-user element-type-preserving bitcasts inside a
// computation.
const HloInstruction* StripBitcastsSingleUser(
    const HloInstruction* instr, bool require_plain_layout = false) {
  while (instr->opcode() == HloOpcode::kBitcast && instr->user_count() == 1 &&
         !instr->HasControlDependencies() &&
         instr->shape().element_type() ==
             instr->operand(0)->shape().element_type() &&
         (!require_plain_layout ||
          HasPlainStaticDefaultMemoryLayout(instr->shape()))) {
    instr = instr->operand(0);
  }
  return instr;
}

// Returns true if `prologue` is either a single-user widening `kConvert`
// instruction (as produced by FissionBackend before FusionWrapper runs) or a
// single-user kLoop fusion whose body is a widening type conversion
// (optionally surrounded by bitcasts) from a strictly narrower element type to
// `dst_type`.
bool IsWideningConvertPrologue(const HloInstruction* prologue,
                               PrimitiveType dst_type) {
  if (prologue->user_count() != 1 || prologue->IsRoot() ||
      prologue->HasControlDependencies() || !prologue->shape().IsArray() ||
      !HasPlainStaticDefaultMemoryLayout(prologue->shape()) ||
      prologue->shape().element_type() != dst_type) {
    return false;
  }
  if (prologue->opcode() == HloOpcode::kConvert) {
    PrimitiveType src_type = prologue->operand(0)->shape().element_type();
    return primitive_util::BitWidth(src_type) <
           primitive_util::BitWidth(dst_type);
  }
  if (prologue->opcode() != HloOpcode::kFusion ||
      prologue->fusion_kind() != HloInstruction::FusionKind::kLoop ||
      prologue->operand_count() != 1 ||
      !HasPlainLoopFusionBackendConfig(prologue)) {
    return false;
  }
  const HloComputation* comp = prologue->fused_instructions_computation();
  if (comp->num_parameters() != 1) {
    return false;
  }
  const HloInstruction* root = comp->root_instruction();
  while (root->opcode() == HloOpcode::kBitcast &&
         !root->HasControlDependencies() &&
         root->shape().element_type() == dst_type &&
         HasPlainStaticDefaultMemoryLayout(root->shape())) {
    root = root->operand(0);
  }
  if (root->opcode() != HloOpcode::kConvert || root->HasControlDependencies() ||
      root->shape().element_type() != dst_type) {
    return false;
  }
  const HloInstruction* src = StripBitcastsSingleUser(root->operand(0));
  if (src->opcode() != HloOpcode::kParameter || src->parameter_number() != 0) {
    return false;
  }
  PrimitiveType src_type = root->operand(0)->shape().element_type();
  return primitive_util::BitWidth(src_type) <
         primitive_util::BitWidth(dst_type);
}

struct EpilogueScaleMatch {
  HloInstruction* epilogue_fusion = nullptr;
  HloInstruction* epilogue_input = nullptr;
  HloInstruction* scale = nullptr;
  Shape mul_shape;
  Shape bcast_input_shape;
  std::vector<int64_t> bcast_dims;
};

// Matches `epilogue_fusion` as a pure kLoop scale multiply on `epilogue_input`:
//   ROOT = bitcast*(multiply(bitcast*(param_input), broadcast(param_scale)))
std::optional<EpilogueScaleMatch> MatchEpilogueScaleFusion(
    HloInstruction* epilogue_fusion, HloInstruction* epilogue_input,
    PrimitiveType dtype) {
  if (epilogue_fusion->opcode() != HloOpcode::kFusion ||
      epilogue_fusion->fusion_kind() != HloInstruction::FusionKind::kLoop ||
      epilogue_fusion->operand_count() != 2 ||
      epilogue_fusion->HasControlDependencies() ||
      !epilogue_fusion->shape().IsArray() ||
      epilogue_fusion->shape().element_type() != dtype ||
      !HasPlainStaticDefaultMemoryLayout(epilogue_fusion->shape()) ||
      !HasPlainStaticDefaultMemoryLayout(epilogue_input->shape()) ||
      !HasPlainLoopFusionBackendConfig(epilogue_fusion)) {
    return std::nullopt;
  }

  const HloComputation* comp =
      epilogue_fusion->fused_instructions_computation();
  if (comp->num_parameters() != 2) {
    return std::nullopt;
  }

  const HloInstruction* cur = comp->root_instruction();
  while (cur->opcode() == HloOpcode::kBitcast &&
         !cur->HasControlDependencies() &&
         cur->shape().element_type() == dtype &&
         HasPlainStaticDefaultMemoryLayout(cur->shape())) {
    cur = cur->operand(0);
  }
  if (cur->opcode() != HloOpcode::kMultiply || cur->HasControlDependencies() ||
      cur->shape().element_type() != dtype ||
      !HasPlainStaticDefaultMemoryLayout(cur->shape())) {
    return std::nullopt;
  }

  for (int i = 0; i < 2; ++i) {
    const HloInstruction* data_branch = cur->operand(i);
    const HloInstruction* scale_branch = cur->operand(1 - i);
    if (scale_branch->opcode() != HloOpcode::kBroadcast ||
        scale_branch->user_count() != 1 ||
        scale_branch->HasControlDependencies()) {
      continue;
    }
    const HloInstruction* scale_param = scale_branch->operand(0);
    if (scale_param->opcode() != HloOpcode::kParameter ||
        scale_param->user_count() != 1 ||
        !HasPlainStaticDefaultMemoryLayout(scale_param->shape())) {
      continue;
    }
    const HloInstruction* data_param =
        StripBitcastsSingleUser(data_branch, /*require_plain_layout=*/true);
    if (data_param->opcode() != HloOpcode::kParameter ||
        data_param->user_count() != 1 || data_param == scale_param ||
        data_param->shape().element_type() != dtype ||
        !HasPlainStaticDefaultMemoryLayout(data_param->shape())) {
      continue;
    }
    if (epilogue_fusion->operand(data_param->parameter_number()) !=
        epilogue_input) {
      continue;
    }
    HloInstruction* scale =
        epilogue_fusion->mutable_operand(scale_param->parameter_number());
    if (!scale->shape().IsArray() || scale->shape().element_type() != dtype) {
      continue;
    }
    return EpilogueScaleMatch{
        /*epilogue_fusion=*/epilogue_fusion,
        /*epilogue_input=*/epilogue_input,
        /*scale=*/scale,
        /*mul_shape=*/cur->shape(),
        /*bcast_input_shape=*/scale_param->shape(),
        /*bcast_dims=*/
        std::vector<int64_t>(scale_branch->dimensions().begin(),
                             scale_branch->dimensions().end()),
    };
  }
  return std::nullopt;
}

// Checks whether broadcasting `bcast_input_shape` onto `bcast_dims` of
// `mul_shape` (which is bitcast-equivalent to 2D `output_shape`) scales
// exclusively along either output dim 0 (LHS non-contracting, returns 0) or
// output dim 1 (RHS non-contracting, returns 1), with matching physical order.
std::optional<int64_t> MatchNonContractingOutputDim(
    const Shape& output_shape, const Shape& mul_shape,
    const Shape& bcast_input_shape, absl::Span<const int64_t> bcast_dims) {
  if (!HasPlainStaticDefaultMemoryLayout(output_shape) ||
      !HasPlainStaticDefaultMemoryLayout(mul_shape) ||
      !HasPlainStaticDefaultMemoryLayout(bcast_input_shape) ||
      output_shape.dimensions().size() != 2 ||
      ShapeUtil::IsZeroElementArray(output_shape) ||
      ShapeUtil::IsZeroElementArray(mul_shape) ||
      ShapeUtil::IsZeroElementArray(bcast_input_shape) ||
      bcast_dims.size() != bcast_input_shape.dimensions().size()) {
    return std::nullopt;
  }

  const int64_t minor_out_dim = output_shape.layout().minor_to_major()[0];
  const int64_t major_out_dim = output_shape.layout().minor_to_major()[1];
  const int64_t max_target_dim =
      std::max(output_shape.dimensions(minor_out_dim),
               output_shape.dimensions(major_out_dim));

  std::vector<int64_t> mul_non_trivial_m2m;
  for (int64_t dim : mul_shape.layout().minor_to_major()) {
    if (mul_shape.dimensions(dim) > 1) {
      mul_non_trivial_m2m.push_back(dim);
    }
  }

  // Map non-trivial dimensions of `bcast_input_shape` in physical
  // minor-to-major order into `mul_shape`'s dimension space.
  std::vector<int64_t> mapped_scale_m2m;
  int64_t scale_elements = 1;
  const int64_t mul_rank = mul_shape.dimensions().size();
  const int64_t scale_rank = bcast_input_shape.dimensions().size();
  for (int64_t input_dim : bcast_input_shape.layout().minor_to_major()) {
    if (input_dim < 0 || input_dim >= scale_rank) {
      return std::nullopt;
    }
    const int64_t out_mul_dim = bcast_dims[input_dim];
    if (out_mul_dim < 0 || out_mul_dim >= mul_rank) {
      return std::nullopt;
    }
    int64_t dim_size = bcast_input_shape.dimensions(input_dim);
    if (dim_size > 1) {
      if (dim_size > max_target_dim / scale_elements) {
        return std::nullopt;
      }
      mapped_scale_m2m.push_back(out_mul_dim);
      scale_elements *= dim_size;
    }
  }
  if (mapped_scale_m2m.empty() ||
      mapped_scale_m2m.size() >= mul_non_trivial_m2m.size()) {
    return std::nullopt;
  }

  // Prefix of `mul_non_trivial_m2m` corresponds to `minor_out_dim`.
  if (output_shape.dimensions(minor_out_dim) == scale_elements &&
      absl::c_equal(mapped_scale_m2m, absl::MakeConstSpan(mul_non_trivial_m2m)
                                          .first(mapped_scale_m2m.size()))) {
    return minor_out_dim;
  }
  // Suffix of `mul_non_trivial_m2m` corresponds to `major_out_dim`.
  if (output_shape.dimensions(major_out_dim) == scale_elements &&
      absl::c_equal(mapped_scale_m2m, absl::MakeConstSpan(mul_non_trivial_m2m)
                                          .last(mapped_scale_m2m.size()))) {
    return major_out_dim;
  }
  return std::nullopt;
}

absl::StatusOr<bool> TryHoistScaleForCublasLt(
    HloInstruction* custom_call, HloComputation* comp,
    std::unique_ptr<HloReachabilityMap>& reachability) {
  if (!IsCublasLtMatmul(*custom_call) || custom_call->operand_count() != 2 ||
      custom_call->IsRoot() || custom_call->HasControlDependencies()) {
    return false;
  }

  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                        custom_call->backend_config<GpuBackendConfig>());
  const GemmBackendConfig& gemm_config = gpu_config.gemm_backend_config();
  if (gemm_config.beta() != 0.0 || gemm_config.alpha_imag() != 0.0 ||
      gemm_config.epilogue() != GemmBackendConfig::DEFAULT ||
      gemm_config.grad_x() || gemm_config.grad_y() ||
      gemm_config.scale_mode() != 0) {
    return false;
  }
  const PrecisionConfig& precision = gemm_config.precision_config();
  if (precision.algorithm() != PrecisionConfig::ALG_UNSET) {
    return false;
  }
  for (int p : precision.operand_precision()) {
    if (p != PrecisionConfig::DEFAULT) {
      return false;
    }
  }

  const DotDimensionNumbers& dnums = gemm_config.dot_dimension_numbers();
  if (!dnums.lhs_batch_dimensions().empty() ||
      !dnums.rhs_batch_dimensions().empty() ||
      dnums.lhs_contracting_dimensions().size() != 1 ||
      dnums.rhs_contracting_dimensions().size() != 1) {
    return false;
  }

  HloInstruction* lhs = custom_call->mutable_operand(0);
  HloInstruction* rhs = custom_call->mutable_operand(1);
  if (lhs == rhs || !lhs->shape().IsArray() || !rhs->shape().IsArray() ||
      lhs->shape().dimensions().size() != 2 ||
      rhs->shape().dimensions().size() != 2) {
    return false;
  }

  HloInstruction* gemm_out = nullptr;
  if (custom_call->shape().IsTuple()) {
    if (custom_call->shape().tuple_shapes().empty()) {
      return false;
    }
    for (HloInstruction* user : custom_call->users()) {
      if (user->opcode() != HloOpcode::kGetTupleElement) {
        return false;
      }
      if (user->tuple_index() == 0) {
        if (gemm_out != nullptr) {
          return false;
        }
        gemm_out = user;
      }
    }
  } else {
    gemm_out = custom_call;
  }
  if (gemm_out == nullptr || !gemm_out->shape().IsArray() ||
      gemm_out->shape().dimensions().size() != 2 || gemm_out->IsRoot() ||
      gemm_out->HasControlDependencies() ||
      !HasPlainStaticDefaultMemoryLayout(gemm_out->shape())) {
    return false;
  }

  const PrimitiveType dtype = gemm_out->shape().element_type();
  const DebugOptions& debug_options = comp->parent()->config().debug_options();
  if (!IsSupportedFloatType(dtype, debug_options) ||
      lhs->shape().element_type() != dtype ||
      rhs->shape().element_type() != dtype ||
      !HasPlainStaticDefaultMemoryLayout(lhs->shape()) ||
      !HasPlainStaticDefaultMemoryLayout(rhs->shape())) {
    return false;
  }

  const int64_t lhs_c_dim = dnums.lhs_contracting_dimensions(0);
  const int64_t rhs_c_dim = dnums.rhs_contracting_dimensions(0);
  if ((lhs_c_dim != 0 && lhs_c_dim != 1) ||
      (rhs_c_dim != 0 && rhs_c_dim != 1)) {
    return false;
  }
  const int64_t lhs_nc_dim = 1 - lhs_c_dim;
  const int64_t rhs_nc_dim = 1 - rhs_c_dim;
  if (lhs->shape().dimensions(lhs_c_dim) !=
          rhs->shape().dimensions(rhs_c_dim) ||
      gemm_out->shape().dimensions(0) != lhs->shape().dimensions(lhs_nc_dim) ||
      gemm_out->shape().dimensions(1) != rhs->shape().dimensions(rhs_nc_dim)) {
    return false;
  }

  // Follow single-user bitcasts from the GEMM output to find the epilogue.
  HloInstruction* epilogue_input = gemm_out;
  while (epilogue_input->user_count() == 1 && !epilogue_input->IsRoot()) {
    HloInstruction* next = epilogue_input->users().front();
    if (next == nullptr || next->opcode() != HloOpcode::kBitcast ||
        next->IsRoot() || next->HasControlDependencies() ||
        next->shape().element_type() != dtype ||
        !HasPlainStaticDefaultMemoryLayout(next->shape())) {
      break;
    }
    epilogue_input = next;
  }
  if (epilogue_input->user_count() != 1 || epilogue_input->IsRoot()) {
    return false;
  }
  HloInstruction* epilogue_candidate = epilogue_input->users().front();
  if (epilogue_candidate == nullptr) {
    return false;
  }
  std::optional<EpilogueScaleMatch> match =
      MatchEpilogueScaleFusion(epilogue_candidate, epilogue_input, dtype);
  if (!match.has_value()) {
    return false;
  }

  std::optional<int64_t> matched_out_dim =
      MatchNonContractingOutputDim(gemm_out->shape(), match->mul_shape,
                                   match->bcast_input_shape, match->bcast_dims);
  if (!matched_out_dim.has_value()) {
    return false;
  }

  const int64_t operand_idx = *matched_out_dim;
  const int64_t nc_dim = operand_idx == 0 ? lhs_nc_dim : rhs_nc_dim;
  HloInstruction* prologue = custom_call->mutable_operand(operand_idx);
  if (!IsWideningConvertPrologue(prologue, dtype)) {
    return false;
  }

  const int64_t channel_size = prologue->shape().dimensions(nc_dim);
  const Shape flat_scale_shape =
      ShapeUtil::MakeShapeWithDescendingLayout(dtype, {channel_size});
  if (!HasPlainStaticDefaultMemoryLayout(match->scale->shape()) ||
      !ShapeUtil::ReshapeIsBitcast(match->scale->shape(), flat_scale_shape)) {
    return false;
  }

  if (reachability == nullptr) {
    reachability = HloReachabilityMap::Build(comp);
  }
  if (match->scale == prologue || match->scale == custom_call ||
      reachability->IsReachable(prologue, match->scale) ||
      reachability->IsReachable(custom_call, match->scale)) {
    return false;
  }

  // Build the fused convert+scale prologue computation.
  HloComputation* old_prologue_comp =
      prologue->opcode() == HloOpcode::kFusion
          ? prologue->fused_instructions_computation()
          : nullptr;
  HloComputation::Builder builder(absl::StrCat(old_prologue_comp != nullptr
                                                   ? old_prologue_comp->name()
                                                   : prologue->name(),
                                               ".scaled"));
  HloInstruction* converted = nullptr;
  if (old_prologue_comp != nullptr) {
    absl::flat_hash_map<const HloInstruction*, HloInstruction*> old_to_new;
    for (const HloInstruction* instr :
         old_prologue_comp->MakeInstructionPostOrder()) {
      std::vector<HloInstruction*> new_operands;
      new_operands.reserve(instr->operand_count());
      for (const HloInstruction* op : instr->operands()) {
        new_operands.push_back(old_to_new.at(op));
      }
      old_to_new[instr] = builder.AddInstruction(
          instr->CloneWithNewOperands(instr->shape(), new_operands));
    }
    converted = old_to_new.at(old_prologue_comp->root_instruction());
  } else {
    HloInstruction* weight_param = builder.AddInstruction(
        HloInstruction::CreateParameter(0, prologue->operand(0)->shape(), "w"));
    converted = builder.AddInstruction(
        HloInstruction::CreateConvert(prologue->shape(), weight_param));
  }
  HloInstruction* scale_param = builder.AddInstruction(
      HloInstruction::CreateParameter(1, flat_scale_shape, "scale"));
  HloInstruction* scale_bcast =
      builder.AddInstruction(HloInstruction::CreateBroadcast(
          prologue->shape(), scale_param, {nc_dim}));
  builder.AddInstruction(HloInstruction::CreateBinary(
      prologue->shape(), HloOpcode::kMultiply, converted, scale_bcast));

  HloModule* module = comp->parent();
  HloComputation* new_prologue_comp =
      module->AddEmbeddedComputation(builder.Build());

  HloInstruction* scale_1d =
      ShapeUtil::Equal(match->scale->shape(), flat_scale_shape)
          ? match->scale
          : comp->AddInstruction(
                HloInstruction::CreateBitcast(flat_scale_shape, match->scale));
  HloInstruction* new_prologue = comp->AddInstruction(
      HloInstruction::CreateFusion(
          prologue->shape(), HloInstruction::FusionKind::kLoop,
          {prologue->mutable_operand(0), scale_1d}, new_prologue_comp),
      &prologue->metadata());
  if (old_prologue_comp != nullptr && prologue->has_backend_config()) {
    new_prologue->set_raw_backend_config_string(
        prologue->raw_backend_config_string());
  }

  ABSL_RETURN_IF_ERROR(comp->ReplaceInstruction(prologue, new_prologue));
  if (old_prologue_comp != nullptr &&
      old_prologue_comp->caller_instructions().empty()) {
    ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_prologue_comp));
  }

  HloComputation* old_epilogue_comp =
      match->epilogue_fusion->fused_instructions_computation();
  HloInstruction* replacement =
      ShapeUtil::Equal(match->epilogue_fusion->shape(),
                       match->epilogue_input->shape())
          ? match->epilogue_input
          : comp->AddInstruction(HloInstruction::CreateBitcast(
                match->epilogue_fusion->shape(), match->epilogue_input));
  ABSL_RETURN_IF_ERROR(
      comp->ReplaceInstruction(match->epilogue_fusion, replacement));
  if (old_epilogue_comp->caller_instructions().empty()) {
    ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(old_epilogue_comp));
  }

  // Invalidate reachability cache after mutating the computation graph.
  reachability.reset();
  return true;
}

}  // namespace

absl::StatusOr<bool> CublasPrologueScaleHoister::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    std::vector<HloInstruction*> custom_calls;
    for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
      if (IsCublasLtMatmul(*instr)) {
        custom_calls.push_back(instr);
      }
    }
    std::unique_ptr<HloReachabilityMap> reachability;
    for (HloInstruction* custom_call : custom_calls) {
      ABSL_ASSIGN_OR_RETURN(bool hoisted, TryHoistScaleForCublasLt(
                                              custom_call, comp, reachability));
      changed |= hoisted;
    }
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
