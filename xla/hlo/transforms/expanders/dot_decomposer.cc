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

#include "xla/hlo/transforms/expanders/dot_decomposer.h"

#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/layout_util.h"
#include "xla/service/shape_inference.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {

namespace {

bool IsIota(absl::Span<const int64_t> dims) {
  for (int64_t i = 0; i < static_cast<int64_t>(dims.size()); ++i) {
    if (dims[i] != i) return false;
  }
  return true;
}

bool SafeMul(int64_t& acc, int64_t b) {
  if (acc < 0 || b < 0) return false;
  if (acc == 0 || b == 0) return (acc = 0), true;
  if (acc > std::numeric_limits<int64_t>::max() / b) return false;
  return (acc *= b), true;
}

bool SafeMulSeq(int64_t& acc, absl::Span<const int64_t> dims) {
  for (int64_t d : dims) {
    if (!SafeMul(acc, d)) return false;
  }
  return true;
}

void ApplyLayoutAttributes(const Shape& src, Shape* dst) {
  if (!src.has_layout()) return dst->clear_layout();
  *dst->mutable_layout() = LayoutUtil::GetDefaultLayoutForShape(*dst);
  dst->mutable_layout()->set_memory_space(src.layout().memory_space());
  dst->mutable_layout()->set_element_size_in_bits(
      src.layout().element_size_in_bits());
}

bool CheckOperand(const Shape& s, absl::Span<const int64_t> bdims,
                  absl::Span<const int64_t> cdims, bool c_minor,
                  std::vector<int64_t>& nc_ext, int64_t& nc_out) {
  const int64_t rank = s.dimensions().size();
  std::vector<uint8_t> used(rank, 0);
  int64_t bbytes = ShapeUtil::ByteSizeOfPrimitiveType(s.element_type());
  for (int64_t d : bdims) {
    if (d < 0 || d >= rank || used[d] || !SafeMul(bbytes, s.dimensions(d)))
      return false;
    used[d] = 1;
  }
  int64_t c_size = 1, nc_size = 1;
  std::vector<int64_t> c_ext;
  c_ext.reserve(cdims.size());
  for (int64_t d : cdims) {
    if (d < 0 || d >= rank || used[d] || !SafeMul(c_size, s.dimensions(d)))
      return false;
    used[d] = 2;
    c_ext.push_back(s.dimensions(d));
  }
  for (int64_t d = 0; d < rank; ++d) {
    if (!used[d]) {
      if (!SafeMul(nc_size, s.dimensions(d))) return false;
      nc_ext.push_back(s.dimensions(d));
    }
  }
  nc_out = nc_size;
  const int64_t rdims[2] = {c_minor ? nc_size : c_size,
                            c_minor ? c_size : nc_size};
  int64_t p = bbytes, r = bbytes;
  return SafeMulSeq(p, c_minor ? nc_ext : c_ext) &&
         SafeMulSeq(p, c_minor ? c_ext : nc_ext) && SafeMulSeq(r, rdims);
}

bool CanCanonicalizeDot(const HloDotInstruction& dot) {
  if (dot.operand_count() != 2) return false;
  const Shape &lhs = dot.operand(0)->shape(), &rhs = dot.operand(1)->shape(),
              &out = dot.shape();
  auto valid = [](const Shape& s) {
    return s.IsArrayExcludingBuffer() && !s.is_unbounded_dynamic();
  };
  const auto& dn = dot.dot_dimension_numbers();
  const auto lb = dn.lhs_batch_dimensions(), rb = dn.rhs_batch_dimensions(),
             lc = dn.lhs_contracting_dimensions(),
             rc = dn.rhs_contracting_dimensions();
  std::vector<int64_t> lnc, rnc;
  int64_t lf = 1, rf = 1, oi = 0;
  if (!valid(lhs) || !valid(rhs) || !valid(out) || lb.size() != rb.size() ||
      lc.size() != rc.size() || !CheckOperand(lhs, lb, lc, true, lnc, lf) ||
      !CheckOperand(rhs, rb, rc, false, rnc, rf) ||
      out.dimensions().size() !=
          static_cast<int64_t>(lb.size() + lnc.size() + rnc.size())) {
    return false;
  }
  int64_t dbytes = ShapeUtil::ByteSizeOfPrimitiveType(out.element_type());
  for (int64_t i = 0; i < lb.size(); ++i) {
    int64_t b = lhs.dimensions(lb[i]);
    if (b != rhs.dimensions(rb[i]) || out.dimensions(oi++) != b ||
        !SafeMul(dbytes, b))
      return false;
  }
  for (int64_t i = 0; i < lc.size(); ++i) {
    if (lhs.dimensions(lc[i]) != rhs.dimensions(rc[i])) return false;
  }
  auto match_out = [&](absl::Span<const int64_t> ext) {
    return absl::c_all_of(ext,
                          [&](int64_t d) { return out.dimensions(oi++) == d; });
  };
  return match_out(lnc) && match_out(rnc) && SafeMulSeq(dbytes, {lf, rf});
}

bool IsCanonical(const Shape& operand_shape,
                 absl::Span<const int64_t> contracting_dimensions,
                 absl::Span<const int64_t> batch_dimensions) {
  // A dot is not canonical if there is not one contracting dimension or if it
  // has more than one non-contracting dimension.
  if (contracting_dimensions.size() != 1 ||
      batch_dimensions.size() + 2 < operand_shape.dimensions().size()) {
    return false;
  }
  // Check that batch dims, if present, are canonical.
  return IsIota(batch_dimensions);
}

std::pair<HloInstruction*, HloInstruction*> CanonicalizeOperand(
    HloInstruction* operand, absl::Span<const int64_t> original_batch_dims,
    absl::Span<const int64_t> original_contracting_dims,
    tsl::protobuf::RepeatedField<int64_t>* canonical_contracting_dims,
    bool contracting_dim_as_most_minor) {
  const Shape& operand_shape = operand->shape();
  const int64_t rank = operand_shape.dimensions().size();
  const int64_t num_non_contracting_dims =
      rank - original_batch_dims.size() - original_contracting_dims.size();
  std::vector<int64_t> non_contracting_dims;
  non_contracting_dims.reserve(num_non_contracting_dims);
  int64_t contracting_size = 1;
  bool contracting_dynamic = false;
  for (int64_t d : original_contracting_dims) {
    contracting_size *= operand_shape.dimensions(d);
    contracting_dynamic |= operand_shape.is_dynamic_dimension(d);
  }
  int64_t non_contracting_size = 1;
  bool non_contracting_dynamic = false;
  for (int64_t i = 0; i < rank; ++i) {
    if (!absl::c_linear_search(original_contracting_dims, i) &&
        !absl::c_linear_search(original_batch_dims, i)) {
      non_contracting_dims.push_back(i);
      non_contracting_size *= operand_shape.dimensions(i);
      non_contracting_dynamic |= operand_shape.is_dynamic_dimension(i);
    }
  }
  std::vector<int64_t> permutation;
  permutation.reserve(rank);
  permutation.insert(permutation.end(), original_batch_dims.begin(),
                     original_batch_dims.end());
  if (contracting_dim_as_most_minor) {
    permutation.insert(permutation.end(), non_contracting_dims.begin(),
                       non_contracting_dims.end());
    permutation.insert(permutation.end(), original_contracting_dims.begin(),
                       original_contracting_dims.end());
  } else {
    permutation.insert(permutation.end(), original_contracting_dims.begin(),
                       original_contracting_dims.end());
    permutation.insert(permutation.end(), non_contracting_dims.begin(),
                       non_contracting_dims.end());
  }
  HloComputation* computation = operand->parent();
  HloInstruction* transpose_op = nullptr;
  HloInstruction* reshape_input = operand;
  if (!IsIota(permutation)) {
    Shape transpose_shape =
        ShapeUtil::PermuteDimensionsIgnoringLayout(permutation, operand_shape);
    ApplyLayoutAttributes(operand_shape, &transpose_shape);
    transpose_op = computation->AddInstruction(
        HloInstruction::CreateTranspose(transpose_shape, operand, permutation),
        &operand->metadata());
    reshape_input = transpose_op;
  }

  // Keep this operand's own batch dimensions: the lhs and rhs ones can differ
  // in dynamism, and the reshape must not make a static dimension dynamic.
  std::vector<int64_t> reshape_dims;
  std::vector<bool> reshape_dynamic_dims;
  reshape_dims.reserve(original_batch_dims.size() + 2);
  reshape_dynamic_dims.reserve(original_batch_dims.size() + 2);
  for (int64_t batch_dim : original_batch_dims) {
    reshape_dims.push_back(operand_shape.dimensions(batch_dim));
    reshape_dynamic_dims.push_back(
        operand_shape.is_dynamic_dimension(batch_dim));
  }
  const bool keep_non_contracting =
      non_contracting_size != 1 || non_contracting_dynamic;
  if (contracting_dim_as_most_minor) {
    canonical_contracting_dims->Add(original_batch_dims.size() +
                                    (keep_non_contracting ? 1 : 0));
    if (keep_non_contracting) {
      reshape_dims.push_back(non_contracting_size);
      reshape_dynamic_dims.push_back(non_contracting_dynamic);
    }
    reshape_dims.push_back(contracting_size);
    reshape_dynamic_dims.push_back(contracting_dynamic);
  } else {
    canonical_contracting_dims->Add(original_batch_dims.size());
    reshape_dims.push_back(contracting_size);
    reshape_dynamic_dims.push_back(contracting_dynamic);
    if (keep_non_contracting) {
      reshape_dims.push_back(non_contracting_size);
      reshape_dynamic_dims.push_back(non_contracting_dynamic);
    }
  }
  // Reshape the contracting and non-contracting dimensions together.
  Shape reshape_shape = ShapeUtil::MakeShape(
      operand_shape.element_type(), reshape_dims, reshape_dynamic_dims);
  ApplyLayoutAttributes(operand_shape, &reshape_shape);
  return {transpose_op,
          computation->AddInstruction(
              HloInstruction::CreateReshape(reshape_shape, reshape_input),
              &operand->metadata())};
}

// Convert a dot into a canonical form;
// * Non-contracting dimensions are reshaped together,
// * Contracting dimensions are reshaped together,
// * Batch dimensions are the most major dimensions.
// This requires transposing and reshaping of the lhs and rhs, and reshaping the
// output batch to the original shape.
absl::Status CanonicalizeDot(HloDotInstruction* original_dot) {
  auto computation = original_dot->parent();
  const auto& original_dnums = original_dot->dot_dimension_numbers();
  const int64_t num_batch_dims = original_dnums.lhs_batch_dimensions_size();

  HloInstruction* lhs_operand = original_dot->mutable_operand(0);
  HloInstruction* rhs_operand = original_dot->mutable_operand(1);
  DotDimensionNumbers canonical_dnums;
  for (int64_t i = 0; i < num_batch_dims; ++i) {
    canonical_dnums.add_lhs_batch_dimensions(i);
    canonical_dnums.add_rhs_batch_dimensions(i);
  }

  // The canonical form of the lhs is
  // [BatchDims, NonContractingDimsProduct, ContractingsDimsProduct]
  // However, [ContractingDim, NonContractingDim] is considered canonical too.
  // If NonContractingDimsProduct is 1, it is omitted.

  auto [lhs_transpose, reshaped_lhs] =
      CanonicalizeOperand(lhs_operand, original_dnums.lhs_batch_dimensions(),
                          original_dnums.lhs_contracting_dimensions(),
                          canonical_dnums.mutable_lhs_contracting_dimensions(),
                          /*contracting_dim_as_most_minor=*/true);
  // The canonical form of the rhs is
  // [BatchDims, ContractingsDimsProduct, NonContractingDimsProduct]
  // However, [NonContractingDim, ContractingDim] is considered canonical too.
  // If NonContractingDimsProduct is 1, it is omitted.
  auto [rhs_transpose, reshaped_rhs] =
      CanonicalizeOperand(rhs_operand, original_dnums.rhs_batch_dimensions(),
                          original_dnums.rhs_contracting_dimensions(),
                          canonical_dnums.mutable_rhs_contracting_dimensions(),
                          /*contracting_dim_as_most_minor=*/false);

  const Shape& out_shape = original_dot->shape();
  ABSL_ASSIGN_OR_RETURN(Shape canonical_dot_shape,
                        ShapeInference::InferDotOpShape(
                            reshaped_lhs->shape(), reshaped_rhs->shape(),
                            canonical_dnums, out_shape.element_type()));
  for (int64_t i = 0; i < num_batch_dims && i < out_shape.dimensions().size();
       ++i) {
    if (reshaped_rhs->shape().is_dynamic_dimension(i) &&
        out_shape.is_dynamic_dimension(i)) {
      canonical_dot_shape.set_dynamic_dimension(i, true);
    }
  }
  ApplyLayoutAttributes(out_shape, &canonical_dot_shape);
  HloInstruction* dot = computation->AddInstruction(HloInstruction::CreateDot(
      canonical_dot_shape, reshaped_lhs, reshaped_rhs, canonical_dnums,
      original_dot->precision_config()));
  original_dot->SetupDerivedInstruction(dot);
  if (original_dot->has_sharding()) {
    const HloSharding& s = original_dot->sharding();
    if (s.Validate(dot->shape()).ok() &&
        (!s.UseNamedShardingLeaf() ||
         s.named_sharding().dim_shardings().empty() ||
         s.named_sharding().dim_shardings().size() ==
             dot->shape().dimensions().size())) {
      dot->copy_sharding(original_dot);
    } else {
      dot->clear_sharding();
    }
  }
  dot->set_frontend_attributes(original_dot->frontend_attributes());

  HloInstruction* replacement = computation->AddInstruction(
      HloInstruction::CreateReshape(out_shape, dot));
  HloInstruction* lhs_first = lhs_transpose ? lhs_transpose : reshaped_lhs;
  HloInstruction* rhs_first = rhs_transpose ? rhs_transpose : reshaped_rhs;
  for (HloInstruction* pred : original_dot->control_predecessors()) {
    if (pred != original_dot) {
      ABSL_RETURN_IF_ERROR(pred->AddControlDependencyTo(lhs_first));
      ABSL_RETURN_IF_ERROR(pred->AddControlDependencyTo(rhs_first));
    }
  }
  for (HloInstruction* succ : original_dot->control_successors()) {
    if (succ != original_dot) {
      ABSL_RETURN_IF_ERROR(replacement->AddControlDependencyTo(succ));
    }
  }
  ABSL_RETURN_IF_ERROR(original_dot->DropAllControlDeps());
  if (HloModule* module = computation->parent();
      module != nullptr && module->has_schedule() &&
      module->schedule().is_computation_scheduled(computation)) {
    HloInstructionSequence& seq =
        module->schedule().GetOrCreateSequence(computation);
    if (auto it = absl::c_find(seq.instructions(), original_dot);
        it != seq.instructions().end()) {
      int64_t idx = it - seq.instructions().begin();
      for (HloInstruction* op :
           {lhs_transpose, reshaped_lhs, rhs_transpose, reshaped_rhs, dot}) {
        if (op != nullptr) seq.insert_instruction(op, idx++);
      }
      seq.replace_instruction(original_dot, replacement);
    }
  }
  VLOG(3) << "Canonicalizing dot:\n"
          << "\t old: " << original_dot->ToString() << "\n"
          << "\t new: " << dot->ToString() << "\n"
          << "\t   -> " << replacement->ToString();
  ABSL_ASSIGN_OR_RETURN(
      bool replaced,
      computation->ReplaceInstruction(
          original_dot, replacement, /*preserve_sharding=*/true,
          /*relay_control_dependency=*/false, /*remove_unused_operands=*/true,
          /*preserve_frontend_attributes=*/false));
  return replaced ? absl::OkStatus()
                  : absl::InternalError("Failed to replace canonicalized dot");
}

}  // namespace

absl::StatusOr<bool> DotDecomposer::RunOnComputation(
    HloComputation* computation) {
  // Gather all Non-canonical Dot operations.
  std::vector<HloDotInstruction*> non_canonical_dots;
  for (auto inst : computation->instructions_with_info()) {
    if (inst.opcode() != HloOpcode::kDot) continue;
    auto* dot = Cast<HloDotInstruction>(inst.get());
    if (!CanCanonicalizeDot(*dot)) continue;
    const DotDimensionNumbers& dnums = dot->dot_dimension_numbers();
    if (!IsCanonical(dot->operand(0)->shape(),
                     dnums.lhs_contracting_dimensions(),
                     dnums.lhs_batch_dimensions()) ||
        !IsCanonical(dot->operand(1)->shape(),
                     dnums.rhs_contracting_dimensions(),
                     dnums.rhs_batch_dimensions())) {
      non_canonical_dots.push_back(dot);
    }
  }
  bool changed = false;
  for (auto* dot : non_canonical_dots) {
    ABSL_RETURN_IF_ERROR(CanonicalizeDot(dot));
    changed = true;
  }
  return changed;
}

absl::StatusOr<bool> DotDecomposer::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (auto* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    ABSL_ASSIGN_OR_RETURN(bool comp_changed, RunOnComputation(computation));
    changed |= comp_changed;
  }
  return changed;
}

}  // namespace xla
