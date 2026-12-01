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

#include "xla/hlo/transforms/expanders/scatter_utils.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/transforms/call_inliner.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {

absl::StatusOr<HloInstruction*> TransposeIndexVectorDimToLast(
    HloInstruction* scatter_indices, int64_t index_vector_dim) {
  const Shape& scatter_indices_shape = scatter_indices->shape();
  if (index_vector_dim + 1 >=
      static_cast<int64_t>(scatter_indices_shape.dimensions().size())) {
    return scatter_indices;
  }

  std::vector<int64_t> permutation;
  permutation.reserve(scatter_indices_shape.dimensions().size());
  for (int64_t i = 0; i < scatter_indices_shape.dimensions().size(); i++) {
    if (i != index_vector_dim) {
      permutation.push_back(i);
    }
  }
  permutation.push_back(index_vector_dim);
  return MakeTransposeHlo(scatter_indices, permutation);
}

absl::StatusOr<HloInstruction*> PermuteScatterAndWindowDims(
    HloInstruction* updates, absl::Span<const int64_t> update_window_dims) {
  std::vector<int64_t> permutation;
  const int64_t updates_rank = updates->shape().dimensions().size();
  permutation.reserve(updates_rank);

  for (int64_t i = 0; i < updates_rank; ++i) {
    bool is_scatter_dim = !absl::c_binary_search(update_window_dims, i);
    if (is_scatter_dim) {
      permutation.push_back(i);
    }
  }
  for (int64_t window_dim : update_window_dims) {
    permutation.push_back(window_dim);
  }

  return MakeTransposeHlo(updates, permutation);
}

// Expands or contracts the scatter indices in the updates tensor.
absl::StatusOr<HloInstruction*> AdjustScatterDims(
    const Shape& scatter_indices_shape, HloInstruction* updates,
    int64_t index_vector_dim) {
  int64_t num_scatter_dims = scatter_indices_shape.dimensions().size();
  if (index_vector_dim < num_scatter_dims) {
    --num_scatter_dims;
  }
  if (num_scatter_dims == 0) {
    // If there are no scatter dims, this must be a dynamic-update-slice kind of
    // scatter. In this case, we prepend a degenerate dimension to work
    // uniformly in the while loop.
    return PrependDegenerateDims(updates, 1);
  }
  return CollapseFirstNDims(updates, num_scatter_dims);
}

absl::StatusOr<HloInstruction*> CanonicalizeScatterIndices(
    HloInstruction* scatter_indices, int64_t index_vector_dim) {
  // Transpose the non-index-vector dimensions to the front.
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * transposed_scatter_indices,
      TransposeIndexVectorDimToLast(scatter_indices, index_vector_dim));
  if (scatter_indices->shape().dimensions().size() == index_vector_dim + 1 &&
      scatter_indices->shape().dimensions(index_vector_dim) == 1) {
    auto new_shape =
        ShapeUtil::DeleteDimension(index_vector_dim, scatter_indices->shape());
    ABSL_ASSIGN_OR_RETURN(scatter_indices,
                          MakeReshapeHlo(new_shape, scatter_indices));
  }
  bool indices_are_scalar =
      index_vector_dim == scatter_indices->shape().dimensions().size();

  // The number of dimensions in scatter_indices that are index dimensions.
  const int64_t index_dims_in_scatter_indices = indices_are_scalar ? 0 : 1;

  // If there is only one index (i.e. scatter_indices has rank 1 and this
  // scatter is really just a dynamic update slice) add a leading degenerate
  // dimension for uniformity.  Otherwise create a "collapsed" leading dimension
  // that subsumes all of the non-index-vector dimensions.
  const Shape& shape = transposed_scatter_indices->shape();
  if (shape.dimensions().size() == index_dims_in_scatter_indices) {
    return PrependDegenerateDims(transposed_scatter_indices, 1);
  }
  // Collapse all but the dimensions (0 or 1) in scatter_indices containing
  // the index vectors.
  return CollapseFirstNDims(
      transposed_scatter_indices,
      shape.dimensions().size() - index_dims_in_scatter_indices);
}

absl::StatusOr<HloComputation*> CallAndGetOutput(HloComputation* original,
                                                 int output_index) {
  HloInstruction* original_root = original->root_instruction();
  if (!original_root->shape().IsTuple()) {
    return original;
  }
  HloComputation* new_comp = [&] {
    HloComputation::Builder builder(
        absl::StrCat(original->name(), ".dup.", output_index));
    for (int i = 0, n = original->num_parameters(); i < n; ++i) {
      HloInstruction* original_param = original->parameter_instruction(i);
      builder.AddInstruction(HloInstruction::CreateParameter(
          i, original_param->shape(), original_param->name()));
    }
    return original->parent()->AddEmbeddedComputation(builder.Build());
  }();
  HloInstruction* call_original = new_comp->AddInstruction(
      HloInstruction::CreateCall(original_root->shape(),
                                 new_comp->parameter_instructions(), original));
  call_original->set_original_value(
      std::make_shared<OriginalValue>(call_original->shape(),
                                      /*call_hierarchy=*/""));
  new_comp->set_root_instruction(
      new_comp->AddInstruction(
          HloInstruction::CreateGetTupleElement(call_original, output_index)),
      /*accept_different_shape=*/true);
  ABSL_RETURN_IF_ERROR(CallInliner::Inline(call_original).status());
  return new_comp;
}

absl::StatusOr<HloComputation*> CallComputationAndGetIthOutputWithBinaryParams(
    HloComputation* original, int output_index) {
  if (original == nullptr || original->root_instruction() == nullptr) {
    return absl::InvalidArgumentError("Null scatter combiner.");
  }
  HloInstruction* original_root = original->root_instruction();
  int64_t num_params = original->num_parameters();
  if (!original_root->shape().IsTuple()) {
    if (output_index != 0 || num_params != 2) {
      return absl::InvalidArgumentError("Invalid scalar scatter combiner.");
    }
    return original;
  }
  int64_t num_outputs = original_root->shape().tuple_shapes().size();
  if (original->parent() == nullptr || output_index < 0 ||
      output_index >= num_outputs || num_params % 2 != 0 ||
      num_params / 2 != num_outputs) {
    return absl::InvalidArgumentError("Invalid variadic scatter combiner.");
  }
  const int64_t rhs_index = output_index + num_outputs;
  const HloInstruction* out = original_root->opcode() == HloOpcode::kTuple
                                  ? original_root->operand(output_index)
                                  : original_root;
  std::vector<const HloInstruction*> stack = {out};
  absl::flat_hash_set<const HloInstruction*> seen = {out};
  while (!stack.empty()) {
    const HloInstruction* h = stack.back();
    stack.pop_back();
    if (h->opcode() == HloOpcode::kParameter &&
        h->parameter_number() != output_index &&
        h->parameter_number() != rhs_index) {
      return absl::InvalidArgumentError("Cross-coupled scatter combiner.");
    }
    for (const HloInstruction* op : h->operands()) {
      if (seen.insert(op).second) {
        stack.push_back(op);
      }
    }
  }
  for (int64_t i = 0; i < num_params; ++i) {
    const Shape& s = original->parameter_instruction(i)->shape();
    if (i != output_index && i != rhs_index &&
        (!s.IsArray() || s.is_unbounded_dynamic())) {
      return absl::InvalidArgumentError("Invalid unused combiner parameter.");
    }
  }
  HloComputation* new_comp = [&] {
    HloComputation::Builder builder(
        absl::StrCat(original->name(), ".dup.", output_index));
    HloInstruction* original_param_lhs =
        original->parameter_instruction(output_index);
    builder.AddInstruction(HloInstruction::CreateParameter(
        0, original_param_lhs->shape(), original_param_lhs->name()));
    HloInstruction* original_param_rhs =
        original->parameter_instruction(rhs_index);
    builder.AddInstruction(HloInstruction::CreateParameter(
        1, original_param_rhs->shape(), original_param_rhs->name()));
    HloComputation* c =
        original->parent()->AddEmbeddedComputation(builder.Build());
    c->SetExecutionThread(original->execution_thread());
    return c;
  }();
  std::vector<HloInstruction*> operands;
  operands.reserve(num_params);
  for (int64_t i = 0; i < num_params; ++i) {
    const Shape& s = original->parameter_instruction(i)->shape();
    operands.push_back(
        i == output_index ? new_comp->parameter_instruction(0)
        : i == rhs_index
            ? new_comp->parameter_instruction(1)
            : BroadcastZeros(new_comp, ShapeUtil::MakeStaticShape(s)));
  }

  HloInstruction* call_original = new_comp->AddInstruction(
      HloInstruction::CreateCall(original_root->shape(), operands, original));
  call_original->set_original_value(
      std::make_shared<OriginalValue>(call_original->shape(),
                                      /*call_hierarchy=*/""));
  new_comp->set_root_instruction(
      new_comp->AddInstruction(
          HloInstruction::CreateGetTupleElement(call_original, output_index)),
      /*accept_different_shape=*/true);
  ABSL_RETURN_IF_ERROR(CallInliner::Inline(call_original).status());
  HloInstruction* r = new_comp->root_instruction();
  if (r->opcode() == HloOpcode::kGetTupleElement &&
      r->operand(0)->opcode() == HloOpcode::kTuple &&
      !r->HasControlDependencies() &&
      !r->operand(0)->HasControlDependencies()) {
    new_comp->set_root_instruction(
        r->mutable_operand(0)->mutable_operand(output_index),
        /*accept_different_shape=*/true);
  }
  for (auto post = new_comp->MakeInstructionPostOrder(); !post.empty();
       post.pop_back()) {
    HloInstruction* h = post.back();
    if (h->user_count() == 0 && h != new_comp->root_instruction() &&
        !h->HasSideEffect() && new_comp->IsSafelyRemovable(h)) {
      ABSL_RETURN_IF_ERROR(new_comp->RemoveInstruction(h));
    }
  }
  return new_comp;
}

int64_t ScatterIndicesCount(const HloScatterInstruction* scatter) {
  // Compute the number of indices we should scatter into the operand.
  const HloInstruction* scatter_indices = scatter->scatter_indices();
  const Shape& scatter_indices_shape = scatter_indices->shape();
  const ScatterDimensionNumbers& dim_numbers =
      scatter->scatter_dimension_numbers();
  int64_t scatter_loop_trip_count = 1;
  bool overflow = false;
  for (int64_t i = 0, e = scatter_indices_shape.dimensions().size(); i < e;
       i++) {
    if (i != dim_numbers.index_vector_dim()) {
      const int64_t dim = scatter_indices_shape.dimensions(i);
      if (dim == 0) {
        return 0;
      }
      if (dim < 0 ||
          scatter_loop_trip_count > std::numeric_limits<int64_t>::max() / dim) {
        overflow = true;
      } else if (!overflow) {
        scatter_loop_trip_count *= dim;
      }
    }
  }
  return overflow ? std::numeric_limits<int64_t>::max()
                  : scatter_loop_trip_count;
}

bool IsScatterCombinerAssociative(const HloComputation* combiner) {
  // Consider simple binary combiner functions only.
  if (combiner == nullptr || combiner->instruction_count() != 3 ||
      combiner->num_parameters() != 2) {
    return false;
  }
  const HloInstruction* root = combiner->root_instruction();
  const HloInstruction* p0 = combiner->parameter_instruction(0);
  const HloInstruction* p1 = combiner->parameter_instruction(1);
  if (!root->shape().IsArray() || root->operand_count() != 2 ||
      !((root->operand(0) == p0 && root->operand(1) == p1) ||
        (root->operand(0) == p1 && root->operand(1) == p0))) {
    return false;
  }
  switch (root->opcode()) {
    // Minimum and Maximum are common associative combiners.
    case HloOpcode::kMinimum:
    case HloOpcode::kMaximum:
      return true;
    // Other common combiners are associative at least for integer arithmetic.
    case HloOpcode::kAdd:
    case HloOpcode::kMultiply:
      return root->shape().AreAllLeavesIntegers();
    case HloOpcode::kAnd:
    case HloOpcode::kOr:
    case HloOpcode::kXor:
      return root->shape().AreAllLeavesIntegers() ||
             root->shape().element_type() == PRED;
    default:
      return false;
  }
}

bool IsScatterDeterministic(const HloScatterInstruction* scatter) {
  if (scatter->unique_indices()) {
    return true;
  }
  if (IsScatterCombinerAssociative(scatter->to_apply())) {
    return true;
  }
  if (ScatterIndicesCount(scatter) <= 1) {
    return true;
  }
  return false;
}
}  // namespace xla
