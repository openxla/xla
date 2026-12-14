/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/hlo/transforms/collectives/all_reduce_contiguous.h"

#include <cstdint>
#include <optional>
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
#include "tsl/platform/errors.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

// Bitcasts `operands` to 1D and concatenates them.
HloInstruction* ConcatenateFlat(HloComputation& computation,
                                absl::Span<HloInstruction* const> operands,
                                PrimitiveType element_type) {
  std::vector<HloInstruction*> flat_operands;
  flat_operands.reserve(operands.size());
  int64_t total_size = 0;
  for (HloInstruction* operand : operands) {
    int64_t num_elements = ShapeUtil::ElementsIn(operand->shape());
    Shape flat_shape = ShapeUtil::MakeShape(element_type, {num_elements});
    flat_operands.push_back(computation.AddInstruction(
        HloInstruction::CreateBitcast(flat_shape, operand)));
    total_size += num_elements;
  }
  Shape concat_shape = ShapeUtil::MakeShape(element_type, {total_size});
  return computation.AddInstruction(HloInstruction::CreateConcatenate(
      concat_shape, flat_operands, /*dimension=*/0));
}

// Slices `contiguous` and bitcasts the slices back to `shapes`.
std::vector<HloInstruction*> SliceAndBitcast(HloComputation& computation,
                                             HloInstruction* contiguous,
                                             absl::Span<const Shape> shapes) {
  std::vector<HloInstruction*> outputs;
  outputs.reserve(shapes.size());
  int64_t offset = 0;
  for (const Shape& shape : shapes) {
    int64_t end = offset + ShapeUtil::ElementsIn(shape);
    Shape flat_shape = ShapeUtil::MakeShape(contiguous->shape().element_type(),
                                            {end - offset});
    HloInstruction* sliced = computation.AddInstruction(
        HloInstruction::CreateSlice(flat_shape, contiguous,
                                    /*start_indices=*/{offset},
                                    /*limit_indices=*/{end},
                                    /*strides=*/{1}));
    outputs.push_back(computation.AddInstruction(
        HloInstruction::CreateBitcast(shape, sliced)));
    offset = end;
  }
  return outputs;
}

// Creates a copy of `all_reduce` that reduces the single `operand`.
HloInstruction* CreateContiguousAllReduce(
    HloComputation& computation, const HloAllReduceInstruction* all_reduce,
    HloInstruction* operand) {
  HloInstruction* new_all_reduce =
      computation.AddInstruction(HloInstruction::CreateAllReduce(
          operand->shape(), {operand}, all_reduce->to_apply(),
          all_reduce->device_list(),
          /*constrain_layout=*/false, all_reduce->channel_id(),
          all_reduce->use_global_device_ids()));
  all_reduce->SetupDerivedInstruction(new_all_reduce);
  return new_all_reduce;
}

std::vector<Shape> OperandShapes(const HloInstruction* instruction) {
  std::vector<Shape> shapes;
  shapes.reserve(instruction->operand_count());
  for (const HloInstruction* operand : instruction->operands()) {
    shapes.push_back(operand->shape());
  }
  return shapes;
}

absl::Status ReplaceWithContiguousAllReduce(
    HloAllReduceInstruction* all_reduce) {
  TF_RET_CHECK(all_reduce);
  TF_RET_CHECK(!all_reduce->has_sharding());

  HloComputation& computation = *all_reduce->parent();  // never null
  for (const HloInstruction* operand : all_reduce->operands()) {
    TF_RET_CHECK(operand->shape().IsArray());
  }

  HloInstruction* concatenated =
      ConcatenateFlat(computation, all_reduce->operands(),
                      all_reduce->operand(0)->shape().element_type());
  HloInstruction* new_all_reduce =
      CreateContiguousAllReduce(computation, all_reduce, concatenated);
  std::vector<HloInstruction*> outputs =
      SliceAndBitcast(computation, new_all_reduce, OperandShapes(all_reduce));

  // Replace original all-reduce with tuple of slices from new all-reduce.
  ABSL_RETURN_IF_ERROR(computation.ReplaceWithNewInstruction(
      all_reduce, HloInstruction::CreateTuple(outputs),
      /*preserve_sharding=*/false,
      /*relay_control_dependency=*/false,
      /*remove_unused_operands=*/true,
      /*preserve_frontend_attributes=*/false));
  return absl::OkStatus();
}

// Collectives groups may contain only collectives, and other main-thread async
// computations must wrap a single instruction, so a contiguous all-reduce in
// one gets its concatenate before the async-start and its slices after the
// async-done. Returns false and leaves the all-reduce unchanged unless its
// operands are parameters and its results are returned from the root.
absl::StatusOr<bool> HoistContiguousAllReduce(
    HloAllReduceInstruction* all_reduce) {
  TF_RET_CHECK(!all_reduce->has_sharding());
  HloComputation* async_computation = all_reduce->parent();

  std::optional<HloInstruction*> start =
      async_computation->GetUniqueCaller(HloOpcode::kAsyncStart);
  if (!start.has_value() || (*start)->user_count() != 1 ||
      (*start)->users()[0]->opcode() != HloOpcode::kAsyncDone) {
    return false;
  }
  HloInstruction* async_start = *start;
  HloInstruction* async_done = async_start->users()[0];
  HloComputation* parent = async_start->parent();

  if (all_reduce->HasControlDependencies() ||
      !absl::c_all_of(all_reduce->operands(), [](const HloInstruction* op) {
        return op->opcode() == HloOpcode::kParameter && op->shape().IsArray();
      })) {
    return false;
  }

  // For every root element, the index of the all-reduce result it returns, or
  // nullopt if it returns something else.
  HloInstruction* root = async_computation->root_instruction();
  std::vector<std::optional<int64_t>> result_indices;
  if (root == all_reduce) {
    for (int64_t i = 0; i < all_reduce->operand_count(); ++i) {
      result_indices.push_back(i);
    }
  } else if (root->opcode() == HloOpcode::kTuple) {
    for (const HloInstruction* user : all_reduce->users()) {
      if (user->opcode() != HloOpcode::kGetTupleElement ||
          user->HasControlDependencies() ||
          absl::c_any_of(user->users(),
                         [&](const HloInstruction* u) { return u != root; })) {
        return false;
      }
    }
    for (const HloInstruction* operand : root->operands()) {
      bool is_result = operand->opcode() == HloOpcode::kGetTupleElement &&
                       operand->operand(0) == all_reduce;
      result_indices.push_back(is_result ? std::optional(operand->tuple_index())
                                         : std::nullopt);
    }
  } else {
    return false;
  }

  // Concatenate the async-start operands that feed the all-reduce.
  std::vector<HloInstruction*> start_operands;
  for (const HloInstruction* parameter : all_reduce->operands()) {
    start_operands.push_back(
        async_start->mutable_operand(parameter->parameter_number()));
  }
  HloInstruction* concatenated = ConcatenateFlat(
      *parent, start_operands, all_reduce->operand(0)->shape().element_type());

  // All-reduce the concatenation passed in as a new parameter, and return the
  // contiguous result after the other root elements. An all-reduce root stays
  // the root, so that a single-instruction async computation remains one.
  HloInstruction* contiguous_parameter = async_computation->AddParameter(
      HloInstruction::CreateParameter(async_computation->num_parameters(),
                                      concatenated->shape(), "contiguous"));
  HloInstruction* new_all_reduce = CreateContiguousAllReduce(
      *async_computation, all_reduce, contiguous_parameter);
  HloInstruction* new_root = new_all_reduce;
  if (root != all_reduce) {
    std::vector<HloInstruction*> root_operands;
    for (int64_t i = 0; i < result_indices.size(); ++i) {
      if (!result_indices[i].has_value()) {
        root_operands.push_back(root->mutable_operand(i));
      }
    }
    root_operands.push_back(new_all_reduce);
    new_root = async_computation->AddInstruction(
        HloInstruction::CreateTuple(root_operands));
  }
  async_computation->set_root_instruction(new_root,
                                          /*accept_different_shape=*/true);

  std::vector<Shape> result_shapes = OperandShapes(all_reduce);
  if (root != all_reduce) {
    ABSL_RETURN_IF_ERROR(async_computation->RemoveInstruction(root));
    std::vector<HloInstruction*> users(all_reduce->users().begin(),
                                       all_reduce->users().end());
    for (HloInstruction* user : users) {
      ABSL_RETURN_IF_ERROR(async_computation->RemoveInstruction(user));
    }
  }
  ABSL_RETURN_IF_ERROR(async_computation->RemoveInstruction(all_reduce));

  // Pass only the parameters that are still used.
  std::vector<HloInstruction*> new_start_operands;
  for (HloInstruction* parameter :
       async_computation->parameter_instructions()) {
    if (parameter == contiguous_parameter) {
      new_start_operands.push_back(concatenated);
    } else if (parameter->user_count() > 0) {
      new_start_operands.push_back(
          async_start->mutable_operand(parameter->parameter_number()));
    }
  }
  ABSL_RETURN_IF_ERROR(
      async_computation->RemoveUnusedParametersFromAnyComputation());

  std::vector<Shape> start_shapes(async_start->shape().tuple_shapes().begin(),
                                  async_start->shape().tuple_shapes().end());
  std::vector<Shape> operand_shapes;
  operand_shapes.reserve(new_start_operands.size());
  for (const HloInstruction* operand : new_start_operands) {
    operand_shapes.push_back(operand->shape());
  }
  start_shapes[0] = ShapeUtil::MakeTupleShape(operand_shapes);
  start_shapes[1] = new_root->shape();
  HloInstruction* new_start = parent->AddInstruction(
      HloInstruction::CreateAsyncStart(ShapeUtil::MakeTupleShape(start_shapes),
                                       new_start_operands, async_computation,
                                       async_start->async_execution_thread()),
      async_start->name());
  HloInstruction* new_done = parent->AddInstruction(
      HloInstruction::CreateAsyncDone(new_root->shape(), new_start),
      async_done->name());
  for (auto [old_instr, new_instr] :
       {std::pair(async_start, new_start), std::pair(async_done, new_done)}) {
    old_instr->SetupDerivedInstruction(new_instr);
    new_instr->CopyBackendConfigFrom(old_instr);
    ABSL_RETURN_IF_ERROR(new_instr->CopyAllControlDepsFrom(old_instr));
    ABSL_RETURN_IF_ERROR(old_instr->DropAllControlDeps());
  }

  // Rebuild the original results after the async-done.
  auto get_result = [&](int64_t index) {
    return parent->AddInstruction(HloInstruction::CreateGetTupleElement(
        new_done->shape().tuple_shapes(index), new_done, index));
  };
  HloInstruction* contiguous = new_root == new_all_reduce
                                   ? new_done
                                   : get_result(new_root->operand_count() - 1);
  std::vector<HloInstruction*> sliced =
      SliceAndBitcast(*parent, contiguous, result_shapes);
  std::vector<HloInstruction*> results;
  results.reserve(result_indices.size());
  int64_t next_result = 0;
  for (const std::optional<int64_t>& index : result_indices) {
    results.push_back(index.has_value() ? sliced[*index]
                                        : get_result(next_result++));
  }

  std::vector<HloInstruction*> done_users(async_done->users().begin(),
                                          async_done->users().end());
  for (HloInstruction* user : done_users) {
    if (user->opcode() == HloOpcode::kGetTupleElement) {
      ABSL_RETURN_IF_ERROR(
          user->ReplaceAllUsesWith(results[user->tuple_index()]));
      ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(user));
    }
  }
  if (async_done->user_count() > 0 ||
      async_done == parent->root_instruction()) {
    ABSL_RETURN_IF_ERROR(async_done->ReplaceAllUsesWith(
        parent->AddInstruction(HloInstruction::CreateTuple(results))));
  }
  ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(async_done));
  ABSL_RETURN_IF_ERROR(parent->RemoveInstruction(async_start));
  return true;
}

}  // namespace

absl::StatusOr<bool> AllReduceContiguous::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  VLOG(1) << "Running AllReduceContiguous";

  if (hlo_query::ContainsLayoutConstrainedAllReduce(*module)) {
    VLOG(1)
        << "Skip AllReduceContiguous because the module contains all-reduce "
           "with constrained layouts";
    return false;
  }

  std::vector<HloAllReduceInstruction*> all_reduces;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kAllReduce &&
          instruction->operand_count() > 1) {
        all_reduces.push_back(Cast<HloAllReduceInstruction>(instruction));
      }
    }
  }

  bool changed = false;
  for (HloAllReduceInstruction* all_reduce : all_reduces) {
    HloComputation* computation = all_reduce->parent();
    if (computation->IsRestrictedAsyncComputation() ||
        computation->IsCollectivesGroupComputation()) {
      ABSL_ASSIGN_OR_RETURN(bool hoisted, HoistContiguousAllReduce(all_reduce));
      changed |= hoisted;
      continue;
    }
    ABSL_RETURN_IF_ERROR(ReplaceWithContiguousAllReduce(all_reduce));
    changed = true;
  }
  return changed;
}

}  // namespace xla
