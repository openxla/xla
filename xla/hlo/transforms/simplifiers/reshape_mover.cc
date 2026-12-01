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

#include "xla/hlo/transforms/simplifiers/reshape_mover.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/platform/errors.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_context.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/pass/hlo_pass_options.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/permutation_util.h"
#include "xla/primitive_util.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/util.h"

namespace xla {

namespace {

// In this file, let a "rearrange" op be a reshape or a transpose.
bool IsRearrange(const HloInstruction* instruction) {
  return instruction->opcode() == HloOpcode::kReshape ||
         instruction->opcode() == HloOpcode::kTranspose;
}

int64_t GetMemorySpace(const Shape& shape) {
  return shape.has_layout() ? shape.layout().memory_space()
                            : Layout::kDefaultMemorySpace;
}

void CopyMemorySpace(const Shape& src, Shape* dst) {
  const int64_t space = GetMemorySpace(src);
  if (dst->has_layout()) {
    dst->mutable_layout()->set_memory_space(space);
  } else if (space != Layout::kDefaultMemorySpace) {
    LayoutUtil::SetToDefaultLayout(dst);
    dst->mutable_layout()->set_memory_space(space);
  }
}

bool IsSinkableRearrange(const HloInstruction* instruction) {
  if (!IsRearrange(instruction)) {
    return false;
  }
  const Shape& out = instruction->shape();
  const Shape& in = instruction->operand(0)->shape();
  return !out.is_unbounded_dynamic() && !in.is_unbounded_dynamic() &&
         GetMemorySpace(out) == GetMemorySpace(in);
}

bool SameDimensionsAndBounds(const Shape& a, const Shape& b) {
  return a.dimensions() == b.dimensions() &&
         a.dynamic_dimensions() == b.dynamic_dimensions();
}

// True for rank-0 operands of non-scalar elementwise ops (e.g. scalar predicate
// of kSelect or scalar min/max of kClamp), which pass through un-rearranged.
bool IsImplicitScalar(const HloInstruction* instruction,
                      const HloInstruction* operand) {
  return !ShapeUtil::IsScalar(instruction->shape()) &&
         ShapeUtil::IsScalar(operand->shape());
}

// Returns whether `a` and `b` are equivalent sinkable reshapes/transposes.
bool AreEquivalentRearranges(const HloInstruction* a, const HloInstruction* b) {
  if (a == b) {
    return true;
  }
  if (!IsSinkableRearrange(a) || !IsSinkableRearrange(b) ||
      a->opcode() != b->opcode() ||
      !SameDimensionsAndBounds(a->shape(), b->shape())) {
    return false;
  }
  switch (a->opcode()) {
    case HloOpcode::kTranspose:
      return a->dimensions() == b->dimensions() &&
             SameDimensionsAndBounds(a->operand(0)->shape(),
                                     b->operand(0)->shape());
    case HloOpcode::kReshape: {
      const Shape& a_in = a->operand(0)->shape();
      if (!SameDimensionsAndBounds(a_in, b->operand(0)->shape())) {
        return false;
      }
      if (a->operand(0) == b->operand(0)) {
        return true;
      }
      const int64_t dyn_dims = absl::c_count(a_in.dynamic_dimensions(), true);
      return dyn_dims == 0 ||
             (dyn_dims == 1 && !ShapeUtil::IsZeroElementArray(a_in));
    }
    default:
      return false;
  }
}

bool OnlyInsertsDeletesOrPermutes1SizedDims(const HloInstruction* rearrange) {
  if (rearrange->opcode() == HloOpcode::kReshape) {
    return rearrange->ReshapeMerelyInsertsOrDeletes1SizedDimensions()
        .has_value();
  }
  if (rearrange->opcode() == HloOpcode::kTranspose) {
    int64_t prev_non_degenerate_dim = -1;
    for (int64_t dim : rearrange->dimensions()) {
      if (rearrange->operand(0)->shape().dimensions(dim) != 1) {
        if (dim < prev_non_degenerate_dim) {
          return false;
        }
        prev_non_degenerate_dim = dim;
      }
    }
    return true;
  }
  return false;
}

bool ProducedByContraction(const HloInstruction* instr) {
  while (HloPredicateIsOp<HloOpcode::kConvert, HloOpcode::kReducePrecision>(
      instr)) {
    instr = instr->operand(0);
  }
  return HloPredicateIsOp<HloOpcode::kDot, HloOpcode::kConvolution,
                          HloOpcode::kRaggedDot>(instr);
}

bool AllUsersAreRearranges(const HloInstruction* instr) {
  return instr != instr->parent()->root_instruction() &&
         !instr->users().empty() && absl::c_all_of(instr->users(), IsRearrange);
}

bool AllUsersAreCustomCalls(const HloInstruction* instr) {
  return instr != instr->parent()->root_instruction() &&
         !instr->users().empty() &&
         absl::c_all_of(instr->users(),
                        HloPredicateIsOp<HloOpcode::kCustomCall>);
}

}  // namespace

// Returns true if `instr` can easily change its shape according to the inverse
// of `rearrange`, which must be a kReshape or kTranspose op.
bool ReshapeMover::CanTriviallyRearrange(const HloInstruction* instr,
                                         const HloInstruction* rearrange) {
  CHECK(IsRearrange(rearrange)) << rearrange->ToString();

  // Check for nop reshapes / transposes.  These are, by definition, trivial.
  // These "shouldn't happen", because algsimp should run before this pass.  But
  // sometimes they appear anyway, e.g. because algsimp does not run to a fixed
  // point before this pass runs.
  if (rearrange->opcode() == HloOpcode::kReshape &&
      rearrange->shape().dimensions() ==
          rearrange->operand(0)->shape().dimensions() &&
      ShapeUtil::Equal(rearrange->shape(), rearrange->operand(0)->shape())) {
    return true;
  }
  if (rearrange->opcode() == HloOpcode::kTranspose &&
      IsIdentityPermutation(rearrange->dimensions()) &&
      SameDimensionsAndBounds(rearrange->shape(),
                              rearrange->operand(0)->shape())) {
    return true;
  }
  if (rearrange->shape().is_dynamic() ||
      rearrange->operand(0)->shape().is_dynamic() ||
      instr->shape().is_dynamic()) {
    return false;
  }

  // NOTE: Technically a sequence of rearrange(rearrange(constant)) is also
  // trivially rearrangeable, so we might be tempted to simply recurse if
  // instruction is kReshape or kTranspose.
  //
  // But it's not that simple. E.g. reshape(reshape(rng)) is only trivially
  // reshapable if *all* instructions in the chain have user_count == 1. And
  // reshape(scalar) isn't trivial at all if the reshape itself isn't scalar.
  //
  // So don't handle these chains, unless you update the tests and code to deal
  // with these properly. One idea is to add a pass immediately beforehand that
  // collapses trivial runs of reshapes / transposes.

  // A constant can trivially rearrange the literal it holds.
  if (instr->opcode() == HloOpcode::kConstant) {
    return true;
  }

  // An Rng instruction can be any shape as long as it has one user. Two copies
  // of the same Rng would be problematic if an Rng of a different shape would
  // produce random numbers in a different order.
  if (instr->opcode() == HloOpcode::kRng && instr->user_count() == 1) {
    return true;
  }

  if (instr->opcode() == HloOpcode::kBroadcast) {
    // Cowardly refuse to handle broadcasts where the broadcast dims are not
    // sorted.  Such broadcasts are basically transposes, which is confusing.
    if (!absl::c_is_sorted(instr->dimensions())) {
      return false;
    }

    // reshape(broadcast(x)) is trivially representable as broadcast'(x) if
    //  * the reshape does not modify any of the broadcasted dims, or
    //  * x is scalar or effective rank 1 (in which case, the reshape is trivial
    //    even if it *does* modify broadcasted dims).
    //
    // (It doesn't really matter, but note that we go *from* rearrange->shape()
    // *to* its operand shape -- not the other way around -- because we're
    // interested in applying the *inverse* of the rearrange.
    //
    // TODO(jlebar): Get rid of the reshape_of_1d_broadcast_is_cheap check on
    // the ReshapeLeavesDimensionsUnmodified branch.  I think this is needed
    // only because algsimp doesn't currently do this simplification itself.
    if (rearrange->opcode() == HloOpcode::kReshape) {
      return ShapeUtil::IsScalar(instr->operand(0)->shape()) ||
             (options_.reshape_of_1d_broadcast_is_cheap &&
              ShapeUtil::TrueNumDimensions(instr->operand(0)->shape()) <= 1) ||
             (options_.reshape_of_1d_broadcast_is_cheap &&
              ShapeUtil::ReshapeLeavesDimensionsUnmodified(
                  /*from_shape=*/rearrange->shape(),
                  /*to_shape=*/rearrange->operand(0)->shape(),
                  instr->dimensions())
                  .has_value());
    }

    // Similarly, transpose(broadcast(x)) is trivially representable as
    // broadcast'(x) if the transpose does not change the relative order of any
    // of the broadcasted dims.
    //
    // (The permutation we're interested in is the inverse of `transpose`
    // because we're considering applying transpose' to the broadcast operand.
    // Although like in the case of kReshape, this doesn't really matter,
    // because the inverse permutation leaves the relative order of the dims
    // unchanged iff the non-inverse permutation leaves them unchanged.)
    if (rearrange->opcode() == HloOpcode::kTranspose) {
      const absl::Span<const int64_t> perm = rearrange->dimensions();
      int64_t prev = -1;
      for (int64_t dim : instr->dimensions()) {
        if (perm[dim] < prev) {
          return false;
        }
        prev = perm[dim];
      }
      return true;
    }
  }

  return false;
}

const HloInstruction* ReshapeMover::FirstNontrivialRearrange(
    const HloInstruction* instruction) {
  for (const HloInstruction* operand : instruction->operands()) {
    if (!IsImplicitScalar(instruction, operand) &&
        IsSinkableRearrange(operand) &&
        !CanTriviallyRearrange(operand->operand(0), operand)) {
      return operand;
    }
  }
  return nullptr;
}

// Returns the defining rearrange if `instruction` is a reshape-move candidate:
//
//   * at least one non-scalar-broadcast operand is a nontrivial sinkable
//     rearrange, and
//   * all other rearrange operands are equivalent, and
//   * we can trivially apply the inverse rearrange to all remaining operands.
const HloInstruction* ReshapeMover::FindReshapeMoveRearrange(
    HloInstruction* instruction) {
  if (VLOG_IS_ON(5)) {
    VLOG(5) << "** Checking instruction: "
            << instruction->ToString(
                   HloPrintOptions().set_print_metadata(false));
  }

  // Only perform reshape-move for elementwise instructions with static or
  // bounded-dynamic shapes.
  if (!instruction->IsElementwise() || instruction->operand_count() == 0 ||
      instruction->shape().is_unbounded_dynamic()) {
    return nullptr;
  }

  const HloInstruction* rearrange = FirstNontrivialRearrange(instruction);
  if (rearrange == nullptr) {
    return nullptr;
  }
  // Do not sink data reordering reshapes or transposes across widening
  // converts unless the source comes from a contraction (so sinking exposes the
  // convert for contraction epilogue fusion or cast folding), the source is a
  // slice (so sinking keeps the slice adjacent to the convert for fusion
  // instead of materializing a standalone slice and rearrange), every user of
  // the convert is itself a rearrange (so adjacent rearranges collapse), or
  // every user of the convert is a custom call (which cannot absorb the
  // convert, so sinking lets conversion folding merge the convert into the
  // rearrange). Otherwise sinking runs the rearrange in the wider element type,
  // inflating intermediate buffer size and blocking convert fusion into
  // downstream consumers, while fighting ConvertMover. Rearranges that only
  // insert, delete, or permute degenerate dimensions of size 1 stay allowed.
  if (options_.keep_rearrange_before_widening_convert &&
      instruction->opcode() == HloOpcode::kConvert &&
      primitive_util::BitWidth(rearrange->shape().element_type()) <
          primitive_util::BitWidth(instruction->shape().element_type()) &&
      !OnlyInsertsDeletesOrPermutes1SizedDims(rearrange) &&
      !ProducedByContraction(rearrange->operand(0)) &&
      !HloPredicateIsOp<HloOpcode::kSlice>(rearrange->operand(0)) &&
      !AllUsersAreRearranges(instruction) &&
      !AllUsersAreCustomCalls(instruction)) {
    return nullptr;
  }
  for (const HloInstruction* operand : instruction->operands()) {
    if (operand == rearrange || IsImplicitScalar(instruction, operand)) {
      continue;
    }
    if (IsRearrange(operand) ? !AreEquivalentRearranges(operand, rearrange)
                             : !CanTriviallyRearrange(operand, rearrange)) {
      return nullptr;
    }
  }
  return rearrange;
}

// Returns a reshape/transpose of `operand` according to the inverse of
// `rearrange`.
//
// This will often create redundant operations that we expect to be eliminated
// by algsimp.  For example, if we have an operand transpose(x), this will
// produce transpose'(transpose(x)), which can be simplified to x.
absl::StatusOr<HloInstruction*> ReshapeMover::ApplyInverseRearrange(
    const HloInstruction* rearrange, HloInstruction* operand,
    absl::Span<const int64_t> inverse_permutation) {
  switch (rearrange->opcode()) {
    case HloOpcode::kReshape: {
      // To make algsimp's life a little easier, don't create a nop reshape, or
      // a nop 2-reshape chain.
      Shape new_shape = ShapeUtil::ChangeElementType(
          rearrange->operand(0)->shape(), operand->shape().element_type());
      UpdateLayout(&new_shape);
      CopyMemorySpace(operand->shape(), &new_shape);
      if (operand->shape() == new_shape) {
        return operand;
      }
      if (operand->opcode() == HloOpcode::kReshape &&
          !operand->HasControlDependencies() &&
          ShapeUtil::Equal(new_shape, operand->operand(0)->shape())) {
        return operand->mutable_operand(0);
      }
      return MakeReshapeHlo(new_shape, operand);
    }
    case HloOpcode::kTranspose: {
      if (inverse_permutation.empty()) {
        return operand;
      }
      ABSL_ASSIGN_OR_RETURN(HloInstruction * inv,
                            MakeTransposeHlo(operand, inverse_permutation));
      CopyMemorySpace(operand->shape(), inv->mutable_shape());
      return inv;
    }
    default:
      LOG(FATAL) << "Invalid rearrange op: " << rearrange->ToString();
  }
}

// Actually performs the reshape-move transformation -- that is, sinks the
// reshape or transpose operands of `instruction` across it.
absl::StatusOr<bool> ReshapeMover::SinkRearrangeOperands(
    HloInstruction* instruction, const HloInstruction* rearrange) {
  HloComputation* computation = instruction->parent();
  CHECK(rearrange != nullptr);

  Shape new_operand_shape = rearrange->operand(0)->shape();
  if (VLOG_IS_ON(3)) {
    auto print_no_metadata = HloPrintOptions().set_print_metadata(false);
    VLOG(3) << "** Sinking reshape or transpose: "
            << instruction->ToString(print_no_metadata)
            << "\n\tfirst rearrange operand: "
            << rearrange->ToString(print_no_metadata)
            << "\n\tnew operand shape: "
            << ShapeUtil::HumanStringWithLayout(new_operand_shape);
  }

  absl::InlinedVector<int64_t, 4> inverse_perm;
  if (rearrange->opcode() == HloOpcode::kTranspose &&
      !IsIdentityPermutation(rearrange->dimensions())) {
    inverse_perm = InversePermutation<absl::InlinedVector<int64_t, 4>>(
        rearrange->dimensions());
  }

  const auto& orig_operands = instruction->operands();
  absl::InlinedVector<HloInstruction*, 3> operands(orig_operands.begin(),
                                                   orig_operands.end());
  for (size_t i = 0; i < operands.size(); ++i) {
    if (IsImplicitScalar(instruction, operands[i])) {
      continue;
    }
    bool reused = false;
    for (size_t j = 0; j < i; ++j) {
      if (orig_operands[j] == orig_operands[i]) {
        operands[i] = operands[j];
        reused = true;
        break;
      }
    }
    if (!reused) {
      ABSL_ASSIGN_OR_RETURN(
          operands[i],
          ApplyInverseRearrange(rearrange, operands[i], inverse_perm));
    }
  }

  new_operand_shape = ShapeUtil::ChangeElementType(
      new_operand_shape, instruction->shape().element_type());
  UpdateLayout(&new_operand_shape);
  CopyMemorySpace(instruction->shape(), &new_operand_shape);
  if (instruction->opcode() == HloOpcode::kCopy &&
      new_operand_shape.has_layout() && operands[0]->shape().has_layout() &&
      GetMemorySpace(instruction->shape()) !=
          GetMemorySpace(operands[0]->shape()) &&
      new_operand_shape.layout().minor_to_major() !=
          operands[0]->shape().layout().minor_to_major()) {
    const absl::Span<const int64_t> src_minor_to_major =
        operands[0]->shape().layout().minor_to_major();
    new_operand_shape.mutable_layout()->mutable_minor_to_major()->assign(
        src_minor_to_major.begin(), src_minor_to_major.end());
    new_operand_shape.mutable_layout()->clear_tiles();
  }
  HloInstruction* new_elementwise = computation->AddInstruction(
      instruction->CloneWithNewOperands(new_operand_shape, operands));
  new_elementwise->set_original_value(nullptr);
  // Sinking the rearrange ops can change the shape of the elementwise op and
  // leave existing sharding annotations out of sync, so clear sharding here.
  if (instruction->has_sharding()) {
    new_elementwise->clear_sharding();
  }

  std::unique_ptr<HloInstruction> new_rearrange;
  switch (rearrange->opcode()) {
    case HloOpcode::kReshape:
      new_rearrange =
          HloInstruction::CreateReshape(instruction->shape(), new_elementwise);
      break;
    case HloOpcode::kTranspose:
      new_rearrange = HloInstruction::CreateTranspose(
          instruction->shape(), new_elementwise, rearrange->dimensions());
      break;
    default:
      LOG(FATAL) << "Bad opcode";
  }

  HloInstruction* replacement =
      computation->AddInstruction(std::move(new_rearrange));
  if (instruction->HasControlDependencies()) {
    ABSL_RETURN_IF_ERROR(
        instruction->CopyAllControlDepsTo(new_elementwise, replacement));
    ABSL_RETURN_IF_ERROR(instruction->DropAllControlDeps());
  }
  ABSL_RETURN_IF_ERROR(
      computation->ReplaceInstruction(instruction, replacement));
  return true;
}

// Reshape-moves all qualifying instructions in `candidates`: a candidate can be
// moved iff every sunk rearrange operand has no control dependencies and every
// user of that rearrange also sinks it as a surviving candidate.
absl::StatusOr<bool> ReshapeMover::TryReshapeMoveOnCandidates(
    absl::Span<const Candidate> candidates) {
  if (candidates.empty()) {
    return false;
  }
  auto sinks_operand = [](const HloInstruction* user,
                          const HloInstruction* operand) {
    return IsRearrange(operand) && !IsImplicitScalar(user, operand);
  };

  absl::flat_hash_set<const HloInstruction*> live_candidates;
  absl::flat_hash_set<const HloInstruction*> checked_rearranges;
  absl::flat_hash_set<const HloInstruction*> invalid_set;
  std::vector<const HloInstruction*> worklist;
  bool materialized = false;

  for (const Candidate& c : candidates) {
    if (VLOG_IS_ON(5)) {
      VLOG(5) << "candidate " << c.instruction->ToString();
    }
    for (const HloInstruction* operand : c.instruction->operands()) {
      if (!sinks_operand(c.instruction, operand)) {
        continue;
      }
      const bool has_ctrl = operand->HasControlDependencies();
      if (!has_ctrl && operand->user_count() == 1) {
        continue;
      }
      if (!materialized) {
        materialized = true;
        live_candidates.reserve(candidates.size());
        for (const Candidate& item : candidates) {
          live_candidates.insert(item.instruction);
        }
      }
      if (checked_rearranges.insert(operand).second &&
          (has_ctrl ||
           absl::c_any_of(operand->users(), [&](const HloInstruction* user) {
             return !live_candidates.contains(user) ||
                    !sinks_operand(user, operand);
           }))) {
        invalid_set.insert(operand);
        worklist.push_back(operand);
      }
    }
  }

  while (!worklist.empty()) {
    const HloInstruction* bad = worklist.back();
    worklist.pop_back();
    for (const HloInstruction* user : bad->users()) {
      if (!sinks_operand(user, bad) || !live_candidates.erase(user)) {
        continue;
      }
      for (const HloInstruction* other : user->operands()) {
        if (other != bad && sinks_operand(user, other) &&
            other->user_count() > 1 && invalid_set.insert(other).second) {
          worklist.push_back(other);
        }
      }
    }
  }

  std::vector<Candidate> survivors;
  survivors.reserve(materialized ? live_candidates.size() : candidates.size());
  for (const Candidate& c : candidates) {
    if (!materialized || live_candidates.contains(c.instruction)) {
      survivors.push_back(c);
    }
  }
  if (survivors.empty()) {
    return false;
  }
  absl::c_sort(survivors, [](const Candidate& a, const Candidate& b) {
    return a.instruction->unique_id() < b.instruction->unique_id();
  });

  bool changed = false;
  for (const Candidate& c : survivors) {
    if (!ConsumeFuel("reshape-mover", [&] {
          return absl::StrCat("instruction: ", c.instruction->ToString(),
                              "\nFull module:\n",
                              c.instruction->GetModule()->ToString());
        })) {
      break;
    }
    ABSL_ASSIGN_OR_RETURN(bool did_change,
                          SinkRearrangeOperands(c.instruction, c.rearrange));
    CHECK(did_change);
    changed = true;
  }
  return changed;
}

absl::StatusOr<bool> ReshapeMover::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  std::vector<Candidate> candidates;
  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    candidates.clear();
    for (HloInstructionInfo info : comp->instructions_with_info()) {
      if (!HloInstruction::IsOpElementwise(info.opcode())) {
        continue;
      }
      HloInstruction* instruction = info.inst();
      if (const HloInstruction* rearrange =
              FindReshapeMoveRearrange(instruction)) {
        candidates.push_back(Candidate{instruction, rearrange});
      }
    }
    ABSL_ASSIGN_OR_RETURN(bool did_change,
                          TryReshapeMoveOnCandidates(candidates));
    changed |= did_change;
  }
  return changed;
}

namespace {

class ReshapeMoverFactory : public HloPassFactory {
 public:
  absl::string_view name() const override { return "reshape-mover"; }

  absl::StatusOr<std::unique_ptr<HloPassInterface>> Create(
      const HloPassContext&, const HloPassOptions& options) const override {
    ReshapeMoverOptions reshape_mover_options;
    reshape_mover_options.reshape_of_1d_broadcast_is_cheap =
        options.Get<bool>("reshape_of_1d_broadcast_is_cheap").value_or(false);
    reshape_mover_options.keep_rearrange_before_widening_convert =
        options.Get<bool>("keep_rearrange_before_widening_convert")
            .value_or(false);
    return std::make_unique<ReshapeMover>(reshape_mover_options);
  }
};

const HloPassFactory* const kReshapeMoverRegistration =
    RegisterHloPassFactory<ReshapeMoverFactory>();

}  // namespace

}  // namespace xla
