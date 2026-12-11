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

#include "xla/hlo/transforms/simplifiers/hlo_constant_folding.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "tsl/platform/platform.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_computation_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/primitive_util.h"
#include "xla/service/slow_operation_alarm.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {

// Checks whether instr is or transitively contains an instruction that we
// shouldn't fold.
//
// Specifically, we don't fold kRng or kAfterAll instructions:
//
//  - kRng is already marked as side-effecting and so is skipped elsewhere, but
//    we check for it here.  Even kRng weren't side-effecting and took an
//    explicit seed, we *still* wouldn't want to constant-fold it, because the
//    evaluator's handling of rng is not guaranteed to be identical to any
//    particular backend's rng.
//
//  - kAfterAll needs to be skipped because a kAfterAll op with no args can
//    currently materialize a token "out of thin air".  TODO(b/110532604):
//    Remove this check once AfterAll requires at least one operand, in which
//    case constant folding will be impossible.
static bool IsOrContainsIllegalInstr(const HloInstruction* instr) {
  if (instr->opcode() == HloOpcode::kAfterAll ||
      instr->opcode() == HloOpcode::kRng) {
    return true;
  }
  for (const HloComputation* c : instr->called_computations()) {
    if (absl::c_any_of(c->instructions(), IsOrContainsIllegalInstr)) {
      return true;
    }
  }
  return false;
}

struct OperandConstantSummary {
  bool any_constant = false;
  bool all_constant_or_broadcast = true;
};

// Summarizes in one pass whether `instr` has at least one constant operand and
// whether all operands are constants (with present literals), broadcasts of
// such constants, or iotas, recursing through kTuple operands.
static OperandConstantSummary SummarizeConstantOperands(
    const HloInstruction* instr) {
  OperandConstantSummary summary;
  for (const HloInstruction* operand : instr->operands()) {
    switch (operand->opcode()) {
      case HloOpcode::kTuple: {
        OperandConstantSummary sub = SummarizeConstantOperands(operand);
        if (!sub.all_constant_or_broadcast) {
          return {false, false};
        }
        summary.any_constant |= sub.any_constant;
        break;
      }
      case HloOpcode::kConstant:
        if (!Cast<HloConstantInstruction>(operand)->HasLiteral()) {
          return {false, false};
        }
        summary.any_constant = true;
        break;
      case HloOpcode::kBroadcast:
        if (operand->operand(0)->opcode() != HloOpcode::kConstant ||
            !Cast<HloConstantInstruction>(operand->operand(0))->HasLiteral()) {
          return {false, false};
        }
        break;
      case HloOpcode::kIota:
        break;
      default:
        return {false, false};
    }
  }
  return summary;
}

/*static*/ std::atomic<int64_t> HloConstantFolding::slow_op_counter_{0};

// Removes a dead instruction and any operands that die as a result,
// transitively. Every removed instruction is recorded in
// `removed_instructions` so that callers iterating over an instruction list
// taken before the removal can recognize removed entries by pointer identity
// instead of dereferencing them.
absl::Status RecursivelyRemoveDeadInstructionAndDeadOperands(
    HloComputation& computation, HloInstruction* instruction,
    absl::flat_hash_set<const HloInstruction*>& removed_instructions) {
  std::vector<HloInstruction*> dead_instructions = {instruction};
  while (!dead_instructions.empty()) {
    HloInstruction* dead_instruction = dead_instructions.back();
    dead_instructions.pop_back();
    if (!removed_instructions.insert(dead_instruction).second) {
      continue;
    }

    // Save the operands before calling RemoveInstruction which clears them.
    auto operands = dead_instruction->operands();

    // First remove the instruction itself.
    ABSL_RETURN_IF_ERROR(computation.RemoveInstruction(dead_instruction));

    // Now check if some of its operands are dead as a result of the removal.
    for (auto operand : operands) {
      if (operand->IsDead()) {
        dead_instructions.push_back(operand);
      }
    }
  }
  return absl::OkStatus();
}

namespace {

// Ops that move, select, or reinterpret bytes without arithmetic; folding
// them cannot change numerics for any element type. (Pad copies the padding
// value verbatim, dynamic-slice start indices are clamped per spec, and
// select passes one operand's bits through.)
bool IsPureDataMovement(HloOpcode opcode) {
  switch (opcode) {
    case HloOpcode::kBitcast:
    case HloOpcode::kBitcastConvert:
    case HloOpcode::kConcatenate:
    case HloOpcode::kCopy:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kPad:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kSelect:
    case HloOpcode::kShuffle:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
      return true;
    default:
      return false;
  }
}

// True if every array leaf of `shape` is integer or pred typed.
bool ShapeIsIntegralOrPred(const Shape& shape) {
  bool ok = true;
  ShapeUtil::ForEachSubshape(
      shape, [&ok](const Shape& subshape, const ShapeIndex& /*index*/) {
        if (subshape.IsArray() &&
            !primitive_util::IsIntegralType(subshape.element_type()) &&
            subshape.element_type() != PRED) {
          ok = false;
        }
      });
  return ok;
}

// Structural ops that are exempt from per-instruction options policies: they
// read or regroup existing values and are only reachable through the fold of
// an enclosing instruction.
bool IsStructural(HloOpcode opcode) {
  switch (opcode) {
    case HloOpcode::kConstant:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kParameter:
    case HloOpcode::kTuple:
      return true;
    default:
      return false;
  }
}

bool IsFoldable(
    const HloInstruction* instruction,
    const HloConstantFolding::Options& options,
    absl::flat_hash_map<HloComputation*, bool>& is_foldable_computation) {
  const HloConstantFolding::Level level = options.level;
  // Broadcasts dramatically increase the size of constants, which is often
  // detrimental to performance and memory capacity, so do not fold
  // broadcasts.
  if (instruction->opcode() == HloOpcode::kBroadcast ||
      instruction->opcode() == HloOpcode::kIota) {
    return false;
  }

  // Do not fold FFT. Evaluating it may significantly increase compile time.
  if (instruction->opcode() == HloOpcode::kFft ||
      (instruction->opcode() == HloOpcode::kConstant &&
       !Cast<HloConstantInstruction>(instruction)->HasLiteral())) {
    return false;
  }

  switch (instruction->opcode()) {
    // Opaque, runtime-dependent, or cross-device: never fold, not even inside
    // called computations. Most of these are unimplemented in the evaluator
    // today; the explicit list keeps the policy sound on its own.
    case HloOpcode::kAllGather:
    case HloOpcode::kAllToAll:
    case HloOpcode::kCollectivePermute:
    case HloOpcode::kCopyDone:
    case HloOpcode::kCopyStart:
    case HloOpcode::kCustomCall:
    case HloOpcode::kGetDimensionSize:
    case HloOpcode::kOptimizationBarrier:
    case HloOpcode::kPartitionId:
    case HloOpcode::kRaggedAllToAll:
    case HloOpcode::kRaggedDot:
    case HloOpcode::kReplicaId:
    case HloOpcode::kRngBitGenerator:
    case HloOpcode::kRngGetAndUpdateState:
      return false;
    // Sub-byte types are stored unpacked in literals, so evaluating a
    // width-changing bitcast of a packed type reinterprets unpacked host
    // bytes and produces a constant that differs from the backend result.
    case HloOpcode::kBitcast:
    case HloOpcode::kBitcastConvert: {
      const PrimitiveType from =
          instruction->operand(0)->shape().element_type();
      const PrimitiveType to = instruction->shape().element_type();
      if (primitive_util::BitWidth(from) != primitive_util::BitWidth(to) &&
          (primitive_util::IsSubByteNonPredType(from) ||
           primitive_util::IsSubByteNonPredType(to))) {
        return false;
      }
      break;
    }
    default:
      break;
  }

  // Skip while loops as they can significantly increase compile times.
  if (level == HloConstantFolding::Level::kDefault &&
      instruction->opcode() == HloOpcode::kWhile) {
    return false;
  }

  if (options.can_fold_shape != nullptr &&
      !IsStructural(instruction->opcode()) &&
      !options.can_fold_shape(instruction->shape())) {
    return false;
  }

  if (!options.fold_float_arithmetic && !IsStructural(instruction->opcode()) &&
      // Ops with called computations are judged by the recursion below.
      instruction->called_computations().empty() &&
      !IsPureDataMovement(instruction->opcode())) {
    if (!ShapeIsIntegralOrPred(instruction->shape())) {
      return false;
    }
    for (const HloInstruction* operand : instruction->operands()) {
      if (!ShapeIsIntegralOrPred(operand->shape())) {
        return false;
      }
    }
  }

  // Don't fold across async execution thread if it's not supposed to be
  // changed by this pass.
  if (instruction->IsAsynchronous() &&
      instruction->async_execution_thread() !=
          instruction->parent()->execution_thread()) {
    return false;
  }

  // Don't fold if any of the subcomputations are not foldable. Note that this
  // will recurse into deeper called computations.
  for (HloComputation* subcomputation : instruction->called_computations()) {
    auto iter = is_foldable_computation.find(subcomputation);
    if (iter == is_foldable_computation.end()) {
      for (auto* sub_instruction : subcomputation->MakeInstructionPostOrder()) {
        if (!IsFoldable(sub_instruction, options, is_foldable_computation)) {
          is_foldable_computation[subcomputation] = false;
          return false;
        }
      }
      is_foldable_computation[subcomputation] = true;
    } else if (!iter->second) {
      return false;
    }
  }

  // Check for instructions that we can't fold even if they appear inside of
  // a subcomputation (e.g. a kCall).
  if (IsOrContainsIllegalInstr(instruction)) {
    return false;
  }

  // Don't constant-fold side-effecting instructions or instructions which
  // contain side-effecting instructions.
  if (instruction->HasSideEffect()) {
    return false;
  }

  // Skip constant folding for instructions that have control dependencies.
  if (instruction->HasControlDependencies()) {
    return false;
  }

  // Reduce the compile time by skipping the constant folding of pad
  // instruction with broadcast operand. With 45m shape limit the compile
  // time could be more than 30 seconds. According to the current
  // benchmarks it does not affect the performance.
  if (instruction->opcode() == HloOpcode::kPad &&
      instruction->operand(0)->opcode() == HloOpcode::kBroadcast &&
      instruction->operand(1)->opcode() == HloOpcode::kConstant) {
    return false;
  }

  // Don't constant fold unless output and operand sizes are small.
  if (level == HloConstantFolding::Level::kDefault) {
    static constexpr int64_t kMaximumConstantSizeElements = 45 * 1000 * 1000;
    auto add_elements = [](const Shape& shape, int64_t& total) {
      bool ok = true;
      ShapeUtil::ForEachSubshape(
          shape, [&](const Shape& sub, const ShapeIndex&) {
            if (!ok || !sub.IsArray()) {
              return;
            }
            int64_t n = 1;
            for (int64_t dim : sub.dimensions()) {
              if (dim < 0) {
                ok = false;
                return;
              }
              if (dim == 0) {
                n = 0;
              } else if (n > 0) {
                n = n > kMaximumConstantSizeElements / dim
                        ? kMaximumConstantSizeElements + 1
                        : n * dim;
              }
            }
            if (n > kMaximumConstantSizeElements - total) {
              ok = false;
              return;
            }
            total += n;
          });
      return ok;
    };
    int64_t out_elements = 0;
    int64_t operand_elements = 0;
    if (!add_elements(instruction->shape(), out_elements)) {
      return false;
    }
    for (const HloInstruction* operand : instruction->operands()) {
      if (!add_elements(operand->shape(), operand_elements)) {
        return false;
      }
    }
  }
  return true;
}

// Makes a constant declared with the exact shape of the instruction it
// replaces: literals normalize away layout decorations (tiles,
// element_size_in_bits, tail padding). The evaluator only guarantees the
// minor_to_major of array results, so relayout the literal first when it
// disagrees with `shape` (e.g. tuple leaves come back in default layouts).
std::unique_ptr<HloInstruction> MakeFoldedConstant(Literal literal,
                                                   const Shape& shape) {
  if (!LayoutUtil::HasLayout(shape)) {
    return HloInstruction::CreateConstant(std::move(literal));
  }
  if (!LayoutUtil::LayoutsInShapesEqual(literal.shape(), shape,
                                        Layout::Equal().MinorToMajorOnly())) {
    literal = literal.Relayout(shape);
  }
  return std::make_unique<HloConstantInstruction>(std::move(literal), shape);
}

// In layout sensitive mode, a producer with a tuple shape can only be folded
// by rewriting each of its get-tuple-element users to a leaf constant.
bool CanRewriteTupleUsers(const HloInstruction* instruction) {
  if (instruction == instruction->parent()->root_instruction()) {
    return false;
  }
  for (const HloInstruction* user : instruction->users()) {
    if (user->opcode() != HloOpcode::kGetTupleElement ||
        !user->shape().IsArray() || user->HasControlDependencies()) {
      return false;
    }
  }
  return true;
}

bool AllCallersAreIncludedCalls(
    const HloComputation* comp,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  auto callers = comp->caller_instructions();
  const int64_t num_params = comp->num_parameters();
  return !callers.empty() &&
         absl::c_all_of(callers, [&](const HloInstruction* instr) {
           return instr->opcode() == HloOpcode::kCall &&
                  instr->operand_count() == num_params &&
                  instr->parent() != nullptr &&
                  HloInstruction::IsThreadIncluded(
                      instr->parent()->execution_thread(), execution_threads);
         });
}

bool ShapesFullyEqual(const Shape& a, const Shape& b) {
  if (!Shape::Equal()(a, b)) {
    return false;
  }
  bool ok = true;
  ShapeUtil::ForEachSubshape(
      a, [&](const Shape& sub_a, const ShapeIndex& index) {
        if (ok && sub_a.IsArray() && sub_a.has_layout()) {
          const Layout& la = sub_a.layout();
          const Layout& lb = ShapeUtil::GetSubshape(b, index).layout();
          ok = la.dynamic_shape_metadata_prefix_bytes() ==
                   lb.dynamic_shape_metadata_prefix_bytes() &&
               (!la.has_physical_shape() ||
                ShapesFullyEqual(la.physical_shape(), lb.physical_shape()));
        }
      });
  return ok;
}

size_t HashMetadataPrefix(const Shape& shape) {
  size_t h = 0;
  ShapeUtil::ForEachSubshape(shape, [&](const Shape& sub, const ShapeIndex&) {
    if (sub.IsArray() && sub.has_layout()) {
      const Layout& l = sub.layout();
      h = absl::HashOf(h, l.dynamic_shape_metadata_prefix_bytes(),
                       l.has_physical_shape()
                           ? HashMetadataPrefix(l.physical_shape())
                           : size_t{0});
    }
  });
  return h;
}

const HloConstantInstruction* SinkableConstantArg(
    const HloInstruction* caller, int64_t p, const HloComputation* comp,
    const HloConstantFolding::Options& options) {
  const HloInstruction* op = caller->operand(p);
  if (op->opcode() != HloOpcode::kConstant) {
    return nullptr;
  }
  const auto* constant = Cast<HloConstantInstruction>(op);
  if (!constant->HasLiteral() ||
      (options.can_fold_shape != nullptr &&
       !options.can_fold_shape(op->shape())) ||
      (options.is_layout_sensitive &&
       (!op->shape().IsArray() ||
        !ShapesFullyEqual(op->shape(),
                          comp->parameter_instruction(p)->shape())))) {
    return nullptr;
  }
  return constant;
}

bool ConstantsBitwiseEqual(const HloConstantInstruction* a,
                           const HloConstantInstruction* b) {
  if (a == b) {
    return true;
  }
  if (!ShapesFullyEqual(a->shape(), b->shape())) {
    return false;
  }
  const Literal& la = a->literal();
  const Literal& lb = b->literal();
  if (&la == &lb) {
    return true;
  }
  if (!Shape::Equal().MinorToMajorOnlyInLayout()(la.shape(), lb.shape())) {
    return false;
  }
  bool equal = true;
  ShapeUtil::ForEachSubshape(
      la.shape(), [&](const Shape& sub, const ShapeIndex& index) {
        if (!equal || !sub.IsArray()) {
          return;
        }
        for (int64_t d = 0; d < sub.dimensions().size(); ++d) {
          if (sub.is_dynamic_dimension(d) &&
              la.GetDynamicSize(d, index) != lb.GetDynamicSize(d, index)) {
            equal = false;
            return;
          }
        }
        const int64_t bytes = la.size_bytes(index);
        if (bytes != lb.size_bytes(index) ||
            (bytes > 0 &&
             std::memcmp(la.untyped_data(index), lb.untyped_data(index),
                         static_cast<size_t>(bytes)) != 0)) {
          equal = false;
        }
      });
  return equal;
}

size_t HashLiteralBitwise(const Literal& lit) {
  size_t h = 0;
  ShapeUtil::ForEachSubshape(
      lit.shape(), [&](const Shape& sub, const ShapeIndex& index) {
        if (!sub.IsArray()) {
          return;
        }
        if (sub.has_layout()) {
          h = absl::HashOf(h, sub.layout().minor_to_major());
        }
        for (int64_t d = 0; d < sub.dimensions().size(); ++d) {
          if (sub.is_dynamic_dimension(d)) {
            h = absl::HashOf(h, lit.GetDynamicSize(d, index));
          }
        }
        const int64_t bytes = lit.size_bytes(index);
        h = absl::HashOf(
            h, bytes,
            bytes > 0 ? absl::string_view(
                            static_cast<const char*>(lit.untyped_data(index)),
                            static_cast<size_t>(bytes))
                      : absl::string_view());
      });
  return h;
}

std::vector<HloInstruction*> SortedCallers(const HloComputation* computation) {
  auto span = computation->caller_instructions();
  std::vector<HloInstruction*> callers(span.begin(), span.end());
  if (callers.size() > 1) {
    absl::c_sort(callers, [](const HloInstruction* a, const HloInstruction* b) {
      return a->unique_id() < b->unique_id();
    });
  }
  return callers;
}

absl::StatusOr<bool> PropagateIdenticalConstantArguments(
    HloComputation* computation, const HloConstantFolding::Options& options) {
  const int64_t num_params = computation->num_parameters();
  if (num_params == 0) {
    return false;
  }
  std::vector<HloInstruction*> callers = SortedCallers(computation);
  auto identical_arg = [&](int64_t p) -> const HloConstantInstruction* {
    const HloConstantInstruction* first =
        SinkableConstantArg(callers[0], p, computation, options);
    for (size_t c = 1; first != nullptr && c < callers.size(); ++c) {
      const HloConstantInstruction* cur =
          SinkableConstantArg(callers[c], p, computation, options);
      if (cur == nullptr || !ConstantsBitwiseEqual(first, cur)) {
        return nullptr;
      }
    }
    return first;
  };

  std::vector<const HloConstantInstruction*> to_sink(num_params, nullptr);
  bool any_live_to_sink = false;
  bool all_live_identical = true;
  for (int64_t p = 0; p < num_params; ++p) {
    if (!computation->parameter_instruction(p)->IsDead()) {
      to_sink[p] = identical_arg(p);
      any_live_to_sink |= to_sink[p] != nullptr;
      all_live_identical &= to_sink[p] != nullptr;
    }
  }
  if (!any_live_to_sink) {
    return false;
  }
  // Leave fully identical constant calls to the call-site folding path.
  if (all_live_identical) {
    int64_t p = 0;
    while (p < num_params &&
           (!computation->parameter_instruction(p)->IsDead() ||
            identical_arg(p) != nullptr)) {
      ++p;
    }
    if (p == num_params) {
      return false;
    }
  }
  for (int64_t p = 0; p < num_params; ++p) {
    if (to_sink[p] != nullptr) {
      ABSL_RETURN_IF_ERROR(
          computation->parameter_instruction(p)->ReplaceAllUsesWith(
              computation->AddInstruction(to_sink[p]->Clone())));
    }
  }
  return true;
}

struct CallArg {
  const HloConstantInstruction* constant = nullptr;
  size_t hash = 0;

  bool operator==(const CallArg& other) const {
    return constant == other.constant ||
           (constant != nullptr && other.constant != nullptr &&
            hash == other.hash &&
            ConstantsBitwiseEqual(constant, other.constant));
  }

  template <typename H>
  friend H AbslHashValue(H h, const CallArg& arg) {
    return H::combine(std::move(h), arg.constant != nullptr, arg.hash);
  }
};

absl::StatusOr<bool> SpecializeCalls(
    HloComputation* computation, const HloConstantFolding::Options& options,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    std::vector<HloComputation*>& computation_versions) {
  const int64_t num_params = computation->num_parameters();
  if (computation->caller_instructions().size() <= 1 || num_params == 0 ||
      !AllCallersAreIncludedCalls(computation, execution_threads)) {
    return false;
  }
  std::vector<HloInstruction*> callers = SortedCallers(computation);
  std::vector<bool> all_const(callers.size(), true);
  for (size_t c = 0; c < callers.size(); ++c) {
    for (int64_t p = 0; p < num_params; ++p) {
      if (SinkableConstantArg(callers[c], p, computation, options) == nullptr) {
        all_const[c] = false;
        break;
      }
    }
  }
  auto effective_arg = [&](size_t c, int64_t p) {
    return all_const[c]
               ? nullptr
               : SinkableConstantArg(callers[c], p, computation, options);
  };
  std::vector<int64_t> active_params;
  for (int64_t p = 0; p < num_params; ++p) {
    if (computation->parameter_instruction(p)->IsDead()) {
      continue;
    }
    const HloConstantInstruction* first = effective_arg(0, p);
    for (size_t c = 1; c < callers.size(); ++c) {
      if (effective_arg(c, p) != first) {
        active_params.push_back(p);
        break;
      }
    }
  }
  if (active_params.empty()) {
    return false;
  }

  absl::flat_hash_map<const Literal*, size_t> literal_hashes;
  absl::flat_hash_map<const HloConstantInstruction*, size_t> constant_hashes;
  auto hash_constant = [&](const HloConstantInstruction* c) -> size_t {
    auto [it, inserted] = constant_hashes.try_emplace(c, 0);
    if (inserted) {
      const Literal& lit = c->literal();
      auto [lit_it, lit_inserted] = literal_hashes.try_emplace(&lit, 0);
      if (lit_inserted) {
        lit_it->second = HashLiteralBitwise(lit);
      }
      it->second = absl::HashOf(c->shape(), HashMetadataPrefix(c->shape()),
                                lit_it->second);
    }
    return it->second;
  };

  absl::flat_hash_map<std::vector<CallArg>, HloComputation*> specializations;
  specializations.reserve(callers.size());
  bool changed = false;
  bool original_used = false;
  for (size_t c = 0; c < callers.size(); ++c) {
    std::vector<CallArg> key(active_params.size());
    if (!all_const[c]) {
      for (size_t i = 0; i < active_params.size(); ++i) {
        if (const HloConstantInstruction* arg =
                effective_arg(c, active_params[i])) {
          key[i] = CallArg{arg, hash_constant(arg)};
        }
      }
    }
    auto [it, inserted] = specializations.try_emplace(std::move(key), nullptr);
    if (inserted) {
      it->second =
          original_used
              ? computation_versions.emplace_back(
                    hlo_computation_utils::CloneComputation(computation))
              : (original_used = true, computation);
    }
    if (callers[c]->to_apply() != it->second) {
      callers[c]->set_to_apply(it->second);
      changed = true;
    }
  }
  return changed;
}

const HloPassFactory* const kHloConstantFoldingRegistration =
    RegisterHloPassFactory<DefaultHloPassFactory<HloConstantFolding>>(
        "constant_folding");

}  // namespace

absl::StatusOr<bool> HloConstantFolding::RunOnComputation(
    HloComputation* computation, HloEvaluator* evaluator,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    absl::flat_hash_map<HloComputation*, bool>& is_foldable_computation) {
  bool changed = false;

  // If the computation is only used by call instructions, check whether for
  // any of the parameters of the computation, the argument passed by the
  // call-sites is always the same constant. In that case, we can sink the
  // parameter into the computation before we perform constant folding on its
  // body.
  if (AllCallersAreIncludedCalls(computation, execution_threads)) {
    ABSL_ASSIGN_OR_RETURN(bool did_change, PropagateIdenticalConstantArguments(
                                               computation, options_));
    changed |= did_change;
  }
  // Instructions removed while folding earlier entries of the snapshot
  // iterated below. Removed entries (e.g. the get-tuple-element users of a
  // folded tuple shaped producer, which appear after the producer in post
  // order) are recognized by pointer identity and skipped without being
  // dereferenced.
  absl::flat_hash_set<const HloInstruction*> removed_instructions;
  for (auto* instruction : computation->MakeInstructionPostOrder()) {
    if (removed_instructions.contains(instruction)) {
      continue;
    }
    // Skip dead code.
    if (instruction->IsDead()) {
      continue;
    }

    // Don't fold Constant, Parameter, and Tuple instructions (tuple constants
    // are not directly supported by backends), nor Broadcast, Iota, or Fft.
    // Subcomputations containing structural instructions may still fold.
    const HloOpcode opcode = instruction->opcode();
    if (opcode == HloOpcode::kParameter || opcode == HloOpcode::kConstant ||
        opcode == HloOpcode::kTuple || opcode == HloOpcode::kBroadcast ||
        opcode == HloOpcode::kIota || opcode == HloOpcode::kFft) {
      continue;
    }

    // We only handle instructions where
    //
    //  - at least one operand is a constant (in kDefault mode), and
    //  - all other operands are either constants or broadcast(constant)/iota.
    //
    // Why this particular set of rules around broadcasts?
    //
    //  - We don't want to fold broadcast(constant) on its own, because in
    //    general it's "simpler" to remember that it's a broadcast.  Also,
    //    algsimp will fold an all-one-value constant into a broadcast, so
    //    we'd just end up fighting with it.
    //
    //  - We don't want to fold an op where all operands are broadcasts of
    //    constants, because algsimp will transform op(broadcast(constant) =>
    //    broadcast(op(constant)).  Then we can constant-fold the smaller op.
    //
    //  - So the only remaining case is where some but not all operands are
    //    broadcasts of constants, e.g. op(constant, broadcast(constant)).
    const OperandConstantSummary operands =
        SummarizeConstantOperands(instruction);
    if (!operands.all_constant_or_broadcast ||
        (options_.level == Level::kDefault && !operands.any_constant)) {
      continue;
    }

    if (!IsFoldable(instruction, options_, is_foldable_computation)) {
      continue;
    }

    // In layout sensitive mode a tuple shaped constant may never be
    // materialized: fold a tuple shaped producer by rewriting each of its
    // get-tuple-element users to a leaf constant instead.
    const bool rewrite_tuple_users =
        options_.is_layout_sensitive && instruction->shape().IsTuple();
    if (rewrite_tuple_users && !CanRewriteTupleUsers(instruction)) {
      continue;
    }
    VLOG(5) << "Constant folding: " << instruction->ToString();

    static constexpr int64_t kMaxSlowOpShift = 16;
    const int64_t shift = std::clamp<int64_t>(
        slow_op_counter_.load(std::memory_order_relaxed), 0, kMaxSlowOpShift);
    absl::Duration slow_timeout = absl::Seconds(int64_t{1} << shift);
    SlowOperationAlarm slow_alarm(slow_timeout, [instruction, slow_timeout] {
      absl::string_view explanation_msg;
      if constexpr (tsl::kIsDebugBuild) {
        explanation_msg =
            "XLA was built without compiler optimizations, which can be "
            "slow. Try rebuilding with -c opt.";
      } else {
        explanation_msg =
            "This isn't necessarily a bug; constant-folding is "
            "inherently a trade-off between compilation time and speed "
            "at runtime. XLA has some guards that attempt to keep "
            "constant folding from taking too long, but fundamentally "
            "you'll always be able to come up with an input program that "
            "takes a long time.\n\n"
            "If you'd like to file a bug, run with envvar "
            "XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.";
      }
      return absl::StrFormat(
          "Constant folding an instruction is taking > %s:\n\n"
          "  %s\n\n"  // instruction->name() or instruction->ToString()
          "%s",       // explanation_msg
          absl::FormatDuration(slow_timeout), instruction->ToString(),
          explanation_msg);
    });

    // Currently we skip unimplemented operations.
    Literal result;
    if (!evaluator->TryEvaluate(
            instruction, &result,
            /*recursively_evaluate_nonconstant_operands=*/true)) {
      VLOG(2) << "Constant folding failed for instruction: "
              << instruction->ToString();
      continue;
    }

    slow_alarm.cancel();
    if (slow_alarm.fired()) {
      int64_t cur = slow_op_counter_.load(std::memory_order_relaxed);
      while (cur < kMaxSlowOpShift && !slow_op_counter_.compare_exchange_weak(
                                          cur, std::max<int64_t>(cur, 0) + 1,
                                          std::memory_order_relaxed)) {
      }
    }

    VLOG(4) << "Constant folded: " << instruction->ToString();
    changed = true;
    if (rewrite_tuple_users) {
      std::vector<Literal> leaves = result.DecomposeTuple();
      std::vector<HloInstruction*> users(instruction->users().begin(),
                                         instruction->users().end());
      for (HloInstruction* user : users) {
        if (!user->IsDead()) {
          HloInstruction* leaf_constant =
              user->AddInstruction(MakeFoldedConstant(
                  leaves[user->tuple_index()].Clone(), user->shape()));
          ABSL_RETURN_IF_ERROR(user->ReplaceAllUsesWith(leaf_constant));
        }
        ABSL_RETURN_IF_ERROR(RecursivelyRemoveDeadInstructionAndDeadOperands(
            *computation, user, removed_instructions));
      }
    } else {
      HloInstruction* new_constant = instruction->AddInstruction(
          MakeFoldedConstant(std::move(result), instruction->shape()));
      ABSL_RETURN_IF_ERROR(instruction->ReplaceAllUsesWith(new_constant));
      ABSL_RETURN_IF_ERROR(RecursivelyRemoveDeadInstructionAndDeadOperands(
          *computation, instruction, removed_instructions));
    }
  }
  return changed;
}

absl::StatusOr<bool> HloConstantFolding::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // Limit the constant folding to 0 iterations to skip folding loops in the
  // default case. This retains the behavior from before while loop support in
  // HloEvaluator and may be revised.
  auto evaluator = std::make_unique<HloEvaluator>(
      /*max_loop_iterations=*/options_.level == Level::kAggressive ? -1 : 0,
      /*cache_call_computation_evals=*/true);
  // fast-path lets us e.g. use Eigen for matmuls.
  evaluator->set_use_fast_path(true);

  bool changed = false;

  // For each computation, cache whether we can fold all the instructions in it.
  absl::flat_hash_map<HloComputation*, bool> is_foldable_computation;

  std::vector<HloComputation*> computations =
      module->MakeNonfusionComputations(execution_threads);
  absl::flat_hash_set<const HloComputation*> had_callers;
  for (const HloComputation* computation : computations) {
    if (!computation->IsEntryComputation() &&
        !computation->caller_instructions().empty()) {
      had_callers.insert(computation);
    }
  }
  absl::flat_hash_set<const HloComputation*> folded_away;

  // Visit computations in reverse post-order, so that we can propagate constant
  // arguments from callers to callees.
  for (auto it = computations.rbegin(); it != computations.rend(); ++it) {
    HloComputation* computation = *it;
    if (had_callers.contains(computation) &&
        absl::c_all_of(computation->caller_instructions(),
                       [&](const HloInstruction* caller) {
                         return caller->parent() != nullptr &&
                                folded_away.contains(caller->parent());
                       })) {
      folded_away.insert(computation);
      continue;
    }
    std::vector<HloComputation*> computation_versions = {computation};
    ABSL_ASSIGN_OR_RETURN(
        bool did_specialize,
        SpecializeCalls(computation, options_, execution_threads,
                        computation_versions));
    changed |= did_specialize;

    for (HloComputation* computation_version : computation_versions) {
      ABSL_ASSIGN_OR_RETURN(
          bool version_changed,
          RunOnComputation(computation_version, evaluator.get(),
                           execution_threads, is_foldable_computation));
      changed |= version_changed;
    }
  }
  return changed;
}

}  // namespace xla
