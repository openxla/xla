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

#ifndef XLA_HLO_TRANSFORMS_COPY_INSERTION_H_
#define XLA_HLO_TRANSFORMS_COPY_INSERTION_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/service/call_graph.h"
#include "xla/service/hlo_value.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"

namespace xla {

// Copy insertion is a legalization HLO pass which inserts copies (kCopy
// instructions) to eliminate several kinds of problems in the HLO module.
//
//   (1) Entry parameter or a constant live out of the entry computation.  Entry
//       computation arguments and constants have different lifetimes than the
//       computation result and cannot share the same allocation. Parameters and
//       constants live out of non-entry computations do not need copies.
//
//   (2) Different values which are simultaneously live and which must be held
//       in the same buffer. This can occur in while bodies. Specifically, the
//       while loop state (the arguments to the while instruction) is updated
//       in-place and the update may clobber the value from the previous
//       iteration before the previous value is dead. Computations called from
//       kCall instructions do not need such copies because kCall has no update
//       in-place semantics.
//
//   (3) The buffer set of the root instruction of the entry computation must be
//       unambiguous and distinct. That is, InstructionAliasSet::IsAmbiguous and
//       InstructionAliasSet::IsDistinct return true.
class CopyInsertion : public HloModulePass {
 public:
  absl::string_view name() const override { return "copy-insertion"; }

  // backend specific function that decides whether an instruction
  // can share buffer with its operand.
  //
  // `view_color` is the layout memory space color of view values (address
  // stand ins with no storage of their own that alias their operand 0's
  // buffer, see BufferAssigner::Options::dus_view_color). When set, copy
  // removal counts the readers of a value's views as uses of that value, so
  // no producer is merged into the viewed buffer between a view and its
  // readers.
  //
  // TODO(b/80315712): Find a better way to tell whether a fusion can share
  // buffer.
  explicit CopyInsertion(const AliasInfo* alias_info,
                         std::function<bool(const HloInstruction* copy)>
                             should_skip_removal = nullptr,
                         std::optional<int64_t> view_color = std::nullopt)
      : alias_info_(alias_info),
        should_skip_removal_(std::move(should_skip_removal)),
        view_color_(view_color) {}

  // Try to remove as many copies from the module as possible without
  // introducing live range interference. Only copy instructions that are
  // eligible for copy elision are considered for removal.
  absl::Status RemoveUnnecessaryCopies(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads = {},
      bool insert_post_scheduling_control_dependencies = false);

  // A callback that allows backends to perform analysis on the HloAliasAnalysis
  // and suggest additional copies.
  using CustomBufferAnalysisFn = std::function<void(
      HloModule* module, const HloAliasAnalysis& alias_analysis,
      std::function<void(HloInstruction*, const ShapeIndex&)> add_copy_fn)>;

  // Add copies to address special constraints on the roots of computations not
  // related to live range interference:
  //
  //    (1) Entry computation root must be unambiguous and distinct.
  //
  //    (2) Any computation called by a kCall instruction must have an
  //        unambiguous root.
  //
  //    (3) Constants and parameters cannot be live out of the entry computation
  //
  absl::Status AddSpecialCaseCopies(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads = {},
      CustomBufferAnalysisFn custom_buffer_analysis = nullptr);

 protected:
  // Override which requires the caller to pass in a call graph. Runs the alias
  // analysis, then ComputeSpecialCaseCopies and InsertSpecialCaseCopies.
  virtual absl::Status AddSpecialCaseCopies(
      const CallGraph& call_graph,
      const absl::flat_hash_set<absl::string_view>& execution_threads,
      HloModule* module, CustomBufferAnalysisFn custom_buffer_analysis);

  // Records the shape indices that need special case copies without inserting
  // them. `alias_analysis` must be current for `module`.
  absl::StatusOr<HloInstructionMap<ShapeTree<bool>>> ComputeSpecialCaseCopies(
      const CallGraph& call_graph,
      const absl::flat_hash_set<absl::string_view>& execution_threads,
      HloModule* module, const HloAliasAnalysis& alias_analysis,
      CustomBufferAnalysisFn custom_buffer_analysis);

  // Inserts the copies computed by ComputeSpecialCaseCopies.
  absl::Status InsertSpecialCaseCopies(
      const HloInstructionMap<ShapeTree<bool>>& instructions_to_copy);

  // Deep copies `instruction` (or the leaves selected by `indices_to_copy`, if
  // non null) and rewires all existing uses of `instruction` to the copy. When
  // `update_root` is true and `instruction` is the computation root, updates
  // the root to the copy; when `update_root` is false, leaves the computation
  // root unchanged. Records inserted `kCopy` instructions in `copies_added` if
  // non null.
  //
  // REQUIRES:
  // - `instruction` is not null.
  // - `instruction` belongs to a computation.
  absl::StatusOr<HloInstruction*> DeepCopyForUsers(
      HloInstruction* instruction,
      const ShapeTree<bool>* indices_to_copy = nullptr, bool update_root = true,
      ShapeTree<HloInstruction*>* copies_added = nullptr);

  // Deep copies the root of `computation` (or the leaves selected by
  // `indices_to_copy`, if non null) and sets the copy as the new root, leaving
  // non root users of the old root unchanged. Records inserted `kCopy`
  // instructions in `copies_added` if non null.
  //
  // REQUIRES: `computation` is not null.
  absl::StatusOr<HloInstruction*> DeepCopyForRoot(
      HloComputation* computation,
      const ShapeTree<bool>* indices_to_copy = nullptr,
      ShapeTree<HloInstruction*>* copies_added = nullptr);

  // Deep copies `user->operand(operand_number)` (or the leaves selected by
  // `indices_to_copy`, if non null) and rewires only operand slot
  // `operand_number` of `user` to the copy. Records inserted `kCopy`
  // instructions in `copies_added` if non null.
  //
  // REQUIRES:
  // - `user` is not null and belongs to a computation.
  // - `operand_number` is in `[0, user->operand_count())`.
  absl::StatusOr<HloInstruction*> DeepCopyForOperand(
      HloInstruction* user, int64_t operand_number,
      const ShapeTree<bool>* indices_to_copy = nullptr,
      ShapeTree<HloInstruction*>* copies_added = nullptr);

  // Add copies for conditional instructions.
  virtual absl::Status AddCopiesForConditional(
      const HloDataflowAnalysis& dataflow, HloInstruction* conditional);

  // Adds copies for transitioning into and out of non-copyable values.
  absl::Status AddCopiesForNonCopyableTransitions(HloInstruction* chain_start);
  // Adds copies for transitioning into and out of non-copyable values for a
  // explicit non-copyable chain.
  absl::Status AddCopiesForExplicitNonCopyableTransitions(
      HloInstruction* chain_start);

  // Backend specific information about whether an instruction can share buffer
  // with its operand.
  const AliasInfo* alias_info_;

  // Function to determine whether a copy should be skipped during removal.
  std::function<bool(const HloInstruction* copy)> should_skip_removal_;

  // Run the pass on the given module. Returns whether the module was changed
  // (copies were inserted).
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  friend class CopyInsertionTestPeer;

  absl::Status AddCopiesForWhile(const HloDataflowAnalysis& dataflow,
                                 const HloAliasAnalysis* alias_analysis,
                                 HloInstruction* xla_while);
  absl::Status AddCopiesForInPlaceOperation(HloInstruction* in_place_op,
                                            int64_t operand_number);
  absl::Status AddCopiesForAliasedInputOutputs(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads);
  absl::Status AddCopiesToResolveInterference(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads);
  std::optional<int64_t> view_color_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_COPY_INSERTION_H_
