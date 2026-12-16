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

#include "xla/hlo/analysis/passthrough_invariance_test_utils.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/utils/hlo_passthrough_utils.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_value.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"

namespace xla {
namespace {

using ::absl_testing::IsOk;
using ::testing::Eq;

template <typename T>
std::vector<std::string> MapKeys(const std::map<std::string, T>& m) {
  std::vector<std::string> keys;
  keys.reserve(m.size());
  for (const auto& [k, _] : m) {
    keys.push_back(k);
  }
  return keys;
}

std::string InstKey(const HloInstruction* inst) {
  return absl::StrCat(inst->parent()->name(), "::", inst->name());
}

std::string ValueId(const HloValue& v) {
  return absl::StrCat(InstKey(v.defining_instruction()),
                      v.defining_index().ToString());
}

std::vector<std::string> ValueSetIds(const HloValueSet& vs) {
  std::vector<std::string> ids;
  for (const HloValue* v : vs.values()) {
    ids.push_back(ValueId(*v));
  }
  absl::c_sort(ids);
  return ids;
}

std::string BufferId(const HloBuffer& buf) {
  std::vector<std::string> ids;
  for (const HloValue* v : buf.values()) {
    ids.push_back(ValueId(*v));
  }
  absl::c_sort(ids);
  return absl::StrCat("{", absl::StrJoin(ids, ","), "}");
}

std::vector<std::string> BufferSetIds(
    const std::vector<const HloBuffer*>& bufs) {
  std::vector<std::string> ids;
  for (const HloBuffer* b : bufs) {
    ids.push_back(BufferId(*b));
  }
  absl::c_sort(ids);
  return ids;
}

bool IsTransparentOp(const HloInstruction* inst) {
  return inst->opcode() == HloOpcode::kTuple ||
         inst->opcode() == HloOpcode::kGetTupleElement;
}

// Walks backward through `kTuple` and `kGetTupleElement` to find the non
// transparent producer and subshape index for a leaf.
//
// REQUIRES:
// - `inst` is not null.
// - `index` is a valid leaf index of `inst->shape()`.
std::pair<const HloInstruction*, ShapeIndex> ResolveLeafValue(
    const HloInstruction* inst, ShapeIndex index) {
  while (true) {
    if (inst->opcode() == HloOpcode::kTuple) {
      CHECK(!index.empty());
      int64_t elem = index.front();
      index.pop_front();
      inst = inst->operand(elem);
    } else if (inst->opcode() == HloOpcode::kGetTupleElement) {
      index.push_front(inst->tuple_index());
      inst = inst->operand(0);
    } else {
      return {inst, std::move(index)};
    }
  }
}

// Removes every instruction in `module` (within `execution_threads`, or all
// threads if empty) accepted by `is_passthrough`, preserving existing schedule
// order on scheduled computations.
//
// REQUIRES:
// - `module` and `is_passthrough` are not null.
// - Every instruction accepted by `is_passthrough` has `operand_count() == 1`.
absl::Status StripPassthroughInstructions(
    HloModule* module,
    const HloDataflowAnalysis::PassthroughPredicate& is_passthrough,
    const absl::flat_hash_set<absl::string_view>& execution_threads = {}) {
  TF_RET_CHECK(module != nullptr);
  TF_RET_CHECK(is_passthrough != nullptr);
  for (HloComputation* comp :
       module->MakeComputationPostOrder(execution_threads)) {
    // Collect in post order and strip in reverse so outer stacked passthroughs
    // are removed before inner ones.
    std::vector<HloInstruction*> to_strip;
    for (HloInstruction* inst : comp->MakeInstructionPostOrder()) {
      if (is_passthrough(inst)) {
        TF_RET_CHECK(inst->operand_count() == 1) << inst->ToString();
        to_strip.push_back(inst);
      }
    }
    if (to_strip.empty()) {
      continue;
    }
    std::reverse(to_strip.begin(), to_strip.end());
    ABSL_RETURN_IF_ERROR(TransferAndRemovePassthroughs(
        to_strip, PassthroughScheduleOrder::kPreserve));
  }
  return absl::OkStatus();
}

struct CanonicalComputation {
  std::string root_shape;
  std::map<std::string, std::string> root_leaves;
  std::map<std::string, std::string> named_instructions;
  std::vector<std::string> created_copies;
  std::vector<std::string> control_edges;
  std::vector<std::string> scheduled_non_copy_order;
};

struct CanonicalModule {
  std::string entry_name;
  bool has_schedule = false;
  std::map<std::string, CanonicalComputation> computations;
};

// Canonicalizes one computation for copy insertion invariance comparison.
class ComputationCanonicalizer {
 public:
  // REQUIRES:
  // - `comp` is not null.
  // - `original_insts` is not null.
  ComputationCanonicalizer(
      const HloComputation* comp,
      const absl::flat_hash_set<std::string>* original_insts)
      : comp_(comp), original_insts_(original_insts) {
    CHECK_NE(comp_, nullptr);
    CHECK_NE(original_insts_, nullptr);
  }

  CanonicalComputation Build(const HloSchedule* schedule) {
    CanonicalComputation out;
    const HloInstruction* root = comp_->root_instruction();
    out.root_shape = ShapeUtil::HumanStringWithLayout(root->shape());
    ShapeUtil::ForEachLeafShape(
        root->shape(), [&](const Shape&, const ShapeIndex& idx) {
          auto [src, src_idx] = ResolveLeafValue(root, idx);
          out.root_leaves[idx.ToString()] =
              absl::StrCat(NodeId(src), src_idx.ToString());
        });

    // Match copies created by copy insertion structurally and all other non
    // transparent instructions by name.
    for (const HloInstruction* inst : comp_->instructions()) {
      if (IsTransparentOp(inst)) {
        continue;
      }
      if (IsCreatedCopy(inst)) {
        out.created_copies.push_back(CopySignature(inst));
      } else {
        out.named_instructions[std::string(inst->name())] =
            FormatNamedInstruction(inst);
      }
    }
    absl::c_sort(out.created_copies);

    // Project control dependencies through transparent ops.
    absl::flat_hash_set<std::string> edges;
    for (const HloInstruction* dst : comp_->instructions()) {
      if (dst->control_predecessors().empty()) {
        continue;
      }
      std::vector<std::string> targets = ControlTargets(dst);
      for (const HloInstruction* pred : dst->control_predecessors()) {
        for (const std::string& src_id : ControlSources(pred)) {
          for (const std::string& dst_id : targets) {
            if (src_id != dst_id) {
              edges.insert(absl::StrCat(src_id, " -> ", dst_id));
            }
          }
        }
      }
    }
    out.control_edges.assign(edges.begin(), edges.end());
    absl::c_sort(out.control_edges);

    if (schedule != nullptr && schedule->is_computation_scheduled(comp_)) {
      for (const HloInstruction* inst :
           schedule->sequence(comp_).instructions()) {
        if (!IsTransparentOp(inst) && inst->opcode() != HloOpcode::kCopy) {
          out.scheduled_non_copy_order.emplace_back(inst->name());
        }
      }
    }
    return out;
  }

 private:
  bool IsCreatedCopy(const HloInstruction* inst) const {
    return inst->opcode() == HloOpcode::kCopy &&
           !original_insts_->contains(InstKey(inst));
  }

  std::string NodeId(const HloInstruction* inst) {
    return IsCreatedCopy(inst) ? CopySignature(inst)
                               : std::string(inst->name());
  }

  std::string CopySourceSignature(const HloInstruction* operand) {
    auto [src, src_idx] = ResolveLeafValue(operand, {});
    if (IsCreatedCopy(src)) {
      return absl::StrCat("COPY(", CopySourceSignature(src->operand(0)), ")");
    }
    return absl::StrCat(src->name(), src_idx.ToString());
  }

  void CollectConsumers(const HloInstruction* inst, const ShapeIndex& cur_idx,
                        std::vector<std::string>* consumers) {
    if (inst == comp_->root_instruction()) {
      consumers->push_back(absl::StrCat("ROOT", cur_idx.ToString()));
    }
    for (const HloInstruction* user : inst->users()) {
      for (int64_t op_idx : user->OperandIndices(inst)) {
        if (user->opcode() == HloOpcode::kTuple) {
          ShapeIndex next = cur_idx;
          next.push_front(op_idx);
          CollectConsumers(user, next, consumers);
        } else if (user->opcode() == HloOpcode::kGetTupleElement) {
          if (!cur_idx.empty() && cur_idx.front() == user->tuple_index()) {
            CollectConsumers(user,
                             ShapeIndex(cur_idx.begin() + 1, cur_idx.end()),
                             consumers);
          }
        } else if (IsCreatedCopy(user)) {
          std::vector<std::string> nested;
          CollectConsumers(user, {}, &nested);
          absl::c_sort(nested);
          consumers->push_back(
              absl::StrCat("COPY->[", absl::StrJoin(nested, ","), "]"));
        } else {
          consumers->push_back(
              absl::StrCat(user->name(), "@", op_idx, cur_idx.ToString()));
        }
      }
    }
  }

  std::string CopySignature(const HloInstruction* copy) {
    if (auto it = copy_sigs_.find(copy); it != copy_sigs_.end()) {
      return it->second;
    }
    std::vector<std::string> consumers;
    CollectConsumers(copy, {}, &consumers);
    absl::c_sort(consumers);
    std::string sig = absl::StrCat(
        "COPY{shape=", ShapeUtil::HumanStringWithLayout(copy->shape()),
        ",src=", CopySourceSignature(copy->operand(0)), ",users=[",
        absl::StrJoin(consumers, ","), "]}");
    copy_sigs_.emplace(copy, sig);
    return sig;
  }

  std::vector<std::string> ControlSources(const HloInstruction* inst) {
    if (!IsTransparentOp(inst)) {
      return {NodeId(inst)};
    }
    absl::flat_hash_set<std::string> sources;
    ShapeUtil::ForEachLeafShape(
        inst->shape(), [&](const Shape&, const ShapeIndex& idx) {
          sources.insert(NodeId(ResolveLeafValue(inst, idx).first));
        });
    std::vector<std::string> sorted(sources.begin(), sources.end());
    absl::c_sort(sorted);
    return sorted;
  }

  void CollectControlTargets(const HloInstruction* inst,
                             absl::flat_hash_set<std::string>* targets) {
    if (!IsTransparentOp(inst)) {
      targets->insert(NodeId(inst));
      return;
    }
    if (inst == comp_->root_instruction()) {
      targets->insert("ROOT");
    }
    for (const HloInstruction* user : inst->users()) {
      CollectControlTargets(user, targets);
    }
  }

  std::vector<std::string> ControlTargets(const HloInstruction* inst) {
    absl::flat_hash_set<std::string> targets;
    CollectControlTargets(inst, &targets);
    std::vector<std::string> sorted(targets.begin(), targets.end());
    absl::c_sort(sorted);
    return sorted;
  }

  std::string FormatNamedInstruction(const HloInstruction* inst) {
    static const HloPrintOptions kPrintOptions =
        HloPrintOptions::ShortParsable()
            .set_print_operand_names(false)
            .set_print_operand_shape(true)
            .set_print_control_dependencies(false)
            .set_print_metadata(false)
            .set_print_original_value(false)
            .set_sort_backend_config(true)
            .set_syntax_sugar_async_ops(false);
    std::string out = inst->ToString(kPrintOptions);
    std::vector<std::string> operands;
    operands.reserve(inst->operand_count());
    for (int64_t i = 0; i < inst->operand_count(); ++i) {
      const HloInstruction* op = inst->operand(i);
      std::vector<std::string> leaves;
      ShapeUtil::ForEachLeafShape(
          op->shape(), [&](const Shape&, const ShapeIndex& idx) {
            auto [src, src_idx] = ResolveLeafValue(op, idx);
            leaves.push_back(absl::StrCat(idx.ToString(), ":", NodeId(src),
                                          src_idx.ToString()));
          });
      operands.push_back(
          absl::StrCat(i, "=(", absl::StrJoin(leaves, ","), ")"));
    }
    absl::StrAppend(&out, " operands=[", absl::StrJoin(operands, ";"), "]");
    return out;
  }

  const HloComputation* comp_;
  const absl::flat_hash_set<std::string>* original_insts_;
  absl::flat_hash_map<const HloInstruction*, std::string> copy_sigs_;
};

CanonicalModule CanonicalizeModule(
    const HloModule& module,
    const absl::flat_hash_set<std::string>& original_insts) {
  CanonicalModule out{std::string(module.entry_computation()->name()),
                      module.has_schedule(),
                      {}};
  const HloSchedule* schedule =
      module.has_schedule() ? &module.schedule() : nullptr;
  for (const HloComputation* comp : module.computations()) {
    out.computations.emplace(
        std::string(comp->name()),
        ComputationCanonicalizer(comp, &original_insts).Build(schedule));
  }
  return out;
}

}  // namespace

void ExpectPassthroughAnalysisInvariance(
    const HloModule& module, const AliasInfo* alias_info,
    HloDataflowAnalysis::PassthroughPredicate is_passthrough,
    const PassthroughAnalysisInvarianceOptions& options) {
  ASSERT_NE(alias_info, nullptr);
  ASSERT_NE(is_passthrough, nullptr);

  auto effective_pred = [&](const HloInstruction* inst) {
    return HloInstruction::IsThreadIncluded(inst->parent()->execution_thread(),
                                            options.execution_threads) &&
           is_passthrough(inst);
  };

  std::unique_ptr<HloModule> stripped = module.Clone(/*suffix=*/"");
  ASSERT_THAT(StripPassthroughInstructions(stripped.get(), is_passthrough,
                                           options.execution_threads),
              IsOk());
  absl::flat_hash_map<std::string, const HloInstruction*> stripped_insts;
  for (const HloComputation* comp : stripped->computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      stripped_insts.emplace(InstKey(inst), inst);
    }
  }

  // Run HloDataflowAnalysis on both modules and compare positions, values,
  // live out status, and uses.
  ASSERT_OK_AND_ASSIGN(
      auto df_with,
      HloDataflowAnalysis::Run(
          module, options.ssa_form, /*bitcast_defines_value=*/false,
          options.execution_threads, /*propagate_through_calls=*/true,
          /*precompute_uses=*/std::nullopt,
          /*propagate_through_control_flow=*/true, is_passthrough));
  ASSERT_OK_AND_ASSIGN(
      auto df_stripped,
      HloDataflowAnalysis::Run(
          *stripped, options.ssa_form, /*bitcast_defines_value=*/false,
          options.execution_threads, /*propagate_through_calls=*/true,
          /*precompute_uses=*/std::nullopt,
          /*propagate_through_control_flow=*/true, /*is_passthrough=*/nullptr));

  absl::flat_hash_map<std::string, std::string> stripped_root_from_passthrough;
  for (const HloComputation* comp :
       module.computations(options.execution_threads)) {
    if (effective_pred(comp->root_instruction())) {
      stripped_root_from_passthrough.emplace(
          std::string(comp->name()),
          std::string(
              df_with->UnwrapPassthrough(comp->root_instruction())->name()));
    }
    for (const HloInstruction* inst : comp->instructions()) {
      if (effective_pred(inst)) {
        EXPECT_TRUE(df_with->IsPassthrough(inst)) << inst->ToString();
        ShapeUtil::ForEachSubshape(
            inst->shape(), [&](const Shape&, const ShapeIndex& idx) {
              EXPECT_FALSE(df_with->ValueIsDefinedAt(inst, idx))
                  << inst->name() << idx.ToString();
              EXPECT_EQ(df_with->GetValueSet(inst, idx).values(),
                        df_with->GetValueSet(inst->operand(0), idx).values())
                  << inst->name() << idx.ToString();
            });
        continue;
      }
      auto it = stripped_insts.find(InstKey(inst));
      ASSERT_NE(it, stripped_insts.end()) << "Missing: " << InstKey(inst);
      ShapeUtil::ForEachSubshape(
          inst->shape(), [&](const Shape&, const ShapeIndex& idx) {
            EXPECT_EQ(df_with->ValueIsDefinedAt(inst, idx),
                      df_stripped->ValueIsDefinedAt(it->second, idx))
                << InstKey(inst) << idx.ToString();
            EXPECT_EQ(ValueSetIds(df_with->GetValueSet(inst, idx)),
                      ValueSetIds(df_stripped->GetValueSet(it->second, idx)))
                << InstKey(inst) << idx.ToString();
          });
    }
  }

  std::map<std::string, const HloValue*> values_with;
  for (const HloValue* v : df_with->values()) {
    values_with.emplace(ValueId(*v), v);
  }
  std::map<std::string, const HloValue*> values_stripped;
  for (const HloValue* v : df_stripped->values()) {
    values_stripped.emplace(ValueId(*v), v);
  }
  EXPECT_EQ(MapKeys(values_with), MapKeys(values_stripped));

  for (const auto& [val_id, val_w] : values_with) {
    auto it = values_stripped.find(val_id);
    if (it == values_stripped.end()) {
      continue;
    }
    const HloValue* val_s = it->second;
    SCOPED_TRACE(absl::StrCat("value=", val_id));
    EXPECT_EQ(val_w->is_phi(), val_s->is_phi());
    EXPECT_EQ(val_w->live_out_of_module(), val_s->live_out_of_module());

    absl::flat_hash_set<std::string> root_marker_comps;
    std::vector<std::string> uses_with;
    for (const HloUse& use : val_w->GetUses()) {
      if (effective_pred(use.instruction)) {
        EXPECT_TRUE(use.instruction->IsRoot())
            << "Non root passthrough in GetUses(): " << use.ToString();
        root_marker_comps.insert(
            std::string(use.instruction->parent()->name()));
        continue;
      }
      uses_with.push_back(absl::StrCat(InstKey(use.instruction), "@",
                                       use.operand_number,
                                       use.operand_index.ToString()));
    }
    absl::c_sort(uses_with);

    // Every value reaching a root passthrough must record a root use on it so
    // a bug dropping root passthroughs from `GetUses()` is caught.
    for (const HloPosition& pos : val_w->positions()) {
      if (effective_pred(pos.instruction) && pos.instruction->IsRoot()) {
        EXPECT_TRUE(
            root_marker_comps.contains(pos.instruction->parent()->name()))
            << "Root passthrough missing from GetUses(): " << pos.ToString();
      }
    }

    std::vector<std::string> uses_stripped;
    for (const HloUse& use : val_s->GetUses()) {
      std::string comp_name(use.instruction->parent()->name());
      auto root_it = stripped_root_from_passthrough.find(comp_name);
      // Skip synthetic root uses created only because stripping a root
      // passthrough promoted a forwarding op to be the computation root.
      if (use.instruction->IsRoot() &&
          !HloValue::MayUseOperandValue(use.operand_index, use.instruction) &&
          root_it != stripped_root_from_passthrough.end() &&
          root_it->second == use.instruction->name() &&
          root_marker_comps.contains(comp_name)) {
        continue;
      }
      uses_stripped.push_back(absl::StrCat(InstKey(use.instruction), "@",
                                           use.operand_number,
                                           use.operand_index.ToString()));
    }
    absl::c_sort(uses_stripped);
    EXPECT_EQ(uses_with, uses_stripped);
  }

  // Run HloAliasAnalysis on both modules and compare canonical buffer sets.
  ASSERT_OK_AND_ASSIGN(
      auto aa_with, HloAliasAnalysis::Run(&module, alias_info, effective_pred));
  ASSERT_OK_AND_ASSIGN(
      auto aa_stripped,
      HloAliasAnalysis::Run(stripped.get(), alias_info, nullptr));

  for (const HloComputation* comp : module.computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      if (effective_pred(inst)) {
        ShapeUtil::ForEachSubshape(
            inst->shape(), [&](const Shape&, const ShapeIndex& idx) {
              EXPECT_EQ(aa_with->ComputeBuffersAt(inst, idx),
                        aa_with->ComputeBuffersAt(inst->operand(0), idx))
                  << inst->name() << idx.ToString();
            });
        continue;
      }
      auto it = stripped_insts.find(InstKey(inst));
      ASSERT_NE(it, stripped_insts.end()) << "Missing: " << InstKey(inst);
      ShapeUtil::ForEachSubshape(inst->shape(), [&](const Shape&,
                                                    const ShapeIndex& idx) {
        EXPECT_EQ(BufferSetIds(aa_with->ComputeBuffersAt(inst, idx)),
                  BufferSetIds(aa_stripped->ComputeBuffersAt(it->second, idx)))
            << InstKey(inst) << idx.ToString();
      });
    }
  }

  std::vector<std::string> all_with;
  std::vector<std::string> all_stripped;
  for (const HloBuffer& b : aa_with->buffers()) {
    all_with.push_back(BufferId(b));
  }
  for (const HloBuffer& b : aa_stripped->buffers()) {
    all_stripped.push_back(BufferId(b));
  }
  absl::c_sort(all_with);
  absl::c_sort(all_stripped);
  EXPECT_THAT(all_with, Eq(all_stripped));
  EXPECT_EQ(BufferSetIds(aa_with->LiveOutBuffers()),
            BufferSetIds(aa_stripped->LiveOutBuffers()));
}

void ExpectCopyInsertionInvariance(
    const HloModule& module_with_passthroughs,
    HloDataflowAnalysis::PassthroughPredicate is_passthrough,
    absl::FunctionRef<absl::Status(HloModule*)> run_copy_insertion) {
  ASSERT_NE(is_passthrough, nullptr);

  std::unique_ptr<HloModule> with_passthroughs =
      module_with_passthroughs.Clone(/*suffix=*/"");
  std::unique_ptr<HloModule> stripped =
      module_with_passthroughs.Clone(/*suffix=*/"");
  ASSERT_THAT(StripPassthroughInstructions(stripped.get(), is_passthrough),
              IsOk());

  absl::flat_hash_set<std::string> original_insts;
  for (const HloComputation* comp : stripped->computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      original_insts.insert(InstKey(inst));
    }
  }

  ASSERT_THAT(run_copy_insertion(with_passthroughs.get()), IsOk());
  ASSERT_THAT(
      StripPassthroughInstructions(with_passthroughs.get(), is_passthrough),
      IsOk());
  ASSERT_THAT(run_copy_insertion(stripped.get()), IsOk());

  if (with_passthroughs->has_schedule()) {
    EXPECT_THAT(with_passthroughs->schedule().Verify(), IsOk());
  }
  if (stripped->has_schedule()) {
    EXPECT_THAT(stripped->schedule().Verify(), IsOk());
  }

  CanonicalModule canon_with =
      CanonicalizeModule(*with_passthroughs, original_insts);
  CanonicalModule canon_stripped =
      CanonicalizeModule(*stripped, original_insts);
  EXPECT_EQ(canon_with.entry_name, canon_stripped.entry_name);
  EXPECT_EQ(canon_with.has_schedule, canon_stripped.has_schedule);
  EXPECT_EQ(MapKeys(canon_with.computations),
            MapKeys(canon_stripped.computations));
  for (const auto& [comp_name, comp_with] : canon_with.computations) {
    auto it = canon_stripped.computations.find(comp_name);
    if (it == canon_stripped.computations.end()) {
      continue;
    }
    SCOPED_TRACE(absl::StrCat("computation=", comp_name));
    EXPECT_EQ(comp_with.root_shape, it->second.root_shape);
    EXPECT_EQ(comp_with.root_leaves, it->second.root_leaves);
    EXPECT_EQ(comp_with.named_instructions, it->second.named_instructions);
    EXPECT_EQ(comp_with.created_copies, it->second.created_copies);
    EXPECT_EQ(comp_with.control_edges, it->second.control_edges);
    EXPECT_EQ(comp_with.scheduled_non_copy_order,
              it->second.scheduled_non_copy_order);
  }
}

}  // namespace xla
