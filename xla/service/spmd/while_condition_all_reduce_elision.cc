/* Copyright 2027 The OpenXLA Authors.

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

#include "xla/service/spmd/while_condition_all_reduce_elision.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/primitive_util.h"
#include "xla/runtime/device_id.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/device_assignment.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/union_find.h"
#include "xla/xla_data.pb.h"

namespace xla::spmd {
namespace {

constexpr int64_t kMaxTotalDevices = 1 << 20;
constexpr int64_t kMaxCallRecursionDepth = 8;

const HloInstruction* StripCopies(const HloInstruction* inst) {
  while (inst->opcode() == HloOpcode::kCopy) {
    inst = inst->operand(0);
  }
  return inst;
}

bool IsScalarPred(const Shape& shape) {
  return shape.IsArray() && ShapeUtil::IsScalar(shape) &&
         shape.element_type() == PRED;
}

bool IsConstantScalarBool(const HloInstruction* inst, bool expected) {
  inst = StripCopies(inst);
  return inst->opcode() == HloOpcode::kConstant &&
         IsScalarPred(inst->shape()) && inst->literal().IsAll(expected);
}

bool IsBinaryBoolReducer(const HloComputation* comp, HloOpcode expected_op) {
  if (comp == nullptr || comp->num_parameters() != 2) {
    return false;
  }
  const HloInstruction* root = StripCopies(comp->root_instruction());
  if (root->opcode() != expected_op || !IsScalarPred(root->shape())) {
    return false;
  }
  const HloInstruction* lhs = StripCopies(root->operand(0));
  const HloInstruction* rhs = StripCopies(root->operand(1));
  const HloInstruction* p0 = comp->parameter_instruction(0);
  const HloInstruction* p1 = comp->parameter_instruction(1);
  return (lhs == p0 && rhs == p1) || (lhs == p1 && rhs == p0);
}

// Parsed `while_condition` reduction chain:
//   OR mode:  root = ar_{k-1}(... ar_0(reduce(pred_raw, false, OR)) ...)
//   AND mode: root = not(ar_{k-1}(... ar_0(reduce(pred_raw, true, AND)) ...))
struct ParsedConditionChain {
  bool negated = false;
  std::vector<HloInstruction*> all_reduces;  // Innermost to outermost.
  HloInstruction* not_op = nullptr;
  HloInstruction* local_reduce = nullptr;
  const HloInstruction* reduce_input_raw = nullptr;
  const HloInstruction* cond_predicate = nullptr;
  bool exit_element_value = false;  // false for OR, true for NOT(AND).
  bool is_uneven_padded = false;
};

std::optional<ParsedConditionChain> ParseConditionChain(
    HloComputation* condition,
    const absl::flat_hash_map<const HloInstruction*, const HloInstruction*>*
        unpadded_reduce_inputs) {
  if (condition->num_parameters() != 1 ||
      !IsScalarPred(condition->root_instruction()->shape())) {
    return std::nullopt;
  }

  ParsedConditionChain parsed;
  HloInstruction* cursor = condition->root_instruction();
  while (cursor->opcode() == HloOpcode::kCopy && cursor->user_count() <= 1) {
    cursor = cursor->mutable_operand(0);
  }
  if (cursor->opcode() == HloOpcode::kNot) {
    parsed.negated = true;
    parsed.not_op = cursor;
    cursor = cursor->mutable_operand(0);
  }

  const HloOpcode expected_reducer =
      parsed.negated ? HloOpcode::kAnd : HloOpcode::kOr;
  parsed.exit_element_value = parsed.negated;

  std::vector<HloInstruction*> reverse_chain;
  HloInstruction* expected_user = parsed.negated ? parsed.not_op : nullptr;
  while (cursor->opcode() == HloOpcode::kAllReduce) {
    const bool single_chain_user = (expected_user == nullptr)
                                       ? (cursor->user_count() == 0)
                                       : (cursor->user_count() == 1 &&
                                          cursor->users()[0] == expected_user);
    if (cursor->operand_count() != 1 || !IsScalarPred(cursor->shape()) ||
        !IsBinaryBoolReducer(cursor->to_apply(), expected_reducer) ||
        !single_chain_user) {
      return std::nullopt;
    }
    reverse_chain.push_back(cursor);
    expected_user = cursor;
    cursor = cursor->mutable_operand(0);
  }
  if (reverse_chain.empty() || cursor->opcode() != HloOpcode::kReduce ||
      cursor->operand_count() != 2 || !IsScalarPred(cursor->shape()) ||
      !IsConstantScalarBool(cursor->operand(1), parsed.exit_element_value) ||
      !IsBinaryBoolReducer(cursor->to_apply(), expected_reducer)) {
    return std::nullopt;
  }

  parsed.all_reduces.assign(reverse_chain.rbegin(), reverse_chain.rend());
  parsed.local_reduce = cursor;
  parsed.reduce_input_raw = cursor->operand(0);
  parsed.cond_predicate = parsed.reduce_input_raw;
  if (unpadded_reduce_inputs != nullptr) {
    if (auto it = unpadded_reduce_inputs->find(parsed.local_reduce);
        it != unpadded_reduce_inputs->end() && it->second != nullptr) {
      parsed.cond_predicate = it->second;
      parsed.is_uneven_padded = true;
    }
  }
  return parsed.cond_predicate->shape().is_dynamic()
             ? std::nullopt
             : std::optional<ParsedConditionChain>(std::move(parsed));
}

DeviceAssignment MakeIdentityDeviceAssignment(int64_t num_replicas,
                                              int64_t num_partitions) {
  DeviceAssignment assignment(num_replicas, num_partitions);
  for (int64_t r = 0; r < num_replicas; ++r) {
    for (int64_t p = 0; p < num_partitions; ++p) {
      assignment(r, p) = r * num_partitions + p;
    }
  }
  return assignment;
}

bool ExtractCollectiveGroups(const HloInstruction& collective,
                             const DeviceAssignment& identity_assignment,
                             int64_t total_devices,
                             std::vector<std::vector<int64_t>>& out_groups) {
  absl::StatusOr<std::vector<std::vector<GlobalDeviceId>>> groups =
      GetParticipatingDevicesGroups(collective, identity_assignment);
  if (!groups.ok()) {
    return false;
  }
  out_groups.clear();
  out_groups.reserve(groups->size());
  for (const std::vector<GlobalDeviceId>& group : *groups) {
    std::vector<int64_t> ids;
    ids.reserve(group.size());
    for (GlobalDeviceId id : group) {
      if (id.value() < 0 || id.value() >= total_devices) {
        return false;
      }
      ids.push_back(id.value());
    }
    if (!ids.empty()) {
      out_groups.push_back(std::move(ids));
    }
  }
  return true;
}

bool MergeCollectiveGroups(const HloInstruction& collective,
                           const DeviceAssignment& identity_assignment,
                           int64_t total_devices, DenseUnionFind& comm_uf) {
  std::vector<std::vector<int64_t>> groups;
  if (!ExtractCollectiveGroups(collective, identity_assignment, total_devices,
                               groups)) {
    return false;
  }
  for (const std::vector<int64_t>& group : groups) {
    for (int64_t i = 1; i < static_cast<int64_t>(group.size()); ++i) {
      comm_uf.Merge(group[0], group[i]);
    }
  }
  return true;
}

// Rejects async Done/Update ops whose Start lies outside the loop computation.
bool AsyncStartIsInSameComputation(const HloInstruction* inst) {
  const HloComputation* parent = inst->parent();
  const HloInstruction* curr = inst;
  for (int64_t steps = 0; curr != nullptr && steps < 64; ++steps) {
    if (curr->parent() != parent) {
      return false;
    }
    if (hlo_query::IsAsyncCollectiveStartOp(curr,
                                            /*include_send_recv=*/false)) {
      return true;
    }
    if (curr->opcode() != HloOpcode::kAsyncUpdate &&
        !hlo_query::IsAsyncCollectiveDoneOp(curr,
                                            /*include_send_recv=*/false)) {
      return false;
    }
    if (curr->operand_count() == 0) {
      return false;
    }
    curr = curr->operand(0);
  }
  return false;
}

// Walks `computation` and transitively called computations (excluding
// `excluded_root_chain`), rejecting side effects and unrecognized ops while
// unioning participating devices of every intra-loop collective into `comm_uf`.
bool CollectIntraLoopCollectivesAndCheckPurity(
    const HloComputation* computation,
    const absl::flat_hash_set<const HloInstruction*>& excluded_root_chain,
    const DeviceAssignment& identity_assignment, int64_t total_devices,
    DenseUnionFind& comm_uf,
    absl::flat_hash_set<const HloComputation*>& visited) {
  if (!visited.insert(computation).second) {
    return true;
  }

  auto visit_callees = [&](const HloInstruction* inst) {
    return absl::c_all_of(
        inst->called_computations(), [&](const HloComputation* callee) {
          return CollectIntraLoopCollectivesAndCheckPurity(
              callee, excluded_root_chain, identity_assignment, total_devices,
              comm_uf, visited);
        });
  };

  for (const HloInstruction* inst : computation->instructions()) {
    if (excluded_root_chain.contains(inst)) {
      continue;
    }
    const HloOpcode op = inst->opcode();
    if (op == HloOpcode::kSend || op == HloOpcode::kSendDone ||
        op == HloOpcode::kRecv || op == HloOpcode::kRecvDone ||
        op == HloOpcode::kCustomCall) {
      return false;
    }
    if (hlo_query::IsCollectiveCommunicationOp(op)) {
      if (!MergeCollectiveGroups(*inst, identity_assignment, total_devices,
                                 comm_uf) ||
          !visit_callees(inst)) {
        return false;
      }
      continue;
    }
    if (op == HloOpcode::kAsyncStart) {
      const HloInstruction* wrapped = inst->async_wrapped_instruction();
      if (hlo_query::IsCollectiveCommunicationOp(wrapped->opcode())) {
        absl::flat_hash_set<const HloInstruction*> wrapped_excluded =
            excluded_root_chain;
        wrapped_excluded.insert(wrapped);
        if (!MergeCollectiveGroups(*wrapped, identity_assignment, total_devices,
                                   comm_uf) ||
            !CollectIntraLoopCollectivesAndCheckPurity(
                inst->async_wrapped_computation(), wrapped_excluded,
                identity_assignment, total_devices, comm_uf, visited) ||
            !visit_callees(wrapped)) {
          return false;
        }
      } else if (!CollectIntraLoopCollectivesAndCheckPurity(
                     inst->async_wrapped_computation(), excluded_root_chain,
                     identity_assignment, total_devices, comm_uf, visited)) {
        return false;
      }
      continue;
    }
    if (op == HloOpcode::kAsyncUpdate ||
        hlo_query::IsAsyncCollectiveDoneOp(inst, /*include_send_recv=*/false) ||
        op == HloOpcode::kAsyncDone) {
      if (IsCollective(inst) ? !AsyncStartIsInSameComputation(inst)
                             : inst->HasSideEffectNoRecurse()) {
        return false;
      }
      continue;
    }
    if (inst->HasSideEffectNoRecurse() || !visit_callees(inst)) {
      return false;
    }
  }
  return true;
}

// Initial value-equivalence classes `rep_class[d]` of `local_reduce`'s input
// guaranteed by `HloSharding` (never merging across distinct replicas).
std::vector<int64_t> ComputeInitialReplicationClasses(
    const HloInstruction* reduce_input_raw, int64_t num_replicas,
    int64_t num_partitions) {
  const int64_t total_devices = num_replicas * num_partitions;
  std::vector<int64_t> rep_class(total_devices);
  absl::c_iota(rep_class, int64_t{0});

  if (!reduce_input_raw->has_sharding() ||
      reduce_input_raw->has_frontend_attribute(sdy::kHasUnreducedAxes)) {
    return rep_class;
  }
  const HloSharding& sharding = reduce_input_raw->sharding();
  if (sharding.IsTuple() || sharding.IsManual() || sharding.IsUnknown() ||
      sharding.IsUnreduced() || sharding.HasNonReplicatedSubgroup()) {
    return rep_class;
  }

  if (sharding.IsReplicated()) {
    for (int64_t r = 0; r < num_replicas; ++r) {
      const int64_t base = r * num_partitions;
      std::fill(rep_class.begin() + base,
                rep_class.begin() + base + num_partitions, base);
    }
  } else if (sharding.IsTiled() && sharding.HasPartialReplication()) {
    for (int64_t r = 0; r < num_replicas; ++r) {
      absl::flat_hash_map<std::vector<int64_t>, int64_t> tile_to_class;
      for (int64_t p = 0; p < num_partitions; ++p) {
        if (!sharding.UsesDevice(p)) {
          continue;
        }
        const int64_t d = r * num_partitions + p;
        rep_class[d] = tile_to_class.emplace(sharding.TileIndexForDevice(p), d)
                           .first->second;
      }
    }
  }
  return rep_class;
}

// Selects a minimal subset `keep` of condition all-reduces such that every
// super-cluster in `closure(comm_uf U keep)` evaluates a uniform kept predicate
// (`val_class`) and lies inside one original global condition class
// (`full_val_class`).
std::optional<std::vector<bool>> SelectMinimalKeptAllReduces(
    int64_t total_devices, const DenseUnionFind& comm_uf,
    const std::vector<int64_t>& rep_class,
    const std::vector<std::vector<std::vector<int64_t>>>& chain_groups) {
  const int64_t k = static_cast<int64_t>(chain_groups.size());
  std::vector<std::vector<int64_t>> device_to_group(
      k, std::vector<int64_t>(total_devices, -1));
  for (int64_t m = 0; m < k; ++m) {
    for (int64_t g_idx = 0;
         g_idx < static_cast<int64_t>(chain_groups[m].size()); ++g_idx) {
      for (int64_t d : chain_groups[m][g_idx]) {
        if (device_to_group[m][d] != -1) {
          return std::nullopt;
        }
        device_to_group[m][d] = g_idx;
      }
    }
    if (absl::c_linear_search(device_to_group[m], int64_t{-1})) {
      return std::nullopt;
    }
  }

  // Exact value-equivalence partition after idempotent commutative OR/AND steps
  // `keep`: two groups yield equal values iff they reduce the same set of input
  // equivalence classes.
  auto compute_val_classes = [&](const std::vector<bool>& keep) {
    std::vector<int64_t> val_class = rep_class;
    for (int64_t m = 0; m < k; ++m) {
      if (!keep[m]) {
        continue;
      }
      absl::flat_hash_map<std::vector<int64_t>, int64_t> sig_to_class;
      std::vector<int64_t> group_class(chain_groups[m].size());
      for (int64_t g_idx = 0;
           g_idx < static_cast<int64_t>(chain_groups[m].size()); ++g_idx) {
        std::vector<int64_t> sig;
        sig.reserve(chain_groups[m][g_idx].size());
        for (int64_t d : chain_groups[m][g_idx]) {
          sig.push_back(val_class[d]);
        }
        absl::c_sort(sig);
        sig.erase(std::unique(sig.begin(), sig.end()), sig.end());
        group_class[g_idx] =
            sig_to_class.emplace(std::move(sig), g_idx).first->second;
      }
      for (int64_t d = 0; d < total_devices; ++d) {
        val_class[d] = group_class[device_to_group[m][d]];
      }
    }
    return val_class;
  };

  const std::vector<int64_t> full_val_class =
      compute_val_classes(std::vector<bool>(k, true));

  auto is_valid_keep = [&](const std::vector<bool>& keep) {
    DenseUnionFind super_uf = comm_uf;
    for (int64_t m = 0; m < k; ++m) {
      if (!keep[m]) {
        continue;
      }
      for (const std::vector<int64_t>& group : chain_groups[m]) {
        for (int64_t i = 1; i < static_cast<int64_t>(group.size()); ++i) {
          super_uf.Merge(group[0], group[i]);
        }
      }
    }
    const std::vector<int64_t> val_class = compute_val_classes(keep);
    for (int64_t d = 0; d < total_devices; ++d) {
      const int root = super_uf.Find(d);
      if (val_class[d] != val_class[root] ||
          full_val_class[d] != full_val_class[root]) {
        return false;
      }
    }
    return true;
  };

  std::vector<bool> empty_keep(k, false);
  if (is_valid_keep(empty_keep)) {
    return empty_keep;
  }
  if (k == 1) {
    return std::nullopt;
  }
  // Prune redundant all-reduces while keeping cluster uniformity intact.
  std::vector<bool> keep(k, true);
  bool elided_any = false;
  for (int64_t m = k - 1; m >= 0; --m) {
    keep[m] = false;
    if (is_valid_keep(keep)) {
      elided_any = true;
    } else {
      keep[m] = true;
    }
  }
  return elided_any ? std::optional<std::vector<bool>>(std::move(keep))
                    : std::nullopt;
}

bool CollectReachedTupleIndices(const HloInstruction* root,
                                const HloInstruction* param,
                                std::vector<bool>& reached) {
  absl::flat_hash_set<const HloInstruction*> visited = {root};
  std::vector<const HloInstruction*> worklist = {root};
  while (!worklist.empty()) {
    const HloInstruction* curr = worklist.back();
    worklist.pop_back();
    if (curr == param) {
      return false;
    }
    if (curr->opcode() == HloOpcode::kGetTupleElement &&
        curr->operand(0) == param) {
      const int64_t idx = curr->tuple_index();
      if (idx >= 0 && idx < static_cast<int64_t>(reached.size())) {
        reached[idx] = true;
      }
      continue;
    }
    for (const HloInstruction* operand : curr->operands()) {
      if (visited.insert(operand).second) {
        worklist.push_back(operand);
      }
    }
  }
  return true;
}

// Observable live-state closure V_obs: tuple indices read after the loop or by
// the condition predicate, closed backward through `while_body`.
std::vector<bool> ComputeObservableTupleIndices(
    const HloInstruction* while_op, const HloInstruction* local_reduce) {
  const int64_t tuple_size = while_op->shape().tuple_shapes().size();
  auto all_indices = [tuple_size]() {
    return std::vector<bool>(tuple_size, true);
  };

  if (while_op == while_op->parent()->root_instruction()) {
    return all_indices();
  }
  std::vector<bool> live(tuple_size, false);
  for (const HloInstruction* user : while_op->users()) {
    if (user->opcode() != HloOpcode::kGetTupleElement) {
      return all_indices();
    }
    const int64_t idx = user->tuple_index();
    if (idx < 0 || idx >= tuple_size) {
      return all_indices();
    }
    live[idx] = true;
  }

  const HloInstruction* cond_param =
      while_op->while_condition()->parameter_instruction(0);
  const HloInstruction* body_root = while_op->while_body()->root_instruction();
  if (!CollectReachedTupleIndices(local_reduce, cond_param, live) ||
      body_root->opcode() != HloOpcode::kTuple) {
    return all_indices();
  }

  const HloInstruction* body_param =
      while_op->while_body()->parameter_instruction(0);
  std::vector<int64_t> worklist;
  worklist.reserve(tuple_size);
  for (int64_t i = 0; i < tuple_size; ++i) {
    if (live[i]) {
      worklist.push_back(i);
    }
  }
  std::vector<bool> deps(tuple_size, false);
  while (!worklist.empty()) {
    const int64_t idx = worklist.back();
    worklist.pop_back();
    absl::c_fill(deps, false);
    if (!CollectReachedTupleIndices(body_root->operand(idx), body_param,
                                    deps)) {
      return all_indices();
    }
    for (int64_t dep = 0; dep < tuple_size; ++dep) {
      if (deps[dep] && !live[dep]) {
        live[dep] = true;
        worklist.push_back(dep);
      }
    }
  }
  return live;
}

// Structural equivalence between `b` in `while_body` and `c` in
// `while_condition` under `body_param <-> cond_param` (handling copies,
// commutative operands, flipped comparisons, and distinct channel IDs).
class ConditionBodyExprMatcher {
 public:
  ConditionBodyExprMatcher(const HloInstruction* body_param,
                           const HloInstruction* cond_param)
      : body_param_(body_param), cond_param_(cond_param) {}

  bool Equivalent(const HloInstruction* b, const HloInstruction* c) {
    b = StripCopies(b);
    c = StripCopies(c);
    auto [it, inserted] = memo_.emplace(std::make_pair(b, c), false);
    if (!inserted) {
      return it->second;
    }
    const bool result = EquivalentImpl(b, c);
    memo_[std::make_pair(b, c)] = result;
    return result;
  }

 private:
  bool EquivalentImpl(const HloInstruction* b, const HloInstruction* c) {
    if (b == body_param_ || c == cond_param_) {
      return b == body_param_ && c == cond_param_ &&
             ShapeUtil::Equal(b->shape(), c->shape());
    }
    if (b->opcode() == HloOpcode::kParameter ||
        c->opcode() == HloOpcode::kParameter ||
        !ShapeUtil::Equal(b->shape(), c->shape())) {
      return false;
    }
    if (b->opcode() == HloOpcode::kCompare &&
        c->opcode() == HloOpcode::kCompare) {
      const auto* bc = Cast<HloCompareInstruction>(b);
      const auto* cc = Cast<HloCompareInstruction>(c);
      return (bc->comparison() == cc->comparison() &&
              Equivalent(b->operand(0), c->operand(0)) &&
              Equivalent(b->operand(1), c->operand(1))) ||
             (bc->comparison() == cc->comparison().Converse() &&
              Equivalent(b->operand(0), c->operand(1)) &&
              Equivalent(b->operand(1), c->operand(0)));
    }
    return b->IdenticalIgnoringChannelIdValues(
        *c,
        [this](const HloInstruction* lhs, const HloInstruction* rhs) {
          return Equivalent(lhs, rhs);
        },
        [](const HloComputation* lhs, const HloComputation* rhs) {
          return lhs == rhs || lhs->EqualIgnoringChannelIdValues(
                                   *rhs, /*is_layout_sensitive=*/false);
        },
        /*layout_sensitive=*/false, /*sharding_sensitive=*/false);
  }

  const HloInstruction* body_param_;
  const HloInstruction* cond_param_;
  absl::flat_hash_map<std::pair<const HloInstruction*, const HloInstruction*>,
                      bool>
      memo_;
};

// Boolean constant fact under local exit (`l_c == false`). `exact == true`
// means every lane in the local buffer equals `*value`; `exact == false` means
// all in-bounds lanes of an unevenly sharded tensor equal `*value`.
struct BoolFact {
  std::optional<bool> value;
  bool exact = false;

  bool HasValue() const { return value.has_value(); }
  bool IsExact() const { return value.has_value() && exact; }
  bool IsExact(bool v) const { return exact && value == v; }
  bool Is(bool v) const { return value == v; }
  BoolFact Negated() const {
    return value.has_value() ? BoolFact{!*value, exact} : BoolFact{};
  }
  static BoolFact Merge(BoolFact a, BoolFact b) {
    return (a.HasValue() && a.value == b.value)
               ? BoolFact{a.value, a.exact && b.exact}
               : BoolFact{};
  }
  bool operator==(const BoolFact&) const = default;

  template <typename H>
  friend H AbslHashValue(H h, BoolFact f) {
    return H::combine(std::move(h), f.value, f.exact);
  }
};

bool HasMatchingArraySharding(const HloInstruction* a,
                              const HloInstruction* b) {
  return a->has_sharding() && b->has_sharding() && !a->sharding().IsTuple() &&
         !b->sharding().IsTuple() && a->sharding() == b->sharding();
}

bool BroadcastPreservesUnevenSharding(const HloInstruction* broadcast,
                                      int64_t num_partitions) {
  const HloInstruction* operand = broadcast->operand(0);
  if (!broadcast->has_sharding() || !operand->has_sharding()) {
    return false;
  }
  const HloSharding& src = operand->sharding();
  const HloSharding& dst = broadcast->sharding();
  if (src.IsTuple() || dst.IsTuple() || !src.IsTiled() || !dst.IsTiled() ||
      src.HasNonReplicatedSubgroup() || dst.HasNonReplicatedSubgroup()) {
    return false;
  }
  absl::Span<const int64_t> dims = broadcast->dimensions();
  for (int64_t sdim = 0; sdim < static_cast<int64_t>(dims.size()); ++sdim) {
    const int64_t ddim = dims[sdim];
    if (src.dimension(sdim) != dst.dimension(ddim)) {
      return false;
    }
    if (src.dimension(sdim) > 1) {
      for (int64_t p = 0; p < num_partitions; ++p) {
        if (!src.UsesDevice(p) || !dst.UsesDevice(p) ||
            src.TileIndexForDevice(p)[sdim] !=
                dst.TileIndexForDevice(p)[ddim]) {
          return false;
        }
      }
    }
  }
  return true;
}

void CollectImpliedConditionFacts(
    const HloInstruction* expr, BoolFact fact,
    std::vector<std::pair<const HloInstruction*, BoolFact>>& out_facts,
    absl::flat_hash_set<std::pair<const HloInstruction*, BoolFact>>& visited) {
  if (!fact.HasValue() || !visited.emplace(expr, fact).second) {
    return;
  }
  out_facts.emplace_back(expr, fact);
  switch (expr->opcode()) {
    case HloOpcode::kCopy:
      CollectImpliedConditionFacts(expr->operand(0), fact, out_facts, visited);
      break;
    case HloOpcode::kNot:
      CollectImpliedConditionFacts(expr->operand(0), fact.Negated(), out_facts,
                                   visited);
      break;
    case HloOpcode::kOr:
      if (fact.Is(false)) {
        CollectImpliedConditionFacts(expr->operand(0), fact, out_facts,
                                     visited);
        CollectImpliedConditionFacts(expr->operand(1), fact, out_facts,
                                     visited);
      }
      break;
    case HloOpcode::kAnd:
      if (fact.Is(true)) {
        CollectImpliedConditionFacts(expr->operand(0), fact, out_facts,
                                     visited);
        CollectImpliedConditionFacts(expr->operand(1), fact, out_facts,
                                     visited);
      }
      break;
    case HloOpcode::kReshape:
    case HloOpcode::kTranspose:
    case HloOpcode::kBitcast:
    case HloOpcode::kBroadcast:
      if (fact.IsExact() && expr->operand(0)->shape().element_type() == PRED &&
          (expr->opcode() != HloOpcode::kBroadcast ||
           !ShapeUtil::IsZeroElementArray(expr->shape()))) {
        CollectImpliedConditionFacts(expr->operand(0), fact, out_facts,
                                     visited);
      }
      break;
    default:
      break;
  }
}

struct AbstractValue {
  static constexpr int64_t kNoneState = -2;
  static constexpr int64_t kWholeParam = -1;

  BoolFact bool_fact;
  bool all_zero_int = false;
  int64_t state_ref = kNoneState;
  std::vector<AbstractValue> tuple_elements;
};

// Evaluates boolean `kAnd` (absorbing=false) or `kOr` (absorbing=true).
BoolFact EvalBoolAndOr(const HloInstruction* inst, BoolFact lhs, BoolFact rhs,
                       bool absorbing) {
  if (lhs.IsExact(absorbing) || rhs.IsExact(absorbing)) {
    return {absorbing, /*exact=*/true};
  }
  if ((lhs.Is(absorbing) && HasMatchingArraySharding(inst, inst->operand(0))) ||
      (rhs.Is(absorbing) && HasMatchingArraySharding(inst, inst->operand(1)))) {
    return {absorbing, /*exact=*/false};
  }
  if (lhs.Is(!absorbing) && rhs.Is(!absorbing)) {
    return BoolFact::Merge(lhs, rhs);
  }
  return {};
}

// Evaluates integral zero-identity rules (`x + 0`, `x - 0`, `x | 0`, `x ^ 0`,
// `x * 0`, `x & 0`). Strictly integral types: FP `-0.0 + 0.0` is not bitwise
// identity.
AbstractValue EvalIntZeroOp(HloOpcode op, const AbstractValue& lhs,
                            const AbstractValue& rhs) {
  AbstractValue out;
  if (op == HloOpcode::kMultiply || op == HloOpcode::kAnd) {
    out.all_zero_int = lhs.all_zero_int || rhs.all_zero_int;
    return out;
  }
  out.all_zero_int = lhs.all_zero_int && rhs.all_zero_int;
  if (rhs.all_zero_int) {
    out.state_ref = lhs.state_ref;
  } else if (op != HloOpcode::kSubtract && lhs.all_zero_int) {
    out.state_ref = rhs.state_ref;
  }
  return out;
}

// Forward abstract interpreter proving (H2) inside `comp`.
AbstractValue EvaluateComputationQuiescence(
    const HloComputation* comp, absl::Span<const AbstractValue> param_values,
    const std::vector<std::pair<const HloInstruction*, BoolFact>>* cond_facts,
    ConditionBodyExprMatcher* expr_matcher, int64_t num_partitions,
    int64_t depth) {
  absl::flat_hash_map<const HloInstruction*, AbstractValue> env;
  const AbstractValue kEmpty;
  auto get_val = [&](const HloInstruction* inst) -> const AbstractValue& {
    auto it = env.find(inst);
    return it != env.end() ? it->second : kEmpty;
  };

  for (const HloInstruction* inst : comp->MakeInstructionPostOrder()) {
    AbstractValue val;
    const PrimitiveType elem_type =
        inst->shape().IsArray() ? inst->shape().element_type() : TUPLE;

    switch (inst->opcode()) {
      case HloOpcode::kParameter: {
        const int64_t pnum = inst->parameter_number();
        if (pnum >= 0 && pnum < static_cast<int64_t>(param_values.size())) {
          val = param_values[pnum];
        }
        break;
      }
      case HloOpcode::kConstant:
        if (elem_type == PRED) {
          if (inst->literal().IsAll(false)) {
            val.bool_fact = {false, /*exact=*/true};
          } else if (inst->literal().IsAll(true)) {
            val.bool_fact = {true, /*exact=*/true};
          }
        } else if (primitive_util::IsIntegralType(elem_type) &&
                   inst->literal().IsAll(0)) {
          val.all_zero_int = true;
        }
        break;
      case HloOpcode::kTuple:
        val.tuple_elements.reserve(inst->operand_count());
        for (const HloInstruction* op : inst->operands()) {
          val.tuple_elements.push_back(get_val(op));
        }
        break;
      case HloOpcode::kGetTupleElement: {
        const AbstractValue& tup = get_val(inst->operand(0));
        const int64_t idx = inst->tuple_index();
        if (idx >= 0 && idx < static_cast<int64_t>(tup.tuple_elements.size())) {
          val = tup.tuple_elements[idx];
        }
        break;
      }
      case HloOpcode::kCopy:
        val = get_val(inst->operand(0));
        break;
      case HloOpcode::kBroadcast: {
        const AbstractValue& op = get_val(inst->operand(0));
        if (op.bool_fact.IsExact() ||
            (op.bool_fact.HasValue() &&
             BroadcastPreservesUnevenSharding(inst, num_partitions))) {
          val.bool_fact = op.bool_fact;
        }
        val.all_zero_int = op.all_zero_int;
        break;
      }
      case HloOpcode::kReshape:
      case HloOpcode::kTranspose:
      case HloOpcode::kSlice:
      case HloOpcode::kDynamicSlice:
      case HloOpcode::kReverse:
      case HloOpcode::kBitcast: {
        const AbstractValue& op = get_val(inst->operand(0));
        if (elem_type == PRED && op.bool_fact.IsExact()) {
          val.bool_fact = op.bool_fact;
        }
        if (primitive_util::IsIntegralType(elem_type)) {
          val.all_zero_int = op.all_zero_int;
        }
        break;
      }
      case HloOpcode::kConcatenate:
        if (elem_type == PRED && inst->operand_count() > 0) {
          BoolFact first = get_val(inst->operand(0)).bool_fact;
          if (first.IsExact() &&
              absl::c_all_of(inst->operands(), [&](const HloInstruction* op) {
                return get_val(op).bool_fact == first;
              })) {
            val.bool_fact = first;
          }
        }
        break;
      case HloOpcode::kPad: {
        const BoolFact op = get_val(inst->operand(0)).bool_fact;
        if (elem_type == PRED && op.IsExact() &&
            op == get_val(inst->operand(1)).bool_fact) {
          val.bool_fact = op;
        }
        break;
      }
      case HloOpcode::kNot:
        if (elem_type == PRED) {
          val.bool_fact = get_val(inst->operand(0)).bool_fact.Negated();
        }
        break;
      case HloOpcode::kAnd:
      case HloOpcode::kOr: {
        const AbstractValue& lhs = get_val(inst->operand(0));
        const AbstractValue& rhs = get_val(inst->operand(1));
        if (elem_type == PRED) {
          val.bool_fact = EvalBoolAndOr(inst, lhs.bool_fact, rhs.bool_fact,
                                        inst->opcode() == HloOpcode::kOr);
        } else if (primitive_util::IsIntegralType(elem_type)) {
          val = EvalIntZeroOp(inst->opcode(), lhs, rhs);
        }
        break;
      }
      case HloOpcode::kXor: {
        const AbstractValue& lhs = get_val(inst->operand(0));
        const AbstractValue& rhs = get_val(inst->operand(1));
        if (elem_type == PRED && lhs.bool_fact.IsExact() &&
            rhs.bool_fact.IsExact()) {
          val.bool_fact = {*lhs.bool_fact.value ^ *rhs.bool_fact.value,
                           /*exact=*/true};
        } else if (primitive_util::IsIntegralType(elem_type)) {
          val = EvalIntZeroOp(HloOpcode::kXor, lhs, rhs);
        }
        break;
      }
      case HloOpcode::kAdd:
      case HloOpcode::kSubtract:
      case HloOpcode::kMultiply:
        if (primitive_util::IsIntegralType(elem_type)) {
          val = EvalIntZeroOp(inst->opcode(), get_val(inst->operand(0)),
                              get_val(inst->operand(1)));
        }
        break;
      case HloOpcode::kConvert: {
        const AbstractValue& op = get_val(inst->operand(0));
        const PrimitiveType src_type = inst->operand(0)->shape().element_type();
        if (primitive_util::IsIntegralType(elem_type) &&
            ((src_type == PRED && op.bool_fact.IsExact(false)) ||
             (primitive_util::IsIntegralType(src_type) && op.all_zero_int))) {
          val.all_zero_int = true;
        }
        break;
      }
      case HloOpcode::kReduce:
        if (inst->operand_count() == 2 && elem_type == PRED) {
          const BoolFact op = get_val(inst->operand(0)).bool_fact;
          if (IsBinaryBoolReducer(inst->to_apply(), HloOpcode::kOr) &&
              IsConstantScalarBool(inst->operand(1), false) &&
              op.IsExact(false)) {
            val.bool_fact = {false, /*exact=*/true};
          } else if (IsBinaryBoolReducer(inst->to_apply(), HloOpcode::kAnd) &&
                     IsConstantScalarBool(inst->operand(1), true) &&
                     op.IsExact(true)) {
            val.bool_fact = {true, /*exact=*/true};
          }
        }
        break;
      case HloOpcode::kSelect: {
        const HloInstruction* pred_op = inst->operand(0);
        const BoolFact pred = get_val(pred_op).bool_fact;
        const AbstractValue& on_true = get_val(inst->operand(1));
        const AbstractValue& on_false = get_val(inst->operand(2));
        const bool aligned =
            pred.IsExact() ||
            (pred.HasValue() && (ShapeUtil::IsScalar(pred_op->shape()) ||
                                 HasMatchingArraySharding(pred_op, inst)));
        if (aligned) {
          val = *pred.value ? on_true : on_false;
        } else {
          if (on_true.state_ref != AbstractValue::kNoneState &&
              on_true.state_ref == on_false.state_ref) {
            val.state_ref = on_true.state_ref;
          }
          val.bool_fact =
              BoolFact::Merge(on_true.bool_fact, on_false.bool_fact);
          val.all_zero_int = on_true.all_zero_int && on_false.all_zero_int;
        }
        break;
      }
      case HloOpcode::kCall:
        if (depth < kMaxCallRecursionDepth) {
          std::vector<AbstractValue> args;
          args.reserve(inst->operand_count());
          for (const HloInstruction* op : inst->operands()) {
            args.push_back(get_val(op));
          }
          val = EvaluateComputationQuiescence(
              inst->to_apply(), args, /*cond_facts=*/nullptr,
              /*expr_matcher=*/nullptr, num_partitions, depth + 1);
        }
        break;
      case HloOpcode::kConditional:
        if (depth < kMaxCallRecursionDepth &&
            inst->operand(0)->shape().element_type() == PRED &&
            inst->branch_count() == 2) {
          const BoolFact pred = get_val(inst->operand(0)).bool_fact;
          if (pred.IsExact()) {
            const int64_t chosen = *pred.value ? 0 : 1;
            val = EvaluateComputationQuiescence(
                inst->branch_computation(chosen),
                {get_val(inst->operand(chosen + 1))}, /*cond_facts=*/nullptr,
                /*expr_matcher=*/nullptr, num_partitions, depth + 1);
          }
        }
        break;
      case HloOpcode::kWhile:
        if (depth < kMaxCallRecursionDepth) {
          const AbstractValue& init_val = get_val(inst->operand(0));
          AbstractValue inner_cond = EvaluateComputationQuiescence(
              inst->while_condition(), {init_val}, /*cond_facts=*/nullptr,
              /*expr_matcher=*/nullptr, num_partitions, depth + 1);
          if (inner_cond.bool_fact.IsExact(false)) {
            val = init_val;
          }
        }
        break;
      default:
        break;
    }

    if (cond_facts != nullptr && expr_matcher != nullptr && elem_type == PRED) {
      for (const auto& [cond_expr, fact] : *cond_facts) {
        if (expr_matcher->Equivalent(inst, cond_expr)) {
          if (!val.bool_fact.HasValue() ||
              (!val.bool_fact.IsExact() && fact.IsExact())) {
            val.bool_fact = fact;
          }
          break;
        }
      }
    }
    env.emplace(inst, std::move(val));
  }
  return get_val(comp->root_instruction());
}

// Verifies (H2) Local Quiescence on every observable state component in V_obs.
bool ProveLocalQuiescence(const HloInstruction* while_op,
                          const ParsedConditionChain& parsed,
                          int64_t num_partitions) {
  if (while_op->shape().is_dynamic()) {
    return false;
  }
  const HloInstruction* cond_param =
      while_op->while_condition()->parameter_instruction(0);
  const HloComputation* body = while_op->while_body();
  const HloInstruction* body_param = body->parameter_instruction(0);

  const BoolFact root_fact{parsed.exit_element_value,
                           /*exact=*/!parsed.is_uneven_padded};
  std::vector<std::pair<const HloInstruction*, BoolFact>> cond_facts;
  absl::flat_hash_set<std::pair<const HloInstruction*, BoolFact>> visited_facts;
  CollectImpliedConditionFacts(parsed.cond_predicate, root_fact, cond_facts,
                               visited_facts);

  AbstractValue param_val;
  param_val.state_ref = AbstractValue::kWholeParam;
  if (while_op->shape().IsTuple()) {
    const int64_t n = while_op->shape().tuple_shapes().size();
    param_val.tuple_elements.resize(n);
    for (int64_t i = 0; i < n; ++i) {
      param_val.tuple_elements[i].state_ref = i;
    }
    for (const auto& [cond_expr, fact] : cond_facts) {
      const HloInstruction* stripped = StripCopies(cond_expr);
      if (stripped->opcode() == HloOpcode::kGetTupleElement &&
          StripCopies(stripped->operand(0)) == cond_param) {
        const int64_t idx = stripped->tuple_index();
        if (idx >= 0 && idx < n) {
          param_val.tuple_elements[idx].bool_fact = fact;
        }
      }
    }
  } else {
    for (const auto& [cond_expr, fact] : cond_facts) {
      if (StripCopies(cond_expr) == cond_param) {
        param_val.bool_fact = fact;
        break;
      }
    }
  }

  ConditionBodyExprMatcher matcher(body_param, cond_param);
  AbstractValue root_val = EvaluateComputationQuiescence(
      body, {param_val}, &cond_facts, &matcher, num_partitions, /*depth=*/0);

  auto is_quiescent = [&](const AbstractValue& in, const AbstractValue& out,
                          int64_t expected_ref) {
    return out.state_ref == expected_ref ||
           (!parsed.is_uneven_padded && in.bool_fact.IsExact() &&
            out.bool_fact == in.bool_fact);
  };

  if (!while_op->shape().IsTuple()) {
    return is_quiescent(param_val, root_val, AbstractValue::kWholeParam);
  }
  if (body->root_instruction()->opcode() != HloOpcode::kTuple) {
    return root_val.state_ref == AbstractValue::kWholeParam;
  }

  const int64_t n = while_op->shape().tuple_shapes().size();
  if (static_cast<int64_t>(root_val.tuple_elements.size()) != n) {
    return false;
  }
  const std::vector<bool> observable =
      ComputeObservableTupleIndices(while_op, parsed.local_reduce);
  for (int64_t i = 0; i < n; ++i) {
    if (observable[i] && !is_quiescent(param_val.tuple_elements[i],
                                       root_val.tuple_elements[i], i)) {
      return false;
    }
  }
  return true;
}

void ReassignChannelIdsDeterministically(
    HloComputation* computation, int64_t& next_channel_id,
    absl::flat_hash_set<const HloComputation*>& visited) {
  if (!visited.insert(computation).second) {
    return;
  }
  for (HloInstruction* inst : computation->MakeInstructionPostOrder()) {
    if (DynCast<HloChannelInstruction>(inst) != nullptr &&
        inst->channel_id().has_value()) {
      inst->set_channel_id(next_channel_id++);
    }
    for (HloComputation* callee : inst->called_computations()) {
      ReassignChannelIdsDeterministically(callee, next_channel_id, visited);
    }
  }
}

absl::Status RewriteConditionChain(HloModule* module, HloInstruction* while_op,
                                   const ParsedConditionChain& parsed,
                                   const std::vector<bool>& keep,
                                   bool condition_is_shared) {
  HloComputation* target_cond = while_op->while_condition();
  HloInstruction* local_reduce = parsed.local_reduce;
  HloInstruction* not_op = parsed.not_op;
  std::vector<HloInstruction*> chain = parsed.all_reduces;

  if (condition_is_shared) {
    HloCloneContext context(module, "local_cond");
    target_cond =
        module->AddEmbeddedComputation(target_cond->CloneInContext(context));
    while_op->set_while_condition(target_cond);
    local_reduce = context.GetInstruction(local_reduce);
    if (not_op != nullptr) {
      not_op = context.GetInstruction(not_op);
    }
    for (HloInstruction*& ar : chain) {
      ar = context.GetInstruction(ar);
    }
  }

  HloInstruction* old_chain_top = chain.back();
  HloInstruction* replacement = local_reduce;
  for (int64_t m = 0; m < static_cast<int64_t>(chain.size()); ++m) {
    if (!keep[m]) {
      continue;
    }
    if (chain[m]->operand(0) != replacement) {
      ABSL_RETURN_IF_ERROR(chain[m]->ReplaceOperandWith(0, replacement));
    }
    replacement = chain[m];
  }

  if (parsed.negated) {
    ABSL_RETURN_IF_ERROR(not_op->ReplaceOperandWith(0, replacement));
  } else {
    HloInstruction* cond_root = target_cond->root_instruction();
    if (replacement != cond_root) {
      if (cond_root->original_value() != nullptr &&
          replacement->original_value() == nullptr) {
        replacement->set_original_value(cond_root->original_value());
      }
      if (cond_root->has_sharding() && !IsCollective(replacement)) {
        replacement->set_sharding(cond_root->sharding());
      }
      if (cond_root == old_chain_top) {
        target_cond->set_root_instruction(replacement);
      } else {
        ABSL_RETURN_IF_ERROR(old_chain_top->ReplaceAllUsesWith(replacement));
      }
    }
  }

  for (int64_t m = static_cast<int64_t>(chain.size()) - 1; m >= 0; --m) {
    if (!keep[m] && chain[m]->user_count() == 0 &&
        chain[m] != target_cond->root_instruction()) {
      ABSL_RETURN_IF_ERROR(target_cond->RemoveInstruction(chain[m]));
    }
  }

  if (condition_is_shared) {
    int64_t next_channel_id = hlo_query::NextChannelId(*module);
    absl::flat_hash_set<const HloComputation*> visited;
    ReassignChannelIdsDeterministically(target_cond, next_channel_id, visited);
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<bool> WhileConditionAllReduceElision::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  const int64_t total_devices = num_replicas_ * num_partitions_;
  if (num_partitions_ <= 1 || total_devices <= 1 ||
      total_devices > kMaxTotalDevices) {
    return false;
  }

  // Fast path: avoid allocating DeviceAssignment, ref-count maps, and
  // post-order traversals when no while loop has a candidate condition chain.
  bool has_candidate_while = false;
  for (HloComputation* comp : module->computations()) {
    if (comp->IsFusionComputation() ||
        (!execution_threads.empty() &&
         !execution_threads.contains(comp->execution_thread()))) {
      continue;
    }
    for (const HloInstruction* inst : comp->instructions()) {
      if (inst->opcode() != HloOpcode::kWhile) {
        continue;
      }
      HloComputation* condition = inst->while_condition();
      HloComputation* body = inst->while_body();
      if (!execution_threads.empty() &&
          (!execution_threads.contains(condition->execution_thread()) ||
           !execution_threads.contains(body->execution_thread()))) {
        continue;
      }
      if (ParseConditionChain(condition, unpadded_reduce_inputs_).has_value()) {
        has_candidate_while = true;
        break;
      }
    }
    if (has_candidate_while) {
      break;
    }
  }
  if (!has_candidate_while) {
    return false;
  }

  const DeviceAssignment identity_assignment =
      MakeIdentityDeviceAssignment(num_replicas_, num_partitions_);

  absl::flat_hash_map<const HloComputation*, int64_t> condition_ref_counts;
  for (const HloComputation* comp : module->computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      for (const HloComputation* callee : inst->called_computations()) {
        ++condition_ref_counts[callee];
      }
    }
  }

  bool changed = false;
  // Visit in post-order so nested inner while loops are elided before outer
  // loops analyze them.
  for (HloComputation* computation :
       module->MakeComputationPostOrder(execution_threads)) {
    for (HloInstruction* inst : computation->MakeInstructionPostOrder()) {
      if (inst->opcode() != HloOpcode::kWhile) {
        continue;
      }
      HloComputation* condition = inst->while_condition();
      HloComputation* body = inst->while_body();
      if (!execution_threads.empty() &&
          (!execution_threads.contains(condition->execution_thread()) ||
           !execution_threads.contains(body->execution_thread()))) {
        continue;
      }

      std::optional<ParsedConditionChain> parsed =
          ParseConditionChain(condition, unpadded_reduce_inputs_);
      if (!parsed.has_value()) {
        continue;
      }

      std::vector<std::vector<std::vector<int64_t>>> chain_groups(
          parsed->all_reduces.size());
      bool chain_groups_ok = true;
      for (int64_t m = 0; m < static_cast<int64_t>(parsed->all_reduces.size());
           ++m) {
        if (!ExtractCollectiveGroups(*parsed->all_reduces[m],
                                     identity_assignment, total_devices,
                                     chain_groups[m])) {
          chain_groups_ok = false;
          break;
        }
      }
      if (!chain_groups_ok) {
        continue;
      }

      // (H1) Cluster independence and purity.
      absl::flat_hash_set<const HloInstruction*> excluded_root_chain(
          parsed->all_reduces.begin(), parsed->all_reduces.end());
      DenseUnionFind comm_uf(static_cast<int>(total_devices));
      absl::flat_hash_set<const HloComputation*> visited_body;
      absl::flat_hash_set<const HloComputation*> visited_cond;
      if (!CollectIntraLoopCollectivesAndCheckPurity(
              body, /*excluded_root_chain=*/{}, identity_assignment,
              total_devices, comm_uf, visited_body) ||
          !CollectIntraLoopCollectivesAndCheckPurity(
              condition, excluded_root_chain, identity_assignment,
              total_devices, comm_uf, visited_cond)) {
        continue;
      }

      const std::vector<int64_t> rep_class = ComputeInitialReplicationClasses(
          parsed->reduce_input_raw, num_replicas_, num_partitions_);
      std::optional<std::vector<bool>> keep = SelectMinimalKeptAllReduces(
          total_devices, comm_uf, rep_class, chain_groups);
      if (!keep.has_value()) {
        continue;
      }

      // (H2) Local quiescence on observable live state V_obs.
      if (!ProveLocalQuiescence(inst, *parsed, num_partitions_)) {
        continue;
      }

      const bool is_shared = condition_ref_counts[condition] > 1;
      VLOG(2) << "Eliding condition all-reduce(s) for while loop "
              << inst->name() << " (shared=" << is_shared << ")";
      ABSL_RETURN_IF_ERROR(
          RewriteConditionChain(module, inst, *parsed, *keep, is_shared));
      if (is_shared) {
        --condition_ref_counts[condition];
        condition_ref_counts[inst->while_condition()] = 1;
      }
      changed = true;
    }
  }
  return changed;
}

}  // namespace xla::spmd
