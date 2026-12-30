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

#include "xla/hlo/analysis/hlo_reachability.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <queue>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/log_severity.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/numeric/bits.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/tsl/lib/math/math_util.h"

namespace xla {
namespace {

struct ChunkRun {
  size_t begin;
  size_t end;
};

// Extracts maximal contiguous [begin, end) runs of set chunk bits from
// `dirty_mask` and resets every word in `dirty_mask` to zero.
void ExtractAndClearDirtyRuns(absl::Span<uint64_t> dirty_mask,
                              absl::InlinedVector<ChunkRun, 16>& runs) {
  runs.clear();
  constexpr size_t kBitsPerWord = sizeof(uint64_t) * 8;
  for (size_t word_idx = 0; word_idx < dirty_mask.size(); ++word_idx) {
    uint64_t bits = dirty_mask[word_idx];
    if (bits == 0) {
      continue;
    }
    dirty_mask[word_idx] = 0;
    while (bits != 0) {
      const int low = absl::countr_zero(bits);
      const int count = absl::countr_one(bits >> low);
      const size_t begin = word_idx * kBitsPerWord + low;
      const size_t end = begin + count;
      if (!runs.empty() && runs.back().end == begin) {
        runs.back().end = end;
      } else {
        runs.push_back({begin, end});
      }
      if (low + count >= static_cast<int>(kBitsPerWord)) {
        break;
      }
      bits &= (~uint64_t{0}) << (low + count);
    }
  }
}

}  // namespace

HloReachabilityMap::HloReachabilityMap(
    absl::Span<const HloInstruction* const> instructions)
    : HloReachabilityMap(instructions, /*should_fill_with_zeros=*/true) {}

HloReachabilityMap::HloReachabilityMap(
    absl::Span<const HloInstruction* const> instructions,
    bool should_fill_with_zeros)
    : num_rows_(instructions.size()),
      words_per_bitset_((instructions.size() + BitSet::kBits - 1) /
                        BitSet::kBits),
      total_words_((instructions.size() + 1 /*for tmp_bit_set_*/) *
                   words_per_bitset_) {
  if (!instructions.empty()) {
    CHECK(instructions[0]->parent() != nullptr)
        << "Instruction must be in a computation.";
    computation_id_ = instructions[0]->parent()->unique_id();
  } else {
    computation_id_ = kComputationIdAbsent;
  }
  uint64_t row = 0;
  uint64_t total_rows = instructions.size() + 1;  // for tmp_bit_set_
  while (row < total_rows) {
    const int rows_to_allocate = std::min(kRowsPerAllocation, total_rows - row);
    size_t words_to_allocate = rows_to_allocate * words_per_bitset_;
    if (should_fill_with_zeros) {
      // make_unique zero fills the words.
      bit_storage_.push_back(
          std::make_unique<BitSet::Word[]>(words_to_allocate));
    } else {
      bit_storage_.push_back(
          std::unique_ptr<BitSet::Word[]>(new BitSet::Word[words_to_allocate]));
      // In debug builds, poison the words so that a row read before it is
      // written fails the tests instead of happening to read fresh zero pages.
      if constexpr (absl::kLogDebugFatal == absl::LogSeverity::kFatal) {
        std::memset(bit_storage_.back().get(), 0xAB,
                    words_to_allocate * sizeof(BitSet::Word));
      }
    }
    row += rows_to_allocate;
  }

  tmp_bit_set_ = BitSetFromIndex(instructions.size());
  int32_t max_local_id = 0;
  for (const HloInstruction* instruction : instructions) {
    max_local_id = std::max(max_local_id, instruction->local_id());
  }
  indices_.resize(max_local_id + 1, kValueAbsent);
  for (size_t i = 0; i < instructions.size(); ++i) {
    indices_[GetKey(instructions[i])] = i;
  }
  if (should_fill_with_zeros) {
    for (size_t i = 0; i < instructions.size(); ++i) {
      BitSetFromIndex(i).Set(i);  // Instructions are reachable from themselves.
    }
  } else {
    tmp_bit_set_.SetToZero();
  }
}

bool HloReachabilityMap::SetReachabilityToUnion(
    absl::Span<const HloInstruction* const> inputs,
    const HloInstruction* instruction) {
  Index index = GetIndex(instruction);
  BitSet bit_set = BitSetFromIndex(index);
  tmp_bit_set_.CopyBitSet(bit_set);
  SetReachabilityToUnionHelper(inputs, index);
  return bit_set != tmp_bit_set_;
}

void HloReachabilityMap::FastSetReachabilityToUnion(
    absl::Span<const HloInstruction* const> inputs,
    const HloInstruction* instruction) {
  SetReachabilityToUnionHelper(inputs, GetIndex(instruction));
}

void HloReachabilityMap::FastSetReachabilityToUnion(
    absl::Span<const Index> input_indices, Index index) {
  SetReachabilityToUnionHelper(input_indices, index);
}

void HloReachabilityMap::SetReachabilityToUnionHelper(
    absl::Span<const HloInstruction* const> inputs, Index index) {
  absl::InlinedVector<Index, 16> input_indices;
  input_indices.reserve(inputs.size());
  for (const HloInstruction* input : inputs) {
    input_indices.push_back(GetIndex(input));
  }
  SetReachabilityToUnionHelper(input_indices, index);
}

void HloReachabilityMap::SetReachabilityToUnionHelper(
    absl::Span<const Index> input_indices, Index index) {
  BitSet bit_set = BitSetFromIndex(index);
  // If instruction is part of inputs, keep the bit-set and union the others
  // in. Otherwise the first input row replaces it, so the row is written once
  // instead of cleared and then unioned.
  bool copied = absl::c_linear_search(input_indices, index);
  for (Index input_index : input_indices) {
    if (input_index == index) {
      continue;
    }
    if (copied) {
      bit_set |= BitSetFromIndex(input_index);
    } else {
      bit_set.CopyBitSet(BitSetFromIndex(input_index));
      copied = true;
    }
  }
  if (!copied) {
    bit_set.SetToZero();
  }
  bit_set.Set(index);
}

void HloReachabilityMap::Replace(const HloInstruction* original,
                                 const HloInstruction* replacement) {
  Key original_key = GetKey(original);
  Key replacement_key = GetKey(replacement);
  if (original_key != replacement_key) {
    DCHECK_LT(original_key, indices_.size());
    if (replacement_key >= indices_.size()) {
      indices_.resize(replacement_key + 1, kValueAbsent);
    }
    indices_[replacement_key] = GetIndex(original);
    indices_[original_key] = kValueAbsent;
  }
}

std::unique_ptr<HloReachabilityMap> HloReachabilityMap::BuildWithRestrictions(
    const HloComputation* computation,
    absl::FunctionRef<void(const HloInstruction*,
                           std::vector<HloInstruction*>*)>
        add_dependencies) {
  const auto& all = computation->MakeInstructionPostOrder();
  auto result = std::make_unique<HloReachabilityMap>(all);

  std::vector<HloInstruction*> inputs;
  for (const HloInstruction* hlo : all) {
    inputs.clear();
    add_dependencies(hlo, &inputs);
    result->FastSetReachabilityToUnion(inputs, hlo);
  }
  return result;
}

std::unique_ptr<HloReachabilityMap> HloReachabilityMap::Build(
    const HloComputation* computation) {
  std::vector<HloInstruction*> instructions =
      computation->MakeInstructionPostOrder();
  // Every row is fully written below before any row reads it, so the matrix
  // skips the zero fill of the public constructor: a whole extra pass over
  // n^2/8 bytes for a large computation.
  std::unique_ptr<HloReachabilityMap> result(
      new HloReachabilityMap(instructions, /*should_fill_with_zeros=*/false));

  for (const HloInstruction* instruction : instructions) {
    const Index index = result->GetIndex(instruction);
    BitSet bit_set = result->BitSetFromIndex(index);
    // Post order makes every input row final here. The first input row is
    // copied, the others are unioned in; a row without inputs is cleared.
    bool copied = false;
    auto add_input = [&](const HloInstruction* input) {
      const Index input_index = result->GetIndex(input);
      if (input_index == index) {
        return;
      }
      DCHECK_LT(input_index, index) << "post order puts inputs first";
      BitSet input_set = result->BitSetFromIndex(input_index);
      if (copied) {
        // Rows are transitively closed, so an input that is already reachable
        // brings nothing new.
        if (!bit_set.Get(input_index)) {
          bit_set |= input_set;
        }
      } else {
        bit_set.CopyBitSet(input_set);
        copied = true;
      }
    };
    for (const HloInstruction* operand : instruction->operands()) {
      add_input(operand);
    }
    for (const HloInstruction* predecessor :
         instruction->control_predecessors()) {
      add_input(predecessor);
    }
    if (!copied) {
      bit_set.SetToZero();
    }
    bit_set.Set(index);  // Instructions are reachable from themselves.
  }
  return result;
}

void HloReachabilityMap::UpdateReachabilityThroughInstruction(
    const HloInstruction* instruction) {
  std::queue<const HloInstruction*> worklist;
  worklist.push(instruction);

  std::vector<HloInstruction*> inputs;

  // Keep track of the number of times an instruction is in the worklist and
  // only process it only if it is the last occurrence. Note that this might
  // still mean that an instruction is processed multiple times.
  absl::flat_hash_map<const HloInstruction*, int64_t> in_worklist;

  while (!worklist.empty()) {
    const HloInstruction* item = worklist.front();
    worklist.pop();
    --in_worklist[item];
    if (in_worklist[item] > 0) {
      continue;
    }

    inputs.assign(item->operands().begin(), item->operands().end());
    inputs.insert(inputs.end(), item->control_predecessors().begin(),
                  item->control_predecessors().end());

    if (SetReachabilityToUnion(inputs, item)) {
      // Add immediate successors to worklist.
      for (const HloInstruction* user : item->users()) {
        worklist.push(user);
        ++in_worklist[user];
      }
      for (const HloInstruction* succ : item->control_successors()) {
        worklist.push(succ);
        ++in_worklist[succ];
      }
    }
  }
}

// Use ptr tagging in `worklist` to check if current instruction is successor of
// left or right.
static constexpr uintptr_t FROM_LEFT_FLAG_MASK = 1;
static constexpr uintptr_t PTR_MASK = ~FROM_LEFT_FLAG_MASK;
static_assert(alignof(HloInstruction) >= 2,
              "HloInstruction must be aligned to at least 2 bytes");
void HloReachabilityMap::UpdateReachabilityForMerge(
    const HloInstruction* left, const HloInstruction* right) {
  DCHECK(tmp_worklist_.empty());
  DCHECK(tmp_indices_to_update_.empty());
  DCHECK(IsKeyPresent(GetKey(left)));
  DCHECK(IsKeyPresent(GetKey(right)));

  if (left == right) {
    return;
  }

  Index left_index = GetIndex(left);
  Index right_index = GetIndex(right);
  BitSet left_bit_set = BitSetFromIndex(left_index);
  BitSet right_bit_set = BitSetFromIndex(right_index);

  absl::flat_hash_set<const HloInstruction*> visited;
  auto add_to_worklist = [&](const HloInstruction* instr,
                             bool from_left) -> void {
    if (visited.insert(instr).second) {
      if (IsKeyPresent(GetKey(instr))) {
        BitSet bit_set = BitSetFromIndex(GetIndex(instr));
        // If the node is already reachable from both sides, we can skip it.
        if ((from_left && bit_set.Get(right_index)) ||
            (!from_left && bit_set.Get(left_index))) {
          return;
        }
      }
      uintptr_t raw_addr = reinterpret_cast<uintptr_t>(instr);
      tmp_worklist_.push_back(raw_addr | from_left);
      return;
    }
    return;
  };
  add_to_worklist(left, /*from_left=*/true);
  const bool left_added = !tmp_worklist_.empty();
  add_to_worklist(right, /*from_left=*/false);
  if (tmp_worklist_.empty()) {
    return;
  }
  left_bit_set.GetDifferingWordUnions(right_bit_set, tmp_changed_words_);
  if (tmp_changed_words_.empty()) {
    tmp_worklist_.clear();
    return;
  }
  while (!tmp_worklist_.empty()) {
    const uintptr_t item_and_from_left = tmp_worklist_.back();
    tmp_worklist_.pop_back();

    // Use ptr tagging to show if instruction is successor of left or right.
    const bool from_left = (item_and_from_left & FROM_LEFT_FLAG_MASK);
    const HloInstruction* item =
        reinterpret_cast<const HloInstruction*>(item_and_from_left & PTR_MASK);

    if (IsKeyPresent(GetKey(item))) {
      tmp_indices_to_update_.push_back(GetIndex(item));
    }
    for (const HloInstruction* user : item->users()) {
      add_to_worklist(user, from_left);
    }
    for (const HloInstruction* succ : item->control_successors()) {
      add_to_worklist(succ, from_left);
    }
  }
  DCHECK(tmp_worklist_.empty());
  // Based on the benchmarks, if the number of changed words is more than 25% of
  // the size of the bitset, it is faster do full |= instead of using
  // OrUpdatePartial.
  if (tmp_changed_words_.size() > words_per_bitset_ * 0.25) {
    // Is is guaranteed that either left_bit_set or right_bit_set is in
    // tmp_indices_to_update_ based on the logic above.
    BitSet info = left_added ? left_bit_set : right_bit_set;
    info.OrUpdatePartial(tmp_changed_words_);
    for (Index index : tmp_indices_to_update_) {
      BitSet bit_set = BitSetFromIndex(index);
      bit_set |= info;
    }
  } else {
    for (Index index : tmp_indices_to_update_) {
      BitSet bit_set = BitSetFromIndex(index);
      bit_set.OrUpdatePartial(tmp_changed_words_);
    }
  }
  tmp_changed_words_.clear();
  tmp_indices_to_update_.clear();
}

void HloReachabilityMap::UpdateMultipleInstructions(
    const absl::flat_hash_map<const HloInstruction*,
                              absl::flat_hash_set<const HloInstruction*>>&
        to_update) {
  if (to_update.empty() || num_rows_ == 0) {
    return;
  }

  // Round up counts so any trailing partial chunk or word is covered.
  const size_t num_chunks =
      tsl::MathUtil::CeilOfRatio(words_per_bitset_, BitSet::kWordsPerChunk);
  const size_t mask_words =
      tsl::MathUtil::CeilOfRatio(num_chunks, size_t{BitSet::kBits});
  const size_t worklist_words =
      tsl::MathUtil::CeilOfRatio(num_rows_, size_t{BitSet::kBits});
  if (tmp_dirty_masks_.empty()) {
    tmp_dirty_masks_.resize(num_rows_ * mask_words, 0);
    tmp_in_worklist_.resize(worklist_words, 0);
  }
  auto dirty_mask_of = [&](Index index) {
    return BitSet(
        tmp_dirty_masks_.data() + static_cast<size_t>(index) * mask_words,
        mask_words);
  };

  // Min-heap of pending rows ordered by row Index. Build assigns indices in
  // post-order, so popping the smallest index processes predecessors before
  // successors along forward edges and avoids redundant re-visits. Rows that
  // later gain bits via a backward edge are re-queued.
  BitSet in_worklist(tmp_in_worklist_.data(), worklist_words);
  auto& worklist = tmp_pending_rows_;
  DCHECK(worklist.empty());
  auto enqueue = [&](Index index, const HloInstruction* instruction) {
    if (!in_worklist.Get(index)) {
      in_worklist.Set(index);
      worklist.push({index, instruction});
    }
  };

  // Seed each updated instruction by unioning its new predecessors and
  // recording every chunk that gained bits. The loop aggregation is order
  // independent.
  // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
  for (const auto& [instruction, new_predecessors] : to_update) {
    const Index index = GetIndex(instruction);
    BitSet row = BitSetFromIndex(index);
    BitSet dirty_mask = dirty_mask_of(index);
    bool changed = false;
    // The loop aggregation is order independent.
    // NOLINTNEXTLINE(*-custom-deterministic-iteration-order)
    for (const HloInstruction* operand : new_predecessors) {
      changed |= row.OrUpdateChunks(BitSetFromIndex(GetIndex(operand)), 0,
                                    num_chunks, dirty_mask);
    }
    if (changed) {
      enqueue(index, instruction);
    }
  }

  auto propagate_to = [&](const HloInstruction* target, const BitSet& source,
                          absl::Span<const ChunkRun> runs) {
    const Index target_index = GetIndex(target);
    BitSet target_row = BitSetFromIndex(target_index);
    BitSet target_mask = dirty_mask_of(target_index);
    bool changed = false;
    for (const ChunkRun& run : runs) {
      changed |=
          target_row.OrUpdateChunks(source, run.begin, run.end, target_mask);
    }
    if (changed) {
      enqueue(target_index, target);
    }
  };

  absl::InlinedVector<ChunkRun, 16> runs;
  while (!worklist.empty()) {
    const PendingRow current = worklist.top();
    worklist.pop();
    // Clear worklist membership on pop so this row can be re-queued if a
    // backward edge later adds new bits, and so `tmp_in_worklist_` returns to
    // all zeros once propagation finishes.
    in_worklist.Clear(current.index);

    ExtractAndClearDirtyRuns(dirty_mask_of(current.index).Words(), runs);

    const BitSet row = BitSetFromIndex(current.index);
    for (const HloInstruction* user : current.instruction->users()) {
      propagate_to(user, row, runs);
    }
    for (const HloInstruction* succ :
         current.instruction->control_successors()) {
      propagate_to(succ, row, runs);
    }
  }
}

}  // namespace xla
