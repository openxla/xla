// Copyright 2026 The OpenXLA Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

#include "xla/service/cpu/collective_memory_schedule.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla::cpu {

int64_t PeakLiveAllGatherBytes(const HloInstructionSequence& sequence) {
  const auto& instructions = sequence.instructions();
  absl::flat_hash_map<const HloInstruction*, size_t> position;
  position.reserve(instructions.size());
  for (size_t i = 0; i < instructions.size(); ++i) {
    position.emplace(instructions[i], i);
  }

  // Bitcasts share storage with their operands. Walk backwards so that each
  // bitcast's last use is known before scoring the buffer that backs it.
  std::vector<size_t> last_uses(instructions.size());
  for (size_t end = instructions.size(); end > 0; --end) {
    const size_t i = end - 1;
    const HloInstruction* instruction = instructions[i];
    size_t last_use = i;
    for (const HloInstruction* user : instruction->users()) {
      const size_t user_position = position.at(user);
      last_use = std::max(last_use, user->opcode() == HloOpcode::kBitcast
                                       ? last_uses[user_position]
                                       : user_position);
    }
    if (instruction == instruction->parent()->root_instruction()) {
      last_use = instructions.size() - 1;
    }
    last_uses[i] = last_use;
  }

  std::vector<int64_t> births(instructions.size()), deaths(instructions.size());
  for (size_t i = 0; i < instructions.size(); ++i) {
    const HloInstruction* instruction = instructions[i];
    if (instruction->opcode() != HloOpcode::kAllGather) {
      continue;
    }
    auto account_result = [&](const Shape& shape, size_t last_use) {
      const int64_t bytes = ShapeUtil::ByteSizeOfElements(shape);
      births[i] += bytes;
      deaths[last_use] += bytes;
    };
    const Shape& shape = instruction->shape();
    if (shape.IsArray()) {
      account_result(shape, last_uses[i]);
      continue;
    }

    // Variadic gathers produce a flat tuple of arrays. Track each result
    // independently when users extract individual elements. If the whole
    // tuple escapes, any of its result buffers can stay live until the end.
    std::vector<size_t> element_last_uses(shape.tuple_shapes_size(), i);
    bool tuple_escapes =
        instruction == instruction->parent()->root_instruction();
    for (const HloInstruction* user : instruction->users()) {
      if (user->opcode() != HloOpcode::kGetTupleElement) {
        tuple_escapes = true;
        break;
      }
      size_t& last_use = element_last_uses[user->tuple_index()];
      last_use = std::max(last_use, last_uses[position.at(user)]);
    }
    for (size_t element = 0; element < element_last_uses.size(); ++element) {
      account_result(shape.tuple_shapes(element),
                     tuple_escapes ? instructions.size() - 1
                                   : element_last_uses[element]);
    }
  }

  int64_t live = 0;
  int64_t peak = 0;
  for (size_t i = 0; i < instructions.size(); ++i) {
    live += births[i];
    peak = std::max(peak, live);
    live -= deaths[i];
  }
  return peak;
}

bool ShouldUseCollectiveMemorySchedule(const HloInstructionSequence& baseline,
                                       const HloInstructionSequence& candidate) {
  // Independent collectives can still need a matching launch order across
  // ranks. Side-effecting operations must also retain their relative order.
  auto communication = [](const HloInstructionSequence& sequence) {
    std::vector<const HloInstruction*> instructions;
    for (const HloInstruction* instruction : sequence.instructions()) {
      if (IsCollective(instruction) || instruction->HasSideEffect()) {
        instructions.push_back(instruction);
      }
    }
    return instructions;
  };
  return communication(baseline) == communication(candidate) &&
         PeakLiveAllGatherBytes(candidate) < PeakLiveAllGatherBytes(baseline);
}

}  // namespace xla::cpu
