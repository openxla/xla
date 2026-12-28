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

#ifndef XLA_HLO_UTILS_HLO_PASSTHROUGH_UTILS_H_
#define XLA_HLO_UTILS_HLO_PASSTHROUGH_UTILS_H_

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla {

// Controls how `TransferAndRemovePassthroughs` handles control predecessors on
// scheduled computations.
enum class PassthroughScheduleOrder {
  // Move every acyclic control predecessor onto operand 0 even if that
  // predecessor appears after operand 0 in the current schedule. Callers on
  // scheduled modules should call `HloSchedule::Update` afterward.
  kAllowReorder,
  // Preserve the existing instruction schedule order: only add control edges
  // that are forward in the computation's schedule, relaying any backward
  // scheduled predecessor onto the passthrough's control successors and data
  // users instead, and remove each stripped passthrough from the schedule.
  kPreserve,
};

// Removes each passthrough instruction in `passthroughs` in order, rewiring
// every user operand slot to `passthrough->mutable_operand(0)` (and promoting
// operand 0 to computation root when `passthrough->IsRoot()`). Control
// predecessors that remain acyclic (and forward in schedule order under
// `PassthroughScheduleOrder::kPreserve`) move onto operand 0; remaining control
// predecessors are relayed onto the passthrough's control successors and data
// users instead.
//
// REQUIRES:
// - Every element of `passthroughs` is non null, distinct, and still alive in
//   its parent computation.
// - Every element of `passthroughs` has `operand_count() >= 1` and belongs to a
//   computation.
absl::Status TransferAndRemovePassthroughs(
    absl::Span<HloInstruction* absl_nonnull const> passthroughs,
    PassthroughScheduleOrder schedule_order =
        PassthroughScheduleOrder::kAllowReorder);

}  // namespace xla

#endif  // XLA_HLO_UTILS_HLO_PASSTHROUGH_UTILS_H_
