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

#ifndef XLA_BACKENDS_GPU_HLO_UTILS_HLO_UTILS_H_
#define XLA_BACKENDS_GPU_HLO_UTILS_HLO_UTILS_H_

#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/utils/hlo_traversal.h"

namespace xla::gpu {

// Returns true if `hlo` will be implemented as a call to a TopK routine.
bool IsCustomCallToTopK(const HloInstruction& hlo);

// Returns true if no thunks are emitted for `hlo`, i.e. it does no work on any
// device stream when the executable runs: its semantics are encoded by buffer
// assignment, by the schedule, or by data that is set up when the executable
// is loaded. This is stricter than the latency hiding scheduler's notion of a
// no-op, which also covers instructions whose work is negligible (e.g.
// partition-id, a memset of 4 bytes).
bool EmitsNoThunks(const HloInstruction& hlo);

// Returns true if a fusion with these roots is emitted as a memcpy: every root
// is a copy of a fusion parameter with the same layout.
bool IsMemcpyFusion(absl::Span<const HloInstructionAdaptor> roots);

// Returns true if `hlo` is known to launch work on the stream it runs on. This
// is conservative: it is false for operations that may launch nothing, such as
// empty sorts, sorts over a single element, memcpy fusions, and custom calls
// other than cuBLAS gemms and cuDNN convolutions, which may run only on the
// host.
bool LaunchesWorkOnStream(const HloInstruction& hlo);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_UTILS_HLO_UTILS_H_
