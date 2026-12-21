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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_PDL_NON_INVARIANT_OPERANDS_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_PDL_NON_INVARIANT_OPERANDS_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {
namespace gpu {

// With programmatic dependent launch (PDL) a kernel may start before the
// kernel launched ahead of it has finished, and before that kernel's writes
// are visible. Kernels emitted by XLA execute griddepcontrol.wait before they
// access memory, but the wait does not order non-coherent loads
// (ld.global.nc): ptxas may hoist them above it, and the data they read must
// not change while the kernel runs. A kernel therefore must not read a buffer
// that a kernel still in flight may write with non-coherent loads.
//
// This pass finds such operands of the kernels XLA emits and lists them in
// the `xla.no_invariant_operands` frontend attribute, which makes the
// emitters use coherent loads for them.
//
// A kernel may start before the operation right before it on the stream has
// completed, so the operands that operation writes are marked. That operation
// has waited for the operations before it to complete. Operations not known
// to launch work on the stream, such as control flow, async operations and
// unknown custom calls, are looked past. Values of
// parameters are marked if no operation runs before the kernel in its
// computation. Where command buffers may run kernels out of schedule order, all
// operands except constants are marked.
class PdlNonInvariantOperandsPass : public HloModulePass {
 public:
  absl::string_view name() const override {
    return "pdl-non-invariant-operands";
  }

  using HloPassInterface::Run;
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_PDL_NON_INVARIANT_OPERANDS_H_
