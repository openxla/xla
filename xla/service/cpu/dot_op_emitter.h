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

#ifndef XLA_SERVICE_CPU_DOT_OP_EMITTER_H_
#define XLA_SERVICE_CPU_DOT_OP_EMITTER_H_

#include <cstdint>
#include <optional>

#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/hlo_module_config.h"

namespace xla::cpu {

// Dictates how a dot operation is implemented.
enum class DotImplementationStrategy {
  // The dot operation is wrapped into a fusion and emitted via the fusion
  // emitter (used for small dots, GEMVs, and fallback cases). Inputs and output
  // do not need to be row major, and transposes can be folded into inputs.
  kNaiveLlvmIr,

  // The dot operation is a small canonical Matrix*Matrix operation wrapped into
  // a fusion and emitted via the fusion emitter. The two inputs and the output
  // have to be row major, and transposes cannot be folded into inputs.
  kTiledLlvmIrGemm,

  // The dot operation is lowered into a call into an Eigen (or library)
  // routine. The two inputs and the output have to be row major. However, we do
  // allow transposing either the LHS or the RHS as part of the GEMM -- we
  // expose this flexibility as flexibility in the contraction dimensions, but
  // we can also see this as flexibility in the input layouts.
  kEigen,
};

// Returns the implementation strategy for the dot instruction `instr`.
DotImplementationStrategy GetDotImplementationStrategy(
    const HloModuleConfig& config, const HloInstruction& instr);

// Returns true if the two operands and the output of `dot_instr` must have row
// major layout.
bool DotOperandsAndResultMustHaveRowMajorLayout(
    const HloInstruction& dot_instr);

// Returns true if our lowering strategy for `dot_instr` can fold in transposes
// to either of the inputs.
bool DotImplementationCanHandleTranspose(const HloInstruction& dot_instr);

// Returns the index for an operand to `hlo` that should ideally be column
// major.  Returns nullopt if there is no such operand or if `hlo` is not a dot
// or a fusion containing a dot.
std::optional<int64_t> ProfitableToMakeDotOperandColumnMajor(
    const HloInstruction& hlo);

}  // namespace xla::cpu

#endif  // XLA_SERVICE_CPU_DOT_OP_EMITTER_H_
