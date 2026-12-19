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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUBLAS_PROLOGUE_SCALE_HOISTER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUBLAS_PROLOGUE_SCALE_HOISTER_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {
namespace gpu {

// Hoists per-channel post-GEMM scale multiplications into a widening weight
// conversion prologue of a cuBLASLt matmul when doing so eliminates the
// standalone post-GEMM multiply fusion.
//
// Pattern matched:
//   prologue = kLoop fusion(narrow_weight) -> T[K, N]  (widening convert)
//   gemm = __cublas$lt$matmul(prologue, act) -> (T[N, M]{0,1}, workspace)
//   epilogue = kLoop fusion(bitcast*(gte(gemm, 0)), scale)
//       computing multiply(bitcast*(p0), broadcast(p1)) along the non-
//       contracting dimension N of `prologue`.
//
// Rewritten to:
//   prologue' = kLoop fusion(narrow_weight, bitcast(scale)) -> T[K, N]
//       computing multiply(convert(p0), broadcast(p1, {nc_dim}))
//   gemm = __cublas$lt$matmul(prologue', act)
//   (epilogue replaced with zero-cost bitcast of gte(gemm, 0))
//
// Because `prologue` already reads and writes the full weight tensor to HBM,
// folding the 1D scale multiply into `prologue` avoids the extra HBM round-trip
// and kernel launch of `epilogue`. Running after config assignment ensures
// fused Triton W8A16 GEMMs are unaffected.
class CublasPrologueScaleHoister : public HloModulePass {
 public:
  absl::string_view name() const override {
    return "cublas-prologue-scale-hoister";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUBLAS_PROLOGUE_SCALE_HOISTER_H_
