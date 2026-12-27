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

#ifndef XLA_BACKENDS_GPU_HLO_UTILS_TRITON_TOPK_H_
#define XLA_BACKENDS_GPU_HLO_UTILS_TRITON_TOPK_H_

#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/decision.h"
#include "xla/stream_executor/gpu_compute_capability.h"

namespace xla::gpu {

// Explicit Triton fusions must opt in just like automatically rewritten TopKs.
inline Decision IsTritonTopKEnabled(const se::GpuComputeCapability& gpu_version,
                                    const HloModule* module) {
  if (!gpu_version.IsRocm()) {
    return Decision::Forbid("Triton TopK requires ROCm.");
  }
  if (module == nullptr || !module->config()
                                .debug_options()
                                .xla_gpu_experimental_enable_triton_topk()) {
    return Decision::Forbid(
        "Triton TopK requires --xla_gpu_experimental_enable_triton_topk.");
  }
  return Decision::Allow();
}

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_UTILS_TRITON_TOPK_H_
