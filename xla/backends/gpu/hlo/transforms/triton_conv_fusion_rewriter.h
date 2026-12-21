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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_TRITON_CONV_FUSION_REWRITER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_TRITON_CONV_FUSION_REWRITER_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla::gpu {

// Wraps each convolution claimed by TritonConvEligibility pass into a
// "__triton_conv" custom fusion.
//
// Wraps the convolution alone - no prologue, no epilogue.
//
// The TritonConvEligibility
// claim is irreversible, so a claimed convolution left unwrapped here has no
// emitter behind it.
class TritonConvFusionRewriter : public HloModulePass {
 public:
  explicit TritonConvFusionRewriter() {}

  absl::string_view name() const override {
    return "triton-conv-fusion-rewriter";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_TRITON_CONV_FUSION_REWRITER_H_
