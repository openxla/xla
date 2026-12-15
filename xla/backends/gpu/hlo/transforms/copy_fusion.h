/* Copyright 2023 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_COPY_FUSION_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_COPY_FUSION_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/stream_executor/device_description.h"

namespace xla {
namespace gpu {

// CopyFusion checks if a fusion is followed by copies that do not alias the
// fusion's inputs or outputs, and if so, folds those copies into the fusion,
// replacing the copies with get-tuple-elements.
class CopyFusion : public HloModulePass {
 public:
  CopyFusion(const se::DeviceDescription& device_description,
             const AliasInfo* alias_info)
      : device_description_(device_description), alias_info_(alias_info) {}

  absl::string_view name() const override { return "copy_fusion"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  const se::DeviceDescription& device_description_;
  const AliasInfo* alias_info_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_COPY_FUSION_H_
