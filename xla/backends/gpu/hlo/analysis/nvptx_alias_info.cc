/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/analysis/nvptx_alias_info.h"

#include <cstdint>
#include <optional>

#include "absl/algorithm/container.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape_util.h"

namespace xla::gpu {
std::optional<bool> NVPTXAliasInfo::MayAlias(
    const HloInstruction* operand, const ShapeIndex& operand_index,
    const HloInstruction* user, const ShapeIndex& user_index) const {
  switch (user->opcode()) {
    // NCCL all-reduce and collective-broadcast can be performed in-place.
    case HloOpcode::kAllReduce:
    case HloOpcode::kCollectiveBroadcast:
      return absl::c_count(user->operands(), operand) == 1 &&
             (user->operand_count() == 1 ||
              (user_index.size() == 1 &&
               user->operand(user_index[0]) == operand));
    case HloOpcode::kCustomCall: {
      // The matrix bias operand 'C' in D = alpha * (A * B) + beta * C can be
      // overwritten in-place when its shape matches 'D'.
      // See https://docs.nvidia.com/cuda/cublas/#cublasltmatmul.
      // Note that we disallow aliasing the matmul workspace or auxiliary
      // output buffers with the bias buffer.
      const absl::string_view target = user->custom_call_target();
      int64_t bias_operand_index = -1;
      const GemmBackendConfig* config = nullptr;
      absl::StatusOr<GpuBackendConfig> gpu_config;
      if (target == kCublasLtMatmulCallTarget ||
          target == kCublasLtMatmulF8CallTarget) {
        bias_operand_index = 2;
        gpu_config = user->backend_config<GpuBackendConfig>();
        if (gpu_config.ok() && gpu_config->has_gemm_backend_config()) {
          config = &gpu_config->gemm_backend_config();
        }
      } else if (target == kCublasLtGroupedMatmulCallTarget) {
        bias_operand_index = 3;
        gpu_config = user->backend_config<GpuBackendConfig>();
        if (gpu_config.ok() && gpu_config->has_grouped_gemm_backend_config()) {
          config =
              &gpu_config->grouped_gemm_backend_config().gemm_backend_config();
        }
      }
      if (config != nullptr) {
        // Output 0 of the tuple (or the root array if not yet wrapped with a
        // workspace) is the result matrix D; other tuple elements are auxiliary
        // or workspace buffers that must not alias C.
        const bool is_output_d =
            user->shape().IsTuple()
                ? (!user->shape().tuple_shapes().empty() &&
                   user_index.size() == 1 && user_index[0] == 0)
                : user_index.empty();
        return config->beta() != 0. && operand_index.empty() && is_output_d &&
               user->operand_count() > bias_operand_index &&
               operand == user->operand(bias_operand_index) &&
               absl::c_count(user->operands(), operand) == 1 &&
               ShapeUtil::Equal(
                   operand->shape(),
                   ShapeUtil::GetSubshape(user->shape(), user_index));
      }
      return false;
    }
    default:
      return GpuAliasInfo::MayAlias(operand, operand_index, user, user_index);
  }
}
}  // namespace xla::gpu
