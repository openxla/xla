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

#ifndef XLA_STREAM_EXECUTOR_CUDA_CUDA_COMMAND_BUFFER_DEVICE_UPDATER_TEST_KERNELS_H_
#define XLA_STREAM_EXECUTOR_CUDA_CUDA_COMMAND_BUFFER_DEVICE_UPDATER_TEST_KERNELS_H_

#include <cstdint>
#include <type_traits>

#include "absl/status/statusor.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/tensor_map.h"

namespace stream_executor::cuda {

struct alignas(64) PackedTmaHostArg {
  int32_t scale = 1;
  int32_t* dst_ptr = nullptr;
  TensorMap tma_a{};
  TensorMap tma_b{};
};
static_assert(std::is_trivially_copyable_v<PackedTmaHostArg>);

absl::StatusOr<KernelLoaderSpec> GetTmaAddPackedBundleKernelLoaderSpec();

}  // namespace stream_executor::cuda

#endif  // XLA_STREAM_EXECUTOR_CUDA_CUDA_COMMAND_BUFFER_DEVICE_UPDATER_TEST_KERNELS_H_
