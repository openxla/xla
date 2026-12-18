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

#ifndef XLA_STREAM_EXECUTOR_GPU_NCCL_CUMEM_ENV_H_
#define XLA_STREAM_EXECUTOR_GPU_NCCL_CUMEM_ENV_H_

namespace stream_executor::gpu {

namespace internal {
// Parses the NCCL_CUMEM_ENABLE environment variable without caching.
// Exposed for testing.
bool ReadNcclCuMemEnabledFromEnv();
}  // namespace internal

// Returns true if NCCL_CUMEM_ENABLE >= 1, the variable RCCL honors to decide
// whether it allocates through VMM (cuMem), which its symmetric memory windows
// require. Defaults to 0 on ROCm. Read once, like RCCL's ncclCuMemEnable().
bool IsNcclCuMemEnabled();

}  // namespace stream_executor::gpu

#endif  // XLA_STREAM_EXECUTOR_GPU_NCCL_CUMEM_ENV_H_
