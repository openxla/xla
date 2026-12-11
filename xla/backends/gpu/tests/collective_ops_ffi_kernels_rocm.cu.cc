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

#include <cstddef>
#include <cstdint>

#include "absl/base/casts.h"
#include "xla/backends/gpu/tests/collective_ops_ffi_kernels.h"
#include "xla/stream_executor/gpu/gpu_kernel_registry.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"

namespace xla::gpu {

// Peer all-reduce is the only one of the three test collective kernels that has
// a ROCm equivalent. `SymmetricAllReduce` needs the device-side symmetric
// memory API from NCCL's nccl_device.h, which RCCL does not ship, and
// `MultimemAllReduce` needs multicast memory, which no AMD GPU provides (RCCL
// always reports nvlsSupport == 0). Both stay CUDA-only in
// collective_ops_ffi_kernels.cu.cc.
//
// WARNING: This kernel doesn't have any barriers and it is a caller
// responsibility to make sure that data is ready on all ranks.
static __global__ void PeerAllReduce(uint32_t* src0, uint32_t* src1,
                                     uint32_t* dst, size_t count) {
  int64_t offset = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = blockDim.x * gridDim.x;

  for (int64_t i = offset; i < count; i += stride) {
    uint32_t data = src0[i] + src1[i];
    dst[i] = data;
  }
}

static se::KernelLoaderSpec Peer2AllReduceKernelSpec(int32_t arity) {
  return se::KernelLoaderSpec::CreateInProcessSymbolSpec(
      absl::bit_cast<void*>(&PeerAllReduce), "Peer2AllReduce_S32", arity);
}

}  // namespace xla::gpu

GPU_KERNEL_REGISTRY_REGISTER_KERNEL_STATICALLY(
    CollectivePeer2AllReduceRocm, xla::gpu::Peer2AllReduce,
    stream_executor::rocm::kROCmPlatformId, xla::gpu::Peer2AllReduceKernelSpec);
