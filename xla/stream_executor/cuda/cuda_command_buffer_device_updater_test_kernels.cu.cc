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

#include "xla/stream_executor/cuda/cuda_command_buffer_device_updater_test_kernels.h"

#include <cstdint>

#include "absl/status/statusor.h"
#include "xla/stream_executor/cuda/cudart_kernel_registry.h"
#include "xla/stream_executor/kernel_spec.h"

namespace stream_executor::cuda {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t SmemAddr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void MbarrierInitAndExpectTx(
    uint64_t* mbarrier, uint32_t expected_bytes) {
  const uint32_t bar_addr = SmemAddr(mbarrier);
  asm volatile(
      "mbarrier.init.shared::cta.b64 [%0], 1;\n\t"
      "fence.mbarrier_init.release.cluster;\n\t"
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
      :
      : "r"(bar_addr), "r"(expected_bytes)
      : "memory");
}

__device__ __forceinline__ void TmaLoad1D(void* smem_dst, const void* tma_desc,
                                          int32_t coord, uint64_t* mbarrier) {
  asm volatile(
      "cp.async.bulk.tensor.1d.shared::cluster.global.tile"
      ".mbarrier::complete_tx::bytes [%0], [%1, {%2}], [%3];\n"
      :
      : "r"(SmemAddr(smem_dst)), "l"(tma_desc), "r"(coord),
        "r"(SmemAddr(mbarrier))
      : "memory");
}

__device__ __forceinline__ void MbarrierWaitAndInval(uint64_t* mbarrier) {
  const uint32_t bar_addr = SmemAddr(mbarrier);
  asm volatile(
      "{\n\t"
      ".reg .pred done;\n\t"
      "wait_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], 0;\n\t"
      "@!done bra wait_%=;\n\t"
      "mbarrier.inval.shared::cta.b64 [%0];\n\t"
      "}\n"
      :
      : "r"(bar_addr)
      : "memory");
}
#endif

extern "C" __global__ void tma_add_packed_bundle_i32(
    const __grid_constant__ PackedTmaHostArg args) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int kLen = 16;
  __shared__ alignas(128) int32_t smem_a[kLen];
  __shared__ alignas(128) int32_t smem_b[kLen];
  __shared__ alignas(8) uint64_t bar;

  if (threadIdx.x == 0) {
    MbarrierInitAndExpectTx(&bar, sizeof(smem_a) + sizeof(smem_b));
    TmaLoad1D(smem_a, &args.tma_a, /*coord=*/0, &bar);
    TmaLoad1D(smem_b, &args.tma_b, /*coord=*/0, &bar);
    MbarrierWaitAndInval(&bar);
  }
  __syncthreads();

  if (threadIdx.x < kLen) {
    args.dst_ptr[threadIdx.x] =
        args.scale * (smem_a[threadIdx.x] + smem_b[threadIdx.x]);
  }
#endif
}

}  // namespace

absl::StatusOr<KernelLoaderSpec> GetTmaAddPackedBundleKernelLoaderSpec() {
  return FindCudaRuntimeKernel(&tma_add_packed_bundle_i32);
}

}  // namespace stream_executor::cuda
