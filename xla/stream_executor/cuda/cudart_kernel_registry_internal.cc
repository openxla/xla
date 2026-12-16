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

#include "xla/stream_executor/cuda/cudart_kernel_registry_internal.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_elf_utils.h"
#include "xla/tsl/util/maybe_owning_span.h"

namespace stream_executor::cuda::internal {

void KernelRegistry::RegisterFatBinary(void** handle, const void* fat_cubin) {
  if (handle == nullptr || fat_cubin == nullptr) {
    return;
  }
  auto span_opt = ParseFatBinaryOrElf(fat_cubin);
  if (!span_opt.has_value()) {
    return;
  }
  absl::MutexLock lock(mutex_);
  fatbin_map_[handle] = *span_opt;
}

void KernelRegistry::RegisterCudaRuntimeKernel(void** handle,
                                               const void* host_fun,
                                               absl::string_view name) {
  if (host_fun == nullptr) {
    return;
  }
  absl::MutexLock lock(mutex_);
  kernel_map_.try_emplace(host_fun,
                          RegisteredKernel{handle, std::string(name)});
}

absl::StatusOr<FatbinAndName> KernelRegistry::FindFatbinAndName(
    const void* host_fun) const {
  if (host_fun == nullptr) {
    return absl::InvalidArgumentError("Host function pointer cannot be null");
  }
  absl::MutexLock lock(mutex_);

  auto k_it = kernel_map_.find(host_fun);
  if (k_it == kernel_map_.end()) {
    return absl::NotFoundError(absl::StrFormat(
        "Kernel with host function pointer %p not found in CUDA runtime kernel "
        "registry. Did you use the embeddable_cuda_library Bazel macro?",
        host_fun));
  }

  void** fat_handle = k_it->second.fatbin_handle;
  auto f_it = fatbin_map_.find(fat_handle);
  if (f_it == fatbin_map_.end()) {
    return absl::NotFoundError(absl::StrFormat(
        "Fatbinary for kernel '%s' (handle %p) not found in CUDA runtime "
        "kernel registry",
        k_it->second.name, static_cast<const void*>(fat_handle)));
  }

  return FatbinAndName{f_it->second, k_it->second.name};
}

template <typename LookupFn>
absl::StatusOr<ResolvedKernel> KernelRegistry::FindCudaRuntimeKernelImpl(
    const void* host_fun, bool is_target,
    const TargetCudaComputeCapability& cache_cc, LookupFn&& lookup_cubin) {
  ABSL_ASSIGN_OR_RETURN(FatbinAndName fatbin_and_name,
                        FindFatbinAndName(host_fun));
  const CubinCacheKey cache_key{fatbin_and_name.fatbin.data(),
                                fatbin_and_name.fatbin.size(), is_target,
                                cache_cc};
  {
    absl::MutexLock lock(mutex_);
    auto it = decompressed_cubin_cache_.find(cache_key);
    if (it != decompressed_cubin_cache_.end()) {
      return ResolvedKernel{it->second, fatbin_and_name.name};
    }
  }

  // Decompress outside the lock so concurrent lookups do not serialize on
  // decompression.
  ABSL_ASSIGN_OR_RETURN(tsl::MaybeOwningSpan<uint8_t> cubin,
                        lookup_cubin(fatbin_and_name.fatbin),
                        _ << " for kernel '" << fatbin_and_name.name << "'");
  if (std::optional<absl::Span<const uint8_t>> borrowed = cubin.borrowed();
      borrowed.has_value()) {
    return ResolvedKernel{*borrowed, fatbin_and_name.name};
  }

  absl::MutexLock lock(mutex_);
  const std::vector<uint8_t>& cached_cubin =
      decompressed_cubin_cache_
          .try_emplace(cache_key, std::move(cubin).TakeOwned())
          .first->second;
  return ResolvedKernel{cached_cubin, fatbin_and_name.name};
}

absl::StatusOr<ResolvedKernel> KernelRegistry::FindCudaRuntimeKernel(
    const void* host_fun, const DeviceCudaComputeCapability& device_cc) {
  ABSL_ASSIGN_OR_RETURN(
      TargetCudaComputeCapability cache_cc,
      TargetCudaComputeCapability::Create(
          device_cc, TargetCudaComputeCapability::FeatureExtension::kNone));
  return FindCudaRuntimeKernelImpl(host_fun, /*is_target=*/false, cache_cc,
                                   [&](absl::Span<const uint8_t> fatbin) {
                                     return FindCubinForArch(fatbin, device_cc);
                                   });
}

absl::StatusOr<ResolvedKernel> KernelRegistry::FindCudaRuntimeKernel(
    const void* host_fun, const TargetCudaComputeCapability& target_cc) {
  return FindCudaRuntimeKernelImpl(host_fun, /*is_target=*/true, target_cc,
                                   [&](absl::Span<const uint8_t> fatbin) {
                                     return FindCubinForArch(fatbin, target_cc);
                                   });
}

}  // namespace stream_executor::cuda::internal
