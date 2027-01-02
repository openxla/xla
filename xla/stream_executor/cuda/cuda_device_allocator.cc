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

#include "xla/stream_executor/cuda/cuda_device_allocator.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/utsname.h>
#endif

#include "absl/base/casts.h"
#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "third_party/gpus/cuda/include/cuda_runtime_api.h"
#include "xla/stream_executor/activate_context.h"
#include "xla/stream_executor/cuda/cuda_status.h"
#include "xla/stream_executor/cuda/locality_domain.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/util.h"

namespace stream_executor::gpu {

namespace {

// Returns whether the process is running on a WSL kernel.
bool IsWsl() {
#if defined(__linux__)
  static const bool is_wsl = [] {
    struct utsname info;
    return uname(&info) == 0 && (absl::StrContains(info.release, "microsoft") ||
                                 absl::StrContains(info.release, "Microsoft"));
  }();
  return is_wsl;
#else
  return false;
#endif
}

absl::StatusOr<bool> IsRdmaSupported(CUdevice device) {
  int rdma_supported = 0;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuDeviceGetAttribute(
      &rdma_supported,
      CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, device)));
  return rdma_supported;
}

absl::StatusOr<bool> IsFabricSupported(CUdevice device) {
  int driver_version = 0;
  if (cuDriverGetVersion(&driver_version) != CUDA_SUCCESS ||
      driver_version < 12030) {
    return false;
  }

  int fabric_supported = 0;
  CUresult result = cuDeviceGetAttribute(
      &fabric_supported, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
      device);
  if (result == CUDA_ERROR_INVALID_VALUE) {
    return false;
  }
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(result));
  return fabric_supported > 0;
}

bool IsMulticastSupported(CUdevice device) {
  int driver_version = 0;
  if (cuDriverGetVersion(&driver_version) != CUDA_SUCCESS ||
      driver_version < 12010) {
    return false;
  }

  int multicast_supported = 0;
  return cuDeviceGetAttribute(&multicast_supported,
                              CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
                              device) == CUDA_SUCCESS &&
         multicast_supported > 0;
}

}  // namespace

CUmemAllocationProp BuildVmmAllocationProp(
    CUdevice device, const CudaDeviceAllocator::Options& options,
    [[maybe_unused]] std::optional<int> locality_domain_id) {
  CUmemAllocationProp properties = {};
  properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  properties.location.id = device;
  bool localized = false;
#if CUDA_VERSION >= 13040
  // Locality-domain (die) placement: back this allocation with physical memory
  // local to a specific die of the device.
  if (locality_domain_id.has_value()) {
    properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
    properties.location.localized.deviceId = static_cast<unsigned char>(device);
    properties.location.localized.localityDomainId =
        static_cast<unsigned char>(*locality_domain_id);
    localized = true;
  }
#endif  // CUDA_VERSION >= 13040
  // Locality-domain memory does not support GPUDirect-RDMA-capable placement;
  // leave allocFlags zeroed for it (matching the driver's supported
  // locality-domain allocation shape). Only request RDMA for ordinary device
  // allocations.
  properties.allocFlags.gpuDirectRDMACapable =
      (!localized && options.enable_rdma) ? 1 : 0;

  // Locality-domain memory is intra-process, per-die memory and does not
  // support exportable handle types (FABRIC / POSIX_FD); request NONE for it.
  // Intra-process peer (P2P/NVLink) access is granted separately via
  // cuMemSetAccess, which does not require exportable handles.
  int handle_types = CU_MEM_HANDLE_TYPE_NONE;
  if (!localized) {
    if (options.enable_posix_fd_handle) {
      handle_types |= CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    }
    if (options.enable_fabric_handle) {
      handle_types |= CU_MEM_HANDLE_TYPE_FABRIC;
    }
  }
  properties.requestedHandleTypes =
      static_cast<CUmemAllocationHandleType>(handle_types);
  return properties;
}

absl::StatusOr<VmmGranularityProbe> ProbeVmmGranularity(
    CUdevice device, CudaDeviceAllocator::Options options) {
  VmmGranularityProbe probe;
  auto try_query = [&]() -> absl::Status {
    CUmemAllocationProp props = BuildVmmAllocationProp(device, options);
    return cuda::ToStatus(cuMemGetAllocationGranularity(
        &probe.granularity, &props, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
  };

  absl::Status status = try_query();
  if (!status.ok() && options.enable_fabric_handle) {
    XLA_LOG_DEVICE(WARNING, device)
        << "Device allocator granularity query with "
        << (options.enable_posix_fd_handle ? "FABRIC+POSIX_FD" : "FABRIC")
        << " handle types failed: " << status << "; retrying without FABRIC.";
    options.enable_fabric_handle = false;
    status = try_query();
  }

  if (!status.ok() && options.enable_posix_fd_handle) {
    XLA_LOG_DEVICE(WARNING, device)
        << "Device allocator granularity query with POSIX_FD handle type "
           "failed: "
        << status << "; retrying with HANDLE_TYPE_NONE.";
    options.enable_posix_fd_handle = false;
    status = try_query();
  }

  if (!status.ok()) {
    XLA_LOG_DEVICE(WARNING, device)
        << "Device allocator granularity query with HANDLE_TYPE_NONE failed: "
        << status << "; device allocation is not supported for this device.";
    return status;
  }

  probe.options = options;
  return probe;
}

absl::StatusOr<CudaDeviceAllocator::Options> QueryDeviceAllocatorOptions(
    CUdevice device) {
  CudaDeviceAllocator::Options requested;
  ABSL_ASSIGN_OR_RETURN(requested.enable_rdma, IsRdmaSupported(device));
  ABSL_ASSIGN_OR_RETURN(requested.enable_fabric_handle,
                        IsFabricSupported(device));
  requested.enable_posix_fd_handle = true;

  ABSL_ASSIGN_OR_RETURN(VmmGranularityProbe probe,
                        ProbeVmmGranularity(device, requested));
  CudaDeviceAllocator::Options options = probe.options;
  options.alignment = probe.granularity;
  return options;
}

// Creates a physical VMM allocation. Tries cuMemCreate with the given
// properties and falls back through progressively simpler handle types:
//   FABRIC+POSIX_FD -> POSIX_FD -> NONE
absl::StatusOr<CUmemGenericAllocationHandle> CreateVmmPhysicalAllocation(
    CUmemAllocationProp properties, uint64_t padded_size) {
  CUmemGenericAllocationHandle handle;

  auto try_create = [&](const char* description)
      -> std::optional<absl::StatusOr<CUmemGenericAllocationHandle>> {
    CUresult result = cuMemCreate(&handle, padded_size, &properties, 0);
    if (result == CUDA_SUCCESS) {
      return handle;
    }
    if (result == CUDA_ERROR_NOT_PERMITTED ||
        result == CUDA_ERROR_NOT_SUPPORTED ||
        result == CUDA_ERROR_INVALID_VALUE) {
      XLA_LOG_DEVICE(WARNING, properties.location.id)
          << "VMM cuMemCreate with " << description
          << " handle types failed: " << cuda::ToStatus(result)
          << "; will retry with simpler handle types.";
      return std::nullopt;
    }
    return cuda::ToStatus(result);
  };

  bool has_fabric = properties.requestedHandleTypes & CU_MEM_HANDLE_TYPE_FABRIC;
  bool has_posix_fd = properties.requestedHandleTypes &
                      CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

  if (has_fabric) {
    if (auto r = try_create("FABRIC+POSIX_FD")) {
      return *r;
    }
    properties.requestedHandleTypes = static_cast<CUmemAllocationHandleType>(
        properties.requestedHandleTypes & ~CU_MEM_HANDLE_TYPE_FABRIC);
  }

  if (has_posix_fd) {
    if (auto r = try_create("POSIX_FD")) {
      return *r;
    }
    properties.requestedHandleTypes =
        static_cast<CUmemAllocationHandleType>(CU_MEM_HANDLE_TYPE_NONE);
  }

  ABSL_RETURN_IF_ERROR(
      cuda::ToStatus(cuMemCreate(&handle, padded_size, &properties, 0)));
  return handle;
}

static CUmemAccessDesc GetAccessDesc(int device) {
  CUmemAccessDesc descriptor = {};
  descriptor.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  descriptor.location.id = device;
  descriptor.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return descriptor;
}

// Allocates device memory using CUDA Virtual Memory Management (VMM) APIs,
// or falls back to cuMemAlloc when VMM is disabled.
// Returns (virtual_address, padded_size, allocation_handle).
static absl::StatusOr<std::tuple<void*, uint64_t, CUmemGenericAllocationHandle>>
AllocateDeviceMemory(StreamExecutor* executor,
                     const CudaDeviceAllocator::Options& options,
                     uint64_t size) {
  std::unique_ptr<ActivateContext> activation = executor->Activate();
  if (!options.use_vmm) {
    CUdeviceptr result = 0;
    ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemAlloc(&result, size)));
    void* ptr = absl::bit_cast<void*>(result);
    XLA_VLOG_DEVICE(3, executor->device_ordinal())
        << "Allocated legacy ptr=" << ptr << " size: " << size;
    return std::make_tuple(ptr, size, /*handle=*/0);
  }

  CUdevice device;
  ABSL_RETURN_IF_ERROR(
      cuda::ToStatus(cuDeviceGet(&device, executor->device_ordinal())));

  const bool localized = options.locality_domain_id.has_value();

  // Query device allocation granularity and pad size to alignment boundary.
  CUmemAllocationProp properties =
      BuildVmmAllocationProp(device, options, options.locality_domain_id);
  size_t granularity = 0;
  CUresult granularity_result = cuMemGetAllocationGranularity(
      &granularity, &properties, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
  if (localized && (granularity_result != CUDA_SUCCESS || granularity == 0)) {
    // Locality-domain properties may only report a minimum granularity.
    XLA_VLOG_DEVICE(1, executor->device_ordinal())
        << "cuMemGetAllocationGranularity(RECOMMENDED) for locality domain "
        << *options.locality_domain_id << " "
        << (granularity_result != CUDA_SUCCESS
                ? absl::StrCat("failed: ",
                               cuda::ToStatus(granularity_result).ToString())
                : std::string("returned 0"))
        << "; will retry with minimum granularity.";
    granularity_result = cuMemGetAllocationGranularity(
        &granularity, &properties, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  }
  ABSL_RETURN_IF_ERROR(
      cuda::ToStatus(granularity_result, "cuMemGetAllocationGranularity"));

  if (granularity == 0) {
    return absl::InternalError("CUDA returned zero VMM allocation granularity");
  }
  size_t effective_alignment = std::max(options.alignment, granularity);
  uint64_t padded_size = xla::RoundUpTo<uint64_t>(size, effective_alignment);
  uint64_t chunk_size = padded_size;
  absl::StatusOr<CUmemGenericAllocationHandle> allocation =
      CreateVmmPhysicalAllocation(properties, padded_size);
  constexpr uint64_t kFallbackChunkSize = uint64_t{1} << 30;
  if (!allocation.ok()) {
    if (!absl::IsResourceExhausted(allocation.status())) {
      return allocation.status();
    }
    if (IsWsl()) {
      auto retry_error = [&](absl::string_view reason) {
        return xla::AppendStatus(
            allocation.status(),
            absl::StrCat("WSL chunk retry not attempted: ", reason));
      };
      if (localized) {
        return retry_error("locality-domain allocation is not eligible");
      }
      if (!options.enable_posix_fd_handle) {
        return retry_error("POSIX-FD handles are disabled");
      }
      if (options.enable_fabric_handle) {
        return retry_error("FABRIC allocations are not eligible");
      }
      if (padded_size <= kFallbackChunkSize) {
        return retry_error("allocation does not exceed the 1 GiB chunk limit");
      }
      if (IsMulticastSupported(device)) {
        return retry_error("multicast is supported");
      }
      // WSL can reject large exportable allocations with OUT_OF_MEMORY despite
      // sufficient free memory. Retry with smaller backing allocations, keeping
      // the contiguous VA range and requested handle types. Fabric and
      // multicast consumers can require a single physical handle.
      chunk_size = kFallbackChunkSize / granularity * granularity;
      if (chunk_size == 0) {
        return retry_error("granularity exceeds the 1 GiB chunk limit");
      }
      CUmemGenericAllocationHandle chunk_handle;
      ABSL_RETURN_IF_ERROR(cuda::ToStatus(
          cuMemCreate(&chunk_handle, chunk_size, &properties, 0)));
      allocation = chunk_handle;
    }
  }
  ABSL_ASSIGN_OR_RETURN(CUmemGenericAllocationHandle handle,
                        std::move(allocation));

  absl::Cleanup release_handle = [&] {
    absl::Status status = cuda::ToStatus(cuMemRelease(handle));
    if (!status.ok()) {
      XLA_LOG_DEVICE(ERROR, executor->device_ordinal())
          << "Failed to release VMM handle during cleanup: " << status;
    }
  };

  // Reserve virtual address range and map the physical allocation into it.
  CUdeviceptr ptr;
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(
      cuMemAddressReserve(&ptr, padded_size, effective_alignment, 0, 0)));
  uint64_t mapped_size = 0;
  absl::Cleanup free_address = [&] {
    absl::Status status;
    if (mapped_size != 0) {
      status = cuda::ToStatus(cuMemUnmap(ptr, mapped_size));
    }
    if (!status.ok()) {
      XLA_LOG_DEVICE(ERROR, executor->device_ordinal())
          << "Failed to unmap VMM memory during cleanup: " << status;
    }
    status = cuda::ToStatus(cuMemAddressFree(ptr, padded_size));
    if (!status.ok()) {
      XLA_LOG_DEVICE(ERROR, executor->device_ordinal())
          << "Failed to free VMM address during cleanup: " << status;
    }
  };
  ABSL_RETURN_IF_ERROR(cuda::ToStatus(cuMemMap(ptr, chunk_size, 0, handle, 0)));
  mapped_size = chunk_size;

  // Only the WSL fallback reduces chunk_size below padded_size, so elsewhere
  // the first mapping covers the full allocation and this loop is skipped.
  // Mappings retain their physical allocations. Keep only the first handle
  // for the existing deallocation path; release later handles after mapping.
  while (mapped_size < padded_size && IsWsl()) {
    uint64_t bytes = std::min(chunk_size, padded_size - mapped_size);
    CUmemGenericAllocationHandle chunk_handle;
    ABSL_RETURN_IF_ERROR(
        cuda::ToStatus(cuMemCreate(&chunk_handle, bytes, &properties, 0)));
    absl::Cleanup release_chunk_handle = [&] {
      absl::Status status = cuda::ToStatus(cuMemRelease(chunk_handle));
      if (!status.ok()) {
        XLA_LOG_DEVICE(ERROR, executor->device_ordinal())
            << "Failed to release VMM chunk handle: " << status;
      }
    };
    ABSL_RETURN_IF_ERROR(
        cuda::ToStatus(cuMemMap(ptr + mapped_size, bytes, 0, chunk_handle, 0)));
    mapped_size += bytes;
  }

  // Grant read/write access — to all peers if peer access is enabled,
  // otherwise only to the owning device.
  if (options.enable_peer_access) {
    int device_count = 0;
    ABSL_RETURN_IF_ERROR(cuda::ToStatus(cudaGetDeviceCount(&device_count)));
    for (int peer = 0; peer < device_count; peer++) {
      if (peer == executor->device_ordinal() ||
          executor->CanEnablePeerAccessTo(peer)) {
        XLA_VLOG_DEVICE(5, executor->device_ordinal())
            << "Setting VMM access for peer device " << peer;
        CUmemAccessDesc access_desc = GetAccessDesc(peer);
        ABSL_RETURN_IF_ERROR(
            cuda::ToStatus(cuMemSetAccess(ptr, padded_size, &access_desc, 1)));
      }
    }
  } else {
    CUmemAccessDesc access_desc = GetAccessDesc(executor->device_ordinal());
    ABSL_RETURN_IF_ERROR(
        cuda::ToStatus(cuMemSetAccess(ptr, padded_size, &access_desc, 1)));
  }

  XLA_VLOG_DEVICE(3, executor->device_ordinal())
      << "Allocated ptr=" << absl::bit_cast<void*>(ptr)
      << " requested size: " << size << " padded size: " << padded_size
      << " granularity: " << granularity
      << " effective alignment: " << effective_alignment;

  // Success — cancel cleanups and return ownership to caller.
  std::move(release_handle).Cancel();
  std::move(free_address).Cancel();
  return std::make_tuple(absl::bit_cast<void*>(ptr), padded_size, handle);
}

namespace {

struct PendingVmmDeallocation {
  void* ptr;
  uint64_t padded_size;
  CUmemGenericAllocationHandle handle;
};

// Bounded priority window per synchronizer wait episode. While at least one
// synchronizer is waiting, outermost kStreamCapture EnterStreamCapture() calls
// and pre-lock YieldForPendingSync() calls yield until the earliest of: active
// captures draining, the synchronizer timing out, or this shared deadline
// expiring. Bounding by a single episode deadline (rather than per-entry)
// prevents both: (a) a linear N * window tax across repeated entries during a
// long capture/cuDNN hold, and (b) starvation of synchronizers by overlapping
// registrations shorter than this window. It also breaks arbitrary-lock cycles
// (e.g. an entrant holding a mutex needed by an active capture).
constexpr absl::Duration kDefaultCaptureYieldTimeout = absl::Milliseconds(10);

// Default bound on how long SynchronizeAllActivity() waits for concurrent
// captures on other threads before returning false. Callers may hold locks
// (e.g. BFCAllocator::mutex_) needed by an active capture, so an unbounded wait
// could deadlock.
constexpr absl::Duration kDefaultCaptureWaitTimeout = absl::Seconds(10);

// Minimum yield duration counted in `long_yield_count` and logged at VLOG(1),
// excluding sub-millisecond wakeup jitter from noisy diagnostic logging.
constexpr absl::Duration kLongYieldLogThreshold = absl::Milliseconds(1);

void DoUnmapAndRelease(StreamExecutor* executor, void* ptr,
                       uint64_t padded_size,
                       CUmemGenericAllocationHandle handle) {
  CUdeviceptr device_ptr = absl::bit_cast<CUdeviceptr>(ptr);
  absl::Status status = cuda::ToStatus(cuMemUnmap(device_ptr, padded_size));
  if (!status.ok()) {
    XLA_LOG_DEVICE(ERROR, executor->device_ordinal())
        << "Failed to unmap VMM memory at " << ptr << ": " << status;
  }

  status = cuda::ToStatus(cuMemRelease(handle));
  if (!status.ok()) {
    XLA_LOG_DEVICE(ERROR, executor->device_ordinal())
        << "Failed to release VMM handle for " << ptr << ": " << status;
  }

  status = cuda::ToStatus(cuMemAddressFree(device_ptr, padded_size));
  if (!status.ok()) {
    XLA_LOG_DEVICE(ERROR, executor->device_ordinal())
        << "Failed to free VMM address at " << ptr << ": " << status;
  }
}

}  // namespace

namespace internal {

struct ExecutorVmmState {
  // Lock order and wait policy (see also cuda_device_allocator.h):
  // - `mu` is a leaf lock: never acquire another lock and never call into CUDA
  //   while holding it.
  // - Callers of EnterStreamCapture(), ExitStreamCapture() and
  //   ScopedSyncGuard::AcquireWithTimeout() may hold arbitrary locks (the cuDNN
  //   handle mutex, cmd_buffer->mutex, BFCAllocator::mutex_, ...), and a thread
  //   with an active capture may need such a lock before it can exit.
  //   Therefore no wait on `mu` may depend on another host thread's progress
  //   without a deadline:
  //   * an outermost kStreamCapture (or pre-lock YieldForPendingSync) yields
  //     to waiting synchronizers within a single bounded priority window per
  //     wait episode (kDefaultCaptureYieldTimeout), then waits only for an
  //     in-progress cuCtxSynchronize() (active_syncs) or VMM drain
  //     (deallocating). Those waits are device-bound plus any queued CUDA host
  //     callbacks (cuLaunchHostFunc / graph host nodes), so no host callback
  //     may acquire a lock held across EnterStreamCapture();
  //   * kCudnnHandle EnterStreamCapture() calls do not yield (their callers
  //     already hold the cuDNN mutex); instead CudnnAccess calls
  //     YieldForPendingSync() before acquiring the cuDNN mutex;
  //   * a synchronizer waits for active captures for at most its timeout.
  absl::Mutex mu;
  struct ThreadDepth {
    int stream_captures = 0;
    int cudnn_handles = 0;
  };
  struct ActiveCapture {
    uint64_t id;
    int64_t owner_thread;
    CudaDeviceAllocator::CaptureKind kind;
  };
  // Registration depth per thread, so that nested captures and
  // SynchronizeAllActivity() on a capturing thread never wait for themselves.
  absl::flat_hash_map<int64_t, ThreadDepth> depth_by_thread ABSL_GUARDED_BY(mu);
  // Active registrations (both kinds) in insertion order so
  // ExitStreamCapture(token) always clears the originating thread's depth.
  std::vector<ActiveCapture> active_captures ABSL_GUARDED_BY(mu);
  uint64_t next_capture_id ABSL_GUARDED_BY(mu) = 1;
  uint64_t unmatched_exits ABSL_GUARDED_BY(mu) = 0;
  uint64_t sync_timeouts ABSL_GUARDED_BY(mu) = 0;
  uint64_t long_yield_count ABSL_GUARDED_BY(mu) = 0;
  absl::Duration capture_wait_timeout ABSL_GUARDED_BY(mu) =
      kDefaultCaptureWaitTimeout;
  absl::Duration capture_yield_timeout ABSL_GUARDED_BY(mu) =
      kDefaultCaptureYieldTimeout;
  int waiting_syncs ABSL_GUARDED_BY(mu) = 0;
  int waiting_captures ABSL_GUARDED_BY(mu) = 0;
  absl::Time sync_yield_deadline ABSL_GUARDED_BY(mu) = absl::InfinitePast();
  int active_syncs ABSL_GUARDED_BY(mu) = 0;
  bool deallocating ABSL_GUARDED_BY(mu) = false;
  std::vector<PendingVmmDeallocation> pending_deallocations ABSL_GUARDED_BY(mu);

  bool CanEnterOutermostCapture() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) {
    return !deallocating && active_syncs == 0;
  }

  bool CanEnterOutermostCaptureWithoutOvertaking() const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) {
    return CanEnterOutermostCapture() && waiting_syncs == 0;
  }

  bool HasWaitingSync() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) {
    return waiting_syncs > 0;
  }

  bool HasWaitingCapture() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) {
    return waiting_captures > 0;
  }

  void WaitForSyncGuard(int device_ordinal, bool yield_to_waiting_sync)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) {
    if (yield_to_waiting_sync && waiting_syncs > 0) {
      const absl::Time yield_start = absl::Now();
      if (yield_start < sync_yield_deadline) {
        // Bounded writer preference: give waiting synchronizers at most one
        // shared priority window per wait episode to drain active captures,
        // without extending the deadline on every arriving caller.
        ++waiting_captures;
        mu.AwaitWithDeadline(
            absl::Condition(
                this,
                &ExecutorVmmState::CanEnterOutermostCaptureWithoutOvertaking),
            sync_yield_deadline);
        --waiting_captures;
        const absl::Duration yielded = absl::Now() - yield_start;
        if (yielded > kLongYieldLogThreshold) {
          ++long_yield_count;
          VLOG(1) << xla::XlaFormatDevice(device_ordinal)
                  << "Stream-capture guard yielded for " << yielded
                  << " to waiting synchronizer (long_yield_count="
                  << long_yield_count << ").";
        }
      }
    }
    // Waits only for an in-progress cuCtxSynchronize() or VMM drain.
    mu.Await(
        absl::Condition(this, &ExecutorVmmState::CanEnterOutermostCapture));
  }

  ThreadDepth DepthOf(int64_t tid) const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) {
    auto it = depth_by_thread.find(tid);
    return it == depth_by_thread.end() ? ThreadDepth{} : it->second;
  }

  void DecrementThreadDepth(int64_t tid, CudaDeviceAllocator::CaptureKind kind)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) {
    auto it = depth_by_thread.find(tid);
    DCHECK(it != depth_by_thread.end());
    if (it == depth_by_thread.end()) {
      return;
    }
    int& count = kind == CudaDeviceAllocator::CaptureKind::kStreamCapture
                     ? it->second.stream_captures
                     : it->second.cudnn_handles;
    DCHECK_GT(count, 0);
    if (count > 0) {
      --count;
    }
    if (it->second.stream_captures == 0 && it->second.cudnn_handles == 0) {
      depth_by_thread.erase(it);
    }
  }
};

}  // namespace internal

internal::ExecutorVmmState* CudaDeviceAllocator::GetExecutorVmmState(
    StreamExecutor* executor) {
  static absl::NoDestructor<absl::Mutex> states_mu;
  static absl::NoDestructor<absl::flat_hash_map<
      StreamExecutor*, std::unique_ptr<internal::ExecutorVmmState>>>
      states ABSL_GUARDED_BY(*states_mu);

  absl::MutexLock lock(*states_mu);
  std::unique_ptr<internal::ExecutorVmmState>& state = (*states)[executor];
  if (state == nullptr) {
    state = std::make_unique<internal::ExecutorVmmState>();
  }
  return state.get();
}

void CudaDeviceAllocator::DrainPendingVmmDeallocations(
    StreamExecutor* executor, internal::ExecutorVmmState* state) {
  std::vector<PendingVmmDeallocation> to_free;
  {
    absl::MutexLock lock(state->mu);
    if (!state->active_captures.empty() || state->active_syncs > 0 ||
        state->deallocating || state->pending_deallocations.empty()) {
      return;
    }
    state->deallocating = true;
    to_free.swap(state->pending_deallocations);
  }

  std::unique_ptr<ActivateContext> activation = executor->Activate();
  while (!to_free.empty()) {
    // Unlike cuMemFree which defers until in-flight kernels complete,
    // cuMemUnmap immediately invalidates the virtual address mapping.
    // Synchronize to ensure no kernels are still accessing this memory.
    // Because active_captures.empty() and active_syncs == 0 are enforced
    // before setting deallocating = true (and outermost EnterStreamCapture
    // waits while deallocating is true), cuCtxSynchronize() is guaranteed
    // never to run concurrently with an active CUDA graph capture on this
    // executor.
    absl::Status status = cuda::ToStatus(cuCtxSynchronize());
    if (!status.ok()) {
      XLA_LOG_DEVICE(ERROR, executor->device_ordinal())
          << "Failed to synchronize before device memory deallocation: "
          << status;
    }

    for (const PendingVmmDeallocation& item : to_free) {
      DoUnmapAndRelease(executor, item.ptr, item.padded_size, item.handle);
    }
    to_free.clear();

    absl::MutexLock lock(state->mu);
    if (!state->active_captures.empty() || state->active_syncs > 0 ||
        state->pending_deallocations.empty()) {
      state->deallocating = false;
      break;
    }
    to_free.swap(state->pending_deallocations);
  }
}

void CudaDeviceAllocator::DeallocateVmmMemory(
    StreamExecutor* executor, void* ptr, uint64_t padded_size,
    CUmemGenericAllocationHandle handle) {
  XLA_VLOG_DEVICE(3, executor->device_ordinal())
      << "Deallocating " << ptr << " padded size: " << padded_size;
  if (handle == 0) {
    std::unique_ptr<ActivateContext> activation = executor->Activate();
    CUdeviceptr pointer = absl::bit_cast<CUdeviceptr>(ptr);
    absl::Status status = cuda::ToStatus(cuMemFree(pointer));
    if (!status.ok()) {
      XLA_LOG_DEVICE(ERROR, executor->device_ordinal())
          << "Failed to free device memory at " << ptr << ": " << status;
    }
    return;
  }

  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  {
    absl::MutexLock lock(state->mu);
    state->pending_deallocations.push_back({ptr, padded_size, handle});
  }
  DrainPendingVmmDeallocations(executor, state);
}

CudaDeviceAllocator::CaptureToken::~CaptureToken() {
  DCHECK(!is_valid())
      << "Destroying an active CaptureToken leaks its registration.";
}

CudaDeviceAllocator::CaptureToken& CudaDeviceAllocator::CaptureToken::operator=(
    CaptureToken&& other) noexcept {
  if (this != &other) {
    DCHECK(!is_valid())
        << "Overwriting an active CaptureToken leaks its registration.";
    id_ = std::exchange(other.id_, 0);
  }
  return *this;
}

void CudaDeviceAllocator::YieldForPendingSync(StreamExecutor* executor) {
  if (executor == nullptr) {
    return;
  }
  const int64_t tid = tsl::Env::Default()->GetCurrentThreadId();
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  const internal::ExecutorVmmState::ThreadDepth depth = state->DepthOf(tid);
  if (depth.stream_captures == 0 && depth.cudnn_handles == 0) {
    state->WaitForSyncGuard(executor->device_ordinal(),
                            /*yield_to_waiting_sync=*/true);
  }
}

CudaDeviceAllocator::CaptureToken CudaDeviceAllocator::EnterStreamCapture(
    StreamExecutor* executor, CaptureKind kind) {
  if (executor == nullptr) {
    return CaptureToken{};
  }
  const int64_t tid = tsl::Env::Default()->GetCurrentThreadId();
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  const internal::ExecutorVmmState::ThreadDepth depth = state->DepthOf(tid);
  if (depth.stream_captures == 0 && depth.cudnn_handles == 0) {
    // kCudnnHandle entries skip yielding here because callers hold the cuDNN
    // mutex (CudnnAccess calls YieldForPendingSync() beforehand).
    state->WaitForSyncGuard(
        executor->device_ordinal(),
        /*yield_to_waiting_sync=*/kind == CaptureKind::kStreamCapture);
  }
  const uint64_t id = state->next_capture_id++;
  state->active_captures.push_back({id, tid, kind});
  internal::ExecutorVmmState::ThreadDepth& entry = state->depth_by_thread[tid];
  if (kind == CaptureKind::kStreamCapture) {
    ++entry.stream_captures;
  } else {
    ++entry.cudnn_handles;
  }
  return CaptureToken{id};
}

void CudaDeviceAllocator::ExitStreamCapture(StreamExecutor* executor,
                                            CaptureToken token) {
  const uint64_t id = std::exchange(token.id_, 0);
  if (executor == nullptr || id == 0) {
    return;
  }
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  {
    absl::MutexLock lock(state->mu);
    auto it = std::find_if(
        state->active_captures.rbegin(), state->active_captures.rend(),
        [&](const internal::ExecutorVmmState::ActiveCapture& entry) {
          return entry.id == id;
        });
    if (it == state->active_captures.rend()) {
      ++state->unmatched_exits;
      LOG_EVERY_N_SEC(ERROR, 5)
          << xla::XlaFormatDevice(executor->device_ordinal())
          << "ExitStreamCapture() called with an unknown or already-exited "
             "CaptureToken (total unmatched="
          << state->unmatched_exits << ").";
    } else {
      const int64_t owner_tid = it->owner_thread;
      const CaptureKind kind = it->kind;
      state->active_captures.erase(std::next(it).base());
      state->DecrementThreadDepth(owner_tid, kind);
      DCHECK(!state->active_captures.empty() || state->depth_by_thread.empty());
    }
  }
  DrainPendingVmmDeallocations(executor, state);
}

bool CudaDeviceAllocator::IsStreamCaptureActiveOnCurrentThread(
    StreamExecutor* executor) {
  if (executor == nullptr) {
    return false;
  }
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  return state->DepthOf(tsl::Env::Default()->GetCurrentThreadId())
             .stream_captures > 0;
}

CudaDeviceAllocator::ScopedSyncGuard::ScopedSyncGuard(
    StreamExecutor* executor, internal::ExecutorVmmState* state)
    : executor_(executor), state_(state) {}

CudaDeviceAllocator::ScopedSyncGuard::ScopedSyncGuard(
    ScopedSyncGuard&& other) noexcept
    : executor_(std::exchange(other.executor_, nullptr)),
      state_(std::exchange(other.state_, nullptr)) {}

CudaDeviceAllocator::ScopedSyncGuard&
CudaDeviceAllocator::ScopedSyncGuard::operator=(
    ScopedSyncGuard&& other) noexcept {
  if (this != &other) {
    Release();
    executor_ = std::exchange(other.executor_, nullptr);
    state_ = std::exchange(other.state_, nullptr);
  }
  return *this;
}

CudaDeviceAllocator::ScopedSyncGuard::~ScopedSyncGuard() { Release(); }

void CudaDeviceAllocator::ScopedSyncGuard::Release() {
  StreamExecutor* executor = std::exchange(executor_, nullptr);
  internal::ExecutorVmmState* state = std::exchange(state_, nullptr);
  if (state == nullptr) {
    return;
  }
  bool should_drain = false;
  {
    absl::MutexLock lock(state->mu);
    DCHECK_GT(state->active_syncs, 0);
    --state->active_syncs;
    should_drain = state->active_syncs == 0 && state->active_captures.empty() &&
                   !state->deallocating &&
                   !state->pending_deallocations.empty();
  }
  if (should_drain) {
    DrainPendingVmmDeallocations(executor, state);
  }
}

absl::StatusOr<CudaDeviceAllocator::ScopedSyncGuard>
CudaDeviceAllocator::ScopedSyncGuard::TryAcquire(StreamExecutor* executor) {
  if (executor == nullptr) {
    return ScopedSyncGuard(nullptr, nullptr);
  }
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  const internal::ExecutorVmmState::ThreadDepth depth =
      state->DepthOf(tsl::Env::Default()->GetCurrentThreadId());
  if (depth.stream_captures > 0) {
    return absl::FailedPreconditionError(
        "Stream capture is active on the calling thread");
  }
  if (state->active_captures.size() >
      static_cast<size_t>(depth.cudnn_handles)) {
    return absl::UnavailableError(
        "Concurrent CUDA stream capture is active on another thread");
  }
  ++state->active_syncs;
  return ScopedSyncGuard(executor, state);
}

absl::StatusOr<CudaDeviceAllocator::ScopedSyncGuard>
CudaDeviceAllocator::ScopedSyncGuard::AcquireImpl(
    StreamExecutor* executor, std::optional<absl::Duration> explicit_timeout) {
  if (executor == nullptr) {
    return ScopedSyncGuard(nullptr, nullptr);
  }
  const int64_t tid = tsl::Env::Default()->GetCurrentThreadId();
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  const internal::ExecutorVmmState::ThreadDepth depth = state->DepthOf(tid);
  if (depth.stream_captures > 0) {
    return absl::FailedPreconditionError(
        "Stream capture is active on the calling thread");
  }
  // Only captures held by other threads matter: this thread's own cuDNN
  // handle registrations cannot exit while it waits here. Recompute
  // DepthOf(tid) dynamically inside Eval() in case a kCudnnHandle token
  // originated on this thread exits from another thread while waiting.
  struct NoOtherCaptures {
    bool Eval() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(state->mu) {
      return state->active_captures.size() ==
             static_cast<size_t>(state->DepthOf(tid).cudnn_handles);
    }
    internal::ExecutorVmmState* state;
    int64_t tid;
  } no_other_captures{state, tid};
  if (!no_other_captures.Eval()) {
    if (state->waiting_syncs == 0) {
      state->sync_yield_deadline = absl::Now() + state->capture_yield_timeout;
    }
    ++state->waiting_syncs;
    const absl::Duration timeout =
        explicit_timeout.value_or(state->capture_wait_timeout);
    const bool ready = state->mu.AwaitWithTimeout(
        absl::Condition(&no_other_captures, &NoOtherCaptures::Eval), timeout);
    --state->waiting_syncs;
    if (state->waiting_syncs == 0) {
      state->sync_yield_deadline = absl::InfinitePast();
    }
    if (!ready) {
      ++state->sync_timeouts;
      return absl::DeadlineExceededError(
          "Timed out waiting for concurrent CUDA stream captures to complete");
    }
  }
  ++state->active_syncs;
  return ScopedSyncGuard(executor, state);
}

absl::StatusOr<CudaDeviceAllocator::ScopedSyncGuard>
CudaDeviceAllocator::ScopedSyncGuard::AcquireWithTimeout(
    StreamExecutor* executor, absl::Duration timeout) {
  return AcquireImpl(executor, timeout);
}

absl::StatusOr<CudaDeviceAllocator::ScopedSyncGuard>
CudaDeviceAllocator::ScopedSyncGuard::AcquireWithDefaultTimeout(
    StreamExecutor* executor) {
  return AcquireImpl(executor, /*explicit_timeout=*/std::nullopt);
}

void CudaDeviceAllocator::SetCaptureWaitTimeoutForTesting(
    StreamExecutor* executor, absl::Duration timeout) {
  if (executor == nullptr) {
    return;
  }
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  state->capture_wait_timeout = timeout;
}

void CudaDeviceAllocator::ResetCaptureWaitTimeoutForTesting(
    StreamExecutor* executor) {
  SetCaptureWaitTimeoutForTesting(executor, kDefaultCaptureWaitTimeout);
}

void CudaDeviceAllocator::SetCaptureYieldTimeoutForTesting(
    StreamExecutor* executor, absl::Duration timeout) {
  if (executor == nullptr) {
    return;
  }
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  state->capture_yield_timeout = timeout;
}

void CudaDeviceAllocator::ResetCaptureYieldTimeoutForTesting(
    StreamExecutor* executor) {
  SetCaptureYieldTimeoutForTesting(executor, kDefaultCaptureYieldTimeout);
}

uint64_t CudaDeviceAllocator::UnmatchedExitCountForTesting(
    StreamExecutor* executor) {
  if (executor == nullptr) {
    return 0;
  }
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  return state->unmatched_exits;
}

size_t CudaDeviceAllocator::ActiveCaptureCountForTesting(
    StreamExecutor* executor) {
  if (executor == nullptr) {
    return 0;
  }
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  return state->active_captures.size();
}

CudaDeviceAllocator::CaptureToken
CudaDeviceAllocator::DuplicateCaptureTokenForTesting(
    const CaptureToken& token) {
  return CaptureToken{token.id_};
}

uint64_t CudaDeviceAllocator::SyncTimeoutCountForTesting(
    StreamExecutor* executor) {
  if (executor == nullptr) {
    return 0;
  }
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  return state->sync_timeouts;
}

uint64_t CudaDeviceAllocator::LongYieldCountForTesting(
    StreamExecutor* executor) {
  if (executor == nullptr) {
    return 0;
  }
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  return state->long_yield_count;
}

size_t CudaDeviceAllocator::PendingVmmDeallocationCountForTesting(
    StreamExecutor* executor) {
  if (executor == nullptr) {
    return 0;
  }
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  return state->pending_deallocations.size();
}

bool CudaDeviceAllocator::WaitForWaitingSyncForTesting(StreamExecutor* executor,
                                                       absl::Duration timeout) {
  if (executor == nullptr) {
    return false;
  }
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  return state->mu.AwaitWithTimeout(
      absl::Condition(state, &internal::ExecutorVmmState::HasWaitingSync),
      timeout);
}

bool CudaDeviceAllocator::WaitForYieldingCaptureForTesting(
    StreamExecutor* executor, absl::Duration timeout) {
  if (executor == nullptr) {
    return false;
  }
  internal::ExecutorVmmState* state = GetExecutorVmmState(executor);
  absl::MutexLock lock(state->mu);
  return state->mu.AwaitWithTimeout(
      absl::Condition(state, &internal::ExecutorVmmState::HasWaitingCapture),
      timeout);
}

CudaDeviceMemoryAllocation::CudaDeviceMemoryAllocation(
    StreamExecutor* executor, void* ptr, uint64_t requested_size,
    uint64_t padded_size, CUmemGenericAllocationHandle handle)
    : executor_(executor),
      ptr_(ptr),
      requested_size_(requested_size),
      padded_size_(padded_size),
      handle_(handle) {}

CudaDeviceMemoryAllocation::~CudaDeviceMemoryAllocation() {
  if (ptr_ != nullptr) {
    CudaDeviceAllocator::DeallocateVmmMemory(executor_, ptr_, padded_size_,
                                             handle_);
  }
}

DeviceAddressBase CudaDeviceMemoryAllocation::address() const {
  return DeviceAddressBase(ptr_, padded_size_);
}

std::string CudaDeviceMemoryAllocation::ToString() const {
  return absl::StrFormat(
      "CudaDeviceMemoryAllocation[device=%d, ptr=%p, size=%d, "
      "padded_size=%d, handle=%llu]",
      executor_->device_ordinal(), ptr_, requested_size_, padded_size_,
      handle_);
}

CudaDeviceAllocator::CudaDeviceAllocator(StreamExecutor* executor)
    : executor_(executor) {
  CUdevice device;
  absl::Status status =
      cuda::ToStatus(cuDeviceGet(&device, executor_->device_ordinal()));
  if (!status.ok()) {
    XLA_LOG_DEVICE(ERROR, executor_->device_ordinal())
        << "Failed to get CUDA device while initializing device allocator: "
        << status;
    return;
  }

  auto options = QueryDeviceAllocatorOptions(device);
  if (!options.ok()) {
    XLA_LOG_DEVICE(ERROR, executor_->device_ordinal())
        << "Failed to query device allocator options while initializing device "
           "allocator: "
        << options.status();
    return;
  }
  options_ = *options;
}

CudaDeviceAllocator::CudaDeviceAllocator(StreamExecutor* executor,
                                         Options options)
    : executor_(executor), options_(options) {}

absl::StatusOr<std::unique_ptr<CudaDeviceAllocator>>
CudaDeviceAllocator::Create(StreamExecutor* executor, Options options) {
  if (options.locality_domain_id.has_value()) {
    if (*options.locality_domain_id < 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid CUDA locality domain id: %d", *options.locality_domain_id));
    }
    if (!options.use_vmm) {
      return absl::InvalidArgumentError(
          "Locality-domain memory placement requires the VMM allocation path "
          "(use_vmm=true)");
    }
    CUdevice device;
    ABSL_RETURN_IF_ERROR(
        cuda::ToStatus(cuDeviceGet(&device, executor->device_ordinal())));
    ABSL_ASSIGN_OR_RETURN(int domain_count, GetLocalityDomainCount(device));
    if (*options.locality_domain_id >= domain_count) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid CUDA locality domain id %d; device %d has %d locality "
          "domains",
          *options.locality_domain_id, executor->device_ordinal(),
          domain_count));
    }
  }
  return absl::WrapUnique(new CudaDeviceAllocator(executor, options));
}

absl::StatusOr<std::unique_ptr<MemoryAllocation>> CudaDeviceAllocator::Allocate(
    uint64_t size) {
  if (size == 0) {
    return std::make_unique<CudaDeviceMemoryAllocation>(executor_, nullptr, 0,
                                                        0, 0);
  }

  ABSL_ASSIGN_OR_RETURN(auto result,
                        AllocateDeviceMemory(executor_, options_, size));
  auto [ptr, padded_size, handle] = result;

  return std::make_unique<CudaDeviceMemoryAllocation>(executor_, ptr, size,
                                                      padded_size, handle);
}

}  // namespace stream_executor::gpu
