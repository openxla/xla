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

#ifndef XLA_STREAM_EXECUTOR_CUDA_CUDA_DEVICE_ALLOCATOR_H_
#define XLA_STREAM_EXECUTOR_CUDA_CUDA_DEVICE_ALLOCATOR_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/memory_allocator.h"
#include "xla/stream_executor/stream_executor.h"

namespace stream_executor::gpu {

namespace internal {
struct ExecutorVmmState;
}  // namespace internal

// CUDA device memory allocator. The current implementation uses CUDA Virtual
// Memory Management (VMM) APIs (cuMemCreate/cuMemAddressReserve/cuMemMap).
class CudaDeviceAllocator : public MemoryAllocator {
 public:
  struct Options {
    // Minimum alignment for allocations. The actual alignment is the maximum
    // of this value and the device-reported allocation granularity.
    size_t alignment = 4096;

    // Whether to enable peer access from all accessible devices.
    bool enable_peer_access = false;

    // Whether to request POSIX_FILE_DESCRIPTOR handle type.
    bool enable_posix_fd_handle = true;

    // Whether to request FABRIC handle type.
    bool enable_fabric_handle = false;

    // Whether to mark allocations as GPUDirect RDMA capable.
    bool enable_rdma = false;

    // Whether to use CUDA Virtual Memory Management (VMM) APIs. If false,
    // falls back to legacy cuMemAlloc / cuMemFree APIs.
    bool use_vmm = true;

    // If set, place physical memory on this locality domain (die) of the
    // device. Requires CUDA 13.4 or newer. Unset requests ordinary
    // whole-device memory.
    std::optional<int> locality_domain_id;
  };

  // Validates `options` and creates an allocator. Returns an error if the
  // locality-domain options are invalid or unsupported by this CUDA build.
  static absl::StatusOr<std::unique_ptr<CudaDeviceAllocator>> Create(
      StreamExecutor* executor, Options options);

  explicit CudaDeviceAllocator(StreamExecutor* executor);

  absl::StatusOr<std::unique_ptr<MemoryAllocation>> Allocate(
      uint64_t size) final;

  const Options& options() const { return options_; }

  // Coordination of CUDA stream captures with cuCtxSynchronize() and VMM
  // unmapping on one executor.
  //
  // Lock order: callers may hold arbitrary locks (e.g. the cuDNN handle mutex,
  // cmd_buffer->mutex, or BFCAllocator::mutex_) when calling
  // EnterStreamCapture(), ExitStreamCapture() or
  // ScopedSyncGuard::AcquireWithTimeout(), and a thread with an active capture
  // may need such a lock before it can exit. The internal state mutex is a
  // leaf lock. To stay deadlock-free under that contract, no wait depends on
  // another host thread without a deadline:
  // - An outermost kStreamCapture EnterStreamCapture() yields to waiting
  //   synchronizers within one shared bounded priority window (10 ms by
  //   default) per wait episode, so overlapping captures shorter than that
  //   window cannot starve a synchronizer and subsequent entries in the same
  //   episode do not re-pay the yield. It then waits only for an in-progress
  //   cuCtxSynchronize() or VMM drain.
  // - kCudnnHandle EnterStreamCapture() calls do not yield because their
  //   callers already hold the cuDNN mutex. Instead, CudnnAccess::GetHandle()
  //   and GetCompilationHandle() call YieldForPendingSync() before acquiring
  //   the cuDNN mutex so cuDNN traffic respects the same 10 ms episode window
  //   without sleeping under the mutex. Direct kCudnnHandle registrations that
  //   skip YieldForPendingSync(), or any registration lasting >= 10 ms, can
  //   still delay or starve a synchronizer up to its 10 s timeout.
  // - The device-bound wait (cuCtxSynchronize() / VMM drain) also waits for
  //   queued CUDA host callbacks (cuLaunchHostFunc / graph host nodes), so no
  //   host callback may acquire a lock that is held across
  //   EnterStreamCapture().
  // - Nested EnterStreamCapture() calls on a capturing thread never wait.
  // - ScopedSyncGuard::AcquireWithTimeout() waits at most `timeout`.
  //
  // EnterStreamCapture() returns a CaptureToken that ExitStreamCapture()
  // consumes, so cross-thread moves of CaptureHandle or CudnnHandle always
  // clear the originating thread's depth entry cleanly.
  enum class CaptureKind {
    // A real CUDA stream capture (cuStreamBeginCapture*) on this thread.
    kStreamCapture,
    // A cuDNN handle held by this thread. cuDNN captures only inside its own
    // API calls, so the holder itself may still synchronize the context
    // (assuming the token stays on its originating thread while cuDNN calls
    // are active).
    kCudnnHandle,
  };

  // Opaque move-only registration token returned by EnterStreamCapture() so
  // that an Enter/Exit pair moved across threads always clears the
  // originating thread's registration.
  class [[nodiscard]] CaptureToken {
   public:
    CaptureToken() = default;
    CaptureToken(const CaptureToken&) = delete;
    CaptureToken& operator=(const CaptureToken&) = delete;
    CaptureToken(CaptureToken&& other) noexcept
        : id_(std::exchange(other.id_, 0)) {}
    CaptureToken& operator=(CaptureToken&& other) noexcept;
    ~CaptureToken();

    bool is_valid() const { return id_ != 0; }

   private:
    friend class CudaDeviceAllocator;
    explicit CaptureToken(uint64_t id) : id_(id) {}
    // Non-zero unique registration ID assigned by EnterStreamCapture(), or 0
    // when default-constructed or moved-from.
    uint64_t id_ = 0;
  };

  // Yields within the active sync-wait episode's bounded priority window and
  // waits for any in-progress cuCtxSynchronize() or VMM drain before acquiring
  // an external lock such as the cuDNN handle mutex. No-op if the calling
  // thread already holds an active registration on `executor`.
  static void YieldForPendingSync(StreamExecutor* executor);

  // Registers an active CUDA stream capture (`CaptureKind::kStreamCapture`) on
  // `executor`, waiting for any in-progress VMM unmap drain or pending sync
  // if this thread has no active registration. Returns an invalid token if
  // `executor == nullptr`.
  static CaptureToken EnterStreamCapture(StreamExecutor* executor) {
    return EnterStreamCapture(executor, CaptureKind::kStreamCapture);
  }

  // Registers an active stream capture or cuDNN handle on `executor` with
  // `kind`, waiting for any in-progress VMM unmap drain or pending sync if this
  // thread has no active registration. Returns an invalid token if
  // `executor == nullptr`.
  static CaptureToken EnterStreamCapture(StreamExecutor* executor,
                                         CaptureKind kind);

  // Consumes `token` and removes its active registration from `executor`,
  // draining any queued VMM deallocations once no registrations remain.
  // No-op when `executor == nullptr` or `!token.is_valid()` (e.g.,
  // default-constructed or moved-from tokens). Logs a rate-limited error and
  // increments UnmatchedExitCountForTesting() if a valid token is unknown or
  // has already exited.
  static void ExitStreamCapture(StreamExecutor* executor, CaptureToken token);

  // Returns true if the calling thread currently holds at least one active
  // kStreamCapture on `executor`.
  static bool IsStreamCaptureActiveOnCurrentThread(StreamExecutor* executor);

  // RAII guard coordinating SynchronizeAllActivity() / cuCtxSynchronize() with
  // CUDA stream captures on `executor`. While held, new outermost captures and
  // YieldForPendingSync() calls on any thread wait until synchronization
  // completes. Callers must never call EnterStreamCapture() or
  // YieldForPendingSync() while holding ScopedSyncGuard (without an active
  // registration it self-deadlocks; even with an active kCudnnHandle, starting
  // a stream capture violates mutual exclusion with cuCtxSynchronize()).
  class ScopedSyncGuard {
   public:
    ScopedSyncGuard(ScopedSyncGuard&& other) noexcept;
    ScopedSyncGuard& operator=(ScopedSyncGuard&& other) noexcept;
    ~ScopedSyncGuard();

    ScopedSyncGuard(const ScopedSyncGuard&) = delete;
    ScopedSyncGuard& operator=(const ScopedSyncGuard&) = delete;

    // Non-blocking acquire. Returns FailedPreconditionError if the calling
    // thread holds an active kStreamCapture, or UnavailableError if any capture
    // other than the calling thread's own kCudnnHandle registrations is active
    // on `executor`. Self-exemption assumes kCudnnHandle tokens remain on
    // their originating thread while cuDNN calls are active.
    static absl::StatusOr<ScopedSyncGuard> TryAcquire(StreamExecutor* executor);

    // Bounded-wait acquire. Returns FailedPreconditionError immediately if the
    // calling thread holds an active kStreamCapture on `executor`. Otherwise
    // waits up to `timeout` for captures held by other threads to exit (the
    // calling thread's own kCudnnHandle registrations do not count, assuming
    // they stay on their originating thread while cuDNN calls are active);
    // while it waits, new outermost kStreamCapture entries yield within one
    // shared bounded priority window per wait episode. Returns
    // DeadlineExceededError on timeout.
    static absl::StatusOr<ScopedSyncGuard> AcquireWithTimeout(
        StreamExecutor* executor, absl::Duration timeout);

    // Acquires using the executor's configured capture-wait timeout (10 s by
    // default, overridable via SetCaptureWaitTimeoutForTesting).
    static absl::StatusOr<ScopedSyncGuard> AcquireWithDefaultTimeout(
        StreamExecutor* executor);

   private:
    static absl::StatusOr<ScopedSyncGuard> AcquireImpl(
        StreamExecutor* executor,
        std::optional<absl::Duration> explicit_timeout);

    ScopedSyncGuard(StreamExecutor* executor,
                    internal::ExecutorVmmState* state);

    void Release();

    StreamExecutor* executor_ = nullptr;
    internal::ExecutorVmmState* state_ = nullptr;
  };

  // Test-only hooks for capture-wait/yield timeout injection and guard
  // diagnostics.
  static void SetCaptureWaitTimeoutForTesting(StreamExecutor* executor,
                                              absl::Duration timeout);
  static void ResetCaptureWaitTimeoutForTesting(StreamExecutor* executor);
  static void SetCaptureYieldTimeoutForTesting(StreamExecutor* executor,
                                               absl::Duration timeout);
  static void ResetCaptureYieldTimeoutForTesting(StreamExecutor* executor);
  static uint64_t UnmatchedExitCountForTesting(StreamExecutor* executor);
  static size_t ActiveCaptureCountForTesting(StreamExecutor* executor);
  static CaptureToken DuplicateCaptureTokenForTesting(
      const CaptureToken& token);
  static uint64_t SyncTimeoutCountForTesting(StreamExecutor* executor);
  static uint64_t LongYieldCountForTesting(StreamExecutor* executor);
  static size_t PendingVmmDeallocationCountForTesting(StreamExecutor* executor);
  static bool WaitForWaitingSyncForTesting(StreamExecutor* executor,
                                           absl::Duration timeout);
  static bool WaitForYieldingCaptureForTesting(StreamExecutor* executor,
                                               absl::Duration timeout);

 private:
  friend class CudaDeviceMemoryAllocation;

  static internal::ExecutorVmmState* GetExecutorVmmState(
      StreamExecutor* executor);
  static void DrainPendingVmmDeallocations(StreamExecutor* executor,
                                           internal::ExecutorVmmState* state);
  static void DeallocateVmmMemory(StreamExecutor* executor, void* ptr,
                                  uint64_t padded_size,
                                  CUmemGenericAllocationHandle handle);

  CudaDeviceAllocator(StreamExecutor* executor, Options options);

  StreamExecutor* executor_;
  Options options_;
};

class CudaDeviceMemoryAllocation : public MemoryAllocation {
 public:
  CudaDeviceMemoryAllocation(StreamExecutor* executor, void* ptr,
                             uint64_t requested_size, uint64_t padded_size,
                             CUmemGenericAllocationHandle handle);

  ~CudaDeviceMemoryAllocation() final;

  DeviceAddressBase address() const final;

  std::string ToString() const final;

 private:
  StreamExecutor* executor_;
  void* ptr_;
  uint64_t requested_size_;
  uint64_t padded_size_;
  CUmemGenericAllocationHandle handle_;
};

// Builds the VMM allocation properties for `device`. If `locality_domain_id`
// is set (and CUDA >= 13.4), the physical allocation is placed on that
// locality domain (die) of the device via
// CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN; otherwise it is a normal
// whole-device allocation.
CUmemAllocationProp BuildVmmAllocationProp(
    CUdevice device, const CudaDeviceAllocator::Options& options,
    std::optional<int> locality_domain_id = std::nullopt);

// Probes device allocator options supported by CUDA VMM; falls back through
// simpler handle-type combinations if the device rejects the strongest one.
absl::StatusOr<CudaDeviceAllocator::Options> QueryDeviceAllocatorOptions(
    CUdevice device);

// The handle types the driver accepted for a granularity query, and the
// recommended mapping granularity for them.
struct VmmGranularityProbe {
  CudaDeviceAllocator::Options options;
  size_t granularity = 0;
};

// Queries the recommended VMM allocation granularity for `options`. Drivers can
// reject the query itself for unsupported handle types, so this falls back the
// same way CreateVmmPhysicalAllocation does (FABRIC+POSIX_FD -> POSIX_FD ->
// NONE) and returns `options` with the handle types that were accepted. The
// caller must have activated the device context.
absl::StatusOr<VmmGranularityProbe> ProbeVmmGranularity(
    CUdevice device, CudaDeviceAllocator::Options options);

// Creates a physical VMM allocation of `padded_size` bytes with cuMemCreate,
// falling back through simpler handle types (FABRIC+POSIX_FD -> POSIX_FD ->
// NONE) when the driver reports NOT_PERMITTED, NOT_SUPPORTED or INVALID_VALUE.
// The returned handle may therefore carry fewer handle types than `properties`
// requested; callers that computed `padded_size` from the original properties
// accept that. The caller must have activated the device context.
absl::StatusOr<CUmemGenericAllocationHandle> CreateVmmPhysicalAllocation(
    CUmemAllocationProp properties, uint64_t padded_size);

}  // namespace stream_executor::gpu

#endif  // XLA_STREAM_EXECUTOR_CUDA_CUDA_DEVICE_ALLOCATOR_H_
