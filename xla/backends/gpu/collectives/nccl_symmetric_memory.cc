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

#include "xla/backends/gpu/collectives/nccl_symmetric_memory.h"

#include <memory>
#include <string>
#include <utility>

#include "absl/base/thread_annotations.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/synchronization/mutex.h"
#include "xla/backends/gpu/collectives/nccl_errors.h"
#include "xla/backends/gpu/collectives/nccl_types.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/future.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/stream_executor.h"

// Include NCCL after XLA headers.
#include "third_party/nccl/nccl.h"
#include "third_party/nccl/nccl_device.h"  // IWYU pragma: keep
#include "xla/tsl/concurrency/executor.h"

namespace xla::gpu {

namespace {

Future<> Execute(absl::AnyInvocable<absl::Status() &&> f,
                 std::shared_ptr<tsl::Executor> executor) {
  return executor ? MakeFutureOn<void>(*executor, std::move(f))
                  : Future<>(std::move(f)());
}

void LogInterconnectStatus(stream_executor::StreamExecutor* stream_executor) {
  if (stream_executor == nullptr) {
    LOG(ERROR) << "Interconnect Status: Unknown (StreamExecutor not available)";
    return;
  }

  absl::StatusOr<std::string> interconnect_status_or =
      stream_executor->GetInterconnectStatus();
  if (!interconnect_status_or.ok()) {
    LOG(ERROR) << "Failed to get interconnect status: "
               << interconnect_status_or.status();
    return;
  }

  LOG(ERROR) << "Interconnect Status: " << *interconnect_status_or;
}

// Its caller Create() holds the communicator mutex during registration,
// completion polling, and abort to prevent concurrent NCCL calls on this
// communicator.
absl::StatusOr<ncclWindow_t> RegisterWindow(
    NcclCommState& comm_state, stream_executor::DeviceAddressBase addr,
    int win_flags, const CancellationToken& cancel)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(comm_state.mutex) {
  // NCCL can override the requested blocking mode and retain the output
  // pointer until registration completes.
  auto window = std::make_unique<ncclWindow_t>(nullptr);
  absl::Status status = XLA_NCCL_STATUS(ncclCommWindowRegister(
      comm_state.comm, addr.opaque(), addr.size(), window.get(), win_flags));
  if (comm_state.blocking) {
    ncclResult_t state = ncclInProgress;
    if (ncclCommGetAsyncError(comm_state.comm, &state) == ncclSuccess &&
        state == ncclSuccess) {
      if (!status.ok()) {
        return status;
      }
      return *window;
    }
  }
  if (status.ok()) {
    status = PollUntilDone(comm_state.comm, cancel);
  }
  if (!status.ok()) {
    // Abort joins the pending NCCL work before its output storage is freed.
    // Clear the shared handle first to prevent reuse after a failed abort.
    ncclComm_t comm = comm_state.ReleaseComm();
    ncclResult_t abort_status = ncclCommAbort(comm);
    XLA_NCCL_LOG_IF_ERROR(abort_status);
    if (abort_status != ncclSuccess) {
      // Without completed teardown, NCCL may still write to this output.
      LOG(WARNING) << "Leaking NCCL window output storage after failed abort";
      (void)window.release();
    }
    return status;
  }
  return *window;
}

absl::Status CheckWindowCommunicator(const NcclCommState& comm_state)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(comm_state.mutex) {
  if (comm_state.comm == nullptr) {
    return absl::FailedPreconditionError(
        "NCCL window's communicator has been torn down.");
  }
  return absl::OkStatus();
}

}  // namespace

NcclSymmetricMemory::NcclSymmetricMemory(
    std::shared_ptr<NcclCommState> comm_state, ncclWindow_t win,
    stream_executor::DeviceAddressBase addr,
    std::shared_ptr<tsl::Executor> executor, bool symmetric_window)
    : comm_state_(std::move(comm_state)),
      win_(win),
      addr_(addr),
      executor_(std::move(executor)),
      symmetric_window_(symmetric_window) {}

absl::StatusOr<std::unique_ptr<NcclSymmetricMemory>>
NcclSymmetricMemory::Create(std::shared_ptr<NcclCommState> comm_state,
                            stream_executor::DeviceAddressBase addr,
                            const std::shared_ptr<tsl::Executor> executor,
                            stream_executor::StreamExecutor* stream_executor,
                            const CancellationToken& cancel,
                            bool symmetric_window) {
  if (comm_state == nullptr) {
    return absl::InvalidArgumentError("NCCL comm_state is null.");
  }

  absl::MutexLock lock(comm_state->mutex);
  if (cancel.IsCancelled()) {
    return absl::CancelledError("NCCL window registration cancelled");
  }
  ncclComm_t comm = comm_state->comm;
  if (comm == nullptr) {
    return absl::InvalidArgumentError("NCCL comm is null.");
  }
  // Use NCCL_WIN_COLL_SYMMETRIC only when memory is symmetric across ranks.
  // Default to NCCL_WIN_DEFAULT to keep cached windows from enabling symmetric
  // kernels for non-symmetric allocations.
  int win_flags = symmetric_window ? NCCL_WIN_COLL_SYMMETRIC : NCCL_WIN_DEFAULT;
  VLOG(3) << absl::StrFormat(
      "Create NCCL symmetric memory on comm=%p from: ptr=%p; size=%ld; "
      "win_flags=%d",
      comm, addr.opaque(), addr.size(), win_flags);
  auto window = RegisterWindow(*comm_state, addr, win_flags, cancel);
  if (!window.ok()) {
    if (!absl::IsCancelled(window.status())) {
      LogInterconnectStatus(stream_executor);
    }
    return window.status();
  }

  if (*window == nullptr) {
    LogInterconnectStatus(stream_executor);
    return absl::FailedPreconditionError(
        "ncclCommWindowRegister returned a null window because NCCL symmetric "
        "memory is not supported on this communicator (e.g. P2P/NVLink or "
        "CUMEM is unavailable on fractional/virtualized GPU slices).");
  }

  if (symmetric_window) {
    ++comm_state->num_symmetric_windows;
  }
  return absl::WrapUnique(new NcclSymmetricMemory(
      std::move(comm_state), *window, addr, executor, symmetric_window));
}

NcclSymmetricMemory::~NcclSymmetricMemory() {
  if (win_ == nullptr) {
    return;
  }
  absl::Status status =
      Execute(
          [&] {
            VLOG(3) << absl::StrFormat(
                "Destroy %v with addr=%p, size=%ld executor=%p", *this,
                addr_.opaque(), addr_.size(), executor_.get());
            absl::MutexLock lock(comm_state_->mutex);
            if (comm_state_->comm == nullptr) {
              return absl::OkStatus();
            }
            ncclResult_t nccl_status =
                ncclCommWindowDeregister(comm_state_->comm, win_);
            if (nccl_status == ncclSuccess && symmetric_window_) {
              --comm_state_->num_symmetric_windows;
            }
            XLA_NCCL_LOG_IF_ERROR(nccl_status);
            return absl::OkStatus();
          },
          executor_)
          .Await();
  if (!status.ok()) {
    LOG(ERROR) << "Failed to destroy NCCL symmetric memory: " << status;
  }
}

stream_executor::DeviceAddressBase NcclSymmetricMemory::addr() const {
  return addr_;
}

absl::StatusOr<stream_executor::DeviceAddressBase>
NcclSymmetricMemory::multimem_addr() const {
  absl::MutexLock lock(comm_state_->mutex);
  ABSL_RETURN_IF_ERROR(CheckWindowCommunicator(*comm_state_));
  if (win_ == nullptr) {
    return absl::FailedPreconditionError(
        "Cannot get multimem address from null NCCL window.");
  }
  void* multimem = nullptr;
  XLA_NCCL_RETURN_IF_ERROR(ncclGetLsaMultimemDevicePointer(win_, 0, &multimem));
  if (multimem != nullptr) {
    return stream_executor::DeviceAddressBase(multimem, addr_.size());
  }
  return absl::UnimplementedError(
      "Multimem not supported on this NCCL version or device");
}

absl::StatusOr<stream_executor::DeviceAddressBase>
NcclSymmetricMemory::peer_addr(RankId peer) const {
  absl::MutexLock lock(comm_state_->mutex);
  ABSL_RETURN_IF_ERROR(CheckWindowCommunicator(*comm_state_));
  if (win_ == nullptr) {
    return absl::FailedPreconditionError(
        "Cannot get peer address from null NCCL window.");
  }
  void* peer_addr = nullptr;
  XLA_NCCL_RETURN_IF_ERROR(
      ncclGetPeerDevicePointer(win_, 0, peer.value(), &peer_addr));
  if (peer_addr != nullptr) {
    return stream_executor::DeviceAddressBase(peer_addr, addr_.size());
  }
  return absl::FailedPreconditionError(absl::StrFormat(
      "Peer rank %d is not load/store accessible from this rank",
      peer.value()));
}

std::string NcclSymmetricMemory::ToString() const {
  absl::MutexLock lock(comm_state_->mutex);
  return absl::StrFormat(
      "NcclSymmetricMemory(comm=%p, win=%p, ptr=%p, size=%ld)",
      comm_state_->comm, win_, addr_.opaque(), addr_.size());
}

NcclSymmetricMemory::PackedKernelArg NcclSymmetricMemory::PackKernelArg()
    const {
  return win_;
}

}  // namespace xla::gpu
