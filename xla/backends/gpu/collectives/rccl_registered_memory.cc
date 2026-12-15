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

#include "xla/backends/gpu/collectives/rccl_registered_memory.h"

#include <memory>
#include <string>
#include <utility>

#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/synchronization/mutex.h"
#include "rocm/include/rccl/rccl.h"
#include "xla/backends/gpu/collectives/rccl_errors.h"
#include "xla/backends/gpu/collectives/rccl_types.h"
#include "xla/stream_executor/device_address.h"
#include "xla/util.h"

namespace xla::gpu {

RcclRegisteredMemory::RcclRegisteredMemory(
    std::shared_ptr<RcclCommState> comm, void* handle,
    stream_executor::DeviceAddressBase addr)
    : comm_(std::move(comm)), handle_(handle), addr_(addr) {}

absl::StatusOr<std::unique_ptr<RcclRegisteredMemory>>
RcclRegisteredMemory::Create(std::shared_ptr<RcclCommState> comm_state,
                             stream_executor::DeviceAddressBase addr) {
  void* handle = nullptr;
  {
    absl::MutexLock lock(comm_state->mutex);
    if (comm_state->comm == nullptr) {
      return absl::FailedPreconditionError(
          "RCCL communicator has been aborted or destroyed.");
    }
    VLOG(3) << absl::StrFormat(
        "Create RCCL registered memory on comm=%p from: ptr=%p; size=%ld",
        comm_state->comm, addr.opaque(), addr.size());
    XLA_RCCL_RETURN_IF_ERROR(ncclCommRegister(comm_state->comm, addr.opaque(),
                                              addr.size(), &handle));
  }
  return absl::WrapUnique(
      new RcclRegisteredMemory(std::move(comm_state), handle, addr));
}

RcclRegisteredMemory::~RcclRegisteredMemory() {
  // ToString() takes comm_->mutex, which is not reentrant.
  VLOG(3) << absl::StrFormat("Destroy %v", *this);
  // The communicator may have been aborted or destroyed while this
  // registration was still alive, which resets comm_->comm to nullptr.
  absl::MutexLock lock(comm_->mutex);
  if (comm_->comm == nullptr) {
    return;
  }
  XLA_RCCL_LOG_IF_ERROR(ncclCommDeregister(comm_->comm, handle_));
}

stream_executor::DeviceAddressBase RcclRegisteredMemory::addr() const {
  return addr_;
}

std::string RcclRegisteredMemory::ToString() const {
  ncclComm_t comm;
  {
    absl::MutexLock lock(comm_->mutex);
    comm = comm_->comm;
  }
  return absl::StrFormat(
      "RcclRegisteredMemory(comm=%p, handle=%p, ptr=%p, size=%ld)", comm,
      handle_, addr_.opaque(), addr_.size());
}

}  // namespace xla::gpu
