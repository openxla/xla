/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/gpu/collectives/gpu_clique.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/synchronization/mutex.h"
#include "xla/backends/gpu/collectives/cancellation_token.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/core/collectives/clique.h"
#include "xla/core/collectives/clique_id.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/runtime/device_id.h"
#include "xla/service/lockable.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"

namespace xla::gpu {

GpuClique::GpuClique(
    GpuCliqueKey key, std::optional<CliqueIds> ids,
    absl::btree_map<RankId, std::unique_ptr<Communicator>> communicators,
    bool peer_access_enabled, std::shared_ptr<CancellationToken> cancel,
    std::optional<GpuCliqueKey> parent_key)
    : Clique(std::move(communicators)),
      key_(key),
      ids_(ids),
      peer_access_enabled_(peer_access_enabled),
      cancel_(std::move(cancel)),
      parent_key_(std::move(parent_key)) {}

std::optional<GpuDeviceCommunicator*> GpuClique::device_comm(
    RankId rank, const GpuDeviceCommunicator::Requirements& reqs) const {
  absl::MutexLock lock(mu_);
  if (auto it = device_communicators_.find(std::make_pair(rank, reqs));
      it != device_communicators_.end()) {
    return it->second.get();
  }
  return std::nullopt;
}

absl::Status GpuClique::AddDeviceComm(
    RankId rank, GpuDeviceCommunicator::Requirements reqs,
    std::unique_ptr<GpuDeviceCommunicator> communicator) {
  absl::MutexLock lock(mu_);
  auto emplaced = device_communicators_.emplace(std::make_pair(rank, reqs),
                                                std::move(communicator));
  if (!emplaced.second) {
    return InvalidArgument(
        "Rank %v and requrements %v already exists in clique", rank, reqs);
  }
  return absl::OkStatus();
}

std::string GpuClique::DebugString() const {
  std::string out = absl::StrFormat(
      "key: %v; fingerprint(id): %d; size: %d; communicators: ", key_,
      ids_.has_value() ? ids_->fingerprint() : 0, num_communicators());
  int32_t cnt = 0;
  ForEachComm([&](RankId rank, Communicator* comm) {
    if (cnt++) {
      absl::StrAppend(&out, ", ");
    }
    absl::StrAppendFormat(&out, "[rank=%d, comm=%p]", rank.value(), comm);
  });
  return out;
}

absl::Status GpuClique::HealthCheck() const {
  absl::MutexLock lock(health_check_abort_mu_);
  if (IsCancelled()) {
    return FailedPrecondition("GpuClique %v was cancelled", key_);
  }
  absl::Status health_check = absl::OkStatus();
  ForEachComm([this, &health_check](RankId rank, Communicator* comm) {
    if (IsCancelled()) {
      return;
    }
    if (auto s = comm->HealthCheck(); !s.ok() && !IsCancelled()) {
      LOG(ERROR) << "GPU communicator error (rank " << rank << "): " << s;
      if (health_check.ok()) {
        health_check = std::move(s);  // return first error
      }
    }
  });
  if (IsCancelled()) {
    return FailedPrecondition("GpuClique %v was cancelled", key_);
  }
  return health_check;
}

absl::Status GpuClique::Abort() {
  VLOG(1) << "Aborting GpuClique " << key();
  // Cancel before taking `health_check_abort_mu_` so an in-flight
  // HealthCheck() waiting on cancellation can return and release the mutex.
  Cancel();
  absl::MutexLock lock(health_check_abort_mu_);
  if (aborted_) {
    return abort_status_;
  }
  std::unique_ptr<tsl::TiedAny> pre_abort_to_destroy;
  {
    absl::MutexLock mu_lock(mu_);
    pre_abort_to_destroy = std::move(pre_abort_tied_);
  }
  // Destroy pre-abort tied objects (e.g. CommandBufferThunk::CliqueState owning
  // captured CUDA graphs holding NCCL localPersistentRefs) strictly outside
  // `mu_` to preserve DeviceState::mutex -> GpuClique::mu_ lock order and
  // prevent ncclCommAbort() -> commDestroySync() from waiting forever on
  // comm->localPersistentRefs != 0. Regular `tied_any_` stays intact until
  // `~GpuClique()` so VMM and symmetric-memory teardown never runs on live
  // communicators before `comm->Abort()`.
  pre_abort_to_destroy.reset();
  absl::Status result = absl::OkStatus();
  auto abort_comm = [this](RankId rank, Communicator* comm) {
    absl::Status s = comm->Abort();
    if (!s.ok()) {
      LOG(ERROR) << "Error aborting GPU communicator (rank " << rank
                 << ") for clique " << key() << ": " << s;
    }
    return s;
  };
  if (num_communicators() <= 1) {
    ForEachComm([&](RankId rank, Communicator* comm) {
      if (absl::Status s = abort_comm(rank, comm); !s.ok() && result.ok()) {
        result = std::move(s);
      }
    });
  } else {
    // Abort all local communicators concurrently so one communicator's abort
    // cannot stall behind a pending collective on another local GPU.
    absl::Mutex result_mu;
    std::vector<std::unique_ptr<tsl::Thread>> threads;
    threads.reserve(num_communicators());
    ForEachComm([&abort_comm, &result, &result_mu, &threads](
                    RankId rank, Communicator* comm) {
      threads.push_back(absl::WrapUnique(tsl::Env::Default()->StartThread(
          tsl::ThreadOptions(), "abort_comm",
          [&abort_comm, &result, &result_mu, rank, comm]() {
            if (absl::Status s = abort_comm(rank, comm); !s.ok()) {
              absl::MutexLock result_lock(result_mu);
              if (result.ok()) {
                result = std::move(s);
              }
            }
          })));
    });
  }  // threads join before `result_mu` and `health_check_abort_mu_` release.
  aborted_ = true;
  abort_status_ = result;
  return result;
}

void GpuClique::Cancel() {
  VLOG(1) << "Cancel GpuClique " << key();
  cancel_->Cancel();
}

bool GpuClique::IsCancelled() const { return cancel_->IsCancelled(); }

void GpuClique::ReleaseSymmetricMemory(LocalDeviceId device_id,
                                       se::DeviceAddressBase addr) {
  ForEachComm([&](RankId rank, Communicator* comm) {
    auto* gpu_comm = dynamic_cast<GpuCommunicator*>(comm);
    if (gpu_comm == nullptr) {
      return;
    }
    se::StreamExecutor* executor = gpu_comm->stream_executor();
    if (executor != nullptr &&
        executor->device_ordinal() == device_id.value()) {
      gpu_comm->ReleaseSymmetricMemory(addr);
    }
  });
}

std::string GpuClique::LockableName::ToString(const GpuClique& clique) {
  return absl::StrFormat("lockable clique %v", clique.key());
}

LockableGpuClique::LockableGpuClique(
    GpuCliqueKey clique_key, std::optional<CliqueIds> clique_ids,
    absl::btree_map<RankId, std::unique_ptr<Communicator>> communicators,
    bool peer_access_enabled, std::shared_ptr<CancellationToken> cancel,
    std::optional<GpuCliqueKey> parent_key)
    : Lockable(std::move(clique_key), clique_ids, std::move(communicators),
               peer_access_enabled, std::move(cancel), std::move(parent_key)) {}

absl::Status LockableGpuClique::HealthCheck() const {
  return value().HealthCheck();
}

absl::Status LockableGpuClique::Abort() { return mutable_value().Abort(); }

void LockableGpuClique::Cancel() { mutable_value().Cancel(); }

bool LockableGpuClique::IsCancelled() const { return value().IsCancelled(); }

bool LockableGpuClique::IsParentSupersetOf(
    const GpuCliqueKey& clique_key) const {
  const std::optional<GpuCliqueKey>& parent_key = this->value().parent_key();
  if (!parent_key.has_value()) {
    return false;
  }
  return clique_key.IsSubsetOf(*parent_key);
}

std::string LockableGpuClique::DebugString() const {
  return absl::StrFormat("LockableGpuClique: %s", value().DebugString());
}

}  // namespace xla::gpu
