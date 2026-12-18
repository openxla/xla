/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/backends/gpu/runtime/all_to_all_thunk.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_clique_rendezvous.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_execution.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/collective_thunk.pb.h"
#include "xla/backends/gpu/runtime/event_pool.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/runtime/object_pool.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/device_assignment.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

AllToAllConfig GetAllToAllConfig(const HloAllToAllInstruction* instr) {
  AllToAllConfig config;
  config.config = GetCollectiveConfig(instr, std::nullopt);
  config.has_split_dimension = instr->split_dimension().has_value();
  constexpr absl::string_view kSkipSelfCopyAttr =
      "_xla_gpu_all_to_all_skip_self_copy";
  config.skip_self_copy =
      instr->get_frontend_attribute(kSkipSelfCopyAttr) == "true";
  if (!config.skip_self_copy && instr->parent() != nullptr) {
    // Propagate from `async-start` callers. When an async chain crosses a loop
    // or parameter boundary, `async-update` and `async-done` also appear in
    // `caller_instructions()`; ignore those paired ops and require at least one
    // `async-start` caller with every `async-start` carrying the attribute so
    // an unannotated call site never silently skips its copy.
    const auto callers = instr->parent()->caller_instructions();
    bool seen_async_start = false;
    bool all_valid = !callers.empty();
    for (const HloInstruction* caller : callers) {
      if (caller->opcode() == HloOpcode::kAsyncStart) {
        seen_async_start = true;
        if (caller->get_frontend_attribute(kSkipSelfCopyAttr) != "true") {
          all_valid = false;
          break;
        }
      } else if (caller->opcode() != HloOpcode::kAsyncUpdate &&
                 caller->opcode() != HloOpcode::kAsyncDone) {
        all_valid = false;
        break;
      }
    }
    if (all_valid && seen_async_start) {
      config.skip_self_copy = true;
    }
  }
  return config;
}

bool BuffersOverlap(const se::DeviceAddressBase& a,
                    const se::DeviceAddressBase& b) {
  if (a.size() == 0 || b.size() == 0) {
    return false;
  }
  const uintptr_t a_start = reinterpret_cast<uintptr_t>(a.opaque());
  const uintptr_t b_start = reinterpret_cast<uintptr_t>(b.opaque());
  if (a_start <= b_start) {
    return b_start - a_start < a.size();
  }
  return a_start - b_start < b.size();
}

// Event/future bundle exchanged once per local P2P AllToAll execution via
// GpuCliqueRendezvous. Mirrors CollectivePermuteThunk::RunPeerAccessPermute,
// giving each (sender -> receiver) pair its own completion event so receivers
// never reuse a shared CUDA event or serialize on a second global rendezvous.
struct PeerAllToAllEvents {
  // Error status from pre-rendezvous setup so a single-rank failure can still
  // join `GpuCliqueRendezvous::Join` and unblock all peers instead of hanging.
  absl::Status ready_status = absl::OkStatus();
  // Pool-borrowed event recorded on this rank's stream before copies begin.
  // Present iff `ready_status.ok()`.
  std::optional<EventPool::Event> ready;
  // Live destination base addresses contributed by this rank (`size == 1` when
  // `has_split_dimension`, `size == num_ranks` otherwise). Exchanged on every
  // execution inside `GpuCliqueRendezvous::Join` so relocated allocations
  // never observe stale cached peer pointers.
  absl::InlinedVector<uint64_t, 8> local_dst_ptrs;
  // Indexed by target peer rank: resolves once sender->target copy is queued
  // and its completion event has been recorded on the peer copy stream.
  std::vector<std::optional<Future<EventPool::Event>>> sent_to_peer;
};

// Per-device pool of leased auxiliary CUDA streams so remote P2P MemcpyD2D
// pushes across peers can execute concurrently on separate hardware copy
// engines without per-step stream creation overhead or aliasing across
// concurrent `AllToAllThunk` executions.
class AllToAllPeerStreamPool : public se::StreamExecutor::Resource,
                               ObjectPool<std::unique_ptr<se::Stream>> {
  using Base = ObjectPool<std::unique_ptr<se::Stream>>;

 public:
  using Stream = Base::BorrowedObject;

  explicit AllToAllPeerStreamPool(se::StreamExecutor* executor)
      : Base([executor] {
          return executor->CreateStream(se::StreamPriority::Highest);
        }) {}

  absl::StatusOr<Stream> GetOrCreateStream() { return GetOrCreate(); }
};

absl::Status RunPeerMemCpyAllToAll(bool has_split_dimension,
                                   bool skip_self_copy,
                                   std::vector<DeviceBufferPair>& buffers,
                                   se::Stream& stream, int32_t num_ranks,
                                   const GpuCliqueKey& clique_key,
                                   RankId rank) {
  if (buffers.empty()) {
    return absl::OkStatus();
  }
  const int rank_val = rank.value();
  TF_RET_CHECK(rank_val >= 0 && rank_val < num_ranks);

  size_t chunk_element_count = 0;
  if (has_split_dimension) {
    TF_RET_CHECK(buffers.size() == 1);
    TF_RET_CHECK(buffers[0].element_count % num_ranks == 0)
        << "Buffer was not an exact multiple of the number of participants.";
    chunk_element_count = buffers[0].element_count / num_ranks;
  } else {
    TF_RET_CHECK(static_cast<int32_t>(buffers.size()) == num_ranks)
        << "Number of inputs didn't match the number of participants.";
  }

  auto local_self_copy = [&]() -> absl::Status {
    if (has_split_dimension) {
      const DeviceBufferPair& buf = buffers[0];
      se::DeviceAddressBase send_slice = GpuCollectives::Slice(
          buf.source_buffer, buf.element_type,
          static_cast<size_t>(rank_val) * chunk_element_count,
          chunk_element_count);
      se::DeviceAddressBase dst_slice = GpuCollectives::Slice(
          buf.destination_buffer, buf.element_type,
          static_cast<size_t>(rank_val) * chunk_element_count,
          chunk_element_count);
      if (send_slice.size() > 0 &&
          !(send_slice.opaque() == dst_slice.opaque() &&
            send_slice.size() == dst_slice.size())) {
        if (BuffersOverlap(send_slice, dst_slice)) {
          return absl::InvalidArgumentError(
              "P2P memcpy AllToAll does not support partially overlapping "
              "source and destination buffers for local self-copy.");
        }
        ABSL_RETURN_IF_ERROR(
            stream.MemcpyD2D(&dst_slice, send_slice, send_slice.size()));
      }
    } else {
      const DeviceBufferPair& buf = buffers[rank_val];
      se::DeviceAddressBase dst = buf.destination_buffer;
      if (buf.source_buffer.size() > 0 &&
          !(buf.source_buffer.opaque() == dst.opaque() &&
            buf.source_buffer.size() == dst.size())) {
        if (BuffersOverlap(buf.source_buffer, dst)) {
          return absl::InvalidArgumentError(
              "P2P memcpy AllToAll does not support partially overlapping "
              "source and destination buffers for local self-copy.");
        }
        ABSL_RETURN_IF_ERROR(stream.MemcpyD2D(&dst, buf.source_buffer,
                                              buf.source_buffer.size()));
      }
    }
    return absl::OkStatus();
  };

  if (num_ranks == 1) {
    return skip_self_copy ? absl::OkStatus() : local_self_copy();
  }

  auto check_no_src_dst_overlap = [&]() -> absl::Status {
    if (has_split_dimension) {
      const DeviceBufferPair& buf = buffers[0];
      if (BuffersOverlap(buf.source_buffer, buf.destination_buffer)) {
        return absl::InvalidArgumentError(
            "P2P memcpy AllToAll does not support overlapping source and "
            "destination buffers when num_ranks > 1.");
      }
      return absl::OkStatus();
    }
    for (int i = 0; i < num_ranks; ++i) {
      if (skip_self_copy && i == rank_val) {
        continue;
      }
      for (int j = 0; j < num_ranks; ++j) {
        if (i == rank_val && j == rank_val &&
            buffers[i].source_buffer.opaque() ==
                buffers[j].destination_buffer.opaque() &&
            buffers[i].source_buffer.size() ==
                buffers[j].destination_buffer.size()) {
          continue;
        }
        if (BuffersOverlap(buffers[i].source_buffer,
                           buffers[j].destination_buffer)) {
          return absl::InvalidArgumentError(
              "P2P memcpy AllToAll does not support overlapping source and "
              "destination buffers across peer ranks.");
        }
      }
    }
    return absl::OkStatus();
  };

  se::StreamExecutor* executor = stream.parent();
  auto* pool = executor->GetOrConstructResource<EventPool>(executor);
  auto* peer_stream_pool =
      executor->GetOrConstructResource<AllToAllPeerStreamPool>(executor);

  // Record setup errors inside `ready_status` instead of returning before
  // `GpuCliqueRendezvous::Join` so peer ranks cannot hang waiting inside the
  // barrier on a single-rank failure.
  absl::Status ready_status = check_no_src_dst_overlap();
  std::optional<EventPool::Event> ready;
  se::Event* ready_raw = nullptr;
  if (ready_status.ok()) {
    absl::StatusOr<EventPool::Event> ready_or = pool->GetOrCreateEvent();
    if (!ready_or.ok()) {
      ready_status = ready_or.status();
    } else {
      ready.emplace(std::move(*ready_or));
      ready_raw = (*ready)->get();
      ready_status = stream.RecordEvent(ready_raw);
    }
  }

  // Issue the purely local self-copy on `stream` immediately so local DMA runs
  // while CPU threads join the rendezvous (skipped when the caller guarantees
  // the diagonal slot is never read downstream).
  if (ready_status.ok() && !skip_self_copy) {
    ready_status = local_self_copy();
  }

  absl::InlinedVector<uint64_t, 8> local_dst_ptrs;
  if (has_split_dimension) {
    local_dst_ptrs.push_back(
        reinterpret_cast<uint64_t>(buffers[0].destination_buffer.opaque()));
  } else {
    local_dst_ptrs.reserve(num_ranks);
    for (int i = 0; i < num_ranks; ++i) {
      local_dst_ptrs.push_back(
          reinterpret_cast<uint64_t>(buffers[i].destination_buffer.opaque()));
    }
  }

  std::vector<std::optional<Promise<EventPool::Event>>> done_promises(
      num_ranks);
  std::vector<std::optional<Future<EventPool::Event>>> sent_futures(num_ranks);
  for (int p = 0; p < num_ranks; ++p) {
    if (p == rank_val) {
      continue;
    }
    auto [promise, future] = MakePromise<EventPool::Event>();
    done_promises[p].emplace(std::move(promise));
    sent_futures[p].emplace(std::move(future));
  }

  PeerAllToAllEvents my_events{ready_status, std::move(ready),
                               std::move(local_dst_ptrs),
                               std::move(sent_futures)};
  ABSL_ASSIGN_OR_RETURN(
      auto rendezvous,
      GpuCliqueRendezvous::Join(clique_key, rank, std::move(my_events)));

  // Guarantee peers waiting on `sent_to_peer[p].Await()` never hang on error.
  absl::InlinedVector<bool, 8> fulfilled(num_ranks, false);
  absl::Status abort_status = absl::OkStatus();
  auto fail_unfulfilled_promises = [&]() {
    absl::Status err =
        abort_status.ok()
            ? absl::InternalError("AllToAll P2P memcpy exited unexpectedly")
            : abort_status;
    for (int p = 0; p < num_ranks; ++p) {
      if (p != rank_val && !fulfilled[p]) {
        done_promises[p]->Set(err);
        fulfilled[p] = true;
      }
    }
  };
  auto cleanup_promises =
      absl::MakeCleanup([&]() { fail_unfulfilled_promises(); });

  if (!ready_status.ok()) {
    abort_status = ready_status;
    return abort_status;
  }

  // Validate every peer's rendezvous payload before leasing copy streams or
  // dispatching any cross-GPU DMA so a pre-rendezvous failure on one rank
  // never causes a partial `MemcpyD2D` write into another rank's buffer.
  const size_t expected_dst_ptr_count =
      has_split_dimension ? 1 : static_cast<size_t>(num_ranks);
  for (int offset = 1; offset < num_ranks; ++offset) {
    const int peer = (rank_val + offset) % num_ranks;
    auto peer_events_or = rendezvous->at<PeerAllToAllEvents>(RankId(peer));
    if (!peer_events_or.ok()) {
      abort_status = peer_events_or.status();
      return abort_status;
    }
    const PeerAllToAllEvents& peer_events = *peer_events_or;
    if (!peer_events.ready_status.ok()) {
      abort_status = peer_events.ready_status;
      return abort_status;
    }
    if (!peer_events.ready.has_value()) {
      abort_status = absl::InternalError("Missing peer ready event");
      return abort_status;
    }
    if (peer_events.local_dst_ptrs.size() != expected_dst_ptr_count) {
      abort_status = absl::InternalError(
          has_split_dimension
              ? "Unexpected peer destination pointer count for split AllToAll"
              : "Unexpected peer destination pointer count for tuple AllToAll");
      return abort_status;
    }
  }

  absl::InlinedVector<AllToAllPeerStreamPool::Stream, 8> copy_streams;
  copy_streams.reserve(num_ranks - 1);
  for (int offset = 1; offset < num_ranks; ++offset) {
    absl::StatusOr<AllToAllPeerStreamPool::Stream> leased =
        peer_stream_pool->GetOrCreateStream();
    if (!leased.ok()) {
      abort_status = leased.status();
      break;
    }
    copy_streams.push_back(std::move(*leased));
  }

  // Dispatch remote P2P copies in ring-shifted order `peer = (rank + offset) %
  // N` onto separate leased auxiliary CUDA copy streams so:
  //   (a) there is zero 4-to-1 NVLink RX incast at each step,
  //   (b) transfers across peers execute concurrently on distinct copy engines,
  //   (c) a slow peer does not head-of-line block transfers to ready peers.
  if (abort_status.ok()) {
    for (int offset = 1; offset < num_ranks; ++offset) {
      const int peer = (rank_val + offset) % num_ranks;
      se::Stream* cs = copy_streams[offset - 1]->get();
      const PeerAllToAllEvents& peer_events =
          *rendezvous->at<PeerAllToAllEvents>(RankId(peer));

      if (absl::Status st = cs->WaitFor(ready_raw); !st.ok()) {
        abort_status = st;
        break;
      }
      if (absl::Status st = cs->WaitFor((*peer_events.ready)->get());
          !st.ok()) {
        abort_status = st;
        break;
      }

      se::DeviceAddressBase send_slice;
      uint64_t dst_ptr = 0;
      if (has_split_dimension) {
        const DeviceBufferPair& buf = buffers[0];
        send_slice = GpuCollectives::Slice(
            buf.source_buffer, buf.element_type,
            static_cast<size_t>(peer) * chunk_element_count,
            chunk_element_count);
        se::DeviceAddressBase peer_dst_base(
            reinterpret_cast<void*>(peer_events.local_dst_ptrs[0]),
            buf.destination_buffer.size());
        dst_ptr = reinterpret_cast<uint64_t>(
            GpuCollectives::Slice(
                peer_dst_base, buf.element_type,
                static_cast<size_t>(rank_val) * chunk_element_count,
                chunk_element_count)
                .opaque());
      } else {
        send_slice = buffers[peer].source_buffer;
        dst_ptr = peer_events.local_dst_ptrs[rank_val];
      }
      se::DeviceAddressBase dst_addr(reinterpret_cast<void*>(dst_ptr),
                                     send_slice.size());
      if (send_slice.size() > 0) {
        if (absl::Status st =
                cs->MemcpyD2D(&dst_addr, send_slice, send_slice.size());
            !st.ok()) {
          abort_status = st;
          break;
        }
      }

      auto done_or = pool->GetOrCreateEvent();
      if (!done_or.ok()) {
        abort_status = done_or.status();
        if (send_slice.size() > 0) {
          (void)cs->BlockHostUntilDone();
        }
        break;
      }
      EventPool::Event done = std::move(*done_or);
      se::Event* done_raw = done->get();
      if (absl::Status st = cs->RecordEvent(done_raw); !st.ok()) {
        abort_status = st;
        if (send_slice.size() > 0) {
          (void)cs->BlockHostUntilDone();
        }
        break;
      }
      // WAR barrier: prevent `stream` from overwriting `source_buffer` before
      // this auxiliary copy stream finishes reading `send_slice`.
      if (absl::Status st = stream.WaitFor(done_raw); !st.ok()) {
        abort_status = st;
        if (send_slice.size() > 0) {
          (void)cs->BlockHostUntilDone();
        }
        break;
      }
      done_promises[peer]->Set(std::move(done));
      fulfilled[peer] = true;
    }
  }

  // Publish failure to all peers that have not yet received a completion event
  // BEFORE draining incoming peer futures so neither side can hang on a late
  // stream/event error and all in-flight remote copies into our buffer are
  // synchronized onto `stream` prior to returning.
  if (!abort_status.ok()) {
    fail_unfulfilled_promises();
  }

  // RAW barrier: ensure all remote ranks' writes into our destination buffer
  // complete before downstream ops on `stream` consume it.
  absl::Status first_raw_error = absl::OkStatus();
  for (int offset = 1; offset < num_ranks; ++offset) {
    const int source = (rank_val + num_ranks - offset) % num_ranks;
    auto source_events_or = rendezvous->at<PeerAllToAllEvents>(RankId(source));
    if (!source_events_or.ok()) {
      if (first_raw_error.ok()) {
        first_raw_error = source_events_or.status();
      }
      continue;
    }
    const PeerAllToAllEvents& source_events = *source_events_or;
    if (static_cast<size_t>(rank_val) >= source_events.sent_to_peer.size() ||
        !source_events.sent_to_peer[rank_val].has_value()) {
      if (first_raw_error.ok()) {
        first_raw_error = absl::InternalError("Missing peer completion future");
      }
      continue;
    }
    const absl::StatusOr<EventPool::Event>& recv_done =
        source_events.sent_to_peer[rank_val]->Await();
    if (!recv_done.ok()) {
      if (first_raw_error.ok()) {
        first_raw_error = recv_done.status();
      }
      continue;
    }
    if (absl::Status st = stream.WaitFor((*recv_done)->get());
        !st.ok() && first_raw_error.ok()) {
      first_raw_error = st;
    }
  }

  ABSL_RETURN_IF_ERROR(abort_status);
  return first_raw_error;
}

struct AllToAllSendRecvBuffers {
  absl::InlinedVector<se::DeviceAddressBase, 4> send;
  absl::InlinedVector<se::DeviceAddressBase, 4> recv;
  size_t count;
};

absl::StatusOr<AllToAllSendRecvBuffers> BuildAllToAllSendRecvBuffers(
    bool has_split_dimension, absl::Span<const DeviceBufferPair> buffers,
    int32_t num_ranks) {
  AllToAllSendRecvBuffers result;
  if (has_split_dimension) {
    PrimitiveType element_type = buffers[0].element_type;
    int64_t element_count = buffers[0].element_count;
    TF_RET_CHECK(element_count % num_ranks == 0)
        << "Buffer element count must be an exact multiple of the number of "
           "participants";
    result.count = element_count / num_ranks;
    for (const DeviceBufferPair& buffer : buffers) {
      for (int peer = 0; peer < num_ranks; ++peer) {
        result.send.push_back(
            GpuCollectives::Slice(buffer.source_buffer, element_type,
                                  peer * result.count, result.count));
        result.recv.push_back(
            GpuCollectives::Slice(buffer.destination_buffer, element_type,
                                  peer * result.count, result.count));
      }
    }
  } else {
    result.count = buffers[0].element_count;
    for (const DeviceBufferPair& buffer : buffers) {
      result.send.push_back(buffer.source_buffer);
      result.recv.push_back(buffer.destination_buffer);
    }
  }
  return result;
}

}  // namespace

// `devices_per_host` is kept in both constructors for external caller
// signature compatibility; local P2P gating uses `clique_key.is_local()` and
// `local_device_count`.
AllToAllThunk::AllToAllThunk(ThunkInfo thunk_info, const AllToAllConfig& config,
                             std::vector<CollectiveThunk::Buffer> buffers,
                             bool p2p_memcpy_enabled, int /*devices_per_host*/,
                             CommunicationId communication_id)
    : CollectiveThunk(Thunk::kAllToAll, thunk_info, std::move(buffers),
                      communication_id),
      config_(config),
      p2p_memcpy_enabled_(p2p_memcpy_enabled) {
  CHECK_EQ(config_.config.operand_element_type.size(), this->buffers().size());
}

AllToAllThunk::AllToAllThunk(ThunkInfo thunk_info,
                             const HloAllToAllInstruction* instr,
                             std::vector<CollectiveThunk::Buffer> buffers,
                             bool p2p_memcpy_enabled, int /*devices_per_host*/,
                             CommunicationId communication_id)
    : CollectiveThunk(Thunk::kAllToAll, thunk_info, std::move(buffers),
                      communication_id),
      config_(GetAllToAllConfig(instr)),
      p2p_memcpy_enabled_(p2p_memcpy_enabled) {
  CHECK_EQ(config_.config.operand_element_type.size(), this->buffers().size());
}

/*static*/ absl::Status AllToAllThunk::CheckImplementable(
    const HloAllToAllInstruction* instr, int64_t replica_count,
    int64_t partition_count) {
  auto status = [&instr]() -> absl::Status {
    std::optional<uint64_t> split_dim = instr->split_dimension();
    for (HloInstruction* operand : instr->operands()) {
      Shape shape = operand->shape();
      ABSL_RETURN_IF_ERROR(IsValidOperand(shape, Thunk::kAllToAll));
      if (split_dim &&
          !ShapeUtil::IsEffectivelyMostMajorDimension(shape, *split_dim)) {
        return absl::UnimplementedError(absl::Substitute(
            "all-to-all split dim $0 is not the most major in input shape $1",
            *split_dim, shape.ToString(/*print_layout=*/true)));
      }
    }
    return absl::OkStatus();
  };
  return AddOpDescription<AllToAllThunk>(status(), instr, replica_count,
                                         partition_count);
}

/*static*/ CollectiveOpGroupMode AllToAllThunk::GetGroupMode(
    const HloAllToAllInstruction* instr) {
  return GetAllToAllConfig(instr).config.group_mode;
}

bool AllToAllThunk::ShouldUseP2pMemcpy(int local_device_count,
                                       const DeviceAssignment* device_assn,
                                       const GpuCliqueKey& clique_key) const {
  return p2p_memcpy_enabled_ && local_device_count > 0 &&
         clique_key.is_local() &&
         IsAllReplicasLocal(local_device_count, config_.config.replica_groups,
                            config_.config.group_mode, device_assn);
}

bool AllToAllThunk::RequiresRendezvousForCall(
    const ExecuteParams& params, const GpuCliqueKey& clique_key) const {
  if (params.is_recording_command_buffer ||
      params.is_warming_up_command_buffer ||
      params.collective_params == nullptr) {
    return true;
  }
  return !ShouldUseP2pMemcpy(params.collective_params->local_device_count,
                             params.collective_params->device_assn, clique_key);
}

absl::Status AllToAllThunk::Initialize(const InitializeParams& params) {
  CHECK_GT(params.local_device_count, 0);
  XLA_VLOG_DEVICE(5, params.executor->device_ordinal())
      << "Local device count : " << params.local_device_count;

  if (!p2p_memcpy_enabled_ || buffers().empty() ||
      params.collective_params == nullptr ||
      params.collective_cliques == nullptr) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(*params.collective_params, config().replica_groups,
                      config().group_mode, communication_id()));
  if (!ShouldUseP2pMemcpy(params.local_device_count,
                          params.collective_params->device_assn, clique_key)) {
    return absl::OkStatus();
  }
  ABSL_ASSIGN_OR_RETURN(
      Communicator * comm,
      params.collective_cliques->GetComm(
          clique_key, params.collective_params->global_device_id));
  ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm->NumRanks());
  if (config_.has_split_dimension) {
    TF_RET_CHECK(buffers().size() == 1);
    TF_RET_CHECK(buffers()[0].element_count % num_ranks == 0)
        << "Buffer was not an exact multiple of the number of participants.";
  } else {
    TF_RET_CHECK(static_cast<int32_t>(buffers().size()) == num_ranks)
        << "Number of inputs didn't match the number of participants.";
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> AllToAllThunk::SupportsLaunchCompletion(
    const ExecuteParams& params) const {
  // Split CollectiveGroupThunk groups only on rank-uniform conditions; tuple
  // all-to-all pointer contiguity can vary across ranks and cause group
  // boundary mismatches. RMA/Copy-Engine collectives do not record launch
  // events.
  if (buffers().empty() || !config_.has_split_dimension ||
      buffers().size() != 1 || buffers()[0].IsRMA() ||
      buffers()[0].element_count == 0) {
    return false;
  }
  ABSL_ASSIGN_OR_RETURN(GpuCliqueKey clique_key, GetCliqueKey(params));
  if (!params.is_recording_command_buffer &&
      !params.is_warming_up_command_buffer &&
      ShouldUseP2pMemcpy(params.collective_params->local_device_count,
                         params.collective_params->device_assn, clique_key)) {
    return false;
  }
  ABSL_ASSIGN_OR_RETURN(
      Communicator * comm,
      params.collective_cliques->GetComm(
          clique_key, params.collective_params->global_device_id));
  auto* gpu_comm = absl::down_cast<GpuCommunicator*>(comm);
  ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm->NumRanks());
  if (num_ranks <= 1 || buffers()[0].element_count % num_ranks != 0) {
    return false;
  }
  return gpu_comm->SupportsLaunchCompletion();
}

absl::Status AllToAllThunk::RunCollective(const ExecuteParams& params,
                                          const GpuCliqueKey& clique_key,
                                          se::Stream& stream,
                                          Communicator& comm) {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<DeviceBufferPair> device_buffers,
      ConvertToDeviceBuffers(params.buffer_allocations, buffers(),
                             config_.config.operand_element_type));

  // Skip the P2P memcpy path during command-buffer warmup and stream capture
  // (stream capture does not support cross-device CUDA events or auxiliary copy
  // streams, and warmup must exercise the same NCCL path that will later be
  // captured).
  if (!params.is_recording_command_buffer &&
      !params.is_warming_up_command_buffer &&
      ShouldUseP2pMemcpy(params.collective_params->local_device_count,
                         params.collective_params->device_assn, clique_key)) {
    std::optional<RankId> rank =
        clique_key.rank(params.collective_params->global_device_id);
    TF_RET_CHECK(rank.has_value());
    ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm.NumRanks());
    return RunPeerMemCpyAllToAll(config_.has_split_dimension,
                                 config_.skip_self_copy, device_buffers, stream,
                                 num_ranks, clique_key, *rank);
  }
  return xla::gpu::RunAllToAll(
      config_.has_split_dimension, device_buffers, stream, comm,
      [&] { return params.TakeLaunchEvent(this, &stream); });
}

absl::StatusOr<std::unique_ptr<AllToAllThunk>> AllToAllThunk::FromProto(
    ThunkInfo thunk_info, const AllToAllThunkProto& thunk_proto,
    absl::Span<const BufferAllocation> buffer_allocations,
    int devices_per_host) {
  std::vector<CollectiveThunk::Buffer> buffers;
  buffers.reserve(thunk_proto.buffers_size());
  for (const CollectiveBufferProto& proto : thunk_proto.buffers()) {
    ABSL_ASSIGN_OR_RETURN(
        CollectiveThunk::Buffer buffer,
        CollectiveThunk::Buffer::FromProto(proto, buffer_allocations));
    buffers.push_back(buffer);
  }

  CollectiveConfig config =
      CollectiveConfig::FromProto(thunk_proto.collective_config());

  return std::make_unique<AllToAllThunk>(
      std::move(thunk_info),
      AllToAllConfig{config, thunk_proto.has_split_dimension(),
                     thunk_proto.skip_self_copy()},
      buffers, thunk_proto.p2p_memcpy_enabled(), devices_per_host,
      CommunicationId(thunk_proto.communication_id()));
}

absl::StatusOr<ThunkProto> AllToAllThunk::ToProto() const {
  ThunkProto proto;
  *proto.mutable_thunk_info() = thunk_info().ToProto();

  AllToAllThunkProto* thunk_proto = proto.mutable_all_to_all_thunk();

  for (const Buffer& buffer : buffers()) {
    ABSL_ASSIGN_OR_RETURN(*thunk_proto->add_buffers(), buffer.ToProto());
  }

  *thunk_proto->mutable_collective_config() = config_.config.ToProto();

  thunk_proto->set_has_split_dimension(has_split_dimension());
  thunk_proto->set_p2p_memcpy_enabled(p2p_memcpy_enabled_);
  thunk_proto->set_skip_self_copy(skip_self_copy());
  thunk_proto->set_communication_id(communication_id().value());

  return proto;
}

absl::Status RunAllToAll(
    bool has_split_dimension, std::vector<DeviceBufferPair>& buffers,
    se::Stream& stream, Communicator& comm,
    absl::FunctionRef<absl::StatusOr<se::Event*>()> take_launch_event) {
  int device_ordinal = stream.parent()->device_ordinal();
  XLA_VLOG_DEVICE(3, device_ordinal)
      << "Performing all-to-all, has_split_dimension: " << has_split_dimension;

  ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm.NumRanks());

  PrimitiveType element_type = buffers[0].element_type;
  int64_t element_count = buffers[0].element_count;

  // All buffers must have the same element type and count.
  bool all_buffers_match = absl::c_all_of(buffers, [&](const auto& buffer) {
    return buffer.element_type == element_type &&
           buffer.element_count == element_count;
  });

  if (!all_buffers_match) {
    return InvalidArgument(
        "All buffers must have the same element type and count");
  }

  // AllToAll can operate in two modes. Either it specifies a split dimension,
  // in which case inputs are split and outputs concatenated in that dimension
  // (here, we only support dimension 0), or it takes a list of inputs
  // and produces a tuple of outputs.
  ABSL_ASSIGN_OR_RETURN(
      AllToAllSendRecvBuffers send_recv,
      BuildAllToAllSendRecvBuffers(has_split_dimension, buffers, num_ranks));

  bool is_rma = absl::c_all_of(
      buffers, [](const DeviceBufferPair& buffer) { return buffer.IsRMA(); });

  auto* gpu_comm = absl::down_cast<GpuCommunicator*>(&comm);
  // An event without a launch that records it must not be taken.
  // RMA/Copy-Engine, single-rank, and zero-element collectives do not record
  // launch-completion events.
  se::Event* launch_event = nullptr;
  if (!is_rma && num_ranks > 1 && send_recv.count > 0 &&
      gpu_comm->AllToAllSupportsLaunchCompletion(send_recv.send,
                                                 send_recv.recv)) {
    ABSL_ASSIGN_OR_RETURN(launch_event, take_launch_event());
  }
  auto future = gpu_comm->GroupExecute([&]() -> absl::Status {
    return gpu_comm->LaunchAllToAll(
        std::move(send_recv.send), std::move(send_recv.recv), element_type,
        send_recv.count, GpuCollectives::On(stream, launch_event), is_rma);
  });
  ABSL_RETURN_IF_ERROR(future.Await());

  return absl::OkStatus();
}

}  // namespace gpu
}  // namespace xla
