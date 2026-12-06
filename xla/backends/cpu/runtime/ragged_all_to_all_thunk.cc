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

#include "xla/backends/cpu/runtime/ragged_all_to_all_thunk.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/collectives/cpu_collectives.h"
#include "xla/backends/cpu/runtime/collective_thunk.h"
#include "xla/backends/cpu/runtime/ragged_all_to_all_plan.h"
#include "xla/core/collectives/communicator.h"
#include "xla/future.h"
#include "xla/layout_util.h"
#include "xla/service/collective_rendezvous.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

bool IsIndexType(PrimitiveType type) {
  return type == S32 || type == S64 || type == U32 || type == U64;
}

template <typename T>
T Read(const std::byte* buffer, size_t index) {
  T value;
  std::memcpy(&value, buffer + index * sizeof(T), sizeof(T));
  return value;
}

int64_t ReadIndex(se::DeviceAddressBase address, PrimitiveType type,
                  size_t index) {
  const auto* buffer = static_cast<const std::byte*>(address.opaque());
  switch (type) {
    case S32:
      return Read<int32_t>(buffer, index);
    case S64:
      return Read<int64_t>(buffer, index);
    case U32:
      return Read<uint32_t>(buffer, index);
    case U64: {
      const uint64_t value = Read<uint64_t>(buffer, index);
      return value <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())
                 ? static_cast<int64_t>(value)
                 : -1;
    }
    default:
      return -1;
  }
}

bool BuffersOverlap(const void* first, size_t first_size, const void* second,
                    size_t second_size) {
  const auto a = reinterpret_cast<uintptr_t>(first);
  const auto b = reinterpret_cast<uintptr_t>(second);
  return a <= b ? b - a < first_size : a - b < second_size;
}

absl::Status ToStatus(RaggedCopyError error) {
  switch (error) {
    case RaggedCopyError::kNone:
      return absl::OkStatus();
    case RaggedCopyError::kInvalidBuffer:
      return absl::InvalidArgumentError("Invalid ragged all-to-all buffers");
    case RaggedCopyError::kInvalidRange:
      return absl::InvalidArgumentError("Ragged all-to-all row range is invalid");
    case RaggedCopyError::kMismatchedCounts:
      return absl::InvalidArgumentError(
          "Ragged all-to-all send and receive sizes differ");
    case RaggedCopyError::kOverlappingOutput:
      return absl::InvalidArgumentError("Ragged all-to-all output regions overlap");
  }
  return absl::InternalError("Unknown ragged all-to-all copy status");
}

}  // namespace

absl::StatusOr<std::unique_ptr<RaggedAllToAllThunk>> RaggedAllToAllThunk::Create(
    Info info, OpParams op_params, OpBuffers op_buffers,
    OpResources op_resources) {
  if (op_buffers.source_buffers.size() != 6 ||
      op_buffers.source_shapes.size() != 6 ||
      op_buffers.destination_buffers.size() != 1 ||
      op_buffers.destination_shapes.size() != 1) {
    return absl::InvalidArgumentError("Expected six input buffers and one output");
  }
  const Shape& input = op_buffers.source_shapes[0];
  const Shape& initial = op_buffers.source_shapes[1];
  const Shape& destination = op_buffers.destination_shapes[0];
  if (!input.IsArray() || input.dimensions().empty() ||
      input.dimensions().size() != initial.dimensions().size() ||
      input.element_type() != initial.element_type() ||
      input.dimensions().subspan(1) != initial.dimensions().subspan(1) ||
      !ShapeUtil::Compatible(initial, destination)) {
    return absl::InvalidArgumentError("Incompatible ragged all-to-all row shapes");
  }
  for (const Shape* shape : {&input, &initial, &destination}) {
    if (!shape->IsStatic() || !shape->has_layout() ||
        !LayoutUtil::IsMonotonicWithDim0Major(shape->layout()) ||
        !shape->layout().tiles().empty() ||
        shape->layout().element_size_in_bits() != 0) {
      return absl::UnimplementedError(
          "CPU ragged all-to-all requires static, dense row-major buffers");
    }
  }
  const Shape& offsets = op_buffers.source_shapes[2];
  for (size_t i = 2; i < 6; ++i) {
    const Shape& index_shape = op_buffers.source_shapes[i];
    if (!index_shape.IsArray() || !index_shape.IsStatic() ||
        index_shape.dimensions().size() != 1 ||
        index_shape.dimensions() != offsets.dimensions() ||
        !IsIndexType(index_shape.element_type())) {
      return absl::UnimplementedError(
          "CPU ragged all-to-all requires 32-bit or 64-bit index vectors");
    }
  }
  return std::unique_ptr<RaggedAllToAllThunk>(new RaggedAllToAllThunk(
      CollectiveKind::kRaggedAllToAll, std::move(info), std::move(op_params),
      std::move(op_buffers), std::move(op_resources)));
}

tsl::AsyncValueRef<RaggedAllToAllThunk::ExecuteEvent>
RaggedAllToAllThunk::Execute(const ExecuteParams& params) {
  ABSL_ASSIGN_OR_RETURN(OpDeviceMemory data, GetOpDeviceMemory(params));
  for (size_t i = 0; i < data.source.size(); ++i) {
    const auto bytes = static_cast<uint64_t>(
        ShapeUtil::ByteSizeOfElements(source_shape(i)));
    if (data.source[i].size() < bytes) {
      return absl::InvalidArgumentError(
          "Ragged all-to-all input buffer is too small");
    }
  }
  const size_t output_bytes =
      ShapeUtil::ByteSizeOfElements(destination_shape(0));
  if (data.destination[0].size() < output_bytes) {
    return absl::InvalidArgumentError(
        "Ragged all-to-all output buffer is too small");
  }
  const size_t input_rows = source_shape(0).dimensions(0);
  const size_t output_rows = destination_shape(0).dimensions(0);
  const size_t input_bytes = ShapeUtil::ByteSizeOfElements(source_shape(0));
  const size_t updates = source_shape(2).dimensions(0);
  const size_t row_bytes = input_rows > 0
                               ? input_bytes / input_rows
                               : (output_rows > 0 ? output_bytes / output_rows : 0);

  return ToExecuteEvent(ExecuteWithCommunicator(
      params.collective_params,
      [&](const RendezvousKey& key, Communicator& comm) -> Future<> {
        ABSL_ASSIGN_OR_RETURN(size_t ranks, comm.NumRanks());
        ABSL_ASSIGN_OR_RETURN(
            int32_t rank,
            RankInGlobalDevices(key, params.collective_params->global_device_id));
        if (ranks == 0 || rank < 0 || static_cast<size_t>(rank) >= ranks ||
            updates % ranks != 0) {
          return absl::InvalidArgumentError(
              "Invalid ragged all-to-all rank or update count");
        }

        if (updates > std::vector<int64_t>().max_size() /
                          kRaggedMetadataFields / ranks) {
          return absl::ResourceExhaustedError(
              "Ragged all-to-all metadata size overflow");
        }
        std::vector<int64_t> metadata(updates * kRaggedMetadataFields);
        for (size_t field = 0; field < kRaggedMetadataFields; ++field) {
          for (size_t i = 0; i < updates; ++i) {
            metadata[field * updates + i] = ReadIndex(
                data.source[field + 2], source_shape(field + 2).element_type(), i);
          }
        }

        CpuCollectives::Executor executor(key, DefaultCollectiveTimeout());
        std::vector<int64_t> gathered(ranks * metadata.size());
        if (!metadata.empty()) {
          ABSL_RETURN_IF_ERROR(
              comm.AllGather(
                      se::DeviceAddressBase(metadata.data(),
                                            metadata.size() * sizeof(int64_t)),
                      se::DeviceAddressBase(gathered.data(),
                                            gathered.size() * sizeof(int64_t)),
                      S64, metadata.size(), executor)
                  .Await());
        }

        RaggedExchangePlan plan;
        ABSL_RETURN_IF_ERROR(ToStatus(PlanRaggedExchange(
            gathered, ranks, rank, input_rows, output_rows, row_bytes, plan)));
        constexpr size_t kChunkBytes = 64 * 1024;
        const size_t capacity = std::min(kChunkBytes, plan.max_peer_bytes);
        if (capacity != 0 && ranks > std::vector<std::byte>().max_size() / capacity) {
          return absl::ResourceExhaustedError("Ragged all-to-all scratch size overflow");
        }

        auto* output = static_cast<std::byte*>(data.destination[0].opaque());
        const auto* input = static_cast<const std::byte*>(data.source[0].opaque());
        const auto* initial = static_cast<const std::byte*>(data.source[1].opaque());
        std::vector<std::byte> aliased_input;
        if (capacity != 0 && input_bytes != 0 && output_bytes != 0 &&
            BuffersOverlap(input, input_bytes, output, output_bytes)) {
          aliased_input.assign(input, input + input_bytes);
          input = aliased_input.data();
        }
        if (output_bytes != 0 && output != initial) {
          std::memmove(output, initial, output_bytes);
        }
        if (capacity == 0) {
          return absl::OkStatus();
        }

        std::vector<std::byte> send(ranks * capacity);
        std::vector<std::byte> receive(ranks * capacity);
        std::vector<RaggedStreamCursor> send_cursors(ranks);
        std::vector<RaggedStreamCursor> recv_cursors(ranks);
        absl::InlinedVector<se::DeviceAddressBase, 4> send_buffers;
        absl::InlinedVector<se::DeviceAddressBase, 4> recv_buffers;
        send_buffers.reserve(ranks);
        recv_buffers.reserve(ranks);
        for (size_t remaining = plan.max_peer_bytes; remaining != 0;) {
          const size_t bytes = std::min(capacity, remaining);
          send_buffers.clear();
          recv_buffers.clear();
          for (size_t peer = 0; peer < ranks; ++peer) {
            auto* send_chunk = send.data() + peer * capacity;
            const size_t packed =
                send_cursors[peer].Pack(plan.sends[peer], input, send_chunk, bytes);
            std::fill(send_chunk + packed, send_chunk + bytes, std::byte{0});
            send_buffers.emplace_back(send_chunk, bytes);
            recv_buffers.emplace_back(receive.data() + peer * capacity, bytes);
          }
          ABSL_RETURN_IF_ERROR(comm.AllToAll(send_buffers, recv_buffers, U8,
                                             bytes, executor).Await());
          for (size_t peer = 0; peer < ranks; ++peer) {
            recv_cursors[peer].Unpack(plan.receives[peer],
                                     receive.data() + peer * capacity,
                                     output, bytes);
          }
          remaining -= bytes;
        }
        return absl::OkStatus();
      }));
}

}  // namespace xla::cpu
