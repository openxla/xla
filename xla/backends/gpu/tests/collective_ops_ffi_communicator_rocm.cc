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
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "rocm/include/hip/hip_runtime.h"
#include "rocm/include/rccl/rccl.h"
#include "rocm/rocm_config.h"  // defines TF_ROCM_VERSION
#include "xla/ffi/api/collectives_c_api.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/stream.h"

#if (TF_ROCM_VERSION >= 100000)
// ROCm/RCCL 10.0+ exposes the host-side symmetric-memory pointer helper
// ncclGetPeerDevicePointer as an `NCCL_EXTERN_C __host__` symbol exported from
// librccl.so.
//
// These are declared in RCCL's nccl_device/core.h, but that header is NOT
// shipped by the ROCm install -- the installed RCCL dev package only provides
// rocm/include/rccl/rccl.h (nccl_device/ lives solely in the RCCL source
// tree).
//
// PROVENANCE: copied verbatim from RCCL hip-version_10.2.62640,
// nccl_device/core.h.
extern "C" {
ncclResult_t ncclGetPeerDevicePointer(ncclWindow_t window, size_t offset,
                                      int peer, void** outPtr);
}  // extern "C"
#endif  // TF_ROCM_VERSION >= 100000

namespace xla::gpu {

absl::Status CommunicatorAllReduceU32(stream_executor::Stream* stream,
                                      XLA_FFI_Communicator* communicator,
                                      const void* send_buffer,
                                      void* recv_buffer, int64_t count) {
  ncclComm_t rccl_comm = reinterpret_cast<ncclComm_t>(communicator);
  hipStream_t hip_stream =
      absl::bit_cast<hipStream_t>(stream->platform_specific_handle().stream);

  ncclResult_t result =
      ncclAllReduce(send_buffer, recv_buffer, count, ncclUint32, ncclSum,
                    rccl_comm, hip_stream);
  TF_RET_CHECK(result == ncclSuccess)
      << "ncclAllReduce failed: " << ncclGetErrorString(result);
  return stream->BlockHostUntilDone();
}

absl::StatusOr<void*> GetWindowPeerDevicePointer(XLA_FFI_Window* window,
                                                 size_t window_offset,
                                                 int peer) {
#if (TF_ROCM_VERSION >= 100000)
  ncclWindow_t rccl_win = reinterpret_cast<ncclWindow_t>(window);
  void* ptr = nullptr;
  ncclResult_t r =
      ncclGetPeerDevicePointer(rccl_win, window_offset, peer, &ptr);
  TF_RET_CHECK(r == ncclSuccess) << "ncclGetPeerDevicePointer(peer=" << peer
                                 << ") failed: " << ncclGetErrorString(r);
  return ptr;
#else
  return absl::UnimplementedError(
      "ncclGetPeerDevicePointer requires ROCm 10.0 or newer");
#endif  // TF_ROCM_VERSION >= 100000
}

}  // namespace xla::gpu
