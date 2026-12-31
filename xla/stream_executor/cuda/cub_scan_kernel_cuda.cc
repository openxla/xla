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

#include "xla/stream_executor/cuda/cub_scan_kernel_cuda.h"

#include <cstdint>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "third_party/gpus/cuda/include/cuda.h"
#include "xla/backends/gpu/ffi/ffi.h"
#include "xla/backends/gpu/libraries/cub/cub_support_utils.h"
#include "xla/ffi/ffi.h"
#include "xla/xla_data.pb.h"

XLA_FFI_REGISTER_ENUM_ATTR_DECODING(stream_executor::cuda::CubScanKind);

namespace stream_executor::cuda {

namespace {

namespace ffi = ::xla::ffi;

absl::Status CubScanLaunchKernelFfiHandler(
    ffi::AnyBuffer d_in, ffi::Result<ffi::AnyBuffer> d_out,
    ffi::Result<ffi::BufferR1<xla::U8>> d_temp_storage, int64_t vector_length,
    int64_t row_length, int64_t column_length, CubScanKind kind,
    bool is_reverse, CUstream stream) {
  ABSL_RETURN_IF_ERROR(
      ffi::Verify("output", *d_out, ffi::match::Buffer().Like(d_in)));

  return CubScanLaunchKernel(
      d_in.element_type(), d_temp_storage->untyped_data(),
      d_temp_storage->size_bytes(), d_in.untyped_data(), d_out->untyped_data(),
      vector_length, row_length, column_length, kind, is_reverse, stream);
}

}  // namespace

XLA_FFI_DEFINE_HANDLER(kCubScanExecute, CubScanLaunchKernelFfiHandler,
                       ffi::Ffi::Bind()
                           .Arg<ffi::AnyBuffer>()          // d_in
                           .Ret<ffi::AnyBuffer>()          // d_out
                           .Ret<ffi::BufferR1<xla::U8>>()  // d_temp_storage
                           .Attr<int64_t>("vector_length")
                           .Attr<int64_t>("row_length")
                           .Attr<int64_t>("column_length")
                           .Attr<CubScanKind>("kind")
                           .Attr<bool>("is_reverse")
                           .Ctx<ffi::PlatformStream<CUstream>>(),
                       {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         xla::gpu::kCubDeviceScanTarget.data(), "CUDA",
                         {/*instantiate=*/nullptr, /*prepare=*/nullptr,
                          /*initialize=*/nullptr,
                          /*.execute=*/kCubScanExecute});

}  // namespace stream_executor::cuda
