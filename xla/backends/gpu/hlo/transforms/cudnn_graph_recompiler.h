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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUDNN_GRAPH_RECOMPILER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUDNN_GRAPH_RECOMPILER_H_

#include "absl/status/status.h"
#include "xla/backends/gpu/executable/gpu_executable.pb.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla.pb.h"

namespace xla::gpu {

// If the serialized cuDNN graphs in `executable_proto` were compiled with a
// different cuDNN version than `device_description.dnn_version()`, recompiles
// all cuDNN graphs referenced by `CudnnThunkProto`s in `executable_proto` from
// the per-fingerprint HLO snippets in `dnn_compiled_graphs_hlo`, updates
// `dnn_compiled_graphs` and `executable_abi_version`, clears stale
// `target_device` on recompiled thunks, and zeroes workspace slices if a
// recompiled graph no longer needs one.
absl::Status RecompileCudnnGraphsIfNeeded(
    GpuExecutableProto& executable_proto,
    const stream_executor::DeviceDescription& device_description,
    const DebugOptions& debug_options);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_CUDNN_GRAPH_RECOMPILER_H_
