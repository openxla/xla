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

#ifndef XLA_BACKENDS_PROFILER_GPU_KERNEL_DETAILS_PARSER_H_
#define XLA_BACKENDS_PROFILER_GPU_KERNEL_DETAILS_PARSER_H_

#include <optional>

#include "absl/strings/string_view.h"
#include "xla/backends/profiler/gpu/gpu_kernel_launch.pb.h"

namespace xla::profiler {

// Parses the `kernel_details` stat that the CUPTI tracer attaches to kernel
// events (see `ToXStat` in cupti_buffer_events.h), e.g.
// "regs:96 static_shared:0 dynamic_shared:119040 grid:32,1,1 block:544,1,1
// occ_pct:26.5". Returns nullopt if the grid or block size is missing or
// malformed.
std::optional<GpuKernelLaunchProto> ParseKernelDetails(
    absl::string_view details);

// Merge launch configs, keeping the launch with the most thread
// blocks. An instruction's SM footprint is set by its widest kernel, so this is
// the rule both for kernels within one instruction and across profiles.
void MergeKernelLaunch(const GpuKernelLaunchProto& launch,
                       std::optional<GpuKernelLaunchProto>* merged);

}  // namespace xla::profiler

#endif  // XLA_BACKENDS_PROFILER_GPU_KERNEL_DETAILS_PARSER_H_
