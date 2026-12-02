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

#include "xla/backends/profiler/gpu/kernel_details_parser.h"

#include <cstdint>
#include <optional>
#include <utility>

#include "absl/strings/numbers.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "xla/backends/profiler/gpu/gpu_kernel_launch.pb.h"

namespace xla::profiler {
namespace {

// Returns the product of a comma-separated list of dimensions, e.g. "32,1,1".
std::optional<int64_t> ParseDimsProduct(absl::string_view dims) {
  int64_t product = 1;
  for (absl::string_view dim : absl::StrSplit(dims, ',')) {
    int64_t value;
    if (!absl::SimpleAtoi(dim, &value) || value < 0) {
      return std::nullopt;
    }
    product *= value;
  }
  return product;
}

}  // namespace

std::optional<GpuKernelLaunchProto> ParseKernelDetails(
    absl::string_view details) {
  std::optional<int64_t> num_blocks;
  std::optional<int64_t> threads_per_block;
  GpuKernelLaunchProto launch;
  for (absl::string_view field :
       absl::StrSplit(details, ' ', absl::SkipEmpty())) {
    std::pair<absl::string_view, absl::string_view> key_value =
        absl::StrSplit(field, absl::MaxSplits(':', 1));
    const auto& [key, value] = key_value;
    int64_t int_value;
    double double_value;
    if (key == "grid") {
      num_blocks = ParseDimsProduct(value);
    } else if (key == "block") {
      threads_per_block = ParseDimsProduct(value);
    } else if (key == "regs" && absl::SimpleAtoi(value, &int_value)) {
      launch.set_registers_per_thread(int_value);
    } else if ((key == "static_shared" || key == "dynamic_shared") &&
               absl::SimpleAtoi(value, &int_value)) {
      launch.set_shared_memory_bytes(launch.shared_memory_bytes() + int_value);
    } else if (key == "occ_pct" && absl::SimpleAtod(value, &double_value)) {
      launch.set_theoretical_occupancy_pct(double_value);
    }
  }
  if (!num_blocks.has_value() || !threads_per_block.has_value()) {
    return std::nullopt;
  }
  launch.set_num_blocks(*num_blocks);
  launch.set_threads_per_block(*threads_per_block);
  return launch;
}

void MergeKernelLaunch(const GpuKernelLaunchProto& launch,
                       std::optional<GpuKernelLaunchProto>* merged) {
  if (!merged->has_value() || launch.num_blocks() > (*merged)->num_blocks()) {
    *merged = launch;
  }
}

}  // namespace xla::profiler
