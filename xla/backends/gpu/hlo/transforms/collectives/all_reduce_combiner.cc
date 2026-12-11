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

#include "xla/backends/gpu/hlo/transforms/collectives/all_reduce_combiner.h"

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/collectives/gpu_collective_combiner_utils.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/transforms/collectives/all_reduce_combiner.h"

namespace xla::gpu {

absl::StatusOr<bool> GpuAllReduceCombiner::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  return RunGpuCollectiveCombiner(
      *module, &combine_threshold_in_bytes_,
      default_combine_threshold_in_bytes_,
      [&]() {
        return RunWithKeyCombiner(module, execution_threads,
                                  DefaultGpuCombinerKey<AllReduceCombiner>,
                                  MergeCollectiveBackendConfig);
      },
      [&]() {
        return RunWithKeyCombiner(module, execution_threads,
                                  CustomGpuCombinerKey<AllReduceCombiner>,
                                  MergeCollectiveBackendConfig);
      });
}

}  // namespace xla::gpu
