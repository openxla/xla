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

#ifndef XLA_BACKENDS_CPU_RUNTIME_PARALLEL_FOR_RUNNER_H_
#define XLA_BACKENDS_CPU_RUNTIME_PARALLEL_FOR_RUNNER_H_

#include <cstdint>

#include "absl/functional/function_ref.h"

namespace xla::cpu {

// Backend-agnostic fork-join parallel execution hook that callers can inject
// into XLA:CPU to execute intra-op work on an externally managed thread pool.
//
// Worker threads are expected to flush denormals by default (matching XLA's
// `xla_cpu_ftz` default); XLA wraps the runner when `xla_cpu_ftz` is disabled.
class ParallelForRunner {
 public:
  virtual ~ParallelForRunner() = default;

  // Returns the total number of threads participating in ParallelFor
  // (workers + caller). Must be >= 1.
  virtual int NumThreads() const = 0;

  // Runs `fn(task)` for every `task` in `[0, num_tasks)` synchronously
  // (returns only after all tasks have completed). Must be safe to call
  // concurrently from multiple host threads and re-entrantly from workers.
  virtual void ParallelFor(uint64_t num_tasks,
                           absl::FunctionRef<void(uint64_t)> fn) = 0;
};

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_RUNTIME_PARALLEL_FOR_RUNNER_H_
