/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/gpu/collectives/single_threaded_executor.h"

#include <utility>

#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla::gpu {

namespace {
// Asynchronous NCCL communicators are created on this thread, and NCCL's
// topology search (`ncclTopoSearchRecGpu`) overflows the default thread stack
// for large cliques (for example 64 GPUs over multi-node NVLink).
tsl::ThreadOptions ExecutorThreadOptions() {
  tsl::ThreadOptions options;
  options.stack_size = 64 * 1024 * 1024;
  return options;
}
}  // namespace

SingleThreadedExecutor::SingleThreadedExecutor(tsl::Env& env)
    : thread_pool_(&env, ExecutorThreadOptions(), "SingleThreadedExecutor", 1) {
}

void SingleThreadedExecutor::Execute(SingleThreadedExecutor::Task task) {
  thread_pool_.AsExecutor()->Execute(std::move(task));
}

}  // namespace xla::gpu
