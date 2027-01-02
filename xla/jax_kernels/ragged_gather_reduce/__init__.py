# Copyright 2026 The OpenXLA Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Plain JAX TensorCore ragged gather reduce champion kernel package."""

try:
  from xla.jax_kernels.ragged_gather_reduce import champion
  from xla.jax_kernels.ragged_gather_reduce import configs
  from xla.jax_kernels.ragged_gather_reduce import reference
except ImportError:
  from . import champion  # type: ignore[no-redef]
  from . import configs  # type: ignore[no-redef]
  from . import reference  # type: ignore[no-redef]

baseline = reference
BENCHMARK_CONFIGS = configs.BENCHMARK_CONFIGS
RaggedGatherReduceBenchmarkConfig = configs.RaggedGatherReduceBenchmarkConfig
RaggedGatherReduceTiling = configs.RaggedGatherReduceTiling
select_tiling = configs.select_tiling
reference_ragged_gather_reduce = reference.reference_ragged_gather_reduce
jax_k_ragged_gather_reduce = champion.jax_k_ragged_gather_reduce
ragged_gather_reduce = champion.ragged_gather_reduce

__all__ = [
    "BENCHMARK_CONFIGS",
    "RaggedGatherReduceBenchmarkConfig",
    "RaggedGatherReduceTiling",
    "baseline",
    "champion",
    "configs",
    "jax_k_ragged_gather_reduce",
    "ragged_gather_reduce",
    "reference",
    "reference_ragged_gather_reduce",
    "select_tiling",
]
