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

"""Plain JAX ragged gather champion kernel package."""

try:
  from xla.jax_kernels.ragged_gather import champion
  from xla.jax_kernels.ragged_gather import configs
  from xla.jax_kernels.ragged_gather import reference
except ImportError:
  from . import champion  # type: ignore[no-redef]
  from . import configs  # type: ignore[no-redef]
  from . import reference  # type: ignore[no-redef]

baseline = reference
RaggedGatherShapeConfig = configs.RaggedGatherShapeConfig
TARGET_SHAPES = configs.TARGET_SHAPES
make_ragged_gather_inputs = configs.make_ragged_gather_inputs
ragged_gather_reference = reference.ragged_gather_reference
ragged_gather_2d_kernel = champion.ragged_gather_2d_kernel
jax_k_ragged_gather = champion.jax_k_ragged_gather
ragged_gather = champion.ragged_gather

__all__ = [
    "RaggedGatherShapeConfig",
    "TARGET_SHAPES",
    "baseline",
    "champion",
    "configs",
    "jax_k_ragged_gather",
    "make_ragged_gather_inputs",
    "ragged_gather",
    "ragged_gather_2d_kernel",
    "ragged_gather_reference",
    "reference",
]
