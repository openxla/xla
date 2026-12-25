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

"""Plain JAX chunked MoE with SparseCore and TensorCore concurrent overlap."""

from xla.jax_kernels.sc_tc_moe_overlap import champion
from xla.jax_kernels.sc_tc_moe_overlap import configs
from xla.jax_kernels.sc_tc_moe_overlap import reference

ScTcOverlapConfig = configs.ScTcOverlapConfig
TARGET_SHAPES = configs.TARGET_SHAPES
make_inputs = configs.make_inputs
local_ep_moe_chunk_reference = reference.local_ep_moe_chunk_reference
chunked_sc_tc_overlapped_moe = champion.chunked_sc_tc_overlapped_moe
jax_k_chunked_sc_tc_overlapped_moe = champion.jax_k_chunked_sc_tc_overlapped_moe

__all__ = [
    "ScTcOverlapConfig",
    "TARGET_SHAPES",
    "champion",
    "chunked_sc_tc_overlapped_moe",
    "configs",
    "jax_k_chunked_sc_tc_overlapped_moe",
    "local_ep_moe_chunk_reference",
    "make_inputs",
    "reference",
]
