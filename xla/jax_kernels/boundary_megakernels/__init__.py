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

"""Expanded boundary plain JAX megakernels for TPU7x serving."""

from xla.jax_kernels.boundary_megakernels import attn_prologue_megakernel
from xla.jax_kernels.boundary_megakernels import common
from xla.jax_kernels.boundary_megakernels import gdn_epilogue_megakernel
from xla.jax_kernels.boundary_megakernels import lm_head_megakernel
from xla.jax_kernels.boundary_megakernels import norm_quant_linear_megakernel
from xla.jax_kernels.boundary_megakernels import shared_expert_megakernel

__all__ = [
    "attn_prologue_megakernel",
    "common",
    "gdn_epilogue_megakernel",
    "lm_head_megakernel",
    "norm_quant_linear_megakernel",
    "shared_expert_megakernel",
]
