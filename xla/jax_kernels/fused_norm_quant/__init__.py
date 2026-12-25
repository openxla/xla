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

"""Fused RMSNorm and dynamic FP8 activation quantization plain JAX kernels."""

from xla.jax_kernels.fused_norm_quant.champion import (
    DEFAULT_SCOPED_VMEM_KIB,
    fused_add_rms_norm,
    fused_add_rms_norm_fp8_quant,
    fused_add_rms_norm_fp8_quant_pipelined,
    fused_add_rms_norm_quant_matmul,
    jax_k_fused_add_rms_norm,
    jax_k_fused_add_rms_norm_fp8_quant,
    jax_k_fused_add_rms_norm_fp8_quant_pipelined,
    jax_k_fused_add_rms_norm_quant_matmul,
    jax_k_per_token_fp8_quant,
    jax_k_quantize_tensor_common,
    jax_k_quantize_tensor_util,
    jax_k_rms_norm,
    jax_k_rms_norm_fp8_quant,
    jax_k_rms_norm_gated,
    jax_k_xla_quantized_matmul,
    per_token_fp8_quant,
    quantize_tensor_common,
    quantize_tensor_util,
    rms_norm,
    rms_norm_fp8_quant,
    rms_norm_gated,
    xla_quantized_matmul,
)
from xla.jax_kernels.fused_norm_quant.configs import (
    NormQuantConfig,
    TARGET_SHAPES,
    make_inputs,
)
from xla.jax_kernels.fused_norm_quant.reference import (
    baseline_add_norm_quant,
    baseline_fused_add_rms_norm,
    baseline_quantize_tensor,
    baseline_rms_norm,
    baseline_rms_norm_gated,
)

__all__ = [
    "DEFAULT_SCOPED_VMEM_KIB",
    "NormQuantConfig",
    "TARGET_SHAPES",
    "baseline_add_norm_quant",
    "baseline_fused_add_rms_norm",
    "baseline_quantize_tensor",
    "baseline_rms_norm",
    "baseline_rms_norm_gated",
    "fused_add_rms_norm",
    "fused_add_rms_norm_fp8_quant",
    "fused_add_rms_norm_fp8_quant_pipelined",
    "fused_add_rms_norm_quant_matmul",
    "jax_k_fused_add_rms_norm",
    "jax_k_fused_add_rms_norm_fp8_quant",
    "jax_k_fused_add_rms_norm_fp8_quant_pipelined",
    "jax_k_fused_add_rms_norm_quant_matmul",
    "jax_k_per_token_fp8_quant",
    "jax_k_quantize_tensor_common",
    "jax_k_quantize_tensor_util",
    "jax_k_rms_norm",
    "jax_k_rms_norm_fp8_quant",
    "jax_k_rms_norm_gated",
    "jax_k_xla_quantized_matmul",
    "make_inputs",
    "per_token_fp8_quant",
    "quantize_tensor_common",
    "quantize_tensor_util",
    "rms_norm",
    "rms_norm_fp8_quant",
    "rms_norm_gated",
    "xla_quantized_matmul",
]
