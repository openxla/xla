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

"""Plain JAX Ragged Paged Attention (RPA v3) decode kernel package."""

from xla.jax_kernels.rpa_decode import champion_head_major
from xla.jax_kernels.rpa_decode import champion_page_major
from xla.jax_kernels.rpa_decode import configs
from xla.jax_kernels.rpa_decode import reference

baseline = reference
RpaDims = configs.RpaDims
align_to = configs.align_to
get_dtype_packing = configs.get_dtype_packing
default_pages_per_kv_block = configs.default_pages_per_kv_block
make_rpa_dims = configs.make_rpa_dims
compiler_options = configs.compiler_options
PageMajorTuningConfig = configs.PageMajorTuningConfig
DEFAULT_PAGE_MAJOR_TUNING = configs.DEFAULT_PAGE_MAJOR_TUNING
QWEN35_397B_C64_E2E_TUNING = configs.QWEN35_397B_C64_E2E_TUNING
RpaDecodeBenchmarkConfig = configs.RpaDecodeBenchmarkConfig
RpaDecodeShapeConfig = configs.RpaDecodeShapeConfig
RpaDecodeInputs = configs.RpaDecodeInputs
RPA_DECODE_BENCHMARK_CONFIGS = configs.RPA_DECODE_BENCHMARK_CONFIGS
NAMED_RPA_DECODE_CONFIGS = configs.NAMED_RPA_DECODE_CONFIGS
make_rpa_decode_inputs = configs.make_rpa_decode_inputs
make_kv_lens = configs.make_kv_lens
make_page_indices = configs.make_page_indices
kv_cache_5d_to_head_major = configs.kv_cache_5d_to_head_major
to_page_major = configs.to_page_major

reference_outputs = reference.reference_outputs
reference_rpa_v3 = reference.reference_rpa_v3
run_reference_rpa_v3 = reference.run_reference_rpa_v3
reference_rpa_decode = reference.reference_rpa_decode

async_gather_custom_call = champion_head_major.async_gather_custom_call
rpa_v3_head_major_jax_k = champion_head_major.rpa_v3_head_major_jax_k
rpa_decode_jax_k = champion_head_major.rpa_decode_jax_k
compile_rpa_v3_head_major_jax_k = (
    champion_head_major.compile_rpa_v3_head_major_jax_k
)
run_rpa_v3_head_major_jax_k = champion_head_major.run_rpa_v3_head_major_jax_k
run_jax_k = champion_head_major.run_jax_k

rpa_v3_page_major_jax_k = champion_page_major.rpa_v3_page_major_jax_k
rpa_v3_page_major = champion_page_major.rpa_v3_page_major
ragged_paged_attention_decode_jax_k = (
    champion_page_major.ragged_paged_attention_decode_jax_k
)
ragged_paged_attention_decode = (
    champion_page_major.ragged_paged_attention_decode
)
compile_rpa_v3_page_major_jax_k = (
    champion_page_major.compile_rpa_v3_page_major_jax_k
)
run_rpa_v3_page_major_jax_k = champion_page_major.run_rpa_v3_page_major_jax_k

__all__ = [
    "DEFAULT_PAGE_MAJOR_TUNING",
    "NAMED_RPA_DECODE_CONFIGS",
    "PageMajorTuningConfig",
    "QWEN35_397B_C64_E2E_TUNING",
    "RPA_DECODE_BENCHMARK_CONFIGS",
    "RpaDecodeBenchmarkConfig",
    "RpaDecodeInputs",
    "RpaDecodeShapeConfig",
    "RpaDims",
    "align_to",
    "async_gather_custom_call",
    "baseline",
    "champion_head_major",
    "champion_page_major",
    "compile_rpa_v3_head_major_jax_k",
    "compile_rpa_v3_page_major_jax_k",
    "compiler_options",
    "configs",
    "default_pages_per_kv_block",
    "get_dtype_packing",
    "kv_cache_5d_to_head_major",
    "make_kv_lens",
    "make_page_indices",
    "make_rpa_decode_inputs",
    "make_rpa_dims",
    "ragged_paged_attention_decode",
    "ragged_paged_attention_decode_jax_k",
    "reference",
    "reference_outputs",
    "reference_rpa_decode",
    "reference_rpa_v3",
    "rpa_decode_jax_k",
    "rpa_v3_head_major_jax_k",
    "rpa_v3_page_major",
    "rpa_v3_page_major_jax_k",
    "run_jax_k",
    "run_reference_rpa_v3",
    "run_rpa_v3_head_major_jax_k",
    "run_rpa_v3_page_major_jax_k",
    "to_page_major",
]
