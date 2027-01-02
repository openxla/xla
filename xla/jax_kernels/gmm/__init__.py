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

"""Plain JAX gmm and gmm_v2 champion kernel package."""

try:
  from xla.jax_kernels.gmm import champion
  from xla.jax_kernels.gmm import configs
  from xla.jax_kernels.gmm import reference
except ImportError:
  from . import champion  # type: ignore[no-redef]
  from . import configs  # type: ignore[no-redef]
  from . import reference  # type: ignore[no-redef]

baseline = reference
GmmBenchmarkConfig = configs.GmmBenchmarkConfig
GmmShapeConfig = configs.GmmShapeConfig
GmmV2Config = configs.GmmV2Config
GmmV2ModelConfig = configs.GmmV2ModelConfig
GmmV2Case = configs.GmmV2Case
GMM_BENCHMARK_CONFIGS = configs.GMM_BENCHMARK_CONFIGS
GMM_V2_MODELS = configs.GMM_V2_MODELS
GMM_V2_BENCHMARK_CASES = configs.GMM_V2_BENCHMARK_CASES
SHAPES = configs.SHAPES
RaggedDotTilingConfig = configs.RaggedDotTilingConfig
select_gmm_v2_tiling = configs.select_gmm_v2_tiling
generate_group_sizes = configs.generate_group_sizes
make_gmm_inputs = configs.make_gmm_inputs
make_gmm_v2_case = configs.make_gmm_v2_case
make_gmm_v2_lhs = configs.make_gmm_v2_lhs
make_gmm_v2_weights = configs.make_gmm_v2_weights
row_local_group = configs.row_local_group

gmm_reference = reference.gmm_reference
gmm_ref = reference.gmm_ref
gmm_v2_reference_f32 = reference.gmm_v2_reference_f32

SLOT_META_LANES = champion.SLOT_META_LANES
gmm_active_tile_pipeline = champion.gmm_active_tile_pipeline
build_slot_meta = champion.build_slot_meta
bulk_slot_meta_spec = champion.bulk_slot_meta_spec
ragged_dot_forward_kernel = champion.ragged_dot_forward_kernel
ragged_dot_jax_k = champion.ragged_dot_jax_k
ragged_dot = champion.ragged_dot
gmm_v2_jax_k = champion.gmm_v2_jax_k
gmm_v2 = champion.gmm_v2
build_gmm_v2_tile_meta = champion.build_gmm_v2_tile_meta
unpack_gmm_v2_tile_meta = champion.unpack_gmm_v2_tile_meta

__all__ = [
    "GMM_BENCHMARK_CONFIGS",
    "GMM_V2_BENCHMARK_CASES",
    "GMM_V2_MODELS",
    "GmmBenchmarkConfig",
    "GmmShapeConfig",
    "GmmV2Case",
    "GmmV2Config",
    "GmmV2ModelConfig",
    "RaggedDotTilingConfig",
    "SHAPES",
    "SLOT_META_LANES",
    "baseline",
    "build_gmm_v2_tile_meta",
    "build_slot_meta",
    "bulk_slot_meta_spec",
    "champion",
    "configs",
    "generate_group_sizes",
    "gmm_active_tile_pipeline",
    "gmm_ref",
    "gmm_reference",
    "gmm_v2",
    "gmm_v2_jax_k",
    "gmm_v2_reference_f32",
    "make_gmm_inputs",
    "make_gmm_v2_case",
    "make_gmm_v2_lhs",
    "make_gmm_v2_weights",
    "ragged_dot",
    "ragged_dot_forward_kernel",
    "ragged_dot_jax_k",
    "reference",
    "row_local_group",
    "select_gmm_v2_tiling",
    "unpack_gmm_v2_tile_meta",
]
