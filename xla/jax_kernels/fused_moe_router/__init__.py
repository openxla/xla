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

"""Plain JAX VMEM and SparseCore fused MoE router kernel package."""

try:
  from xla.jax_kernels.fused_moe_router import champion
  from xla.jax_kernels.fused_moe_router import configs
  from xla.jax_kernels.fused_moe_router import reference
except ImportError:
  from . import champion  # type: ignore[no-redef]
  from . import configs  # type: ignore[no-redef]
  from . import reference  # type: ignore[no-redef]

baseline = reference
DEFAULT_ROUTER_VMEM_KIB = configs.DEFAULT_ROUTER_VMEM_KIB
FusedMoeRouterConfig = configs.FusedMoeRouterConfig
ROUTER_BENCHMARK_CONFIGS = configs.ROUTER_BENCHMARK_CONFIGS
make_router_inputs = configs.make_router_inputs

reference_select_experts = reference.reference_select_experts
reference_permute_and_group_sizes = reference.reference_permute_and_group_sizes

balance_padding_experts = champion.balance_padding_experts
jax_k_select_experts = champion.jax_k_select_experts
jax_k_counting_sort_permute = champion.jax_k_counting_sort_permute
jax_k_vmem_single_sort_permute = champion.jax_k_vmem_single_sort_permute
jax_k_sc_scatter_permute = champion.jax_k_sc_scatter_permute
jax_k_single_sort_permutation = champion.jax_k_single_sort_permutation
jax_k_expert_histogram = champion.jax_k_expert_histogram
jax_k_moe_permute_and_group_sizes = champion.jax_k_moe_permute_and_group_sizes

select_experts = champion.select_experts
counting_sort_permute = champion.counting_sort_permute
vmem_single_sort_permute = champion.vmem_single_sort_permute
sc_scatter_permute = champion.sc_scatter_permute
single_sort_permutation = champion.single_sort_permutation
expert_histogram = champion.expert_histogram
moe_permute_and_group_sizes = champion.moe_permute_and_group_sizes

__all__ = [
    "DEFAULT_ROUTER_VMEM_KIB",
    "FusedMoeRouterConfig",
    "ROUTER_BENCHMARK_CONFIGS",
    "balance_padding_experts",
    "baseline",
    "champion",
    "configs",
    "counting_sort_permute",
    "expert_histogram",
    "jax_k_counting_sort_permute",
    "jax_k_expert_histogram",
    "jax_k_moe_permute_and_group_sizes",
    "jax_k_sc_scatter_permute",
    "jax_k_select_experts",
    "jax_k_single_sort_permutation",
    "jax_k_vmem_single_sort_permute",
    "make_router_inputs",
    "moe_permute_and_group_sizes",
    "reference",
    "reference_permute_and_group_sizes",
    "reference_select_experts",
    "sc_scatter_permute",
    "select_experts",
    "single_sort_permutation",
    "vmem_single_sort_permute",
]
