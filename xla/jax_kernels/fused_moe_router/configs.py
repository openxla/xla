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

"""Shape and tuning configurations for plain JAX fused MoE router kernels."""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp

DEFAULT_ROUTER_VMEM_KIB = 32768


@dataclasses.dataclass(frozen=True)
class FusedMoeRouterConfig:
  """Specification for a single MoE router selection and permutation shape.

  Attributes:
    name: Unique identifier for the workload shape.
    num_tokens: Number of tokens `T`.
    num_experts: Number of experts `E`.
    topk: Number of selected experts `k` per token.
    dtype: Element data type of the router logits.
  """

  name: str
  num_tokens: int
  num_experts: int
  topk: int
  dtype: Any = jnp.bfloat16


ROUTER_BENCHMARK_CONFIGS: tuple[FusedMoeRouterConfig, ...] = (
    FusedMoeRouterConfig(
        name="decode_397b_c4_bf16",
        num_tokens=4,
        num_experts=512,
        topk=10,
        dtype=jnp.bfloat16,
    ),
    FusedMoeRouterConfig(
        name="decode_397b_c16_bf16",
        num_tokens=16,
        num_experts=512,
        topk=10,
        dtype=jnp.bfloat16,
    ),
    FusedMoeRouterConfig(
        name="decode_397b_c16_f32",
        num_tokens=16,
        num_experts=512,
        topk=10,
        dtype=jnp.float32,
    ),
    FusedMoeRouterConfig(
        name="prefill_397b_8k_bf16",
        num_tokens=8192,
        num_experts=512,
        topk=10,
        dtype=jnp.bfloat16,
    ),
    FusedMoeRouterConfig(
        name="prefill_397b_16k_bf16",
        num_tokens=16384,
        num_experts=512,
        topk=10,
        dtype=jnp.bfloat16,
    ),
    FusedMoeRouterConfig(
        name="decode_30b_480b_c16_f32",
        num_tokens=16,
        num_experts=128,
        topk=8,
        dtype=jnp.float32,
    ),
    FusedMoeRouterConfig(
        name="prefill_30b_480b_16k_bf16",
        num_tokens=16384,
        num_experts=128,
        topk=8,
        dtype=jnp.bfloat16,
    ),
)


def make_router_inputs(
    cfg: FusedMoeRouterConfig,
    seed: int = 42,
) -> tuple[jax.Array, jax.Array]:
  """Creates deterministic logits and expert indices for a router config.

  Args:
    cfg: Router shape configuration.
    seed: Random seed for reproducible input generation.

  Returns:
    Tuple `(gating_output, topk_indices)` of shapes `(num_tokens, num_experts)`
    and `(num_tokens, topk)`.
  """
  k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
  logits = jax.random.normal(
      k1, (cfg.num_tokens, cfg.num_experts), dtype=cfg.dtype
  )
  topk_indices = jax.random.randint(
      k2, (cfg.num_tokens, cfg.topk), 0, cfg.num_experts, dtype=jnp.int32
  )
  return logits, topk_indices
