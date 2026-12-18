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

"""Benchmark and test configurations for chunked SC/TC overlapped EP MoE."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass(frozen=True)
class ScTcOverlapConfig:
  """One chunked SparseCore and TensorCore overlapped EP MoE shape.

  Attributes:
    name: Unique configuration label.
    num_tokens: Total prefill tokens per shard.
    hidden_size: Model hidden dimension.
    intermediate_size: MoE expert intermediate dimension.
    local_num_experts: Number of experts owned per EP device.
    topk: Number of routed experts per token.
    num_chunks: Number of token macro chunks for overlap pipelining.
  """

  name: str
  num_tokens: int
  hidden_size: int
  intermediate_size: int
  local_num_experts: int
  topk: int
  num_chunks: int = 4


TARGET_SHAPES: tuple[ScTcOverlapConfig, ...] = (
    ScTcOverlapConfig(
        name="smoke_t512_h1024_i256_k4",
        num_tokens=512,
        hidden_size=1024,
        intermediate_size=256,
        local_num_experts=4,
        topk=4,
        num_chunks=4,
    ),
    ScTcOverlapConfig(
        name="qwen35_prefill_t1024_h2048_i512_k8",
        num_tokens=1024,
        hidden_size=2048,
        intermediate_size=512,
        local_num_experts=4,
        topk=8,
        num_chunks=4,
    ),
)


def make_inputs(
    cfg: ScTcOverlapConfig,
    num_devices: int,
    seed: int = 7,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Builds test inputs `(x, ids, weights, w1, w2)` for `num_devices` EP."""
  global_e = cfg.local_num_experts * num_devices
  topk = min(cfg.topk, global_e)
  rng = np.random.default_rng(seed)
  x = jnp.asarray(
      rng.normal(0.0, 0.3, size=(cfg.num_tokens, cfg.hidden_size)),
      dtype=jnp.bfloat16,
  )
  w1 = jnp.asarray(
      rng.normal(0.0, 0.1, size=(global_e, cfg.hidden_size, 2 * cfg.intermediate_size)),
      dtype=jnp.bfloat16,
  )
  w2 = jnp.asarray(
      rng.normal(0.0, 0.1, size=(global_e, cfg.intermediate_size, cfg.hidden_size)),
      dtype=jnp.bfloat16,
  )
  ids = jnp.asarray(
      np.stack(
          [
              rng.choice(global_e, size=topk, replace=False)
              for _ in range(cfg.num_tokens)
          ],
          axis=0,
      ),
      dtype=jnp.int32,
  )
  raw_w = rng.uniform(0.1, 1.0, size=(cfg.num_tokens, topk)).astype(np.float32)
  raw_w /= raw_w.sum(axis=-1, keepdims=True)
  weights = jnp.asarray(raw_w, dtype=jnp.bfloat16)
  return x, ids, weights, w1, w2
