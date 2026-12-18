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

"""Production EP=8 decode MoE shapes for megakernel parity and benchmarks."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass(frozen=True)
class MoeDecodeConfig:
  """One EP local MoE decode benchmark shape."""

  name: str
  num_tokens: int
  hidden_size: int
  intermediate_size: int
  num_local_experts: int
  topk: int
  ep_size: int = 8
  weight_dtype: jax.typing.DTypeLike = jnp.float8_e4m3fn
  subchannel_size: int | None = None
  skew_factor: float = 1.0


TARGET_SHAPES: tuple[MoeDecodeConfig, ...] = (
    MoeDecodeConfig(
        name="qwen35_397b_c4_t4_e64_h4096_i1024_fp8",
        num_tokens=4,
        hidden_size=4096,
        intermediate_size=1024,
        num_local_experts=64,
        topk=10,
        weight_dtype=jnp.float8_e4m3fn,
        subchannel_size=None,
    ),
    MoeDecodeConfig(
        name="qwen35_397b_c16_t16_e64_h4096_i1024_fp8",
        num_tokens=16,
        hidden_size=4096,
        intermediate_size=1024,
        num_local_experts=64,
        topk=10,
        weight_dtype=jnp.float8_e4m3fn,
        subchannel_size=None,
    ),
    MoeDecodeConfig(
        name="coder_480b_c16_t16_e20_h6144_i2560_fp8",
        num_tokens=16,
        hidden_size=6144,
        intermediate_size=2560,
        num_local_experts=20,
        topk=8,
        weight_dtype=jnp.float8_e4m3fn,
        subchannel_size=None,
    ),
    MoeDecodeConfig(
        name="coder_30b_c16_t16_e16_h2048_i768_fp8",
        num_tokens=16,
        hidden_size=2048,
        intermediate_size=768,
        num_local_experts=16,
        topk=8,
        weight_dtype=jnp.float8_e4m3fn,
        subchannel_size=None,
    ),
    MoeDecodeConfig(
        name="nvfp4_30b_c16_t16_e16_h2048_i768_fp4",
        num_tokens=16,
        hidden_size=2048,
        intermediate_size=768,
        num_local_experts=16,
        topk=8,
        weight_dtype=jnp.float4_e2m1fn,
        subchannel_size=16,
    ),
)


def make_inputs(
    cfg: MoeDecodeConfig,
    seed: int = 42,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
  """Builds EP local inputs `(x, w1, w2, s1, s2, local_ids, local_w)`."""
  rng = np.random.default_rng(seed)
  t, h, i_dim, e_loc, k = (
      cfg.num_tokens,
      cfg.hidden_size,
      cfg.intermediate_size,
      cfg.num_local_experts,
      cfg.topk,
  )
  global_e = e_loc * cfg.ep_size

  x = jnp.asarray(
      rng.normal(0.0, 0.5, size=(t, h)).astype(np.float32), dtype=jnp.bfloat16
  )

  # Route tokens globally without replacement per token, then localize shard 0.
  global_ids = np.stack(
      [rng.choice(global_e, size=k, replace=False) for _ in range(t)], axis=0
  ).astype(np.int32)
  raw_w = rng.uniform(0.05, 1.0, size=(t, k)).astype(np.float32)
  raw_w /= raw_w.sum(axis=-1, keepdims=True)
  valid = global_ids < e_loc
  local_ids = jnp.asarray(np.where(valid, global_ids, -1), dtype=jnp.int32)
  local_weights = jnp.asarray(
      np.where(valid, raw_w, 0.0).astype(np.float32), dtype=jnp.bfloat16
  )

  w1_f = rng.normal(0.0, 0.25, size=(e_loc, h, 2 * i_dim)).astype(np.float32)
  w2_f = rng.normal(0.0, 0.25, size=(e_loc, i_dim, h)).astype(np.float32)
  w_dt = jnp.dtype(cfg.weight_dtype)

  if w_dt == jnp.float8_e4m3fn:
    qmax = 448.0
  elif w_dt == jnp.float4_e2m1fn:
    qmax = 6.0
  else:
    qmax = 1.0

  if cfg.subchannel_size is None:
    s1_np = np.maximum(np.max(np.abs(w1_f), axis=1, keepdims=True), 1e-6) / qmax
    w1_q = jnp.asarray(w1_f / s1_np, dtype=w_dt)
    s1 = jnp.asarray(s1_np[:, None, :, :], dtype=jnp.float32)
    s2_np = np.maximum(np.max(np.abs(w2_f), axis=1, keepdims=True), 1e-6) / qmax
    w2_q = jnp.asarray(w2_f / s2_np, dtype=w_dt)
    s2 = jnp.asarray(s2_np[:, None, :, :], dtype=jnp.float32)
  else:
    sc = cfg.subchannel_size
    b1 = h // sc
    w1_blk = w1_f.reshape(e_loc, b1, sc, 2 * i_dim)
    s1_np = (
        np.maximum(np.max(np.abs(w1_blk), axis=2, keepdims=True), 1e-6) / qmax
    )
    w1_q = jnp.asarray(
        (w1_blk / s1_np).reshape(e_loc, h, 2 * i_dim), dtype=w_dt
    )
    s1 = jnp.asarray(s1_np, dtype=jnp.float32)

    b2 = i_dim // sc
    w2_blk = w2_f.reshape(e_loc, b2, sc, h)
    s2_np = (
        np.maximum(np.max(np.abs(w2_blk), axis=2, keepdims=True), 1e-6) / qmax
    )
    w2_q = jnp.asarray((w2_blk / s2_np).reshape(e_loc, i_dim, h), dtype=w_dt)
    s2 = jnp.asarray(s2_np, dtype=jnp.float32)

  return x, w1_q, w2_q, s1, s2, local_ids, local_weights
