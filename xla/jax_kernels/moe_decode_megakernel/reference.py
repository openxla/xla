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

"""Pure JAX numerical reference for EP local MoE decode megakernel."""

import jax
import jax.numpy as jnp


def _dequant_weight(w: jax.Array, scale: jax.Array | None) -> jax.Array:
  """Dequantizes `(E, K, N)` weight with `(E, B, 1, N)` scale into f32."""
  w_f32 = w.astype(jnp.float32)
  if scale is None:
    return w_f32
  e, k, n = w_f32.shape
  b = scale.shape[1]
  sub = k // b
  return (w_f32.reshape(e, b, sub, n) * scale.astype(jnp.float32)).reshape(
      e, k, n
  )


def reference_moe_decode_local(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    local_ids: jax.Array,
    local_weights: jax.Array,
) -> jax.Array:
  """Computes exact float32 EP local MoE partial sum over local experts."""
  num_tokens, hidden_size = hidden_states.shape
  e_loc = w1.shape[0]
  inter = w2.shape[1]

  x_f32 = hidden_states.astype(jnp.float32)
  w1_f32 = _dequant_weight(w1, w1_scale)
  w2_f32 = _dequant_weight(w2, w2_scale)

  expert_iota = jnp.arange(e_loc, dtype=jnp.int32)
  match = local_ids[:, :, None] == expert_iota[None, None, :]
  wtab = jnp.sum(
      jnp.where(match, local_weights.astype(jnp.float32)[:, :, None], 0.0),
      axis=1,
  )

  out = jnp.zeros((num_tokens, hidden_size), dtype=jnp.float32)
  for e in range(e_loc):
    h1 = x_f32 @ w1_f32[e]
    gate = h1[:, :inter]
    up = h1[:, inter:]
    act = jax.nn.silu(gate) * up
    y = act @ w2_f32[e]
    out = out + y * wtab[:, e : e + 1]
  return out.astype(hidden_states.dtype)
