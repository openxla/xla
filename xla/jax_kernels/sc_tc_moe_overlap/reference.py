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

"""Pure JAX local EP MoE chunk helper and unchunked reference oracle."""

import jax
import jax.numpy as jnp


def local_ep_moe_chunk_reference(
    x_c: jax.Array,
    ids_c: jax.Array,
    w_c: jax.Array,
    w1_local: jax.Array,
    w2_local: jax.Array,
    local_num_experts: int,
    global_num_experts: int,
    *,
    axis_name: str = "ep",
) -> jax.Array:
  """Pure JAX local EP MoE chunk using ragged dot and scatter combine.

  Computes the local EP shard partial sum for one token chunk without issuing
  any collective reduction.

  Args:
    x_c: Chunk activations `(T_c, H)` in bf16.
    ids_c: Global expert indices `(T_c, K)` in int32.
    w_c: Routing weights `(T_c, K)`.
    w1_local: Local gate and up weights `(E_local, H, 2 * I)`.
    w2_local: Local down weights `(E_local, I, H)`.
    local_num_experts: Number of experts owned by this EP shard.
    global_num_experts: Total global experts across all EP shards.
    axis_name: Shard map EP axis name.

  Returns:
    Local EP shard partial sum `(T_c, H)` in `x_c.dtype`.
  """
  num_tokens, hidden_size = x_c.shape
  inter = w2_local.shape[1]
  shard_idx = jax.lax.axis_index(axis_name)
  group_offset = shard_idx * local_num_experts

  local_ids = ids_c - group_offset
  is_local = (local_ids >= 0) & (local_ids < local_num_experts)

  flat_local_ids = local_ids.reshape(-1)
  flat_is_local = is_local.reshape(-1)
  flat_weights = jnp.where(
      flat_is_local, w_c.reshape(-1).astype(jnp.float32), jnp.float32(0.0)
  )
  # Map non local entries into expert 0 with zero routing weight so ragged dot
  # processes only valid local entries cleanly without out of bounds indices.
  safe_local_ids = jnp.where(flat_is_local, flat_local_ids, jnp.int32(0))
  num_rows = flat_local_ids.shape[0]
  topk = ids_c.shape[1]
  tok_ids = jnp.repeat(jnp.arange(num_tokens, dtype=jnp.int32), topk)

  # Sort local rows before non local rows, ordered by local expert id.
  sort_key = jnp.where(
      flat_is_local,
      safe_local_ids,
      jnp.int32(local_num_experts),
  )
  order = jnp.argsort(sort_key, stable=True)
  x_perm = x_c[tok_ids[order]]
  group_sizes = jnp.sum(
      jax.nn.one_hot(safe_local_ids, local_num_experts, dtype=jnp.int32)
      * flat_is_local[:, None].astype(jnp.int32),
      axis=0,
  )

  h1 = jax.lax.ragged_dot(
      x_perm, w1_local, group_sizes, preferred_element_type=jnp.float32
  )
  gate = h1[:, :inter]
  up = h1[:, inter:]
  act = (jax.nn.silu(gate) * up).astype(x_c.dtype)
  h2 = jax.lax.ragged_dot(
      act, w2_local, group_sizes, preferred_element_type=jnp.float32
  )

  # Unpermute back to `(T_c, K, H)` and accumulate weighted partial sum.
  inv_order = jnp.zeros_like(order).at[order].set(
      jnp.arange(num_rows, dtype=jnp.int32), unique_indices=True
  )
  h2_unperm = h2[inv_order] * flat_weights[:, None]
  out = jnp.sum(
      h2_unperm.reshape(num_tokens, topk, hidden_size), axis=1
  )
  del global_num_experts
  return out.astype(x_c.dtype)
