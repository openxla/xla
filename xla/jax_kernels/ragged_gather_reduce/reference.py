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

"""Exact NaN safe JAX reference for ragged_gather_reduce."""

import jax
import jax.numpy as jnp


def reference_ragged_gather_reduce(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
) -> jax.Array:
  """Reference ragged gather reduce matching `ragged_gather_reduce_v2`.

  Safe against NaNs in invalid rows of `x` and out of bounds entries in
  `indices` where `valid_rows_mask` is False.

  Args:
    x: 2D input features `(num_rows, hidden_size)`.
    indices: 1D gather row indices `(num_tokens * reduce_group_size,)`.
    topk_weights: 1D per row weights `(num_tokens * reduce_group_size,)`.
    valid_rows_mask: 1D boolean validity mask `(num_tokens * reduce_group_size,)`.
    reduce_group_size: Number of consecutive rows summed per output token.

  Returns:
    Reduced array of shape `(num_tokens, hidden_size)` and dtype `x.dtype`.
  """
  num_rows = int(x.shape[0])
  safe_idx = jnp.where(
      valid_rows_mask,
      jnp.clip(indices.astype(jnp.int32), 0, max(0, num_rows - 1)),
      jnp.int32(0),
  )
  gathered = jnp.where(
      valid_rows_mask[:, None],
      x[safe_idx].astype(jnp.float32),
      jnp.float32(0.0),
  )
  weighted = gathered * topk_weights[:, None].astype(jnp.float32)
  grouped = weighted.reshape(-1, reduce_group_size, x.shape[-1])
  return jnp.sum(grouped, axis=1).astype(x.dtype)
