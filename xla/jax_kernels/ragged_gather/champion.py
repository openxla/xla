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

"""Plain JAX ragged gather champion kernel for MoE token dispatch."""

import math

import jax
import jax.numpy as jnp


def ragged_gather_2d_kernel(
    x: jax.Array,
    indices: jax.Array,
    start: jax.Array | int,
    end: jax.Array | int,
) -> jax.Array:
  """Plain JAX ragged gather kernel over 2D activation rows in `[start, end)`.

  Output rows outside `[start, end)` are unspecified (clamped to `x[0]` under
  default XLA gather lowering, including root gathers without a downstream
  consumer, and left unwritten in HBM under
  `--xla_tpu_impure_enable_cross_buffer_slice_rewriter=true` with
  `--xla_msa_explicit_prefetch_memory_limit_kib=30000` when feeding a
  downstream consumer) and must not be read without masking. Active indices
  `indices[r]` for `r` in `[start, end)` must lie in `[0, M)`; a `-1` index
  inside `[start, end)` is treated as an inactive sentinel and left unwritten
  under `cross_buffer_slice` lowering.

  Args:
    x: 2D source activation matrix in HBM of shape `(M, K)`.
    indices: 1D `int32` row index vector in HBM of shape `(N,)` with active
      entries in `[0, M)`.
    start: Inclusive scalar `int32` start of the active output row range.
    end: Exclusive scalar `int32` end of the active output row range.

  Returns:
    Gathered 2D activation matrix in HBM of shape `(N, K)`, where rows in
    `[start, end)` equal `x[indices[start:end]]` and rows outside `[start, end)`
    are unspecified.
  """
  row_ids = jax.lax.iota(jnp.int32, indices.shape[0])
  start_idx = jax.lax.reshape(jnp.asarray(start, dtype=jnp.int32), ())
  end_idx = jax.lax.reshape(jnp.asarray(end, dtype=jnp.int32), ())
  in_range = jax.lax.bitwise_and(
      jax.lax.ge(row_ids, start_idx), jax.lax.lt(row_ids, end_idx)
  )
  neg_one = jnp.full(indices.shape, -1, dtype=jnp.int32)
  masked_indices = jnp.where(in_range, indices, neg_one)
  dnums = jax.lax.GatherDimensionNumbers(
      offset_dims=(1,),
      collapsed_slice_dims=(0,),
      start_index_map=(0,),
  )
  return jax.lax.gather(
      x,
      masked_indices[:, None],
      dimension_numbers=dnums,
      slice_sizes=(1, int(x.shape[1])),
  )


def jax_k_ragged_gather(
    x: jax.Array,
    indices: jax.Array,
    start: jax.Array | int,
    end: jax.Array | int,
) -> jax.Array:
  """Gathers `x[indices]` for output rows in `[start, end)` in plain JAX.

  Output rows outside `[start, end)` are unspecified (clamped to `x[0]` under
  default XLA gather lowering, including root gathers without a downstream
  consumer, and left unwritten in HBM under
  `--xla_tpu_impure_enable_cross_buffer_slice_rewriter=true` with
  `--xla_msa_explicit_prefetch_memory_limit_kib=30000` when feeding a
  downstream consumer) and must not be read without masking. Active indices
  `indices[r]` for `r` in `[start, end)` must lie in `[0, src_rows)`; a `-1`
  index inside `[start, end)` is treated as an inactive sentinel and left
  unwritten under `cross_buffer_slice` lowering.

  Args:
    x: Source tensor of shape `(src_rows, *trailing_dims)` with rank at least 2.
    indices: 1D `int32` row index tensor of shape `(out_rows,)` with active
      entries in `[0, src_rows)`.
    start: Scalar or 1 element `int32` inclusive start of the active window.
    end: Scalar or 1 element `int32` exclusive end of the active window.

  Returns:
    Gathered tensor of shape `(out_rows, *trailing_dims)`, where rows in
    `[start, end)` equal `x[indices[start:end]]` and rows outside `[start, end)`
    are unspecified.
  """
  if x.ndim < 2 or indices.ndim != 1:
    raise ValueError(
        "jax_k_ragged_gather requires x with rank >= 2 and 1D indices; got"
        f" x.shape={x.shape}, indices.shape={indices.shape}."
    )
  orig_trailing = x.shape[1:]
  k_flat = int(math.prod(orig_trailing))
  x_2d = x if x.ndim == 2 else jnp.reshape(x, (x.shape[0], k_flat))
  idx_i32 = jnp.asarray(indices, dtype=jnp.int32)
  start_scalar = jnp.reshape(jnp.asarray(start, dtype=jnp.int32), ())
  end_scalar = jnp.reshape(jnp.asarray(end, dtype=jnp.int32), ())
  out_2d = ragged_gather_2d_kernel(x_2d, idx_i32, start_scalar, end_scalar)
  if x.ndim == 2:
    return out_2d
  return jnp.reshape(out_2d, (int(indices.shape[0]), *orig_trailing))


ragged_gather = jax_k_ragged_gather
