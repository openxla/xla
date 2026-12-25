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

"""Expanded boundary plain JAX megakernel for LM Head projection.

Accelerates large vocabulary HBM bound projections `x [T, H] @ W [V, H].T` (or
pre transposed `W_kn [H, V]`) by pinning small decode activations `x` in VMEM
and streaming double buffered vocabulary weight tiles through a pipelined loop
inside scoped VMEM (`24 MiB`), eliminating low bandwidth tail and transpose
stalls.
"""

from typing import Any

import jax
import jax.numpy as jnp

from xla.jax_kernels.boundary_megakernels import common


def _choose_vocab_tile_n(
    vocab_size: int,
    hidden_size: int,
    elem_bytes: int,
    *,
    vmem_kib: int = common.DEFAULT_VMEM_KIB,
    buffering_level: int = 2,
    min_tile: int = 128,
    max_tile: int = 2048,
) -> int:
  """Analytically chooses a vocabulary tile `tile_n` dividing `vocab_size`."""
  budget_bytes = int(vmem_kib * 1024 * 0.60)
  bytes_per_col = max(1, hidden_size * elem_bytes * max(1, buffering_level))
  raw_tile = min(max_tile, max(min_tile, budget_bytes // bytes_per_col))
  # Pick the largest multiple of 128 <= raw_tile dividing vocab_size; fall back
  # to multiples of 64 if vocab_size is only 64 aligned (e.g. 31040 = 485 * 64).
  for align in (128, 64):
    cand = (raw_tile // align) * align
    while cand >= align:
      if vocab_size % cand == 0:
        return cand
      cand -= align
  return vocab_size


def lm_head_linear(
    x: jax.Array,
    weight: jax.Array,
    bias: jax.Array | None = None,
    *,
    weight_transposed_kn: bool = False,
    vmem_kib: int = common.DEFAULT_VMEM_KIB,
    tile_n_override: int | None = None,
    buffering_level: int = 2,
    use_pipeline: bool = True,
) -> jax.Array:
  """Executes `x [T, H] @ W` via N tiled double buffered pipeline or fusion."""
  orig_shape = x.shape
  x_2d = jnp.reshape(x, (-1, orig_shape[-1]))
  num_tokens, hidden_size = x_2d.shape
  vocab_size = weight.shape[1] if weight_transposed_kn else weight.shape[0]
  elem_bytes = jnp.dtype(weight.dtype).itemsize

  if use_pipeline and num_tokens <= 128:
    tile_n = (
        tile_n_override
        if tile_n_override is not None
        else _choose_vocab_tile_n(
            vocab_size,
            hidden_size,
            elem_bytes,
            vmem_kib=vmem_kib,
            buffering_level=buffering_level,
        )
    )
    if tile_n < vocab_size and (vocab_size % tile_n) == 0:
      num_tiles = vocab_size // tile_n
      x_v = common.color_memory(x_2d, "vmem", is_output=False)
      w_in = common.pin_2d_layout(weight)
      b_in = bias
      out_init = jnp.empty((num_tokens, vocab_size), dtype=x_2d.dtype)
      dim_nums = (
          (((1,), (0,)), ((), ()))
          if weight_transposed_kn
          else (((1,), (1,)), ((), ()))
      )

      def _body(step: jax.Array, out_acc: jax.Array) -> jax.Array:
        n0 = step * tile_n
        if weight_transposed_kn:
          w_tile = common.block_slice(
              w_in,
              index=(0, n0),
              block_shape=(hidden_size, tile_n),
              immediate_revisiting=True,
          )
        else:
          w_tile = common.block_slice(
              w_in,
              index=(n0, 0),
              block_shape=(tile_n, hidden_size),
              immediate_revisiting=True,
          )
        acc = jax.lax.dot_general(
            x_v,
            w_tile,
            dimension_numbers=dim_nums,
            preferred_element_type=jnp.float32,
        )
        if b_in is not None:
          b_tile = common.block_slice(
              b_in,
              index=(n0,),
              block_shape=(tile_n,),
              immediate_revisiting=True,
          )
          acc = acc + jnp.reshape(b_tile.astype(jnp.float32), (1, -1))
        y_tile = common.color_memory(
            acc.astype(x_2d.dtype), "vmem", is_output=True
        )
        return common.block_update(
            out_acc, y_tile, index=(0, n0), disjoint_read_write_regions=True
        )

      out_2d = common.pipelined_loop(
          grid=num_tiles,
          init=out_init,
          body=_body,
          buffering_level=buffering_level,
          scoped_vmem_limit_kib=vmem_kib,
          post_fusion_pipelined=True,
          pipeline_loop_carried_dus=True,
          immediate_revisiting=False,
          has_dus=True,
      )
      return jnp.reshape(out_2d, (*orig_shape[:-1], vocab_size))

  dim_nums = (
      (((1,), (0,)), ((), ()))
      if weight_transposed_kn
      else (((1,), (1,)), ((), ()))
  )

  @common.scoped_fusion(
      scoped_vmem_limit_kib=vmem_kib,
      buffering_level=buffering_level,
      allow_split=True,
  )
  def _flat_lm_head(x_in: Any, w_in: Any, b_in: Any) -> Any:
    acc = jax.lax.dot_general(
        x_in,
        w_in,
        dimension_numbers=dim_nums,
        preferred_element_type=jnp.float32,
    )
    if b_in is not None:
      acc = acc + jnp.reshape(b_in.astype(jnp.float32), (1, -1))
    return acc.astype(x_in.dtype)

  out_2d = _flat_lm_head(x_2d, weight, bias)
  return jnp.reshape(out_2d, (*orig_shape[:-1], vocab_size))


jax_k_lm_head_linear = lm_head_linear
