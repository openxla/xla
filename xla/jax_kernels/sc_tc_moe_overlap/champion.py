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

"""Chunked prefill MoE overlapping SparseCore all reduce with TensorCore compute.

Splits large prefill token batches into `num_chunks` independent token chunks
before permute, grouped matmul, SwiGLU, and combine. Within each pipelined
step `c`, `_scheduling_group_id` metadata pairs SparseCore all reduce on chunk
`c - 1` with TensorCore MoE execution on chunk `c`, hiding
`(num_chunks - 1) / num_chunks` of interconnect collective latency behind
TensorCore MXU compute while reducing peak activation HBM by `num_chunks`x.
"""

from collections.abc import Callable
import functools
from typing import Any

import jax
from jax.experimental import compute_on as jax_compute_on
import jax.numpy as jnp

try:
  from jax.experimental import xla_metadata  # pylint: disable=g-import-not-at-top
except ImportError:
  from jax._src import xla_metadata  # pylint: disable=g-import-not-at-top  # pytype: disable=import-error


_SCHED_GROUP_BASE = 40000
_sched_group_seq = 0


def _next_sched_group_base(num_groups: int) -> int:
  global _sched_group_seq
  base = _SCHED_GROUP_BASE + _sched_group_seq
  _sched_group_seq += max(1, num_groups) + 1
  return base


def _make_sc_all_reduce(
    axis_name: str | tuple[str, ...],
) -> Callable[[jax.Array], jax.Array]:
  """Returns a SparseCore bf16 sum all reduce callable over `axis_name`."""

  @functools.partial(
      jax_compute_on.compute_on,
      compute_type="tpu_sparsecore",
      out_memory_spaces=jax.memory.Space.Device,
  )
  def _sc_ar_bf16(x: Any) -> Any:
    return jax.lax.psum(x, axis_name=axis_name)

  return _sc_ar_bf16


def chunked_sc_tc_overlapped_moe(
    hidden_states: jax.Array,
    topk_indices: jax.Array,
    topk_weights: jax.Array,
    chunk_moe_fn: Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
    *,
    axis_name: str | tuple[str, ...],
    num_chunks: int = 4,
    shared_expert_fn: Callable[[jax.Array], jax.Array] | None = None,
    use_sparsecore_ar: bool = True,
    use_sched_group: bool = False,
) -> jax.Array:
  """Executes chunked EP MoE overlapping SparseCore all reduce with TensorCore.

  Must be invoked inside `jax.shard_map` where `axis_name` is the EP (or TP)
  reduction axis with even size >= 2.

  Args:
    hidden_states: Local shard tokens `(T, H)` in bf16.
    topk_indices: Global routed expert ids `(T, K)` int32.
    topk_weights: Routing weights `(T, K)`.
    chunk_moe_fn: Pure local per chunk MoE callable `(x_c, ids_c, weights_c) ->
      local_out_c` returning `(T_c, H)` partial sum in bf16 (without collective
      reduction).
    axis_name: Collective reduction axis name (or tuple of axis names).
    num_chunks: Number of token macro chunks (must divide `T` and be >= 1).
    shared_expert_fn: Optional local TP sharded shared expert callable `x_c ->
      shared_local_c` summed into `local_out_c` before all reduce. Passing None
      skips adding a shared expert contribution.
    use_sparsecore_ar: If True, executes sum all reduce inside a SparseCore
      `compute_on` region paired with the next chunk.
    use_sched_group: If True, annotates each overlapped chunk pair with a unique
      `_scheduling_group_id` via `xla_metadata.set_xla_metadata` (bypassing
      `jax.experimental.scheduling_groups.scheduling_group`, which emits the
      unrecognized `scheduling_group` key instead of `_scheduling_group_id`).

  Returns:
    Reduced output `(T, H)` in `hidden_states.dtype`.
  """
  num_tokens = hidden_states.shape[0]
  out_dtype = hidden_states.dtype
  if num_chunks <= 1 or num_tokens % num_chunks != 0:
    local_out = chunk_moe_fn(hidden_states, topk_indices, topk_weights)
    if shared_expert_fn is not None:
      local_out = local_out + shared_expert_fn(hidden_states)
    local_bf16 = local_out.astype(jnp.bfloat16)
    if use_sparsecore_ar:
      reduced = _make_sc_all_reduce(axis_name)(local_bf16)
    else:
      reduced = jax.lax.psum(local_bf16, axis_name=axis_name)
    return reduced.astype(out_dtype)

  chunk_tokens = num_tokens // num_chunks
  sc_ar = _make_sc_all_reduce(axis_name) if use_sparsecore_ar else None

  def _run_chunk_local(c: int) -> jax.Array:
    start = c * chunk_tokens
    end = start + chunk_tokens
    x_c = hidden_states[start:end]
    ids_c = topk_indices[start:end]
    w_c = topk_weights[start:end]
    local_c = chunk_moe_fn(x_c, ids_c, w_c)
    if shared_expert_fn is not None:
      local_c = local_c + shared_expert_fn(x_c)
    return local_c.astype(jnp.bfloat16)

  gid_base = _next_sched_group_base(num_chunks)
  prev_local = _run_chunk_local(0)
  reduced_chunks: list[jax.Array] = []

  for c in range(1, num_chunks):
    if use_sched_group:
      # Use `_scheduling_group_id` directly because XLA consumes that exact
      # frontend attribute key for SC/TC overlap scheduling groups.
      with xla_metadata.set_xla_metadata(_scheduling_group_id=str(gid_base + c)):
        if sc_ar is not None:
          red_prev = sc_ar(prev_local)
        else:
          red_prev = jax.lax.psum(prev_local, axis_name=axis_name)
        cur_local = _run_chunk_local(c)
    else:
      # Issue async SparseCore all reduce on chunk c - 1 right before the data
      # independent TensorCore compute of chunk c so LHS overlaps them cleanly.
      if sc_ar is not None:
        red_prev = sc_ar(prev_local)
      else:
        red_prev = jax.lax.psum(prev_local, axis_name=axis_name)
      cur_local = _run_chunk_local(c)
    reduced_chunks.append(red_prev.astype(out_dtype))
    prev_local = cur_local

  if sc_ar is not None:
    red_last = sc_ar(prev_local)
  else:
    red_last = jax.lax.psum(prev_local, axis_name=axis_name)
  reduced_chunks.append(red_last.astype(out_dtype))

  return jnp.concatenate(reduced_chunks, axis=0)


jax_k_chunked_sc_tc_overlapped_moe = chunked_sc_tc_overlapped_moe
