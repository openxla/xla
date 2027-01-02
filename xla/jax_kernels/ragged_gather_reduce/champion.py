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

"""Plain JAX TensorCore ragged gather reduce champion kernel.

Drop in replacement for SparseCore `ragged_gather_reduce_v2` with zero Pallas
ops:
  1. Small decode or VMEM resident inputs: NaN safe masked gather and float32
     weighted reduction in a single VMEM fusion.
  2. Large prefill inputs: bijective `unique_indices=True` compaction of valid
     rows (preserving token order without sorting), bounded rolled compact
     gather over `[0, total_valid)` (skipping inactive EP shards in O(1)), and
     16 row tile aligned pipelined MXU block banded combine with an SMEM flat
     window schedule (immune to token or expert skew).
"""

import math
from typing import Any

import jax
from jax.interpreters import ad as _jax_ad
from jax.interpreters import batching as _jax_batching
from jax.interpreters import mlir as _jax_mlir
import jax.numpy as jnp

try:
  from jax.experimental import xla_metadata
except ImportError:
  from jax._src import xla_metadata  # type: ignore[no-redef]

try:
  from xla.jax_kernels.ragged_gather import champion as rg_champion
  from xla.jax_kernels.ragged_gather_reduce import configs
except ImportError:
  from ..ragged_gather import champion as rg_champion  # type: ignore[no-redef]
  from . import configs  # type: ignore[no-redef]

_CHUNK_ROWS = 16  # BF16 T(8,128)(2,1) physical sublane tile height on TPU.

_CLEAR_META: dict[str, None] = {
    "MUST_FUSE": None,
    "MAXIMAL_FUSE": None,
    "FUSE_LIMIT": None,
    "scoped_vmem_limit_kib": None,
    "buffering_level": None,
    "output_window_bounds": None,
    "kernel_window_bounds": None,
    "input_window_bounds": None,
    "integer": None,
    "_xla_tpu_native_bf16": None,
    "xla_disable_while_loop_copies": None,
    "xla_while_loop_async_pipelining_levels": None,
    "xla_pipeline_loop_carried_dus": None,
    "xla_while_loop_async_immediate_revisiting": None,
    "xla_post_fusion_pipelined_loop": None,
    "_xla_disable_loop_instr_hoisting": None,
    "xla_disjoint_read_write_regions": None,
    "slice_sizes": None,
    "ColorToVMEM": None,
    "ColorInputToHBM": None,
    "explicit_layout": None,
}

_LOOP_CLEAR_META: dict[str, None] = {
    "scoped_vmem_limit_kib": None,
    "buffering_level": None,
    "xla_disable_while_loop_copies": None,
    "xla_while_loop_async_pipelining_levels": None,
    "xla_pipeline_loop_carried_dus": None,
    "xla_while_loop_async_immediate_revisiting": None,
    "xla_post_fusion_pipelined_loop": None,
    "_xla_disable_loop_instr_hoisting": None,
}

_memory_space_coloring_p = type(jax.lax.add_p)("xla_memory_space_coloring")
_memory_space_coloring_p.def_impl(
    lambda x, *, memory_space, is_output: x
)
_memory_space_coloring_p.def_abstract_eval(
    lambda x, *, memory_space, is_output: x
)


def _memory_space_coloring_lowering(
    ctx: Any, x: Any, *, memory_space: str, is_output: bool
) -> Any:
  target = (
      f"xla_color_{'prev_output' if is_output else 'next_input'}_{memory_space}"
  )
  ir = _jax_mlir.ir
  op = ir.Operation.create(
      "stablehlo.custom_call",
      results=_jax_mlir.aval_to_ir_types(ctx.module_context, ctx.avals_out[0]),
      operands=[x],
      attributes={
          "call_target_name": ir.StringAttr.get(target),
          "has_side_effect": ir.BoolAttr.get(False),
          "backend_config": ir.StringAttr.get(""),
          "api_version": _jax_mlir.i32_attr(2),
          "called_computations": ir.ArrayAttr.get([]),
          "mhlo.frontend_attributes": ir.DictAttr.get({
              "xla_coloring_hint": ir.StringAttr.get("true"),
          }),
      },
  )
  return op.results


_jax_mlir.register_lowering(
    _memory_space_coloring_p, _memory_space_coloring_lowering
)
_jax_mlir.register_lowering(
    _memory_space_coloring_p,
    lambda ctx, x, *, memory_space, is_output: [x],
    platform="cpu",
)
_jax_ad.deflinear(
    _memory_space_coloring_p,
    lambda ct, *, memory_space, is_output: (
        [ct]
        if isinstance(ct, _jax_ad.Zero)
        else [
            _memory_space_coloring_p.bind(
                ct, memory_space=memory_space, is_output=is_output
            )
        ]
    ),
)
_jax_batching.primitive_batchers[_memory_space_coloring_p] = (
    lambda args, dims, *, memory_space, is_output: (
        _memory_space_coloring_p.bind(
            args[0], memory_space=memory_space, is_output=is_output
        ),
        dims[0],
    )
)


def _color(x: jax.Array, memory_space: str, *, is_output: bool = False) -> jax.Array:
  """Emits a layout free XLA memory space coloring marker."""
  with xla_metadata.set_xla_metadata(**_CLEAR_META):
    return _memory_space_coloring_p.bind(
        x, memory_space=memory_space, is_output=is_output
    )


def _block_slice(
    src: jax.Array,
    index: tuple[Any, ...],
    block_shape: tuple[int, ...],
    *,
    immediate_revisiting: bool = True,
) -> jax.Array:
  idx = tuple(jnp.asarray(i, dtype=jnp.int32) for i in index)
  if any(d < s for d, s in zip(src.shape, block_shape)):
    src = jax.lax.pad(
        src,
        jnp.zeros((), dtype=src.dtype),
        tuple((0, max(0, s - d), 0) for d, s in zip(src.shape, block_shape)),
    )
  if immediate_revisiting:
    return jax.lax.dynamic_slice(src, idx, block_shape)
  with xla_metadata.set_xla_metadata(
      xla_while_loop_async_immediate_revisiting="false"
  ):
    return jax.lax.dynamic_slice(src, idx, block_shape)


def _block_update(
    dst: jax.Array,
    tile: jax.Array,
    index: tuple[Any, ...],
    *,
    in_pipelined_loop: bool,
    disjoint_read_write_regions: bool = True,
) -> jax.Array:
  idx = tuple(jnp.asarray(i, dtype=jnp.int32) for i in index)
  orig_shape: tuple[int, ...] | None = None
  if any(d < s for d, s in zip(dst.shape, tile.shape)):
    orig_shape = dst.shape
    dst = jax.lax.pad(
        dst,
        jnp.zeros((), dtype=dst.dtype),
        tuple((0, max(0, s - d), 0) for d, s in zip(orig_shape, tile.shape)),
    )
  meta: dict[str, str] = {} if in_pipelined_loop else {"ColorInputToHBM": "false"}
  if disjoint_read_write_regions:
    meta["xla_disjoint_read_write_regions"] = "true"
  with xla_metadata.set_xla_metadata(**meta):
    res = jax.lax.dynamic_update_slice(dst, tile, idx)
  if orig_shape is not None:
    return res[tuple(slice(0, d) for d in orig_shape)]
  return res


def _pipelined_while(
    upper: jax.Array,
    init: Any,
    body: Any,
    *,
    buffering_level: int,
    scoped_vmem_limit_kib: int,
    post_fusion_pipelined: bool,
    async_pipelining_levels: int,
    pipeline_loop_carried_dus: bool = False,
    immediate_revisiting: bool = False,
) -> Any:
  """Lowers a dynamic trip count pipelined loop to `jax.lax.while_loop`."""
  hi = upper if upper.dtype == jnp.int32 else jnp.asarray(upper, dtype=jnp.int32)
  while_meta: dict[str, str] = {
      "xla_disable_while_loop_copies": "true",
      "xla_while_loop_async_immediate_revisiting": (
          "true" if immediate_revisiting else "false"
      ),
      "xla_while_loop_async_pipelining_levels": str(async_pipelining_levels),
  }
  if pipeline_loop_carried_dus:
    while_meta["xla_pipeline_loop_carried_dus"] = "true"
  if post_fusion_pipelined:
    while_meta["xla_post_fusion_pipelined_loop"] = "true"

  body_meta: dict[str, Any] = dict(_LOOP_CLEAR_META)
  body_meta["scoped_vmem_limit_kib"] = str(scoped_vmem_limit_kib)

  def _cond_fn(state: tuple[jax.Array, Any]) -> jax.Array:
    with xla_metadata.set_xla_metadata(**_LOOP_CLEAR_META):
      return state[0] < hi

  def _body_fn(state: tuple[jax.Array, Any]) -> tuple[jax.Array, Any]:
    with xla_metadata.set_xla_metadata(**body_meta):
      i, carry = state
      return (i + jnp.int32(1), body(i, carry))

  with xla_metadata.set_xla_metadata(**while_meta):
    _, final_carry = jax.lax.while_loop(_cond_fn, _body_fn, (jnp.int32(0), init))
  return final_carry


def _align_up(x: int, align: int) -> int:
  return ((x + align - 1) // align) * align


def _color_smem(x: jax.Array) -> jax.Array:
  return _color(x, "smem", is_output=True)


def _read_smem_scalar(arr: jax.Array, idx: jax.Array) -> jax.Array:
  return jnp.reshape(
      _color(
          jax.lax.dynamic_slice(
              arr, (idx,), (1,), allow_negative_indices=False
          ),
          "smem",
          is_output=False,
      ),
      (),
  )


def _small_vmem_ragged_gather_reduce(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
) -> jax.Array:
  """NaN safe fast path for decode and small VMEM resident inputs."""
  num_rows = int(x.shape[0])
  input_size = int(indices.shape[0])
  num_tokens = input_size // reduce_group_size
  valid_b = valid_rows_mask.astype(jnp.bool_) & (
      topk_weights.astype(jnp.float32) != jnp.float32(0.0)
  )
  safe_idx = jnp.where(
      valid_b,
      jnp.clip(indices.astype(jnp.int32), 0, max(0, num_rows - 1)),
      jnp.int32(0),
  )
  # Pure MXU one hot combine for small decode inputs (zero random HBM gathers):
  # reads `x` sequentially once at full HBM bandwidth while staying 100%
  # NaN safe on unreferenced rows.
  if num_rows > 0 and num_rows <= 512 and input_size * num_rows <= 65536:
    row_ids = jax.lax.iota(jnp.int32, num_rows)[None, :]
    hit = valid_b[:, None] & (safe_idx[:, None] == row_ids)
    row_used = jnp.any(hit, axis=0)
    x_clean = jnp.where(row_used[:, None], x, jnp.zeros((), dtype=x.dtype))
    sel_dt = jnp.bfloat16 if x.dtype == jnp.bfloat16 else jnp.float32
    w_flat = jnp.where(
        hit, topk_weights[:, None].astype(jnp.float32), jnp.float32(0.0)
    )
    w_mat = jnp.sum(
        jnp.reshape(w_flat, (num_tokens, reduce_group_size, num_rows)), axis=1
    ).astype(sel_dt)
    return jnp.matmul(
        w_mat, x_clean, preferred_element_type=jnp.float32
    ).astype(x.dtype)

  gathered = jnp.where(
      valid_b[:, None],
      x[safe_idx].astype(jnp.float32),
      jnp.float32(0.0),
  )
  weighted = gathered * topk_weights[:, None].astype(jnp.float32)
  grouped = weighted.reshape(-1, reduce_group_size, int(x.shape[-1]))
  return jnp.sum(grouped, axis=1).astype(x.dtype)


def _tc_pipelined_window_combine(
    gathered_3d: jax.Array,
    meta_tok_w_3d: jax.Array,
    meta_b_id: jax.Array,
    meta_chunk_start: jax.Array,
    meta_lo_hi: jax.Array,
    meta_flags: jax.Array,
    total_wins_smem: jax.Array,
    *,
    num_blocks: int,
    block_tokens: int,
    win_chunks: int,
    hidden_size: int,
    buffering_level: int,
    scoped_vmem_kib: int,
) -> jax.Array:
  """Pipelined 16 row tile aligned MXU combine over active windows."""
  win_rows = win_chunks * _CHUNK_ROWS
  pipe_async_levels = 0 if buffering_level <= 1 else buffering_level
  use_post_fusion_pipe = buffering_level > 1
  total_wins = _read_smem_scalar(total_wins_smem, jnp.int32(0))

  out_dtype = gathered_3d.dtype
  acc_init = _color(
      jnp.zeros((block_tokens, hidden_size), jnp.float32),
      "vmem",
      is_output=False,
  )
  row_iota = jax.lax.iota(jnp.int32, win_rows)
  tok_iota = jax.lax.iota(jnp.int32, block_tokens)[:, None]
  step_meta = {
      "scoped_vmem_limit_kib": str(scoped_vmem_kib),
      "buffering_level": str(buffering_level),
  }

  def _combine_step(
      step_idx: jax.Array, acc: jax.Array
  ) -> tuple[jax.Array, jax.Array]:
    b_id = _read_smem_scalar(meta_b_id, step_idx)
    chunk_start = _read_smem_scalar(meta_chunk_start, step_idx)
    lo_hi = _read_smem_scalar(meta_lo_hi, step_idx)
    flags = _read_smem_scalar(meta_flags, step_idx)

    win_lo = lo_hi & jnp.int32(0xFFFF)
    win_hi = lo_hi >> jnp.int32(16)
    is_first = (flags & jnp.int32(1)) != jnp.int32(0)

    with xla_metadata.set_xla_metadata(**step_meta):
      rows_3d = _block_slice(
          gathered_3d,
          index=(chunk_start, jnp.int32(0), jnp.int32(0)),
          block_shape=(win_chunks, _CHUNK_ROWS, hidden_size),
          immediate_revisiting=False,
      )
      meta_win = _block_slice(
          meta_tok_w_3d,
          index=(chunk_start, jnp.int32(0), jnp.int32(0)),
          block_shape=(win_chunks, _CHUNK_ROWS, 2),
          immediate_revisiting=False,
      )
      meta_flat = jnp.reshape(meta_win, (win_rows, 2))
      tok_1d = meta_flat[:, 0]
      w_1d = jax.lax.bitcast_convert_type(meta_flat[:, 1], jnp.float32)

      rows_2d = jnp.reshape(rows_3d, (win_rows, hidden_size))

      in_win = (row_iota >= win_lo) & (row_iota < win_hi)
      rows_safe = jnp.where(
          in_win[:, None],
          rows_2d,
          jnp.zeros((), dtype=rows_2d.dtype),
      )
      tok_match = tok_1d[None, :] == tok_iota
      sel_dt = (
          jnp.bfloat16 if rows_2d.dtype == jnp.bfloat16 else jnp.float32
      )
      sel = jnp.where(
          in_win[None, :] & tok_match,
          w_1d[None, :].astype(sel_dt),
          jnp.zeros((), dtype=sel_dt),
      )
      part = jnp.matmul(sel, rows_safe, preferred_element_type=jnp.float32)
      next_acc = jnp.where(is_first, part, acc + part)
    return b_id, next_acc

  if num_blocks == 1:

    def step_single(step_idx: jax.Array, acc: jax.Array) -> jax.Array:
      _, next_acc = _combine_step(step_idx, acc)
      return next_acc

    final_acc = _pipelined_while(
        total_wins,
        acc_init,
        step_single,
        buffering_level=buffering_level,
        scoped_vmem_limit_kib=scoped_vmem_kib,
        post_fusion_pipelined=use_post_fusion_pipe,
        async_pipelining_levels=pipe_async_levels,
        immediate_revisiting=False,
    )
    return jnp.reshape(
        final_acc.astype(out_dtype), (1, block_tokens, hidden_size)
    )

  out_init = jnp.zeros((num_blocks, block_tokens, hidden_size), out_dtype)

  def step_multi(
      step_idx: jax.Array, state: tuple[jax.Array, jax.Array]
  ) -> tuple[jax.Array, jax.Array]:
    out_blocks, acc = state
    b_id, next_acc = _combine_step(step_idx, acc)
    out_tile = jnp.reshape(
        next_acc.astype(out_dtype), (1, block_tokens, hidden_size)
    )
    with xla_metadata.set_xla_metadata(**step_meta):
      next_out = _block_update(
          out_blocks,
          out_tile,
          index=(b_id, jnp.int32(0), jnp.int32(0)),
          in_pipelined_loop=(buffering_level >= 2),
      )
    return next_out, next_acc

  final_out, _ = _pipelined_while(
      total_wins,
      (out_init, acc_init),
      step_multi,
      buffering_level=buffering_level,
      scoped_vmem_limit_kib=scoped_vmem_kib,
      post_fusion_pipelined=use_post_fusion_pipe,
      async_pipelining_levels=pipe_async_levels,
      pipeline_loop_carried_dus=True,
      immediate_revisiting=False,
  )
  return final_out


def jax_k_ragged_gather_reduce(
    x: jax.Array,
    indices: jax.Array,
    topk_weights: jax.Array,
    valid_rows_mask: jax.Array,
    reduce_group_size: int,
    tunable_params: configs.RaggedGatherReduceTiling | None = None,
) -> jax.Array:
  """Plain JAX TensorCore ragged gather reduce (drop in for SC v2).

  Args:
    x: 2D input features `(num_rows, hidden_size)` (bf16 or f32). Invalid rows
      (where `valid_rows_mask` is False) may contain NaNs.
    indices: 1D `int32` gather row indices `(num_tokens * reduce_group_size,)`.
    topk_weights: 1D per row weights `(num_tokens * reduce_group_size,)`.
    valid_rows_mask: 1D boolean mask `(num_tokens * reduce_group_size,)`.
    reduce_group_size: Number of consecutive rows summed per output token.
    tunable_params: Optional `RaggedGatherReduceTiling` override.

  Returns:
    Reduced tensor of shape `(num_tokens, hidden_size)` and dtype `x.dtype`.
  """
  if x.ndim != 2 or indices.ndim != 1:
    raise ValueError(
        "jax_k_ragged_gather_reduce expects 2D x and 1D indices; got"
        f" x.shape={x.shape}, indices.shape={indices.shape}."
    )
  input_size = int(indices.shape[0])
  if input_size % reduce_group_size != 0:
    raise ValueError(
        f"input_size={input_size} must be divisible by"
        f" reduce_group_size={reduce_group_size}."
    )
  num_rows, hidden_size = int(x.shape[0]), int(x.shape[1])
  num_tokens = input_size // reduce_group_size
  if num_tokens == 0:
    return jnp.zeros((0, hidden_size), dtype=x.dtype)

  tiling = (
      tunable_params
      if isinstance(tunable_params, configs.RaggedGatherReduceTiling)
      else configs.select_tiling(
          num_tokens=num_tokens, hidden_size=hidden_size, dtype=x.dtype
      )
  )
  elem_bytes = jnp.dtype(x.dtype).itemsize
  # The rolled compact gather path is validated for packed bf16 sublane
  # gathers under default Cost Based MSA; other dtypes take the XLA gather path.
  if (
      x.dtype != jnp.bfloat16
      or num_tokens <= tiling.small_token_threshold
      or num_rows * hidden_size * elem_bytes <= tiling.small_vmem_bytes
      or hidden_size % 128 != 0
  ):
    return _small_vmem_ragged_gather_reduce(
        x, indices, topk_weights, valid_rows_mask, reduce_group_size
    )

  block_tokens = tiling.block_tokens
  win_rows = _align_up(max(32, tiling.window_rows), _CHUNK_ROWS)
  eff_win_rows = win_rows - _CHUNK_ROWS  # Reserve 16 rows for tile alignment.
  win_chunks = win_rows // _CHUNK_ROWS
  num_blocks = math.ceil(num_tokens / block_tokens)

  # Step 1: Single pass vectorized compaction of valid nonzero weight rows via
  # `jax.lax.sort` (skipping zero weight padded slots so mixed E2E padded
  # buckets do not trigger EP combine work).
  valid_b = valid_rows_mask.astype(jnp.bool_) & (
      topk_weights.astype(jnp.float32) != jnp.float32(0.0)
  )
  valid_i32 = valid_b.astype(jnp.int32)
  total_valid = jnp.sum(valid_i32)

  flat_iota = jax.lax.iota(jnp.int32, input_size)
  sort_key = jnp.where(valid_b, flat_iota, flat_iota + jnp.int32(input_size))
  safe_src = jnp.where(
      valid_b,
      jnp.clip(indices.astype(jnp.int32), 0, max(0, num_rows - 1)),
      jnp.int32(-1),
  )
  w_clean = jnp.where(
      valid_b, topk_weights.astype(jnp.float32), jnp.float32(0.0)
  )

  # `sort_key` is strictly unique, so `is_stable=False` avoids an extra iota
  # tie breaker payload in the sort.
  sorted_key, compact_src, compact_w = jax.lax.sort(
      (sort_key, safe_src, w_clean), dimension=0, is_stable=False, num_keys=1
  )
  sorted_tok = sorted_key // jnp.int32(reduce_group_size)
  compact_local_tok = sorted_tok - (
      sorted_tok // jnp.int32(block_tokens)
  ) * jnp.int32(block_tokens)

  m_pad = max(win_rows, _align_up(input_size, _CHUNK_ROWS))
  if m_pad > input_size:
    pad_n = m_pad - input_size
    compact_src = jnp.pad(compact_src, (0, pad_n), constant_values=-1)
    compact_local_tok = jnp.pad(compact_local_tok, (0, pad_n))
    compact_w = jnp.pad(compact_w, (0, pad_n))

  # Step 2: Bounded rolled compact gather over active rows `[0, total_valid)`.
  # `total_valid >= 0` by construction (`sum` of `{0, 1}`), so
  # `min(total_valid, 0)` is always `0` while remaining opaque to
  # `AlgebraicSimplifier` constant folding (avoiding `optimization_barrier`
  # over a shared `constant(0)` that can create control dep cycles across layers
  # in `OptimizationBarrierExpander` and `TupleSimplifier`).
  gather_start = jnp.minimum(total_valid, jnp.int32(0))
  gathered_2d = rg_champion.ragged_gather_2d_kernel(
      x, compact_src, gather_start, total_valid
  )

  # Step 3: Build flat SMEM window schedule across token blocks (0 empty wins).
  padded_slots = num_blocks * block_tokens * reduce_group_size
  valid_padded = (
      jnp.pad(valid_i32, (0, padded_slots - input_size))
      if padded_slots > input_size
      else valid_i32
  )
  block_counts = jnp.sum(
      jnp.reshape(valid_padded, (num_blocks, block_tokens * reduce_group_size)),
      axis=1,
      dtype=jnp.int32,
  )
  block_ends = jnp.cumsum(block_counts)
  block_starts = block_ends - block_counts
  win_per_block = (block_counts + jnp.int32(eff_win_rows - 1)) // jnp.int32(
      eff_win_rows
  )
  cum_wins = jnp.cumsum(win_per_block)
  total_wins = cum_wins[-1]
  prev_cum_wins = cum_wins - win_per_block

  max_wins = (input_size + eff_win_rows - 1) // eff_win_rows + num_blocks + 1
  w_ids = jax.lax.iota(jnp.int32, max_wins)
  b_all = jnp.sum(
      (w_ids[:, None] >= cum_wins[None, :]).astype(jnp.int32),
      axis=1,
      dtype=jnp.int32,
  )
  b_id = jnp.minimum(b_all, jnp.int32(num_blocks - 1))
  b_iota = jax.lax.iota(jnp.int32, num_blocks)[None, :]
  eq_b = b_id[:, None] == b_iota
  b_start = jnp.sum(jnp.where(eq_b, block_starts[None, :], 0), axis=1)
  b_end = jnp.sum(jnp.where(eq_b, block_ends[None, :], 0), axis=1)
  b_prev_w = jnp.sum(jnp.where(eq_b, prev_cum_wins[None, :], 0), axis=1)
  b_num_w = jnp.sum(jnp.where(eq_b, win_per_block[None, :], 0), axis=1)

  local_w = jnp.maximum(jnp.int32(0), w_ids - b_prev_w)
  raw_start = b_start + local_w * jnp.int32(eff_win_rows)
  raw_end = jnp.minimum(b_end, raw_start + jnp.int32(eff_win_rows))
  max_chunk = (m_pad // _CHUNK_ROWS) - win_chunks
  chunk_start = jnp.clip(raw_start >> jnp.int32(4), 0, max_chunk)
  aligned_start = chunk_start << jnp.int32(4)

  valid_win = b_all < jnp.int32(num_blocks)
  win_lo = jnp.where(
      valid_win, jnp.clip(raw_start - aligned_start, 0, win_rows), jnp.int32(0)
  )
  win_hi = jnp.where(
      valid_win, jnp.clip(raw_end - aligned_start, 0, win_rows), jnp.int32(0)
  )
  lo_hi = win_lo | (win_hi << jnp.int32(16))
  is_first = (local_w == jnp.int32(0)).astype(jnp.int32)
  is_last = ((local_w + jnp.int32(1)) == b_num_w).astype(jnp.int32)
  flags = is_first | (is_last << jnp.int32(1))

  meta_b_id = _color_smem(b_id)
  meta_chunk_start = _color_smem(chunk_start)
  meta_lo_hi = _color_smem(lo_hi)
  meta_flags = _color_smem(flags)
  total_wins_smem = _color_smem(jnp.reshape(total_wins, (1,)))

  # Step 4: Tile aligned pipelined MXU combine.
  m_chunks = m_pad // _CHUNK_ROWS
  gathered_3d = jnp.reshape(gathered_2d, (m_chunks, _CHUNK_ROWS, hidden_size))
  meta_tok_w_3d = jnp.reshape(
      jnp.stack(
          [
              compact_local_tok,
              jax.lax.bitcast_convert_type(compact_w, jnp.int32),
          ],
          axis=-1,
      ),
      (m_chunks, _CHUNK_ROWS, 2),
  )

  out_blocks = _tc_pipelined_window_combine(
      gathered_3d,
      meta_tok_w_3d,
      meta_b_id,
      meta_chunk_start,
      meta_lo_hi,
      meta_flags,
      total_wins_smem,
      num_blocks=num_blocks,
      block_tokens=block_tokens,
      win_chunks=win_chunks,
      hidden_size=hidden_size,
      buffering_level=tiling.buffering_level,
      scoped_vmem_kib=tiling.scoped_vmem_kib,
  )
  out_2d = jnp.reshape(out_blocks, (num_blocks * block_tokens, hidden_size))
  return out_2d[:num_tokens]


ragged_gather_reduce = jax_k_ragged_gather_reduce
