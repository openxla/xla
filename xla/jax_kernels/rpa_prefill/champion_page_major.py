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

"""Plain JAX 5D page major RPA prefill champion kernel."""

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp

from xla.jax_kernels.rpa_prefill import champion

_jax_k_color = champion._jax_k_color
_jax_k_with_layout = champion._jax_k_with_layout
_jax_k_pipeline = champion._jax_k_pipeline
_jax_k_layout = champion._jax_k_layout
PipelinerOptions = champion.PipelinerOptions

_PAGE_MAJOR_5D = (0, 1, 2, 3, 4)
_PAGE_MAJOR_6D = (0, 1, 2, 3, 4, 5)


def make_page_major_plan(q_shape: Any, kv_cache_shape: Any, num_page_indices: int, max_num_seqs: int, *, num_kv_heads: Any=None, max_rows_per_group: int=4096, pages_per_block: Any=None, async_kv: Any=None, sliding_window: Any=None) -> Any:
    """Chooses row group and KV block sizes for a 5D page major prefill shape.

  Args:
    q_shape: `[num_tokens, num_q_heads, head_dim]`.
    kv_cache_shape: `[total_pages, page_size, words, packing, head_dim]`.
    num_page_indices: Length of the flat page table, `max_num_seqs` times the
      pages per sequence.
    max_num_seqs: Capacity of `kv_lens`.
    num_kv_heads: KV head count. Optional for `bfloat16` (`packing == 2`);
      required for standard 8 bit caches (`packing == 4`) where `words` can hold
      `2 * words - 1` or `2 * words` heads.
    max_rows_per_group: Upper bound on query rows per row group.
    pages_per_block: KV pages per block override.
    async_kv: Async KV prefetch override.
    sliding_window: Sliding window size, or None.

  Returns:
    The static `RpaPrefillPlan`.
  """
    if len(q_shape) != 3 or len(kv_cache_shape) != 5:
        raise ValueError(f'Expected 3D q_shape and 5D kv_cache_shape, got {q_shape} and {kv_cache_shape}.')
    num_tokens, num_q_heads, head_dim = q_shape
    _, page_size, words, packing, cache_head_dim = kv_cache_shape
    if packing == 2:
        resolved_kv_heads = words if num_kv_heads is None else num_kv_heads
        if resolved_kv_heads != words:
            raise ValueError(f'16 bit 5D kv_cache of shape {kv_cache_shape} has {words} KV heads, got num_kv_heads={num_kv_heads!r}.')
    elif packing == 4:
        if num_kv_heads is None:
            raise ValueError(f'num_kv_heads is required for a standard 8 bit 5D kv_cache: its layout holds {2 * words - 1} or {2 * words} heads.')
        if words != -(-2 * num_kv_heads // packing):
            raise ValueError(f'An 8 bit 5D kv_cache of shape {kv_cache_shape} does not hold num_kv_heads={num_kv_heads!r} heads in words of 4.')
        resolved_kv_heads = num_kv_heads
    else:
        raise ValueError(f'5D page major kv_cache packing axis must be 2 (bf16) or 4 (fp8), got {kv_cache_shape}.')
    return champion.build_plan_from_dims(num_tokens=num_tokens, num_q_heads=num_q_heads, num_kv_heads=resolved_kv_heads, head_dim=head_dim, cache_head_dim=cache_head_dim, page_size=page_size, num_page_indices=num_page_indices, max_num_seqs=max_num_seqs, max_rows_per_group=max_rows_per_group, pages_per_block=pages_per_block, async_kv=async_kv, sliding_window=sliding_window, page_major=True)

def _gather_pages_5d(kv_cache: Any, pages: Any) -> Any:
    """Gathers 5D pages while preserving native 5D layout.

  Uses a 2D gather on `(total_pages, 2, page_size // 2, words, packing, hd)`
  with `collapsed_slice_dims=(0, 1)`. That simultaneously:
  1. Avoids `TpuCrossBufferSliceRewriter` (`collapsed_slice_dims_size() == 1`),
     which fails TPU lowering on freestanding 1D gathers outside async pipelined
     loops when `--xla_tpu_impure_enable_cross_buffer_slice_rewriter=true` is
     enabled in the same process for `rpa_decode`.
  2. Pins `major_to_minor` on both the 6D view and 5D output so `TileKind`
     matches the 5D cache parameter (`T(4, 128)(4, 1)` on fp8, `T(2, 128)(2, 1)`
     on bf16) with zero whole cache relayout copies.

  Args:
    kv_cache: `[total_pages, page_size, words, packing, hd]` 5D cache. Note that
      the `page_size % 2 != 0` fallback uses a 1D `jnp.take` and does not bypass
      `TpuCrossBufferSliceRewriter`.
    pages: 1D `int32` page indices `[N]`.

  Returns:
    Gathered 5D page tensor `[N, page_size, words, packing, hd]` pinned to
    `_PAGE_MAJOR_5D`.
  """
    total_pages, ps, words, packing, hd = kv_cache.shape
    if ps % 2 != 0:
        return _jax_k_with_layout(jnp.take(kv_cache, pages, axis=0, mode='clip'), major_to_minor=_PAGE_MAJOR_5D)
    ps_half = ps // 2
    cache_6d = _jax_k_with_layout(jnp.reshape(kv_cache, (total_pages, 2, ps_half, words, packing, hd)), major_to_minor=_PAGE_MAJOR_6D)
    safe_pages = jnp.clip(pages, 0, total_pages - 1)
    rep_pages = jnp.repeat(safe_pages, 2)
    parities = jnp.tile(jnp.array([0, 1], dtype=jnp.int32), safe_pages.shape[0])
    parities, _ = jax.lax.optimization_barrier((parities, rep_pages))
    indices_2d = jnp.stack([rep_pages, parities], axis=1)
    dnums = jax.lax.GatherDimensionNumbers(offset_dims=(1, 2, 3, 4), collapsed_slice_dims=(0, 1), start_index_map=(0, 1))
    gathered = jax.lax.gather(cache_6d, indices_2d, dimension_numbers=dnums, slice_sizes=(1, 1, ps_half, words, packing, hd), mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS)
    gathered = _jax_k_with_layout(gathered, major_to_minor=_PAGE_MAJOR_5D)
    return _jax_k_with_layout(jnp.reshape(gathered, (safe_pages.shape[0], ps, words, packing, hd)), major_to_minor=_PAGE_MAJOR_5D)

def _write_page_group_page_major(kv_cache: Any, k: Any, v: Any, upd_pages: Any, upd_tokens: Any, first: int, num_upd: int, plan: Any) -> Any:
    """Merges and writes updated 5D pages `first .. first + num_upd` in place."""
    ps, nkv, hd = (plan.page_size, plan.num_kv_heads, plan.head_dim)
    upd_pages_grp = jax.lax.dynamic_slice(upd_pages, (first,), (num_upd,))
    words, packing = (kv_cache.shape[2], kv_cache.shape[3])
    upd_tok = upd_tokens[first * ps:(first + num_upd) * ps]
    idx = jnp.maximum(upd_tok, 0)
    k_tok = jnp.take(k, idx, axis=0, mode='clip')
    v_tok = jnp.take(v, idx, axis=0, mode='clip')
    kv_interleaved = jnp.stack([k_tok, v_tok], axis=2).reshape(num_upd * ps, 2 * nkv, hd)
    pad_lanes = words * packing - 2 * nkv
    if pad_lanes:
        kv_interleaved = jnp.pad(kv_interleaved, ((0, 0), (0, pad_lanes), (0, 0)))
    fresh = kv_interleaved.reshape(num_upd, ps, words, packing, hd)
    old = _gather_pages_5d(kv_cache, upd_pages_grp)
    is_new = (upd_tok >= 0).reshape(num_upd, ps, 1, 1, 1)
    src = jnp.where(is_new, fresh, old)
    if kv_cache.shape[0] == 1:
        return _jax_k_with_layout(src[:1], major_to_minor=_PAGE_MAJOR_5D)
    src = _jax_k_color(src, 'vmem', is_output=True)
    src = _jax_k_with_layout(src, major_to_minor=_PAGE_MAJOR_5D)
    dest = _jax_k_with_layout(kv_cache, major_to_minor=_PAGE_MAJOR_5D)

    def page_step(u: Any, cache: Any) -> Any:
        page = jax.lax.dynamic_slice(src, (u, 0, 0, 0, 0), (1, ps, words, packing, hd))
        cache = jax.lax.dynamic_update_slice(cache, page, (champion.smem_scalar(upd_pages, first + u), 0, 0, 0, 0))
        return _jax_k_with_layout(cache, major_to_minor=_PAGE_MAJOR_5D)
    return champion.smem_for_loop(0, num_upd, dest, page_step)

def _write_new_tokens_direct_page_major(kv_cache: Any, k: Any, v: Any, upd_pages: Any, upd_tokens: Any, num_live_pages: Any, plan: Any) -> Any:
    """Writes new K/V tokens per page via direct contiguous slices into VMEM."""
    t, ps, nkv, hd = (plan.num_tokens, plan.page_size, plan.num_kv_heads, plan.head_dim)
    words, packing = (kv_cache.shape[2], kv_cache.shape[3])
    pad_lanes = words * packing - 2 * nkv
    num_upd = plan.num_update_pages
    tok_2d = upd_tokens.reshape(num_upd, ps)
    is_new_2d = tok_2d >= 0
    min_tok = jnp.min(jnp.where(is_new_2d, tok_2d, t), axis=1)
    base_tok = jnp.clip(min_tok, 0, t - ps)
    is_full = (tok_2d[:, 0] >= 0) & (tok_2d[:, -1] >= 0) & (tok_2d[:, 0] == base_tok)
    live_mask = jnp.arange(num_upd, dtype=jnp.int32) < num_live_pages
    full_mask = live_mask & is_full
    part_mask = live_mask & ~is_full
    u_iota = jnp.arange(num_upd, dtype=jnp.int32)
    full_pos = jnp.cumsum(full_mask.astype(jnp.int32)) - 1
    num_full = jnp.sum(full_mask.astype(jnp.int32))
    full_u = jnp.zeros(num_upd, dtype=jnp.int32).at[jnp.where(full_mask, full_pos, num_upd - 1)].set(u_iota)
    full_pages = _jax_k_color(jnp.maximum(upd_pages[full_u], 0), 'smem', is_output=False)
    full_base = _jax_k_color(jnp.maximum(base_tok[full_u], 0), 'smem', is_output=False)
    part_pos = jnp.cumsum(part_mask.astype(jnp.int32)) - 1
    num_part = jnp.sum(part_mask.astype(jnp.int32))
    part_u = jnp.zeros(num_upd, dtype=jnp.int32).at[jnp.where(part_mask, part_pos, num_upd - 1)].set(u_iota)
    part_pages = _jax_k_color(jnp.maximum(upd_pages[part_u], 0), 'smem', is_output=False)
    part_base = _jax_k_color(jnp.maximum(base_tok[part_u], 0), 'smem', is_output=False)
    slot_iota = jnp.arange(ps, dtype=jnp.int32)[None, :]
    first_slot = jnp.clip(jnp.min(jnp.where(is_new_2d, slot_iota, ps), axis=1), 0, ps - 1)
    shift_all = jnp.clip(min_tok - base_tok - first_slot, -(ps - 1), ps - 1)
    part_shift = _jax_k_color(shift_all[part_u] + ps, 'smem', is_output=False)
    part_u_smem = _jax_k_color(jnp.maximum(part_u, 0), 'smem', is_output=False)
    kv_inter = jnp.stack([k, v], axis=2).reshape(t, 2 * nkv, hd)
    if pad_lanes:
        kv_inter = jnp.pad(kv_inter, ((0, 0), (0, pad_lanes), (0, 0)))
    kv_packed = _jax_k_with_layout(kv_inter.reshape(t, words, packing, hd), major_to_minor=(0, 1, 2, 3))
    dest = _jax_k_with_layout(kv_cache, major_to_minor=_PAGE_MAJOR_5D)

    def full_step(i: Any, cache: Any) -> Any:
        tok0 = champion.smem_scalar(full_base, i)
        page_id = champion.smem_scalar(full_pages, i)
        page = jax.lax.dynamic_slice(kv_packed, (tok0, 0, 0, 0), (ps, words, packing, hd)).reshape(1, ps, words, packing, hd)
        cache = jax.lax.dynamic_update_slice(cache, page, (page_id, 0, 0, 0, 0))
        return _jax_k_with_layout(cache, major_to_minor=_PAGE_MAJOR_5D)

    def part_step(i: Any, cache: Any) -> Any:
        u_idx = champion.smem_scalar(part_u_smem, i)
        tok0 = champion.smem_scalar(part_base, i)
        page_id = champion.smem_scalar(part_pages, i)
        pad_start = champion.smem_scalar(part_shift, i)
        tok_u = jax.lax.dynamic_slice(tok_2d, (u_idx, 0), (1, ps))
        is_new = (tok_u >= 0).reshape(1, ps, 1, 1, 1)
        kv_win = jax.lax.dynamic_slice(kv_packed, (tok0, 0, 0, 0), (ps, words, packing, hd))
        kv_pad = jnp.pad(kv_win, ((ps, ps), (0, 0), (0, 0), (0, 0)))
        fresh = jax.lax.dynamic_slice(kv_pad, (pad_start, 0, 0, 0), (ps, words, packing, hd)).reshape(1, ps, words, packing, hd)
        old = jax.lax.dynamic_slice(cache, (page_id, 0, 0, 0, 0), (1, ps, words, packing, hd))
        merged = _jax_k_with_layout(jnp.where(is_new, fresh, old), major_to_minor=_PAGE_MAJOR_5D)
        cache = jax.lax.dynamic_update_slice(cache, merged, (page_id, 0, 0, 0, 0))
        return _jax_k_with_layout(cache, major_to_minor=_PAGE_MAJOR_5D)
    dest = _jax_k_pipeline(lower=0, upper=num_full, init=dest, body=full_step, buffering_level=2, pipeline_loop_carried_dus=True)
    return champion.smem_for_loop(0, num_part, dest, part_step)

def _write_new_tokens_page_major(kv_cache: Any, k: Any, v: Any, upd_pages: Any, upd_tokens: Any, num_live_pages: Any, plan: Any) -> Any:
    """Writes new K/V tokens of all live sequences into a 5D page major cache."""
    ps, hd = (plan.page_size, plan.head_dim)
    if plan.num_tokens >= ps and kv_cache.shape[0] > 1:
        return _write_new_tokens_direct_page_major(kv_cache, k, v, upd_pages, upd_tokens, num_live_pages, plan)
    itemsize = jnp.dtype(kv_cache.dtype).itemsize
    page_bytes = ps * kv_cache.shape[2] * kv_cache.shape[3] * hd * itemsize
    max_group = max(2, champion.MAX_STAGED_UPDATE_BYTES // page_bytes)
    for first, count in champion.update_page_groups(plan.num_update_pages, max_group):
        kv_cache = _write_page_group_page_major(kv_cache, k, v, upd_pages, upd_tokens, first, count, plan)
    return kv_cache

def _linearize_pages_page_major(kv_cache: Any, page_table: Any, plan: Any) -> Any:
    """Gathers one sequence's 5D pages into `[2 * kvh, L, ps, hd]`.

  Args:
    kv_cache: `[total_pages, ps, words, packing, hd]` 5D cache.
    page_table: 1D `int32` sequence page indices `[L]`.
    plan: Static `RpaPrefillPlan`.

  Returns:
    Linearized `[2 * kvh, L, ps, hd]` sequence KV buffer.
  """
    nkv, ps, hd = (plan.num_kv_heads, plan.page_size, plan.head_dim)
    raw = _gather_pages_5d(kv_cache, page_table)
    flat = raw.reshape(raw.shape[0], ps, raw.shape[2] * raw.shape[3], hd)
    kv = flat[:, :, :2 * nkv, :].reshape(raw.shape[0], ps, nkv, 2, hd)
    kv = kv.transpose(3, 2, 0, 1, 4).reshape(2 * nkv, raw.shape[0], ps, hd)
    return _jax_k_with_layout(kv, major_to_minor=(0, 1, 2, 3), tiling=champion.cache_tiling(kv_cache.dtype))

def update_tables_page_major(kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, *, num_tokens: int, page_size: int, total_pages: int) -> Any:
    """Builds `(upd_pages, upd_tokens)` for 5D page major cache writeback.

  Args:
    kv_lens: `[max_num_seqs]` KV lengths.
    page_indices: Flat `[max_num_seqs * pages_per_seq]` page table.
    cu_q_lens: `[max_num_seqs + 1]` cumulative query lengths.
    distribution: `[3]` RPA distribution (`[decode_end, prefill_end,
      mixed_end]`); sequences `[distribution[0], distribution[2])` are updated.
    num_tokens: Static query token capacity `T`.
    page_size: Tokens per cache page.
    total_pages: Total number of pages in `kv_cache` (used to clamp unused
      page indices to `[0, total_pages - 1]`).

  Returns:
    `(upd_pages [U], upd_tokens [U * page_size])` as `int32`.
  """
    ns = kv_lens.shape[0]
    if page_indices.shape[0] % ns != 0:
        raise ValueError(f'page_indices length {page_indices.shape[0]} is not a multiple of max_num_seqs={ns}.')
    pages_per_seq = page_indices.shape[0] // ns
    bound = math.ceil(num_tokens / page_size) + 2 * ns - 1
    num_update_pages = max(2, min(bound, ns * pages_per_seq))
    seq_idx = jnp.arange(ns)
    live = (seq_idx >= distribution[0]) & (seq_idx < distribution[2])
    q_lens = jnp.where(live, cu_q_lens[1:] - cu_q_lens[:-1], 0)
    kv = jnp.where(live, kv_lens, 0)
    ctx = kv - q_lens
    first_page = ctx // page_size
    seq_pages = jnp.where(live, (kv + page_size - 1) // page_size - first_page, 0)
    pages_end = jnp.cumsum(seq_pages)
    u = jnp.minimum(jnp.arange(num_update_pages), jnp.maximum(pages_end[-1] - 1, 0))
    if ns <= 128:
        u_seq = jnp.minimum(jnp.sum(pages_end[:, None] <= u[None, :], axis=0, dtype=jnp.int32), ns - 1)
    else:
        u_seq = jnp.minimum(jnp.searchsorted(pages_end, u, side='right'), ns - 1)
    lp = first_page[u_seq] + u - (pages_end - seq_pages)[u_seq]
    table = jnp.reshape(page_indices, (ns, pages_per_seq))
    pages = jnp.clip(table[u_seq, jnp.minimum(lp, pages_per_seq - 1)], 0, total_pages - 1)
    pos = lp[:, None] * page_size + jnp.arange(page_size)
    is_new = (pos >= ctx[u_seq][:, None]) & (pos < kv[u_seq][:, None])
    is_new &= pages_end[-1] > 0
    tokens = jnp.where(is_new, cu_q_lens[u_seq][:, None] + pos - ctx[u_seq][:, None], -1)
    flat = lambda x: jnp.reshape(x, (-1,)).astype(jnp.int32)
    return (flat(pages), flat(tokens))

def _rpa_prefill_page_major_kernel(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, upd_pages: Any, upd_tokens: Any, *, sm_scale: Any, plan: Any, q_scale: Any=None, k_scale: Any=None, v_scale: Any=None) -> Any:
    """jax_k kernel body of `rpa_prefill_page_major_jax_k`."""
    upd_pages = _jax_k_color(jnp.maximum(upd_pages, 0), 'smem', is_output=False)
    seq_idx = jnp.arange(plan.max_num_seqs, dtype=jnp.int32)
    live = (seq_idx >= distribution[0]) & (seq_idx < distribution[2])
    q_lens = jnp.where(live, cu_q_lens[1:] - cu_q_lens[:-1], 0)
    kv = jnp.where(live, kv_lens, 0)
    ctx = kv - q_lens
    seq_pages = jnp.where(live, (kv + plan.page_size - 1) // plan.page_size - ctx // plan.page_size, 0)
    num_live_pages = jnp.minimum(jnp.sum(seq_pages), plan.num_update_pages)
    kv_cache = _write_new_tokens_page_major(kv_cache, k, v, upd_pages, upd_tokens, num_live_pages, plan)
    out = champion.run_prefill_sequences(q, kv_cache, kv_lens, page_indices, cu_q_lens, distribution, sm_scale=sm_scale, plan=plan, linearize_fn=_linearize_pages_page_major, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, skip_decode_prefix=True)
    return (out, kv_cache)

def _rpa_prefill_page_major_jax_k(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, schedule: Any=None, *, sm_scale: Any=1.0, max_rows_per_group: int=4096, pages_per_block: Any=None, async_kv: Any=None, kv_loop_hints: Any=None, sliding_window: Any=None, q_scale: Any=None, k_scale: Any=None, v_scale: Any=None) -> Any:
    """5D page major RPA prefill over `[distribution[0], distribution[2])`.

  Skips decode sequences `[0, distribution[0])` in both KV cache writeback and
  attention.

  Args:
    q: `[T, num_q_heads, head_dim]` queries.
    k: `[T, num_kv_heads, head_dim]` new keys.
    v: `[T, num_kv_heads, head_dim]` new values.
    kv_cache: `[total_pages, page_size, words, packing, head_dim]` 5D cache.
    kv_lens: `[max_num_seqs]` KV lengths including new tokens.
    page_indices: `[max_num_seqs * pages_per_seq]` flat page table.
    cu_q_lens: `[max_num_seqs + 1]` cumulative query lengths.
    distribution: `[3]` RPA v3 distribution `(decode_end, prefill_end,
      mixed_end)`.
    schedule: `rpa_prefill_page_major_schedule` `(upd_pages, upd_tokens)` tuple,
      or None to compute inside the call.
    sm_scale: Softmax scale applied to `Q K^T`.
    max_rows_per_group: Upper bound on query rows per row group.
    pages_per_block: KV pages per block override.
    async_kv: Async KV prefetch override.
    kv_loop_hints: Pipeliner options of the KV loop.
    sliding_window: Optional sliding window size.
    q_scale: Optional query quantization scale.
    k_scale: Optional key dequantization scale.
    v_scale: Optional value dequantization scale.

  Returns:
    `(output [T, num_q_heads, head_dim], updated kv_cache)`.
  """
    champion.check_dtypes(q, k, v, kv_cache)
    if kv_cache.ndim != 5:
        raise ValueError(f'5D page major rpa_prefill expects a 5D kv_cache, got {kv_cache.shape}.')
    expected_packing = 4 if jnp.dtype(kv_cache.dtype) == champion.FP8_KV_DTYPE else 2
    if kv_cache.shape[3] != expected_packing:
        raise ValueError(f'5D page major kv_cache packing axis {kv_cache.shape[3]} does not match {kv_cache.dtype} (expected {expected_packing}).')
    if sliding_window is not None and sliding_window <= 0:
        raise ValueError(f'sliding_window={sliding_window!r} must be positive.')
    plan = make_page_major_plan(q.shape, kv_cache.shape, page_indices.shape[0], kv_lens.shape[0], num_kv_heads=k.shape[1], max_rows_per_group=max_rows_per_group, pages_per_block=pages_per_block, async_kv=async_kv, sliding_window=sliding_window)
    if kv_loop_hints is not None:
        plan = dataclasses.replace(plan, kv_loop_hints=kv_loop_hints)
    if schedule is not None:
        if len(schedule) != 2:
            raise ValueError(f'Expected a 2-tuple (upd_pages, upd_tokens) schedule from rpa_prefill_page_major_schedule, got length {len(schedule)}.')
        upd_pages, upd_tokens = schedule
    else:
        upd_pages, upd_tokens = update_tables_page_major(kv_lens, page_indices, cu_q_lens, distribution, num_tokens=plan.num_tokens, page_size=plan.page_size, total_pages=int(kv_cache.shape[0]))
    return _rpa_prefill_page_major_kernel(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution, upd_pages, upd_tokens, sm_scale=sm_scale, plan=plan, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)

@functools.cache
def _jitted_rpa_prefill_page_major(with_schedule: Any=False, cache_sharding: Any=None, **static_kwargs: Any) -> Any:
    """Returns the jitted `_rpa_prefill_page_major_jax_k` for a cache sharding."""
    in_shardings = (None, None, None, cache_sharding) + (None,) * (5 if with_schedule else 4)
    return jax.jit(functools.partial(_rpa_prefill_page_major_jax_k, **static_kwargs), donate_argnums=(3,), in_shardings=in_shardings, out_shardings=(None, cache_sharding))

def rpa_prefill_page_major_jax_k(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, schedule: Any=None, **options: Any) -> Any:
    """Jitted 5D page major RPA prefill over `[distribution[0], distribution[2])`.

  Accepts 5D page major caches `[total_pages, page_size, words, packing,
  head_dim]` (`bfloat16` or `float8_e4m3fn`), donating the cache in place and
  skipping decode sequences `[0, distribution[0])` in both KV writeback and
  attention. Because decode sequences are skipped, token rows
  `out[:cu_q_lens[distribution[0]]]` (and any padding past
  `cu_q_lens[distribution[2]]`) are zero initialized. Use
  `ragged_paged_attention_prefill_jax_k` to preserve decode prefix rows from
  `queries`.

  Args:
    q: `[T, num_q_heads, head_dim]` queries of all sequences.
    k: `[T, num_kv_heads, head_dim]` new keys.
    v: `[T, num_kv_heads, head_dim]` new values.
    kv_cache: 5D page major KV cache, donated.
    kv_lens: `[max_num_seqs]` KV length of each sequence, new tokens included.
    page_indices: `[max_num_seqs * pages_per_seq]` flat page table.
    cu_q_lens: `[max_num_seqs + 1]` cumulative query lengths.
    distribution: `[3]` RPA v3 distribution.
    schedule: `rpa_prefill_page_major_schedule` `(upd_pages, upd_tokens)` tuple,
      or None to build inside the call.
    **options: Static keyword options of `_rpa_prefill_page_major_jax_k` (such as
      `sm_scale`, `sliding_window`, `q_scale`, `k_scale`, `v_scale`,
      `max_rows_per_group`, `pages_per_block`, `async_kv`, `kv_loop_hints`).

  Returns:
    `(output [T, num_q_heads, head_dim], updated kv_cache)`.
  """
    options.pop('page_major', None)
    args = (q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution)
    if schedule is not None:
        args += (tuple(schedule),)
    jitted = _jitted_rpa_prefill_page_major(schedule is not None, getattr(kv_cache, 'sharding', None), **options)
    return jitted(*args)

@functools.cache
def _jitted_page_major_schedule(num_tokens: int, page_size: int, total_pages: int) -> Any:
    """Returns the jitted 5D page major schedule builder."""

    def build(kv_lens, page_indices, cu_q_lens, distribution):
        return update_tables_page_major(kv_lens, page_indices, cu_q_lens, distribution, num_tokens=num_tokens, page_size=page_size, total_pages=total_pages)
    return jax.jit(build)

def rpa_prefill_page_major_schedule(q: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, *, num_kv_heads: Any=None) -> Any:
    """Builds `(upd_pages, upd_tokens)` for `rpa_prefill_page_major_jax_k`.

  Args:
    q: Queries; only the shape is used.
    kv_cache: 5D page major KV cache; only the shape is used.
    kv_lens: As in `rpa_prefill_page_major_jax_k`.
    page_indices: As in `rpa_prefill_page_major_jax_k`.
    cu_q_lens: As in `rpa_prefill_page_major_jax_k`.
    distribution: As in `rpa_prefill_page_major_jax_k`.
    num_kv_heads: Optional KV head count for shape validation.

  Returns:
    `(upd_pages, upd_tokens)` `int32` tables.
  """
    if kv_cache.ndim != 5:
        raise ValueError(f'Expected 5D page major kv_cache, got {kv_cache.shape}.')
    if num_kv_heads is not None or kv_cache.shape[3] == 2:
        make_page_major_plan(tuple(q.shape), tuple(kv_cache.shape), page_indices.shape[0], kv_lens.shape[0], num_kv_heads=num_kv_heads)
    return _jitted_page_major_schedule(int(q.shape[0]), int(kv_cache.shape[1]), int(kv_cache.shape[0]))(kv_lens, page_indices, cu_q_lens, distribution)

def ragged_paged_attention_prefill_jax_k(queries: Any, keys: Any, values: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, *, use_causal_mask: Any=True, update_kv_cache: Any=True, skip_kv_mask: Any=False, sm_scale: Any=1.0, sliding_window: Any=None, soft_cap: Any=None, out_dtype: Any=None, mask_value: Any=None, q_scale: Any=None, k_scale: Any=None, v_scale: Any=None, chunk_prefill_size: Any=None, d_block_sizes: Any=None, p_block_sizes: Any=None, m_block_sizes: Any=None, vmem_limit_bytes: Any=None, debug_mode: Any=False, disable_bounds_checks: Any=True, disable_semaphore_checks: Any=True, max_rows_per_group: int=4096, pages_per_block: Any=None, async_kv: Any=None, kv_loop_hints: Any=None, preserve_non_prefill_queries: Any=True) -> Any:
    """Executes `[distribution[0], distribution[2])` on a 5D page major KV cache.

  Matches the signature of standard serving's `ragged_paged_attention` (and
  `rpa_decode`'s `ragged_paged_attention_decode_jax_k`), preserving token rows
  outside `[cu_q_lens[distribution[0]], cu_q_lens[distribution[2]])` from
  `queries` so decode and prefill can chain in place on a shared 5D cache.
  Intentionally unjitted so callers can compose it inside an outer
  `@jax.jit(..., donate_argnames=...)` without nested jit boundaries.

  Args:
    queries: `[max_num_tokens, num_q_heads, head_dim]` queries (with any decode
      prefix `[0, cu_q_lens[distribution[0]])` already populated).
    keys: `[max_num_tokens, num_kv_heads, head_dim]` new keys.
    values: `[max_num_tokens, num_kv_heads, head_dim]` new values.
    kv_cache: 5D page major KV cache `[total_pages, page_size, words, packing,
      head_dim]`.
    kv_lens: `[max_num_seqs]` KV lengths.
    page_indices: `[max_num_seqs * pages_per_seq]` flat page table.
    cu_q_lens: `[max_num_seqs + 1]` cumulative query lengths.
    distribution: `[3]` `(decode_end, prefill_end, mixed_end)`.
    use_causal_mask: Must be True.
    update_kv_cache: Must be True.
    skip_kv_mask: Must be False.
    sm_scale: Softmax scale.
    sliding_window: Optional sliding window size.
    soft_cap: Unsupported; must be None.
    out_dtype: Optional output dtype (`None`, `bfloat16`, or `float32`).
    mask_value: Unused compatibility parameter.
    q_scale: Optional query quantization scale.
    k_scale: Optional key dequantization scale.
    v_scale: Optional value dequantization scale.
    chunk_prefill_size: Unused compatibility parameter.
    d_block_sizes: Unused compatibility parameter.
    p_block_sizes: Unused compatibility parameter.
    m_block_sizes: Unused compatibility parameter.
    vmem_limit_bytes: Unused compatibility parameter.
    debug_mode: Unused compatibility parameter.
    disable_bounds_checks: Unused compatibility parameter.
    disable_semaphore_checks: Unused compatibility parameter.
    max_rows_per_group: Upper bound on query rows per row group.
    pages_per_block: Optional KV pages per block override.
    async_kv: Optional async KV prefetch override.
    kv_loop_hints: Optional KV loop pipeliner options.
    preserve_non_prefill_queries: Whether to preserve non prefill rows from
      `queries`. Callers passing `distribution[0] == 0` where trailing padding
      rows may be zero filled can set False to skip a full tensor HBM blend
      pass.

  Returns:
    `(outputs, updated_kv_cache)` with prefill/mixed rows populated.
  """
    del mask_value, chunk_prefill_size, d_block_sizes, p_block_sizes
    del m_block_sizes, vmem_limit_bytes, debug_mode
    del disable_bounds_checks, disable_semaphore_checks
    if not use_causal_mask:
        raise NotImplementedError('Non-causal masking is not supported by jax_k RPA prefill.')
    if not update_kv_cache:
        raise NotImplementedError('update_kv_cache=False is not supported by jax_k RPA prefill.')
    if skip_kv_mask:
        raise NotImplementedError('skip_kv_mask=True is not supported by jax_k RPA prefill.')
    if soft_cap is not None:
        raise NotImplementedError('soft_cap is not supported by jax_k RPA prefill.')
    actual_out_dtype = jnp.dtype(queries.dtype) if out_dtype is None else jnp.dtype(out_dtype)
    if actual_out_dtype not in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)):
        raise NotImplementedError(f'out_dtype={out_dtype} is not supported by jax_k RPA prefill.')
    out, updated_kv_cache = _rpa_prefill_page_major_jax_k(queries, keys, values, kv_cache, kv_lens, page_indices, cu_q_lens, distribution, sm_scale=sm_scale, max_rows_per_group=max_rows_per_group, pages_per_block=pages_per_block, async_kv=async_kv, kv_loop_hints=kv_loop_hints, sliding_window=sliding_window, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)
    if not preserve_non_prefill_queries:
        return (out.astype(actual_out_dtype), updated_kv_cache)
    max_seqs = kv_lens.shape[0]
    start_tok = cu_q_lens[jnp.clip(distribution[0], 0, max_seqs)]
    end_tok = cu_q_lens[jnp.clip(distribution[2], 0, max_seqs)]
    tok_idx = jnp.arange(queries.shape[0], dtype=jnp.int32)[:, None, None]
    is_prefill_tok = (tok_idx >= start_tok) & (tok_idx < end_tok)
    return (jnp.where(is_prefill_tok, out.astype(actual_out_dtype), queries.astype(actual_out_dtype)), updated_kv_cache)

rpa_prefill_page_major = rpa_prefill_page_major_jax_k
ragged_paged_attention_prefill = ragged_paged_attention_prefill_jax_k
