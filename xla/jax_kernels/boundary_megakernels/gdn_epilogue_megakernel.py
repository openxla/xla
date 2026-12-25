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

"""Expanded boundary plain JAX megakernel for the GDN neighborhood.

Targets the linear attention layers:
  1. `gdn_norm_gate_fp8_out_proj`: Explicit M tiled pipelined loop and scoped
     fusion swallowing `RMSNormGated(core_attn_out, z, norm_w)` plus rearrange,
     `DynamicFP8Quant`, and FP8 `out_proj` (`w_q: [1024, 4096]`).
  2. Cut A (`_ragged_seq_prefill_with_out_proj_kernel`): Expands the GDN chunked
     prefill pipelined loop all the way through `RMSNormGated * SiLU(z) +
     DynamicFP8Quant + out_proj` in VMEM using zero initialized output buffers
     (preventing trailing padding NaNs) and native `T(32,128)(4,1)` FP8 weight
     tiling.
  3. Cut B (`_ragged_seq_prefill_with_norm_gate_quant_kernel`): Expands the GDN
     chunked prefill loop through `RMSNormGated * SiLU(z) + DynamicFP8Quant` in
     VMEM, writing only `f8[blk, 1024]` (`0.5 MiB/blk`, 2x smaller DMA than
     bf16 and 8x smaller than `bf16[blk, 4096]`) plus `f32[T]` scales, followed
     by a single full matrix FP8 `out_proj` dot.
"""

from typing import Any

import jax
import jax.numpy as jnp

from xla.jax_kernels.boundary_megakernels import common
from xla.jax_kernels.fused_conv1d_gdn import champion as gdn_champion


def _gdn_epilogue_tile_body(
    core_out_2d: jax.Array,
    z_2d: jax.Array,
    norm_w: jax.Array,
    out_w_q: jax.Array,
    out_w_s: jax.Array | None,
    *,
    num_v_heads: int,
    head_v_dim: int,
    eps: float,
    norm_before_gate: bool,
    activation: str,
    quantize_activation: bool,
) -> jax.Array:
  """Computes `RMSNormGated(core_out, z) -> DynamicFP8Quant -> out_proj`."""
  bm = core_out_2d.shape[0]
  x_3d = core_out_2d.reshape(bm, num_v_heads, head_v_dim)
  z_3d = z_2d.reshape(bm, num_v_heads, head_v_dim)
  gated_3d = common.rms_norm_gated_vmem(
      x_3d,
      z_3d,
      norm_w,
      eps=eps,
      norm_before_gate=norm_before_gate,
      activation=activation,
  )
  gated_2d = gated_3d.reshape(bm, num_v_heads * head_v_dim)
  return common.linear_quant_or_bf16_vmem(
      gated_2d,
      out_w_q,
      out_w_s,
      quantize_activation=quantize_activation,
  )


def gdn_norm_gate_fp8_out_proj(
    core_attn_out: jax.Array,
    z: jax.Array,
    norm_w: jax.Array,
    out_w_q: jax.Array,
    out_w_s: jax.Array | None,
    *,
    num_v_heads: int,
    head_v_dim: int,
    eps: float = 1e-6,
    norm_before_gate: bool = True,
    activation: str = "silu",
    quantize_activation: bool = True,
    vmem_kib: int = common.DEFAULT_VMEM_KIB,
    tile_m_override: int | None = None,
    buffering_level_override: int | None = None,
    use_pipeline_override: bool | None = None,
) -> jax.Array:
  """Fuses GDN post core `RMSNormGated * SiLU(z) + DynamicFP8Quant + out`."""
  v_dim = num_v_heads * head_v_dim
  x_2d = jnp.reshape(core_attn_out, (-1, v_dim))
  z_2d = jnp.reshape(z, (-1, v_dim))
  num_tokens = x_2d.shape[0]
  out_dim = out_w_q.shape[1]
  elem_bytes = jnp.dtype(x_2d.dtype).itemsize

  weight_bytes = out_w_q.size * jnp.dtype(out_w_q.dtype).itemsize
  total_act_bytes = num_tokens * (2 * v_dim + out_dim) * elem_bytes
  use_pipeline = (
      use_pipeline_override
      if use_pipeline_override is not None
      else (
          total_act_bytes >= common.MIN_PIPELINE_ACTIVATION_BYTES
          and weight_bytes <= common.MAX_PINNED_WEIGHT_BYTES
      )
  )

  if use_pipeline:
    dma_bytes_per_token = (2 * v_dim + out_dim) * elem_bytes
    scratch_bytes_per_token = v_dim * (elem_bytes + 1)
    if tile_m_override is not None:
      tile_m = tile_m_override
      buf_lvl = buffering_level_override or 2
    else:
      tile_m, buf_lvl = common.choose_pipeline_schedule(
          num_tokens,
          dma_bytes_per_token,
          scratch_bytes_per_token,
          pinned_bytes=weight_bytes,
          vmem_kib=vmem_kib,
          min_tile_for_double_buffer=256,
          max_tile=256,
      )
      if buffering_level_override is not None:
        buf_lvl = buffering_level_override
    if tile_m < num_tokens and (num_tokens % tile_m) == 0:
      num_tiles = num_tokens // tile_m
      x_in = common.pin_2d_layout(x_2d)
      z_in = common.pin_2d_layout(z_2d)
      out_init = common.pin_2d_layout(
          jnp.empty((num_tokens, out_dim), dtype=x_2d.dtype)
      )
      # Pin only the 2D projection weight in VMEM; leave tiny 1D vectors
      # uncolored so XLA MSA places them without small chunk copy start overlap
      # under 24 MiB scoped VMEM.
      wq_v = common.color_memory(out_w_q, "vmem", is_output=False)

      def _body(step: jax.Array, out_acc: jax.Array) -> jax.Array:
        t0 = step * tile_m
        x_t = common.block_slice(
            x_in,
            index=(t0, 0),
            block_shape=(tile_m, v_dim),
            immediate_revisiting=True,
        )
        z_t = common.block_slice(
            z_in,
            index=(t0, 0),
            block_shape=(tile_m, v_dim),
            immediate_revisiting=True,
        )
        out_t = _gdn_epilogue_tile_body(
            x_t,
            z_t,
            norm_w,
            wq_v,
            out_w_s,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            eps=eps,
            norm_before_gate=norm_before_gate,
            activation=activation,
            quantize_activation=quantize_activation,
        )
        out_t = common.pin_2d_layout(
            common.color_memory(out_t, "vmem", is_output=True)
        )
        return common.block_update(
            out_acc, out_t, index=(t0, 0), disjoint_read_write_regions=True
        )

      return common.pipelined_loop(
          grid=num_tiles,
          init=out_init,
          body=_body,
          buffering_level=buf_lvl,
          scoped_vmem_limit_kib=vmem_kib,
          post_fusion_pipelined=True,
          pipeline_loop_carried_dus=True,
          immediate_revisiting=False,
          has_dus=True,
      )

  @common.scoped_fusion(
      scoped_vmem_limit_kib=vmem_kib,
      buffering_level=2,
      allow_split=True,
  )
  def _flat_gdn_epilogue(
      x_in: Any, z_in: Any, nw_in: Any, wq_in: Any, ws_in: Any
  ) -> Any:
    return _gdn_epilogue_tile_body(
        x_in,
        z_in,
        nw_in,
        wq_in,
        ws_in,
        num_v_heads=num_v_heads,
        head_v_dim=head_v_dim,
        eps=eps,
        norm_before_gate=norm_before_gate,
        activation=activation,
        quantize_activation=quantize_activation,
    )

  return _flat_gdn_epilogue(x_2d, z_2d, norm_w, out_w_q, out_w_s)


def _align_to(x: int, multiple: int) -> int:
  return ((x + multiple - 1) // multiple) * multiple


def _with_t8_layout(x: jax.Array, major_to_minor: tuple[int, ...]) -> jax.Array:
  if len(major_to_minor) < 2 or x.shape[major_to_minor[-2]] < 8:
    return common.with_layout(x, major_to_minor=major_to_minor)
  itemsize = jnp.dtype(x.dtype).itemsize
  if itemsize == 1:
    tiling: tuple[tuple[int, ...], ...] = ((32, 128), (4, 1))
  elif itemsize == 2:
    tiling = ((8, 128), (2, 1))
  else:
    tiling = ((8, 128),)
  return common.with_layout(x, major_to_minor=major_to_minor, tiling=tiling)


def _unpadded_block_slice(
    src: jax.Array,
    block_shape: tuple[int, ...],
    index: tuple[Any, ...],
) -> jax.Array:
  return common.block_slice(src, index, block_shape, immediate_revisiting=True)


def _unpadded_block_update(
    dst: jax.Array,
    tile: jax.Array,
    index: tuple[Any, ...],
    *,
    disjoint_read_write_regions: bool = False,
) -> jax.Array:
  return common.block_update(
      dst,
      tile,
      index=index,
      disjoint_read_write_regions=disjoint_read_write_regions,
  )


def _default_conv_layout_is_transposed(n_slots: int, n_taps: int) -> bool:
  def pad(x: int) -> int:
    return 1 << (x - 1).bit_length() if x < 8 else _align_to(x, 8)

  if pad(n_taps) == n_taps:
    return False
  return pad(n_slots) == n_slots or n_taps * pad(n_slots) < n_slots * pad(
      n_taps
  )


def _fast_cumsum_axis0(x: jax.Array, length: int) -> jax.Array:
  m2m = tuple(range(x.ndim))
  out = common.with_layout(x, m2m)
  step = 1
  while step < length:
    pad_spec = [(step, 0)] + [(0, 0)] * (x.ndim - 1)
    out = common.with_layout(out + jnp.pad(out[:-step], pad_spec), m2m)
    step *= 2
  return out


def _tokens_to_heads(
    x: jax.Array, c_blk: int, chunk_size: int, num_heads: int, head_dim: int
) -> jax.Array:
  x_5d = common.with_layout(
      x.reshape(c_blk, chunk_size // 8, 8, num_heads, head_dim),
      major_to_minor=(0, 1, 3, 2, 4),
  )
  x_perm = common.with_layout(
      jnp.transpose(x_5d, (0, 3, 1, 2, 4)),
      major_to_minor=(0, 1, 2, 3, 4),
  )
  return common.with_layout(
      x_perm.reshape(c_blk * num_heads, chunk_size, head_dim),
      (0, 1, 2),
  )


def _heads_to_tokens(
    x: jax.Array, c_blk: int, chunk_size: int, num_heads: int, head_dim: int
) -> jax.Array:
  x_5d = _with_t8_layout(
      x.reshape(c_blk, num_heads, chunk_size // 8, 8, head_dim),
      (0, 1, 2, 3, 4),
  )
  x_perm = _with_t8_layout(
      jnp.transpose(x_5d, (0, 2, 3, 1, 4)),
      (0, 1, 3, 2, 4),
  )
  return _with_t8_layout(
      x_perm.reshape(c_blk * chunk_size, num_heads * head_dim),
      (0, 1),
  )


def _build_chunk_masks(
    chunk_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, tuple[jax.Array, ...], jax.Array]:
  strict_rows = [[i > j for j in range(chunk_size)] for i in range(chunk_size)]
  causal_rows = [[i >= j for j in range(chunk_size)] for i in range(chunk_size)]
  strict_lower = jnp.asarray(strict_rows, dtype=jnp.bool_)[None, :, :]
  causal_mask = jnp.asarray(causal_rows, dtype=jnp.bool_)[None, :, :]
  eye = jnp.eye(chunk_size, dtype=jnp.float32)[None, :, :]
  tri_masks = []
  step = 1
  while step < chunk_size:
    step_rows = []
    for i in range(chunk_size):
      blk_i = i // step
      step_rows.append([
          (blk_i == (j // step) + 1) and ((blk_i & 1) == 1)
          for j in range(chunk_size)
      ])
    tri_masks.append(jnp.asarray(step_rows, dtype=jnp.bool_)[None, :, :])
    step *= 2
  last_col_mask = jnp.asarray(
      [j == chunk_size - 1 for j in range(chunk_size)], dtype=jnp.bool_
  )[None, :]
  return strict_lower, causal_mask, eye, tuple(tri_masks), last_col_mask


def _solve_unit_lower_tri_rhs(
    l_strict: jax.Array,
    vk_rhs: jax.Array,
    eye: jax.Array,
    tri_masks: tuple[jax.Array, ...],
) -> jax.Array:
  m_mat = _with_t8_layout(
      (eye + l_strict.astype(jnp.float32)).astype(jnp.bfloat16), (0, 1, 2)
  )
  for mask_step in tri_masks:
    p_sub = jnp.where(mask_step, m_mat, 0).astype(jnp.bfloat16)
    dot_update = jax.lax.dot(
        p_sub,
        m_mat.astype(jnp.bfloat16),
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    m_mat = _with_t8_layout(
        jnp.where(mask_step, 0.0, m_mat.astype(jnp.float32)) - dot_update,
        (0, 1, 2),
    )
  return jax.lax.dot(
      m_mat.astype(jnp.bfloat16),
      vk_rhs.astype(jnp.bfloat16),
      dimension_numbers=(((2,), (1,)), ((0,), (0,))),
      preferred_element_type=jnp.float32,
  )


def _gdn_chunk_core_step(
    qkv_tile: jax.Array,
    c_prev_8: jax.Array,
    r_prev: jax.Array,
    c_init_v: jax.Array,
    rel_start: jax.Array,
    valid_rows: jax.Array,
    g_cs: jax.Array,
    beta_h: jax.Array,
    conv_w_rows: tuple[jax.Array, ...],
    conv_b_v: jax.Array | None,
    strict_lower: jax.Array,
    causal_mask: jax.Array,
    eye: jax.Array,
    tri_masks: tuple[jax.Array, ...],
    last_col_mask: jax.Array,
    *,
    is_first_blk: bool,
    blk_tokens: int,
    c_blk: int,
    chunk_size: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    prev_k: int,
    scale: float,
    out_dtype: Any,
    rec_dtype: Any,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Executes one GDN chunked prefill block wholly in VMEM."""
  kq_dim = n_kq * d_k
  v_per_kq = n_v // n_kq
  qg_dim_nums = (((1,), (1,)), ((0,), (0,)))
  kg_dim_nums = (((2,), (1,)), ((0,), (0,)))

  qkv_f32 = common.with_layout(qkv_tile.astype(jnp.float32), (0, 1))
  prev_8_f32 = common.with_layout(c_prev_8.astype(jnp.float32), (0, 1))
  x_8 = common.with_layout(jnp.concatenate([prev_8_f32, qkv_f32], axis=0), (0, 1))
  if is_first_blk:
    hist_off = rel_start + jnp.int32(8 - prev_k)
    x_8 = common.with_layout(
        jax.lax.dynamic_update_slice(x_8, c_init_v, (hist_off, 0)), (0, 1)
    )
  c_next_8 = common.with_layout(x_8[blk_tokens : blk_tokens + 8, :], (0, 1))
  acc = qkv_f32 * conv_w_rows[prev_k][None, :]
  for k in range(prev_k):
    shift_offset = (8 - prev_k) + k
    acc = (
        acc
        + x_8[shift_offset : shift_offset + blk_tokens, :]
        * conv_w_rows[k][None, :]
    )
  if conv_b_v is not None:
    acc = acc + conv_b_v[None, :]
  conv_out = common.with_layout(
      jnp.where(valid_rows, jax.nn.silu(acc), 0.0), (0, 1)
  )

  q_raw = _tokens_to_heads(conv_out[:, :kq_dim], c_blk, chunk_size, n_kq, d_k)
  k_raw = _tokens_to_heads(
      conv_out[:, kq_dim : 2 * kq_dim], c_blk, chunk_size, n_kq, d_k
  )
  v_h = _tokens_to_heads(conv_out[:, 2 * kq_dim :], c_blk, chunk_size, n_v, d_v)
  q_norm = common.with_layout(
      q_raw
      * jax.lax.rsqrt(jnp.sum(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6)
      * scale,
      (0, 1, 2),
  )
  k_norm = common.with_layout(
      k_raw
      * jax.lax.rsqrt(jnp.sum(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6),
      (0, 1, 2),
  )
  v_beta = _with_t8_layout(
      (v_h * beta_h[:, :, None]).astype(jnp.bfloat16), (0, 1, 2)
  )

  qk_cat = common.with_layout(
      jnp.concatenate([q_norm, k_norm], axis=1), (0, 1, 2)
  )
  qk_k_t = common.with_layout(
      jax.lax.dot(
          qk_cat,
          k_norm,
          dimension_numbers=(((2,), (2,)), ((0,), (0,))),
          preferred_element_type=jnp.float32,
      ),
      (0, 1, 2),
  )
  qk_t_kq = qk_k_t[:, :chunk_size, :]
  kk_t_kq = qk_k_t[:, chunk_size:, :]
  q_kq_t = common.with_layout(jnp.swapaxes(q_norm, 1, 2), (0, 1, 2))
  k_kq_t = common.with_layout(jnp.swapaxes(k_norm, 1, 2), (0, 1, 2))
  if v_per_kq > 1:
    qk_t = jnp.repeat(qk_t_kq, v_per_kq, axis=0)
    kk_t = jnp.repeat(kk_t_kq, v_per_kq, axis=0)
    q_rep_t = jnp.repeat(q_kq_t, v_per_kq, axis=0)
    k_rep = jnp.repeat(k_norm, v_per_kq, axis=0)
    k_rep_t = jnp.repeat(k_kq_t, v_per_kq, axis=0)
  else:
    qk_t, kk_t, q_rep_t, k_rep, k_rep_t = (
        qk_t_kq,
        kk_t_kq,
        q_kq_t,
        k_norm,
        k_kq_t,
    )

  g_cs_col = g_cs[:, :, None]
  beta_col = beta_h[:, :, None]
  g_forward = common.with_layout(jnp.exp(g_cs), (0, 1))
  g_diff = g_cs_col - g_cs[:, None, :]
  gating_map = jnp.exp(jnp.where(causal_mask, g_diff, 0.0))
  l_mat = jnp.where(strict_lower, (kk_t * beta_col) * gating_map, 0.0)
  g_last_val = jnp.sum(jnp.where(last_col_mask, g_cs, 0.0), axis=-1)
  g_backward = common.with_layout(
      jnp.exp(jnp.minimum(g_last_val[:, None] - g_cs, 0.0)), (0, 1)
  )
  glast_all = jnp.exp(g_last_val)
  k_beta_g = (k_rep * (beta_h * g_forward)[:, :, None]).astype(jnp.bfloat16)
  vk_rhs = jnp.concatenate([v_beta.astype(jnp.bfloat16), k_beta_g], axis=2)
  uw = _solve_unit_lower_tri_rhs(l_mat, vk_rhs, eye, tri_masks)
  u_all = _with_t8_layout(uw[:, :, :d_v], (0, 1, 2))
  w_all = _with_t8_layout(uw[:, :, d_v:].astype(rec_dtype), (0, 1, 2))
  q_g_all = _with_t8_layout(
      (q_rep_t * g_forward[:, None, :]).astype(rec_dtype), (0, 1, 2)
  )
  aqk_all = _with_t8_layout(
      jnp.where(causal_mask, qk_t * gating_map, 0.0).astype(rec_dtype),
      (0, 1, 2),
  )
  kg_all = _with_t8_layout(
      (k_rep_t * g_backward[:, None, :]).astype(rec_dtype), (0, 1, 2)
  )

  r_cur = _with_t8_layout(r_prev, (0, 1, 2))
  r_prev_list = []
  v_new_list = []
  for sub_c in range(c_blk):
    c_lo = sub_c * n_v
    c_hi = (sub_c + 1) * n_v
    u_c = _with_t8_layout(u_all[c_lo:c_hi], (0, 1, 2))
    w_c = _with_t8_layout(w_all[c_lo:c_hi], (0, 1, 2))
    kg_c = _with_t8_layout(kg_all[c_lo:c_hi], (0, 1, 2))
    glast_c = glast_all[c_lo:c_hi]
    r_prev_list.append(r_cur)
    ws_c = jax.lax.dot(
        w_c,
        r_cur,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        preferred_element_type=jnp.float32,
    )
    v_new_c = _with_t8_layout((u_c - ws_c).astype(rec_dtype), (0, 1, 2))
    v_new_list.append(v_new_c)
    delta_s = jax.lax.dot(
        kg_c,
        v_new_c,
        dimension_numbers=kg_dim_nums,
        preferred_element_type=jnp.float32,
    )
    r_cur = _with_t8_layout(
        (r_cur.astype(jnp.float32) * glast_c[:, None, None] + delta_s).astype(
            rec_dtype
        ),
        (0, 1, 2),
    )
  r_next = r_cur
  r_prev_all = _with_t8_layout(jnp.concatenate(r_prev_list, axis=0), (0, 1, 2))
  v_new_all = _with_t8_layout(jnp.concatenate(v_new_list, axis=0), (0, 1, 2))
  qs_all = jax.lax.dot(
      q_g_all,
      r_prev_all,
      dimension_numbers=qg_dim_nums,
      preferred_element_type=jnp.float32,
  )
  attn_v_all = jax.lax.dot(
      aqk_all,
      v_new_all,
      dimension_numbers=(((2,), (1,)), ((0,), (0,))),
      preferred_element_type=jnp.float32,
  )
  out_all = _with_t8_layout((qs_all + attn_v_all).astype(out_dtype), (0, 1, 2))
  core_out_tile = _heads_to_tokens(out_all, c_blk, chunk_size, n_v, d_v)
  return core_out_tile, c_next_8, r_next


def _precompute_gdn_gates(
    b: jax.Array,
    a: jax.Array,
    neg_a_v: jax.Array,
    dt_b_v: jax.Array,
    start: jax.Array,
    end: jax.Array,
    *,
    num_tokens: int,
    num_chunks: int,
    num_outer: int,
    chunk_size: int,
    n_v: int,
    bh_step: int,
    aligned_bh: int,
) -> tuple[jax.Array, jax.Array]:
  tok_idx = jax.lax.broadcasted_iota(jnp.int32, (num_tokens, 1), 0)
  tok_valid = (tok_idx >= start) & (tok_idx < end)
  beta_all = jnp.where(
      tok_valid, jax.nn.sigmoid(b[:, :n_v].astype(jnp.float32)), 0.0
  )
  g_all = jnp.where(
      tok_valid,
      neg_a_v[None, :]
      * jax.nn.softplus(a[:, :n_v].astype(jnp.float32) + dt_b_v[None, :]),
      0.0,
  )
  g_2d_all = common.with_layout(
      g_all.reshape(num_chunks, chunk_size, n_v)
      .swapaxes(0, 1)
      .reshape(chunk_size, num_chunks * n_v),
      (0, 1),
  )
  g_cs_all = common.with_layout(_fast_cumsum_axis0(g_2d_all, chunk_size).T, (0, 1))
  beta_h_all = common.with_layout(
      beta_all.reshape(num_chunks, chunk_size, n_v)
      .swapaxes(0, 1)
      .reshape(chunk_size, num_chunks * n_v)
      .T,
      (0, 1),
  )
  if aligned_bh != bh_step:
    bh_pad = aligned_bh - bh_step
    g_cs_all = common.with_layout(
        jnp.pad(
            g_cs_all.reshape(num_outer, bh_step, chunk_size),
            ((0, 0), (0, bh_pad), (0, 0)),
        ).reshape(num_outer * aligned_bh, chunk_size),
        (0, 1),
    )
    beta_h_all = common.with_layout(
        jnp.pad(
            beta_h_all.reshape(num_outer, bh_step, chunk_size),
            ((0, 0), (0, bh_pad), (0, 0)),
        ).reshape(num_outer * aligned_bh, chunk_size),
        (0, 1),
    )
  return g_cs_all, beta_h_all


def _write_gdn_final_state(
    qkv_hbm: jax.Array,
    conv_hbm: jax.Array,
    rec_hbm: jax.Array,
    c_init_v: jax.Array,
    r_final: jax.Array,
    start: jax.Array,
    end: jax.Array,
    w_slot: jax.Array,
    w_valid: jax.Array,
    *,
    num_tokens: int,
    dim_size: int,
    prev_k: int,
    conv_dtype: Any,
    rec_dtype: Any,
    conv_m2m: tuple[int, ...],
) -> tuple[jax.Array, jax.Array]:
  q_len = end - start
  tail_off = jnp.clip(end - jnp.int32(prev_k), 0, num_tokens - prev_k)
  qkv_tail = _unpadded_block_slice(
      qkv_hbm, (prev_k, dim_size), (tail_off, 0)
  ).astype(jnp.float32)
  c_final_rows = []
  for i in range(prev_k):
    pos = end - jnp.int32(prev_k) + jnp.int32(i)
    from_seq = qkv_tail[0]
    for m in range(1, prev_k):
      from_seq = jnp.where((pos - tail_off) == m, qkv_tail[m], from_seq)
    from_hist = c_init_v[0]
    for m in range(1, prev_k):
      from_hist = jnp.where((q_len + i) == m, c_init_v[m], from_hist)
    c_final_rows.append(jnp.where(pos >= start, from_seq, from_hist))
  c_final_3 = jnp.stack(c_final_rows, axis=0).astype(conv_dtype)
  c_write = _with_t8_layout(c_final_3[None, :, :], conv_m2m)
  r_write = _with_t8_layout(
      r_final.astype(rec_dtype)[None, :, :, :], (0, 1, 2, 3)
  )

  def _do_write(ops):
    cb, rb = ops
    cb = _unpadded_block_update(cb, c_write, (w_slot, 0, 0))
    rb = _unpadded_block_update(rb, r_write, (w_slot, 0, 0, 0))
    return _with_t8_layout(cb, conv_m2m), _with_t8_layout(rb, (0, 1, 2, 3))

  def _skip_write(ops):
    cb, rb = ops
    return _with_t8_layout(cb, conv_m2m), _with_t8_layout(rb, (0, 1, 2, 3))

  return jax.lax.cond(w_valid, _do_write, _skip_write, (conv_hbm, rec_hbm))


def _ragged_seq_prefill_with_out_proj_kernel(
    qkv: jax.Array,
    b: jax.Array,
    a: jax.Array,
    z: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    out_proj_buf: jax.Array,
    conv_w_t: jax.Array,
    conv_bias_f32: jax.Array | None,
    neg_exp_a_log: jax.Array,
    dt_bias_f32: jax.Array,
    norm_w: jax.Array,
    out_w_q: Any,
    out_w_s: jax.Array | None,
    seq_meta: jax.Array,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    chunk_size: int,
    c_blk: int,
    norm_eps: float,
    norm_before_gate: bool,
    activation: str,
    quantize_activation: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Cut A: GDN + RMSNormGated + DynamicFP8Quant + out_proj inside loop."""
  num_tokens, dim_size = qkv.shape
  out_dim = out_proj_buf.shape[-1]
  num_blocks = conv_state.shape[0]
  prev_k = kernel_size - 1
  blk_tokens = c_blk * chunk_size
  num_chunks = num_tokens // chunk_size
  num_outer = num_tokens // blk_tokens
  bh_step = c_blk * n_v
  aligned_bh = _align_to(bh_step, 8)
  out_dtype = out_proj_buf.dtype
  conv_dtype = conv_state.dtype
  rec_dtype = recurrent_state.dtype
  v_dim = n_v * d_v
  scale = float(d_k**-0.5)

  def _smem_i32(arr: jax.Array, idx: int) -> jax.Array:
    return jnp.reshape(
        common.color_memory(
            jax.lax.dynamic_slice(arr, (idx,), (1,)), "smem", is_output=False
        ),
        (),
    ).astype(jnp.int32)

  start = _smem_i32(seq_meta, 0)
  end = _smem_i32(seq_meta, 1)
  r_slot = _smem_i32(seq_meta, 2)
  w_slot = _smem_i32(seq_meta, 3)
  has_init = _smem_i32(seq_meta, 4) > 0
  w_valid = _smem_i32(seq_meta, 5) > 0
  first_blk = _smem_i32(seq_meta, 6)
  num_blks = _smem_i32(seq_meta, 7)
  rel_start = start - first_blk * jnp.int32(blk_tokens)

  conv_m2m = (
      (1, 0, 2)
      if _default_conv_layout_is_transposed(num_blocks, prev_k)
      else (0, 1, 2)
  )
  conv_hbm = _with_t8_layout(conv_state, conv_m2m)
  rec_hbm = _with_t8_layout(recurrent_state, (0, 1, 2, 3))
  qkv_hbm = _with_t8_layout(qkv, (0, 1))
  z_hbm = _with_t8_layout(z, (0, 1))
  out_hbm = _with_t8_layout(out_proj_buf, (0, 1))

  c_init_raw = _unpadded_block_slice(
      conv_hbm, (1, prev_k, dim_size), (r_slot, 0, 0)
  )[0]
  r_init_raw = _unpadded_block_slice(
      rec_hbm, (1, n_v, d_k, d_v), (r_slot, 0, 0, 0)
  )[0]
  c_init_v = common.with_layout(
      jnp.where(has_init, c_init_raw.astype(jnp.float32), 0.0), (0, 1)
  )
  r_init_v = _with_t8_layout(
      jnp.where(has_init, r_init_raw, jnp.zeros_like(r_init_raw)), (0, 1, 2)
  )

  conv_w_rows = tuple(conv_w_t[k] for k in range(kernel_size))
  conv_b_v = conv_bias_f32 if conv_bias_f32 is not None else None
  neg_a_v = neg_exp_a_log
  dt_b_v = dt_bias_f32
  norm_w_v = common.color_memory(norm_w, "vmem", is_output=False)
  out_w_q_v = common.color_memory(out_w_q, "vmem", is_output=False)
  out_w_s_v = (
      common.color_memory(out_w_s, "vmem", is_output=False)
      if out_w_s is not None
      else None
  )
  strict_lower, causal_mask, eye, tri_masks, last_col_mask = _build_chunk_masks(
      chunk_size
  )
  g_cs_v, beta_h_v = _precompute_gdn_gates(
      b,
      a,
      neg_a_v,
      dt_b_v,
      start,
      end,
      num_tokens=num_tokens,
      num_chunks=num_chunks,
      num_outer=num_outer,
      chunk_size=chunk_size,
      n_v=n_v,
      bh_step=bh_step,
      aligned_bh=aligned_bh,
  )
  c_zero_8 = common.with_layout(jnp.zeros((8, dim_size), dtype=jnp.float32), (0, 1))

  def _outer_step(
      blk_rel: Any,
      carry: tuple[jax.Array, jax.Array, jax.Array],
      *,
      is_first_blk: bool,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    curr_out, c_prev_8, r_prev = carry
    blk_abs = first_blk + jnp.asarray(blk_rel, jnp.int32)
    t_start = blk_abs * jnp.int32(blk_tokens)
    qkv_tile = _with_t8_layout(
        _unpadded_block_slice(qkv_hbm, (blk_tokens, dim_size), (t_start, 0)),
        (0, 1),
    )
    z_tile = _with_t8_layout(
        _unpadded_block_slice(z_hbm, (blk_tokens, v_dim), (t_start, 0)),
        (0, 1),
    )
    tok_pos = t_start + jax.lax.broadcasted_iota(
        jnp.int32, (blk_tokens, 1), 0
    )
    valid_rows = (
        (tok_pos >= start) & (tok_pos < end) if is_first_blk else tok_pos < end
    )
    h_start = blk_abs * jnp.int32(aligned_bh)
    g_cs_tile = common.with_layout(
        _unpadded_block_slice(g_cs_v, (aligned_bh, chunk_size), (h_start, 0)),
        (0, 1),
    )
    beta_h_tile = common.with_layout(
        _unpadded_block_slice(beta_h_v, (aligned_bh, chunk_size), (h_start, 0)),
        (0, 1),
    )
    g_cs = (
        common.with_layout(g_cs_tile[:bh_step], (0, 1))
        if aligned_bh != bh_step
        else g_cs_tile
    )
    beta_h = (
        common.with_layout(beta_h_tile[:bh_step], (0, 1))
        if aligned_bh != bh_step
        else beta_h_tile
    )

    core_out_tile, c_next_8, r_next = _gdn_chunk_core_step(
        qkv_tile,
        c_prev_8,
        r_prev,
        c_init_v,
        rel_start,
        valid_rows,
        g_cs,
        beta_h,
        conv_w_rows,
        conv_b_v,
        strict_lower,
        causal_mask,
        eye,
        tri_masks,
        last_col_mask,
        is_first_blk=is_first_blk,
        blk_tokens=blk_tokens,
        c_blk=c_blk,
        chunk_size=chunk_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        prev_k=prev_k,
        scale=scale,
        out_dtype=out_dtype,
        rec_dtype=rec_dtype,
    )
    proj_tile = _gdn_epilogue_tile_body(
        core_out_tile,
        z_tile,
        norm_w_v,
        out_w_q_v,
        out_w_s_v,
        num_v_heads=n_v,
        head_v_dim=d_v,
        eps=norm_eps,
        norm_before_gate=norm_before_gate,
        activation=activation,
        quantize_activation=quantize_activation,
    )
    if is_first_blk:
      existing_out = _with_t8_layout(
          _unpadded_block_slice(curr_out, (blk_tokens, out_dim), (t_start, 0)),
          (0, 1),
      )
      proj_tile = _with_t8_layout(
          jnp.where(
              valid_rows,
              proj_tile,
              jnp.where(tok_pos < start, existing_out, jnp.zeros_like(proj_tile)),
          ),
          (0, 1),
      )
    else:
      proj_tile = _with_t8_layout(
          jnp.where(valid_rows, proj_tile, jnp.zeros_like(proj_tile)), (0, 1)
      )
    next_out = _unpadded_block_update(curr_out, proj_tile, (t_start, 0))
    return _with_t8_layout(next_out, (0, 1)), c_next_8, r_next

  def _loop_body(
      blk_rel: jax.Array,
      carry: tuple[jax.Array, jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    return _outer_step(blk_rel, carry, is_first_blk=False)

  first_carry = _outer_step(0, (out_hbm, c_zero_8, r_init_v), is_first_blk=True)
  if num_outer > 1:
    final_out, _, r_final = common.pipelined_loop(
        lower=1,
        upper=num_blks,
        init=first_carry,
        body=_loop_body,
        buffering_level=2,
        scoped_vmem_limit_kib=common.DEFAULT_VMEM_KIB,
        pipeline_loop_carried_dus=True,
        has_dus=True,
    )
  else:
    final_out, _, r_final = first_carry

  new_conv, new_rec = _write_gdn_final_state(
      qkv_hbm,
      conv_hbm,
      rec_hbm,
      c_init_v,
      r_final,
      start,
      end,
      w_slot,
      w_valid,
      num_tokens=num_tokens,
      dim_size=dim_size,
      prev_k=prev_k,
      conv_dtype=conv_dtype,
      rec_dtype=rec_dtype,
      conv_m2m=conv_m2m,
  )
  return new_conv, new_rec, _with_t8_layout(final_out, (0, 1))


def _ragged_seq_prefill_with_norm_gate_quant_kernel(
    qkv: jax.Array,
    b: jax.Array,
    a: jax.Array,
    z: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    xq_buf: Any,
    xs_buf: jax.Array,
    conv_w_t: jax.Array,
    conv_bias_f32: jax.Array | None,
    neg_exp_a_log: jax.Array,
    dt_bias_f32: jax.Array,
    norm_w: jax.Array,
    seq_meta: jax.Array,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    chunk_size: int,
    c_blk: int,
    norm_eps: float,
    norm_before_gate: bool,
    activation: str,
) -> tuple[jax.Array, jax.Array, Any, jax.Array]:
  """Cut B: GDN + RMSNormGated + DynamicFP8Quant in VMEM -> compact FP8.

  Eliminates the `bf16[T, 1024]` GDN output HBM round trip and the entire
  standalone `RMSNormGated * SiLU(z) + DynamicFP8Quant` pass, while writing
  only `f8[blk, 1024]` (2x smaller DMA than baseline GDN, 8x smaller than
  `bf16[blk, 4096]`, and 0 MiB weight pinning pressure inside GDN's loop).
  """
  num_tokens, dim_size = qkv.shape
  num_blocks = conv_state.shape[0]
  prev_k = kernel_size - 1
  blk_tokens = c_blk * chunk_size
  num_chunks = num_tokens // chunk_size
  num_outer = num_tokens // blk_tokens
  bh_step = c_blk * n_v
  aligned_bh = _align_to(bh_step, 8)
  act_dtype = qkv.dtype
  quant_dtype = xq_buf.dtype
  conv_dtype = conv_state.dtype
  rec_dtype = recurrent_state.dtype
  v_dim = n_v * d_v
  scale = float(d_k**-0.5)

  def _smem_i32(arr: jax.Array, idx: int) -> jax.Array:
    return jnp.reshape(
        common.color_memory(
            jax.lax.dynamic_slice(arr, (idx,), (1,)), "smem", is_output=False
        ),
        (),
    ).astype(jnp.int32)

  start = _smem_i32(seq_meta, 0)
  end = _smem_i32(seq_meta, 1)
  r_slot = _smem_i32(seq_meta, 2)
  w_slot = _smem_i32(seq_meta, 3)
  has_init = _smem_i32(seq_meta, 4) > 0
  w_valid = _smem_i32(seq_meta, 5) > 0
  first_blk = _smem_i32(seq_meta, 6)
  num_blks = _smem_i32(seq_meta, 7)
  rel_start = start - first_blk * jnp.int32(blk_tokens)

  conv_m2m = (
      (1, 0, 2)
      if _default_conv_layout_is_transposed(num_blocks, prev_k)
      else (0, 1, 2)
  )
  conv_hbm = _with_t8_layout(conv_state, conv_m2m)
  rec_hbm = _with_t8_layout(recurrent_state, (0, 1, 2, 3))
  qkv_hbm = _with_t8_layout(qkv, (0, 1))
  z_hbm = _with_t8_layout(z, (0, 1))
  xq_hbm = _with_t8_layout(xq_buf, (0, 1))
  xs_vmem = common.with_layout(xs_buf, (0, 1))

  c_init_raw = _unpadded_block_slice(
      conv_hbm, (1, prev_k, dim_size), (r_slot, 0, 0)
  )[0]
  r_init_raw = _unpadded_block_slice(
      rec_hbm, (1, n_v, d_k, d_v), (r_slot, 0, 0, 0)
  )[0]
  c_init_v = common.with_layout(
      jnp.where(has_init, c_init_raw.astype(jnp.float32), 0.0), (0, 1)
  )
  r_init_v = _with_t8_layout(
      jnp.where(has_init, r_init_raw, jnp.zeros_like(r_init_raw)), (0, 1, 2)
  )

  conv_w_rows = tuple(conv_w_t[k] for k in range(kernel_size))
  conv_b_v = conv_bias_f32 if conv_bias_f32 is not None else None
  neg_a_v = neg_exp_a_log
  dt_b_v = dt_bias_f32
  norm_w_v = norm_w
  strict_lower, causal_mask, eye, tri_masks, last_col_mask = _build_chunk_masks(
      chunk_size
  )
  g_cs_v, beta_h_v = _precompute_gdn_gates(
      b,
      a,
      neg_a_v,
      dt_b_v,
      start,
      end,
      num_tokens=num_tokens,
      num_chunks=num_chunks,
      num_outer=num_outer,
      chunk_size=chunk_size,
      n_v=n_v,
      bh_step=bh_step,
      aligned_bh=aligned_bh,
  )
  c_zero_8 = common.with_layout(jnp.zeros((8, dim_size), dtype=jnp.float32), (0, 1))

  def _outer_step(
      blk_rel: Any,
      carry: tuple[Any, jax.Array, jax.Array, jax.Array],
      *,
      is_first_blk: bool,
  ) -> tuple[Any, jax.Array, jax.Array, jax.Array]:
    curr_xq, curr_xs, c_prev_8, r_prev = carry
    blk_abs = first_blk + jnp.asarray(blk_rel, jnp.int32)
    t_start = blk_abs * jnp.int32(blk_tokens)
    qkv_tile = _with_t8_layout(
        _unpadded_block_slice(qkv_hbm, (blk_tokens, dim_size), (t_start, 0)),
        (0, 1),
    )
    z_tile = _with_t8_layout(
        _unpadded_block_slice(z_hbm, (blk_tokens, v_dim), (t_start, 0)),
        (0, 1),
    )
    tok_pos = t_start + jax.lax.broadcasted_iota(
        jnp.int32, (blk_tokens, 1), 0
    )
    valid_rows = (
        (tok_pos >= start) & (tok_pos < end) if is_first_blk else tok_pos < end
    )
    h_start = blk_abs * jnp.int32(aligned_bh)
    g_cs_tile = common.with_layout(
        _unpadded_block_slice(g_cs_v, (aligned_bh, chunk_size), (h_start, 0)),
        (0, 1),
    )
    beta_h_tile = common.with_layout(
        _unpadded_block_slice(beta_h_v, (aligned_bh, chunk_size), (h_start, 0)),
        (0, 1),
    )
    g_cs = (
        common.with_layout(g_cs_tile[:bh_step], (0, 1))
        if aligned_bh != bh_step
        else g_cs_tile
    )
    beta_h = (
        common.with_layout(beta_h_tile[:bh_step], (0, 1))
        if aligned_bh != bh_step
        else beta_h_tile
    )

    core_out_tile, c_next_8, r_next = _gdn_chunk_core_step(
        qkv_tile,
        c_prev_8,
        r_prev,
        c_init_v,
        rel_start,
        valid_rows,
        g_cs,
        beta_h,
        conv_w_rows,
        conv_b_v,
        strict_lower,
        causal_mask,
        eye,
        tri_masks,
        last_col_mask,
        is_first_blk=is_first_blk,
        blk_tokens=blk_tokens,
        c_blk=c_blk,
        chunk_size=chunk_size,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        prev_k=prev_k,
        scale=scale,
        out_dtype=act_dtype,
        rec_dtype=rec_dtype,
    )

    # RMSNormGated * SiLU(z) + DynamicFP8Quant wholly in VMEM.
    gated_3d = common.rms_norm_gated_vmem(
        core_out_tile.reshape(blk_tokens, n_v, d_v),
        z_tile.reshape(blk_tokens, n_v, d_v),
        norm_w_v,
        eps=norm_eps,
        norm_before_gate=norm_before_gate,
        activation=activation,
    )
    gated_2d = gated_3d.reshape(blk_tokens, v_dim)
    xq_tile, xs_tile = common.per_token_fp8_quant_vmem(
        gated_2d, quant_dtype, axis=-1
    )
    if is_first_blk:
      ex_xq = _with_t8_layout(
          _unpadded_block_slice(curr_xq, (blk_tokens, v_dim), (t_start, 0)),
          (0, 1),
      )
      ex_xs = common.with_layout(
          jax.lax.dynamic_slice(curr_xs, (t_start, 0), (blk_tokens, 1)),
          (0, 1),
      )
      xq_tile = _with_t8_layout(
          jnp.where(
              valid_rows,
              xq_tile,
              jnp.where(tok_pos < start, ex_xq, jnp.zeros_like(xq_tile)),
          ),
          (0, 1),
      )
      xs_tile = common.with_layout(
          jnp.where(
              valid_rows,
              xs_tile,
              jnp.where(tok_pos < start, ex_xs, jnp.ones_like(xs_tile)),
          ),
          (0, 1),
      )
    else:
      xq_tile = _with_t8_layout(
          jnp.where(valid_rows, xq_tile, jnp.zeros_like(xq_tile)), (0, 1)
      )
      xs_tile = common.with_layout(
          jnp.where(valid_rows, xs_tile, jnp.ones_like(xs_tile)), (0, 1)
      )
    next_xq = _unpadded_block_update(curr_xq, xq_tile, (t_start, 0))
    next_xs = jax.lax.dynamic_update_slice(curr_xs, xs_tile, (t_start, 0))
    return (
        _with_t8_layout(next_xq, (0, 1)),
        common.with_layout(next_xs, (0, 1)),
        c_next_8,
        r_next,
    )

  def _loop_body(
      blk_rel: jax.Array,
      carry: tuple[Any, jax.Array, jax.Array, jax.Array],
  ) -> tuple[Any, jax.Array, jax.Array, jax.Array]:
    return _outer_step(blk_rel, carry, is_first_blk=False)

  first_carry = _outer_step(
      0, (xq_hbm, xs_vmem, c_zero_8, r_init_v), is_first_blk=True
  )
  if num_outer > 1:
    final_xq, final_xs, _, r_final = common.pipelined_loop(
        lower=1,
        upper=num_blks,
        init=first_carry,
        body=_loop_body,
        buffering_level=2,
        scoped_vmem_limit_kib=common.DEFAULT_VMEM_KIB,
        pipeline_loop_carried_dus=True,
        has_dus=True,
    )
  else:
    final_xq, final_xs, _, r_final = first_carry

  new_conv, new_rec = _write_gdn_final_state(
      qkv_hbm,
      conv_hbm,
      rec_hbm,
      c_init_v,
      r_final,
      start,
      end,
      w_slot,
      w_valid,
      num_tokens=num_tokens,
      dim_size=dim_size,
      prev_k=prev_k,
      conv_dtype=conv_dtype,
      rec_dtype=rec_dtype,
      conv_m2m=conv_m2m,
  )
  return (
      new_conv,
      new_rec,
      _with_t8_layout(final_xq, (0, 1)),
      common.with_layout(final_xs, (0, 1)),
  )


def fused_conv1d_gdn_with_epilogue(
    qkv: jax.Array,
    b: jax.Array,
    a: jax.Array,
    z: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None,
    a_log: jax.Array,
    dt_bias: jax.Array,
    norm_w: jax.Array,
    out_w_q: jax.Array,
    out_w_s: jax.Array | None,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    read_state_indices: jax.Array | None = None,
    read_offsets: jax.Array | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int = 4,
    norm_eps: float = 1e-6,
    norm_before_gate: bool = True,
    activation: str = "silu",
    quantize_activation: bool = True,
    fuse_out_proj_in_loop: bool = False,
    vmem_kib: int = common.DEFAULT_VMEM_KIB,
) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
  """End to end expanded boundary GDN + RMSNormGated + FP8Quant + OutProj.

  Supports two boundary cuts on large prefill batches (`batch_size >= 512`):
    - `fuse_out_proj_in_loop=False` (Cut B, default): Fuses `GDN + RMSNormGated
      + DynamicFP8Quant` inside the chunk loop, emitting compact `f8[T, v_dim]`
      (2x smaller than baseline `bf16[T, v_dim]`) directly into full matrix
      FP8 `out_proj`.
    - `fuse_out_proj_in_loop=True` (Cut A): Fuses `out_proj` inside the chunk
      loop as well (`0` intermediate HBM bytes between GDN and `out_proj`).
  """
  batch_size = qkv.shape[0]
  max_reqs = state_indices.shape[0]
  v_dim = n_v * d_v
  out_dim = out_w_q.shape[1]
  z_2d = jnp.reshape(z, (batch_size, v_dim))
  weight_bytes = out_w_q.size * jnp.dtype(out_w_q.dtype).itemsize
  can_cut_b = quantize_activation and (out_w_s is None or out_w_s.ndim != 2)

  chunk_size = 128
  if (
      batch_size >= 512
      and batch_size > max_reqs
      and d_k == 128
      and d_v == 128
      and kernel_size == 4
      and read_offsets is None
      and (
          not fuse_out_proj_in_loop
          or weight_bytes <= common.MAX_PINNED_WEIGHT_BYTES
      )
  ):
    c_blk = 4 if n_v <= 8 else 2
    blk_toks = c_blk * chunk_size
    padded_ragged = _align_to(batch_size, blk_toks)
    pad_ragged = padded_ragged - batch_size
    orig_conv_shape = conv_state.shape
    conv_3d = conv_state.squeeze(2) if conv_state.ndim == 4 else conv_state
    num_blocks = conv_3d.shape[0]

    q_loc_i32 = query_start_loc.astype(jnp.int32)
    s_idx_i32 = state_indices.astype(jnp.int32)
    dist_i32 = distribution.astype(jnp.int32)
    s_lens_i32 = seq_lens.astype(jnp.int32)
    r_slots = (
        s_idx_i32
        if read_state_indices is None
        else read_state_indices.astype(jnp.int32)
    )
    num_dec = dist_i32[0]
    num_act = dist_i32[2]

    conv_w_2d = (
        conv_weight.squeeze(1) if conv_weight.ndim == 3 else conv_weight
    )
    conv_w_t = jnp.transpose(conv_w_2d, (1, 0)).astype(jnp.float32)
    conv_bias_f32 = (
        conv_bias.astype(jnp.float32) if conv_bias is not None else None
    )
    neg_exp_a_log = (-jnp.exp(a_log.astype(jnp.float32))).astype(jnp.float32)
    dt_bias_f32 = dt_bias.astype(jnp.float32)

    seq_iota = jnp.arange(max_reqs, dtype=jnp.int32)
    starts = jnp.clip(q_loc_i32[:max_reqs], 0, batch_size)
    ends = jnp.clip(q_loc_i32[1 : max_reqs + 1], 0, batch_size)
    is_pref = (seq_iota >= num_dec) & (seq_iota < num_act) & (ends > starts)
    pure_pref_ok = (num_dec == 0) & (num_act <= max_reqs)

    def _run_fused_prefill(ops):
      c_in, r_in = ops
      qkv_r = jnp.pad(qkv, ((0, pad_ragged), (0, 0))) if pad_ragged > 0 else qkv
      b_r = jnp.pad(b, ((0, pad_ragged), (0, 0))) if pad_ragged > 0 else b
      a_r = jnp.pad(a, ((0, pad_ragged), (0, 0))) if pad_ragged > 0 else a
      z_r = (
          jnp.pad(z_2d, ((0, pad_ragged), (0, 0))) if pad_ragged > 0 else z_2d
      )
      first_blk = starts // jnp.int32(blk_toks)
      num_blks = jnp.maximum(
          (ends + jnp.int32(blk_toks - 1)) // jnp.int32(blk_toks) - first_blk,
          jnp.int32(1),
      )
      r_valid = (r_slots >= 0) & (r_slots < num_blocks)
      w_valid = is_pref & (s_idx_i32 >= 0) & (s_idx_i32 < num_blocks)
      has_init_p = is_pref & r_valid & ((s_lens_i32 - (ends - starts)) > 0)
      pref_meta = jnp.stack(
          [
              starts,
              ends,
              jnp.clip(r_slots, 0, num_blocks - 1),
              jnp.clip(s_idx_i32, 0, num_blocks - 1),
              has_init_p.astype(jnp.int32),
              w_valid.astype(jnp.int32),
              first_blk,
              num_blks,
          ],
          axis=1,
      ).astype(jnp.int32)
      order = jnp.argsort(jnp.logical_not(is_pref), stable=True).astype(
          jnp.int32
      )
      pref_count = jnp.sum(is_pref.astype(jnp.int32))
      max_end = jnp.max(jnp.where(is_pref, ends, jnp.int32(0)))

      if fuse_out_proj_in_loop or not can_cut_b:
        # Cut A: zero initialized so unwritten trailing padding blocks past
        # `max_end` never leak uninitialized HBM bytes (e.g. 0xFFFF bf16 NaNs)
        # into downstream MoE combine reductions.
        out_init = _with_t8_layout(
            jnp.zeros((padded_ragged, out_dim), dtype=qkv.dtype), (0, 1)
        )

        def _pref_body_a(i, carry):
          c_cur, r_cur, o_cur = carry
          s_meta = jax.lax.dynamic_index_in_dim(
              pref_meta, order[i], keepdims=False
          )
          return _ragged_seq_prefill_with_out_proj_kernel(
              qkv_r,
              b_r,
              a_r,
              z_r,
              c_cur,
              r_cur,
              o_cur,
              conv_w_t,
              conv_bias_f32,
              neg_exp_a_log,
              dt_bias_f32,
              norm_w,
              out_w_q,
              out_w_s,
              s_meta,
              n_kq=n_kq,
              n_v=n_v,
              d_k=d_k,
              d_v=d_v,
              kernel_size=kernel_size,
              chunk_size=chunk_size,
              c_blk=c_blk,
              norm_eps=norm_eps,
              norm_before_gate=norm_before_gate,
              activation=activation,
              quantize_activation=quantize_activation,
          )

        new_c, new_r, new_o = jax.lax.fori_loop(
            0, pref_count, _pref_body_a, (c_in, r_in, out_init)
        )
        out_act = new_o[:batch_size] if pad_ragged > 0 else new_o
        return new_c.reshape(orig_conv_shape), new_r, out_act

      # Cut B: GDN + RMSNormGated + DynamicFP8Quant -> compact FP8 -> out_proj.
      # Zero initialized so unwritten trailing blocks past `max_end` cannot hold
      # raw 0x7F or 0xFF float8_e4m3fn NaNs surviving `0.0 * NaN` scale masking.
      xq_init = _with_t8_layout(
          jnp.zeros((padded_ragged, v_dim), dtype=out_w_q.dtype), (0, 1)
      )
      xs_init = _with_t8_layout(
          jnp.ones((padded_ragged, 1), dtype=jnp.float32), (0, 1)
      )

      def _pref_body_b(i, carry):
        c_cur, r_cur, xq_cur, xs_cur = carry
        s_meta = jax.lax.dynamic_index_in_dim(
            pref_meta, order[i], keepdims=False
        )
        return _ragged_seq_prefill_with_norm_gate_quant_kernel(
            qkv_r,
            b_r,
            a_r,
            z_r,
            c_cur,
            r_cur,
            xq_cur,
            xs_cur,
            conv_w_t,
            conv_bias_f32,
            neg_exp_a_log,
            dt_bias_f32,
            norm_w,
            s_meta,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            chunk_size=chunk_size,
            c_blk=c_blk,
            norm_eps=norm_eps,
            norm_before_gate=norm_before_gate,
            activation=activation,
        )

      new_c, new_r, new_xq, new_xs = jax.lax.fori_loop(
          0, pref_count, _pref_body_b, (c_in, r_in, xq_init, xs_init)
      )
      xq_valid = new_xq[:batch_size] if pad_ragged > 0 else new_xq
      xs_valid = new_xs[:batch_size] if pad_ragged > 0 else new_xs
      row_iota = jax.lax.broadcasted_iota(jnp.int32, (batch_size, 1), 0)
      xs_masked = jnp.where(row_iota < max_end, xs_valid, 0.0)
      out_act = common.fp8_scaled_dot_vmem(
          xq_valid, xs_masked, out_w_q, out_w_s, qkv.dtype
      )
      return new_c.reshape(orig_conv_shape), new_r, out_act

    def _run_fallback(ops):
      c_in, r_in = ops
      (new_c, new_r), core_out = gdn_champion.fused_conv1d_gdn_jax_k(
          qkv,
          b,
          a,
          c_in.reshape(orig_conv_shape),
          r_in,
          conv_weight,
          conv_bias,
          a_log,
          dt_bias,
          query_start_loc,
          state_indices,
          distribution,
          seq_lens,
          read_state_indices,
          read_offsets,
          n_kq=n_kq,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          kernel_size=kernel_size,
      )
      out_act = gdn_norm_gate_fp8_out_proj(
          core_out,
          z_2d,
          norm_w,
          out_w_q,
          out_w_s,
          num_v_heads=n_v,
          head_v_dim=d_v,
          eps=norm_eps,
          norm_before_gate=norm_before_gate,
          activation=activation,
          quantize_activation=quantize_activation,
          vmem_kib=vmem_kib,
      )
      return new_c, new_r, out_act

    new_c, new_r, out_act = jax.lax.cond(
        pure_pref_ok,
        _run_fused_prefill,
        _run_fallback,
        (conv_3d, recurrent_state),
    )
    return (new_c, new_r), out_act

  (new_c, new_r), core_out = gdn_champion.fused_conv1d_gdn_jax_k(
      qkv,
      b,
      a,
      conv_state,
      recurrent_state,
      conv_weight,
      conv_bias,
      a_log,
      dt_bias,
      query_start_loc,
      state_indices,
      distribution,
      seq_lens,
      read_state_indices,
      read_offsets,
      n_kq=n_kq,
      n_v=n_v,
      d_k=d_k,
      d_v=d_v,
      kernel_size=kernel_size,
  )
  out_act = gdn_norm_gate_fp8_out_proj(
      core_out,
      z_2d,
      norm_w,
      out_w_q,
      out_w_s,
      num_v_heads=n_v,
      head_v_dim=d_v,
      eps=norm_eps,
      norm_before_gate=norm_before_gate,
      activation=activation,
      quantize_activation=quantize_activation,
      vmem_kib=vmem_kib,
  )
  return (new_c, new_r), out_act


jax_k_gdn_norm_gate_fp8_out_proj = gdn_norm_gate_fp8_out_proj
jax_k_fused_conv1d_gdn_with_epilogue = fused_conv1d_gdn_with_epilogue
