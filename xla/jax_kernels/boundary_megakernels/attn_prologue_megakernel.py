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

"""Expanded boundary plain JAX megakernels for the Attention Prologue.

Collapses the multi pass Attention prologue into explicit VMEM boundaries:
  1. `qkv_norm_rope`: Fuses QKV split (+ optional `q_gate` split), per head
     Q RMSNorm, per head K RMSNorm, and NeoX or GPTJ (full or partial) RoPE
     and MRoPE, eliminating redundant materializations and layout copies.
  2. `add_rmsnorm_qkv_norm_rope`: Composes single pass `inv_rms` cancellation
     (`Add+RMSNorm+FP8Quant+QKVProj` inside scoped fusion) with `qkv_norm_rope`,
     eliminating HBM round trips of `h_norm`, `x_q`, and redundant reduction
     passes over `(x, residual)`.
"""

from typing import Any

import jax
import jax.numpy as jnp

from xla.jax_kernels.boundary_megakernels import common
from xla.jax_kernels.boundary_megakernels import norm_quant_linear_megakernel


def _apply_rope_vmem(
    x: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    *,
    rotary_dim: int,
    is_neox_style: bool = True,
) -> jax.Array:
  """Applies full or partial RoPE to `(bm, H, D)` in VMEM."""
  head_dim = x.shape[-1]
  x_rot = x[..., :rotary_dim] if rotary_dim < head_dim else x
  cos_b = cos[:, None, :].astype(x_rot.dtype)
  sin_b = sin[:, None, :].astype(x_rot.dtype)
  if is_neox_style:
    half = rotary_dim // 2
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    o1 = x1 * cos_b - x2 * sin_b
    o2 = x2 * cos_b + x1 * sin_b
    out_rot = jnp.concatenate([o1, o2], axis=-1)
  else:
    x_pairs = x_rot.reshape(*x_rot.shape[:-1], rotary_dim // 2, 2)
    x1 = x_pairs[..., 0]
    x2 = x_pairs[..., 1]
    o1 = x1 * cos_b - x2 * sin_b
    o2 = x2 * cos_b + x1 * sin_b
    out_rot = jnp.stack([o1, o2], axis=-1).reshape(x_rot.shape)
  if rotary_dim < head_dim:
    return jnp.concatenate([out_rot, x[..., rotary_dim:]], axis=-1)
  return out_rot


def _qkv_split_norm_rope_tile(
    qkv_tile: jax.Array,
    cos_tile: jax.Array,
    sin_tile: jax.Array,
    q_norm_w: jax.Array | None,
    k_norm_w: jax.Array | None,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    norm_weight_offset: float,
    attn_output_gate: bool,
    is_neox_style: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
  """Splits QKV (+ optional gate), runs QK RMSNorm plus RoPE cleanly."""
  bm = qkv_tile.shape[0]
  q_size = num_q_heads * head_dim
  kv_size = num_kv_heads * head_dim
  if attn_output_gate:
    q_gate = qkv_tile[:, : 2 * q_size].reshape(bm, num_q_heads, 2 * head_dim)
    q_3d = q_gate[:, :, :head_dim]
    gate_2d = q_gate[:, :, head_dim:].reshape(bm, q_size)
    k_3d = qkv_tile[:, 2 * q_size : 2 * q_size + kv_size].reshape(
        bm, num_kv_heads, head_dim
    )
    v_2d = qkv_tile[:, 2 * q_size + kv_size : 2 * q_size + 2 * kv_size]
  else:
    q_3d = qkv_tile[:, :q_size].reshape(bm, num_q_heads, head_dim)
    gate_2d = None
    k_3d = qkv_tile[:, q_size : q_size + kv_size].reshape(
        bm, num_kv_heads, head_dim
    )
    v_2d = qkv_tile[:, q_size + kv_size : q_size + 2 * kv_size]

  if q_norm_w is not None:
    q_3d = common.rms_norm_vmem(
        q_3d, q_norm_w, eps, weight_offset=norm_weight_offset
    )
  if k_norm_w is not None:
    k_3d = common.rms_norm_vmem(
        k_3d, k_norm_w, eps, weight_offset=norm_weight_offset
    )

  q_rot = _apply_rope_vmem(
      q_3d, cos_tile, sin_tile, rotary_dim=rotary_dim, is_neox_style=is_neox_style
  )
  k_rot = _apply_rope_vmem(
      k_3d, cos_tile, sin_tile, rotary_dim=rotary_dim, is_neox_style=is_neox_style
  )
  return (
      q_rot.reshape(bm, q_size),
      k_rot.reshape(bm, kv_size),
      v_2d,
      gate_2d,
  )


def qkv_norm_rope(
    qkv: jax.Array,
    positions: jax.Array,
    cos_sin_cache: jax.Array,
    q_norm_w: jax.Array | None,
    k_norm_w: jax.Array | None,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int | None = None,
    eps: float = 1e-6,
    norm_weight_offset: float = 0.0,
    attn_output_gate: bool = False,
    is_neox_style: bool = True,
    mrope_section: tuple[int, ...] | None = None,
    mrope_interleaved: bool = False,
    vmem_kib: int = common.DEFAULT_VMEM_KIB,
    fuse_branch: bool = False,
    pipeline_qkv_split: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
  """Executes fused QKV split plus QK RMSNorm plus RoPE or MRoPE in plain JAX.

  When `pipeline_qkv_split=True` and token count is large (prefill), tiles the
  entire QKV split, QK RMSNorm, and partial RoPE inside an explicit M tiled
  pipelined loop with canonical `T(8,128)(2,1)` 2D boundaries, eliminating
  relayout copies and collapsing QK Norm and RoPE HBM fusions into one pass.
  """
  r_dim = head_dim if rotary_dim is None else rotary_dim
  num_tokens = qkv.shape[0]
  cos_all, sin_all = common.mrope_cos_sin_vmem(
      positions,
      cos_sin_cache,
      r_dim,
      qkv.dtype,
      mrope_section=mrope_section,
      mrope_interleaved=mrope_interleaved,
  )

  q_size = num_q_heads * head_dim
  kv_size = num_kv_heads * head_dim
  qkv_dim = qkv.shape[1]
  half_r = r_dim // 2

  if pipeline_qkv_split:
    elem_bytes = jnp.dtype(qkv.dtype).itemsize
    if (
        num_tokens * qkv_dim * elem_bytes
        >= common.MIN_PIPELINE_ACTIVATION_BYTES
    ):
      dma_bytes_per_token = (2 * qkv_dim + r_dim) * elem_bytes
      tile_m, buf_lvl = common.choose_pipeline_schedule(
          num_tokens,
          dma_bytes_per_token,
          scratch_bytes_per_token=qkv_dim * 2,
          pinned_bytes=0,
          vmem_kib=vmem_kib,
          min_tile_for_double_buffer=256,
          max_tile=256,
      )
      if tile_m < num_tokens and (num_tokens % tile_m) == 0:
        num_tiles = num_tokens // tile_m
        qkv_in = common.pin_2d_layout(qkv)
        q_init = common.pin_2d_layout(
            jnp.empty((num_tokens, q_size), dtype=qkv.dtype)
        )
        k_init = common.pin_2d_layout(
            jnp.empty((num_tokens, kv_size), dtype=qkv.dtype)
        )
        v_init = common.pin_2d_layout(
            jnp.empty((num_tokens, kv_size), dtype=qkv.dtype)
        )
        g_init = (
            common.pin_2d_layout(
                jnp.empty((num_tokens, q_size), dtype=qkv.dtype)
            )
            if attn_output_gate
            else None
        )

        def _body(step: jax.Array, carry: Any) -> Any:
          t0 = step * tile_m
          qkv_t = common.block_slice(
              qkv_in,
              index=(t0, 0),
              block_shape=(tile_m, qkv_dim),
              immediate_revisiting=True,
          )
          cos_t = common.block_slice(
              cos_all,
              index=(t0, 0),
              block_shape=(tile_m, half_r),
              immediate_revisiting=True,
          )
          sin_t = common.block_slice(
              sin_all,
              index=(t0, 0),
              block_shape=(tile_m, half_r),
              immediate_revisiting=True,
          )
          qt, kt, vt, gt = _qkv_split_norm_rope_tile(
              qkv_t,
              cos_t,
              sin_t,
              q_norm_w,
              k_norm_w,
              num_q_heads=num_q_heads,
              num_kv_heads=num_kv_heads,
              head_dim=head_dim,
              rotary_dim=r_dim,
              eps=eps,
              norm_weight_offset=norm_weight_offset,
              attn_output_gate=attn_output_gate,
              is_neox_style=is_neox_style,
          )
          qt = common.pin_2d_layout(
              common.color_memory(qt, "vmem", is_output=True)
          )
          kt = common.pin_2d_layout(
              common.color_memory(kt, "vmem", is_output=True)
          )
          vt = common.pin_2d_layout(
              common.color_memory(vt, "vmem", is_output=True)
          )
          if g_init is not None:
            assert gt is not None
            qa, ka, va, ga = carry
            gt = common.pin_2d_layout(
                common.color_memory(gt, "vmem", is_output=True)
            )
            return (
                common.block_update(
                    qa, qt, index=(t0, 0), disjoint_read_write_regions=True
                ),
                common.block_update(
                    ka, kt, index=(t0, 0), disjoint_read_write_regions=True
                ),
                common.block_update(
                    va, vt, index=(t0, 0), disjoint_read_write_regions=True
                ),
                common.block_update(
                    ga, gt, index=(t0, 0), disjoint_read_write_regions=True
                ),
            )
          qa, ka, va = carry
          return (
              common.block_update(
                  qa, qt, index=(t0, 0), disjoint_read_write_regions=True
              ),
              common.block_update(
                  ka, kt, index=(t0, 0), disjoint_read_write_regions=True
              ),
              common.block_update(
                  va, vt, index=(t0, 0), disjoint_read_write_regions=True
              ),
          )

        init_carry = (
            (q_init, k_init, v_init, g_init)
            if g_init is not None
            else (q_init, k_init, v_init)
        )
        out_c = common.pipelined_loop(
            grid=num_tiles,
            init=init_carry,
            body=_body,
            buffering_level=buf_lvl,
            scoped_vmem_limit_kib=vmem_kib,
            post_fusion_pipelined=True,
            pipeline_loop_carried_dus=True,
            immediate_revisiting=False,
            has_dus=True,
        )
        if g_init is not None:
          return out_c[0], out_c[1], out_c[2], out_c[3]
        return out_c[0], out_c[1], out_c[2], None

    @common.scoped_fusion(
        scoped_vmem_limit_kib=vmem_kib,
        buffering_level=2,
        allow_split=True,
    )
    def _flat_split_norm_rope(
        qkv_in: Any, c_in: Any, s_in: Any, qnw: Any, knw: Any
    ) -> Any:
      return _qkv_split_norm_rope_tile(
          qkv_in,
          c_in,
          s_in,
          qnw,
          knw,
          num_q_heads=num_q_heads,
          num_kv_heads=num_kv_heads,
          head_dim=head_dim,
          rotary_dim=r_dim,
          eps=eps,
          norm_weight_offset=norm_weight_offset,
          attn_output_gate=attn_output_gate,
          is_neox_style=is_neox_style,
      )

    return _flat_split_norm_rope(qkv, cos_all, sin_all, q_norm_w, k_norm_w)

  if not fuse_branch:
    return _qkv_split_norm_rope_tile(
        qkv,
        cos_all,
        sin_all,
        q_norm_w,
        k_norm_w,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rotary_dim=r_dim,
        eps=eps,
        norm_weight_offset=norm_weight_offset,
        attn_output_gate=attn_output_gate,
        is_neox_style=is_neox_style,
    )

  if attn_output_gate:
    q_gate = qkv[:, : 2 * q_size].reshape(num_tokens, num_q_heads, 2 * head_dim)
    q_3d = q_gate[:, :, :head_dim]
    gate_2d = q_gate[:, :, head_dim:].reshape(num_tokens, q_size)
    k_3d = qkv[:, 2 * q_size : 2 * q_size + kv_size].reshape(
        num_tokens, num_kv_heads, head_dim
    )
    v_2d = qkv[:, 2 * q_size + kv_size : 2 * q_size + 2 * kv_size]
  else:
    q_3d = qkv[:, :q_size].reshape(num_tokens, num_q_heads, head_dim)
    gate_2d = None
    k_3d = qkv[:, q_size : q_size + kv_size].reshape(
        num_tokens, num_kv_heads, head_dim
    )
    v_2d = qkv[:, q_size + kv_size : q_size + 2 * kv_size]

  @common.scoped_fusion(
      scoped_vmem_limit_kib=vmem_kib,
      buffering_level=2,
      allow_split=True,
  )
  def _fuse_norm_rope_stream(
      x_3d: Any, nw: Any, cos_in: Any, sin_in: Any
  ) -> Any:
    if nw is not None:
      x_3d = common.rms_norm_vmem(
          x_3d, nw, eps, weight_offset=norm_weight_offset
      )
    return _apply_rope_vmem(
        x_3d, cos_in, sin_in, rotary_dim=r_dim, is_neox_style=is_neox_style
    )

  q_rot = _fuse_norm_rope_stream(q_3d, q_norm_w, cos_all, sin_all).reshape(
      num_tokens, q_size
  )
  k_rot = _fuse_norm_rope_stream(k_3d, k_norm_w, cos_all, sin_all).reshape(
      num_tokens, kv_size
  )
  return q_rot, k_rot, v_2d, gate_2d


def add_rmsnorm_qkv_norm_rope(
    x: jax.Array,
    residual: jax.Array | None,
    input_norm_w: jax.Array | None,
    w_qkv_q: jax.Array,
    w_qkv_s: jax.Array | None,
    positions: jax.Array,
    cos_sin_cache: jax.Array,
    q_norm_w: jax.Array | None,
    k_norm_w: jax.Array | None,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int | None = None,
    eps: float = 1e-6,
    input_norm_offset: float = 0.0,
    qk_norm_offset: float = 0.0,
    attn_output_gate: bool = False,
    is_neox_style: bool = True,
    mrope_section: tuple[int, ...] | None = None,
    mrope_interleaved: bool = False,
    quantize_activation: bool = True,
    qkv_bias: jax.Array | None = None,
    vmem_kib: int = common.DEFAULT_VMEM_KIB,
    two_stage_pipeline: bool = False,
    fuse_branch: bool = False,
    pipeline_qkv_split: bool = False,
) -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array | None
]:
  """Super boundary megakernel: `Add+RMSNorm+FP8Quant+QKVProj+QKNorm+MRoPE`."""
  r_dim = head_dim if rotary_dim is None else rotary_dim
  qkv_out, new_r, _ = norm_quant_linear_megakernel.add_rmsnorm_fp8_linear(
      x,
      residual,
      input_norm_w,
      w_qkv_q,
      w_qkv_s,
      eps=eps,
      weight_offset=input_norm_offset,
      quantize_activation=quantize_activation,
      bias=qkv_bias,
      vmem_kib=vmem_kib,
      use_pipeline_override=False,
      two_stage_pipeline=two_stage_pipeline,
  )

  q_o, k_o, v_o, g_o = qkv_norm_rope(
      qkv_out,
      positions,
      cos_sin_cache,
      q_norm_w,
      k_norm_w,
      num_q_heads=num_q_heads,
      num_kv_heads=num_kv_heads,
      head_dim=head_dim,
      rotary_dim=r_dim,
      eps=eps,
      norm_weight_offset=qk_norm_offset,
      attn_output_gate=attn_output_gate,
      is_neox_style=is_neox_style,
      mrope_section=mrope_section,
      mrope_interleaved=mrope_interleaved,
      vmem_kib=vmem_kib,
      fuse_branch=fuse_branch,
      pipeline_qkv_split=pipeline_qkv_split,
  )
  return q_o, k_o, v_o, g_o, new_r


jax_k_qkv_norm_rope = qkv_norm_rope
jax_k_add_rmsnorm_qkv_norm_rope = add_rmsnorm_qkv_norm_rope
