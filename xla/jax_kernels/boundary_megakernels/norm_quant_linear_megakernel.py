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

"""Expanded boundary plain JAX megakernel: Add+RMSNorm+FP8Quant+Linear.

Uses exact `inv_rms` cancellation (`rmsnorm_fp8_quant_vmem`) to collapse the
two sequential HBM and VMEM reduction passes (`sum(s^2)` and `max(|h|)`) into
one simultaneous pass, eliminating redundant `(x, residual)` reads.
- For small pinned weights (`<= 6 MiB`, e.g. `o_proj` `4 MiB`), wraps the full
  neighborhood inside an M tiled double buffered pipelined loop (`tile_m=256`,
  VMEM colored `w_q`) so quantized activations never materialize in HBM.
- For large weights (`> 6 MiB`, e.g. `480B qkv_proj` `10.5 MiB` or `397B
  in_proj_qkvz` `10 MiB`), uses flat scoped fusion with single pass `inv_rms`
  cancellation so MSA cross program prefetches `w_q` once in native
  `T(32,128)(4,1)` tiling and the MXU runs a single full matrix dot with zero
  loop or DMA stalls.
"""

from typing import Any

import jax
import jax.numpy as jnp

from xla.jax_kernels.boundary_megakernels import common


def _norm_quant_linear_tile_body(
    x_tile: jax.Array,
    res_tile: jax.Array | None,
    norm_w: jax.Array | None,
    w_q: jax.Array,
    w_s: jax.Array | None,
    bias: jax.Array | None,
    aux_w: jax.Array | None,
    aux_w_s: jax.Array | None,
    *,
    eps: float,
    weight_offset: float,
    quantize_activation: bool,
    aux_quantize_activation: bool,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
  """Computes `(Add+)RMSNorm + FP8Quant + Linear (+ AuxLinear)` in VMEM."""
  out_dtype = x_tile.dtype
  can_cancel_rms = (
      quantize_activation
      and (w_s is None or w_s.ndim != 2)
      and aux_w is None
  )

  if can_cancel_rms:
    x_q, x_s, new_r, _ = common.rmsnorm_fp8_quant_vmem(
        x_tile,
        res_tile,
        norm_w,
        w_q.dtype,
        eps=eps,
        weight_offset=weight_offset,
    )
    out_tile = common.fp8_scaled_dot_vmem(
        x_q, x_s, w_q, w_s, out_dtype, bias=bias
    )
    return out_tile, new_r, None

  if (
      quantize_activation
      and (w_s is None or w_s.ndim != 2)
      and aux_w is not None
  ):
    x_q, x_s, new_r, inv_rms = common.rmsnorm_fp8_quant_vmem(
        x_tile,
        res_tile,
        norm_w,
        w_q.dtype,
        eps=eps,
        weight_offset=weight_offset,
    )
    out_tile = common.fp8_scaled_dot_vmem(
        x_q, x_s, w_q, w_s, out_dtype, bias=bias
    )
    s_src = new_r if new_r is not None else x_tile
    aux_tile = common.aux_linear_via_inv_rms_vmem(
        s_src,
        norm_w,
        inv_rms,
        aux_w,
        aux_w_s,
        weight_offset=weight_offset,
        quantize_activation=aux_quantize_activation,
    )
    return out_tile, new_r, aux_tile

  if res_tile is not None:
    h_norm, new_r = common.add_rms_norm_vmem(
        x_tile, res_tile, norm_w, eps, weight_offset=weight_offset
    )
  else:
    h_norm = common.rms_norm_vmem(
        x_tile, norm_w, eps, weight_offset=weight_offset
    )
    new_r = None
  out_tile = common.linear_quant_or_bf16_vmem(
      h_norm, w_q, w_s, quantize_activation=quantize_activation, bias=bias
  )
  aux_tile = (
      common.linear_quant_or_bf16_vmem(
          h_norm,
          aux_w,
          aux_w_s,
          quantize_activation=aux_quantize_activation,
      )
      if aux_w is not None
      else None
  )
  return out_tile, new_r, aux_tile


def add_rmsnorm_fp8_quant_pipelined(
    x: jax.Array,
    residual: jax.Array | None,
    norm_w: jax.Array | None,
    target_dtype: Any = jnp.float8_e4m3fn,
    *,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    aux_w: jax.Array | None = None,
    aux_w_s: jax.Array | None = None,
    aux_quantize_activation: bool = False,
    vmem_kib: int = common.DEFAULT_VMEM_KIB,
    tile_m_override: int | None = None,
    buffering_level_override: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
  """Streaming M tiled pipeline for `(Add+)RMSNorm + FP8Quant (+ Aux)`.

  Reads `(x, residual)` from HBM once in double buffered VMEM tiles so neither
  `h_norm` nor a second pass over `(x, residual)` ever touches HBM, while
  avoiding pinning large `>= 10 MiB` projection weights inside the loop.
  """
  num_tokens, hidden_size = x.shape
  elem_bytes = jnp.dtype(x.dtype).itemsize
  aux_dim = aux_w.shape[1] if aux_w is not None else 0
  aux_bytes = (
      aux_w.size * jnp.dtype(aux_w.dtype).itemsize if aux_w is not None else 0
  )
  dma_bytes_per_token = (
      hidden_size * elem_bytes * (3 if residual is not None else 1)
      + hidden_size * jnp.dtype(target_dtype).itemsize
      + aux_dim * elem_bytes
  )
  if tile_m_override is not None:
    tile_m = tile_m_override
    buf_lvl = buffering_level_override or 2
  else:
    tile_m, buf_lvl = common.choose_pipeline_schedule(
        num_tokens,
        dma_bytes_per_token,
        scratch_bytes_per_token=hidden_size * 4,
        pinned_bytes=aux_bytes,
        vmem_kib=vmem_kib,
        min_tile_for_double_buffer=256,
        max_tile=256,
    )
    if buffering_level_override is not None:
      buf_lvl = buffering_level_override

  if tile_m < num_tokens and (num_tokens % tile_m) == 0:
    num_tiles = num_tokens // tile_m
    x_in = common.pin_2d_layout(x)
    res_in = common.pin_2d_layout(residual) if residual is not None else None
    q_init = common.pin_2d_layout(
        jnp.empty((num_tokens, hidden_size), dtype=target_dtype)
    )
    s_init = jnp.empty((num_tokens, 1), dtype=jnp.float32)
    res_init = (
        common.pin_2d_layout(
            jnp.empty((num_tokens, hidden_size), dtype=x.dtype)
        )
        if residual is not None
        else None
    )
    aux_init = (
        jnp.empty((num_tokens, aux_dim), dtype=x.dtype)
        if aux_w is not None
        else None
    )
    nw_v = (
        common.color_memory(norm_w, "vmem", is_output=False)
        if norm_w is not None
        else None
    )
    aw_v = (
        common.color_memory(aux_w, "vmem", is_output=False)
        if aux_w is not None
        else None
    )
    aws_v = (
        common.color_memory(aux_w_s, "vmem", is_output=False)
        if aux_w_s is not None
        else None
    )

    def _body(step: jax.Array, carry: Any) -> Any:
      t0 = step * tile_m
      x_t = common.block_slice(
          x_in,
          index=(t0, 0),
          block_shape=(tile_m, hidden_size),
          immediate_revisiting=True,
      )
      r_t = (
          common.block_slice(
              res_in,
              index=(t0, 0),
              block_shape=(tile_m, hidden_size),
              immediate_revisiting=True,
          )
          if res_in is not None
          else None
      )
      q_t, s_t, new_r_t, inv_rms = common.rmsnorm_fp8_quant_vmem(
          x_t, r_t, nw_v, target_dtype, eps=eps, weight_offset=weight_offset
      )
      if aw_v is not None:
        s_src = new_r_t if new_r_t is not None else x_t
        aux_t = common.aux_linear_via_inv_rms_vmem(
            s_src,
            nw_v,
            inv_rms,
            aw_v,
            aws_v,
            weight_offset=weight_offset,
            quantize_activation=aux_quantize_activation,
        )
        aux_t = common.color_memory(aux_t, "vmem", is_output=True)
      else:
        aux_t = None

      q_t = common.pin_2d_layout(
          common.color_memory(q_t, "vmem", is_output=True)
      )
      s_t = common.color_memory(s_t, "vmem", is_output=True)
      if res_init is not None and aux_init is not None:
        assert new_r_t is not None and aux_t is not None
        q_a, s_a, r_a, aux_a = carry
        new_r_t = common.pin_2d_layout(
            common.color_memory(new_r_t, "vmem", is_output=True)
        )
        return (
            common.block_update(
                q_a, q_t, index=(t0, 0), disjoint_read_write_regions=True
            ),
            common.block_update(
                s_a, s_t, index=(t0, 0), disjoint_read_write_regions=True
            ),
            common.block_update(
                r_a, new_r_t, index=(t0, 0), disjoint_read_write_regions=True
            ),
            common.block_update(
                aux_a, aux_t, index=(t0, 0), disjoint_read_write_regions=True
            ),
        )
      if res_init is not None:
        assert new_r_t is not None
        q_a, s_a, r_a = carry
        new_r_t = common.pin_2d_layout(
            common.color_memory(new_r_t, "vmem", is_output=True)
        )
        return (
            common.block_update(
                q_a, q_t, index=(t0, 0), disjoint_read_write_regions=True
            ),
            common.block_update(
                s_a, s_t, index=(t0, 0), disjoint_read_write_regions=True
            ),
            common.block_update(
                r_a, new_r_t, index=(t0, 0), disjoint_read_write_regions=True
            ),
        )
      if aux_init is not None:
        assert aux_t is not None
        q_a, s_a, aux_a = carry
        return (
            common.block_update(
                q_a, q_t, index=(t0, 0), disjoint_read_write_regions=True
            ),
            common.block_update(
                s_a, s_t, index=(t0, 0), disjoint_read_write_regions=True
            ),
            common.block_update(
                aux_a, aux_t, index=(t0, 0), disjoint_read_write_regions=True
            ),
        )
      q_a, s_a = carry
      return (
          common.block_update(
              q_a, q_t, index=(t0, 0), disjoint_read_write_regions=True
          ),
          common.block_update(
              s_a, s_t, index=(t0, 0), disjoint_read_write_regions=True
          ),
      )

    if res_init is not None and aux_init is not None:
      init_carry = (q_init, s_init, res_init, aux_init)
    elif res_init is not None:
      init_carry = (q_init, s_init, res_init)
    elif aux_init is not None:
      init_carry = (q_init, s_init, aux_init)
    else:
      init_carry = (q_init, s_init)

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
    if res_init is not None and aux_init is not None:
      return out_c[0], out_c[1], out_c[2], out_c[3]
    if res_init is not None:
      return out_c[0], out_c[1], out_c[2], None
    if aux_init is not None:
      return out_c[0], out_c[1], None, out_c[2]
    return out_c[0], out_c[1], None, None

  @common.scoped_fusion(
      scoped_vmem_limit_kib=vmem_kib,
      buffering_level=2,
      allow_split=True,
  )
  def _flat_q(x_in: Any, r_in: Any, nw_in: Any, aw_in: Any, aws_in: Any) -> Any:
    q_o, s_o, new_r, inv_rms = common.rmsnorm_fp8_quant_vmem(
        x_in, r_in, nw_in, target_dtype, eps=eps, weight_offset=weight_offset
    )
    aux_o = (
        common.aux_linear_via_inv_rms_vmem(
            new_r if new_r is not None else x_in,
            nw_in,
            inv_rms,
            aw_in,
            aws_in,
            weight_offset=weight_offset,
            quantize_activation=aux_quantize_activation,
        )
        if aw_in is not None
        else None
    )
    return q_o, s_o, new_r, aux_o

  return _flat_q(x, residual, norm_w, aux_w, aux_w_s)


def add_rmsnorm_fp8_linear(
    x: jax.Array,
    residual: jax.Array | None,
    norm_w: jax.Array | None,
    w_q: jax.Array,
    w_s: jax.Array | None,
    *,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    quantize_activation: bool = True,
    bias: jax.Array | None = None,
    aux_w: jax.Array | None = None,
    aux_w_s: jax.Array | None = None,
    aux_quantize_activation: bool = False,
    vmem_kib: int = common.DEFAULT_VMEM_KIB,
    tile_m_override: int | None = None,
    buffering_level_override: int | None = None,
    use_pipeline_override: bool | None = None,
    two_stage_pipeline: bool = False,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
  """Fuses `(Add+)RMSNorm + DynamicFP8Quant + Linear (+ AuxLinear)` in VMEM."""
  num_tokens, hidden_size = x.shape
  out_dim = w_q.shape[1]
  aux_dim = aux_w.shape[1] if aux_w is not None else 0
  elem_bytes = jnp.dtype(x.dtype).itemsize

  weight_bytes = w_q.size * jnp.dtype(w_q.dtype).itemsize + (
      aux_w.size * jnp.dtype(aux_w.dtype).itemsize if aux_w is not None else 0
  )
  total_act_bytes = num_tokens * hidden_size * elem_bytes

  if (
      two_stage_pipeline
      and quantize_activation
      and (w_s is None or w_s.ndim != 2)
      and total_act_bytes >= common.MIN_PIPELINE_ACTIVATION_BYTES
  ):
    x_q, x_s, new_r, aux_out = add_rmsnorm_fp8_quant_pipelined(
        x,
        residual,
        norm_w,
        w_q.dtype,
        eps=eps,
        weight_offset=weight_offset,
        aux_w=aux_w,
        aux_w_s=aux_w_s,
        aux_quantize_activation=aux_quantize_activation,
        vmem_kib=vmem_kib,
        tile_m_override=tile_m_override,
        buffering_level_override=buffering_level_override,
    )
    out = common.fp8_scaled_dot_vmem(
        x_q, x_s, w_q, w_s, x.dtype, bias=bias
    )
    return out, new_r, aux_out

  use_pipeline = (
      use_pipeline_override
      if use_pipeline_override is not None
      else (
          total_act_bytes >= common.MIN_PIPELINE_ACTIVATION_BYTES
          and weight_bytes <= common.MAX_PINNED_WEIGHT_BYTES
      )
  )

  if use_pipeline:
    dma_bytes_per_token = (
        hidden_size * elem_bytes * (3 if residual is not None else 1)
        + (out_dim + aux_dim) * elem_bytes
    )
    scratch_bytes_per_token = hidden_size * (
        1 if quantize_activation else elem_bytes
    )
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
      x_in = common.pin_2d_layout(x)
      res_in = common.pin_2d_layout(residual) if residual is not None else None
      out_init = common.pin_2d_layout(
          jnp.empty((num_tokens, out_dim), dtype=x.dtype)
      )
      res_init = (
          common.pin_2d_layout(
              jnp.empty((num_tokens, hidden_size), dtype=x.dtype)
          )
          if residual is not None
          else None
      )
      aux_init = (
          common.pin_2d_layout(jnp.empty((num_tokens, aux_dim), dtype=x.dtype))
          if aux_w is not None
          else None
      )

      nw_v = (
          common.color_memory(norm_w, "vmem", is_output=False)
          if norm_w is not None
          else None
      )
      wq_v = common.color_memory(w_q, "vmem", is_output=False)
      ws_v = (
          common.color_memory(w_s, "vmem", is_output=False)
          if w_s is not None
          else None
      )
      bias_v = (
          common.color_memory(bias, "vmem", is_output=False)
          if bias is not None
          else None
      )
      aux_w_v = (
          common.color_memory(aux_w, "vmem", is_output=False)
          if aux_w is not None
          else None
      )
      aux_w_s_v = (
          common.color_memory(aux_w_s, "vmem", is_output=False)
          if aux_w_s is not None
          else None
      )

      def _body(step: jax.Array, carry: Any) -> Any:
        t0 = step * tile_m
        x_tile = common.block_slice(
            x_in,
            index=(t0, 0),
            block_shape=(tile_m, hidden_size),
            immediate_revisiting=True,
        )
        r_tile = (
            common.block_slice(
                res_in,
                index=(t0, 0),
                block_shape=(tile_m, hidden_size),
                immediate_revisiting=True,
            )
            if res_in is not None
            else None
        )
        out_tile, new_r_tile, aux_tile = _norm_quant_linear_tile_body(
            x_tile,
            r_tile,
            nw_v,
            wq_v,
            ws_v,
            bias_v,
            aux_w_v,
            aux_w_s_v,
            eps=eps,
            weight_offset=weight_offset,
            quantize_activation=quantize_activation,
            aux_quantize_activation=aux_quantize_activation,
        )
        out_tile = common.pin_2d_layout(
            common.color_memory(out_tile, "vmem", is_output=True)
        )
        if res_init is not None and aux_init is not None:
          assert new_r_tile is not None and aux_tile is not None
          out_acc, res_acc, aux_acc = carry
          new_r_tile = common.pin_2d_layout(
              common.color_memory(new_r_tile, "vmem", is_output=True)
          )
          aux_tile = common.pin_2d_layout(
              common.color_memory(aux_tile, "vmem", is_output=True)
          )
          return (
              common.block_update(
                  out_acc,
                  out_tile,
                  index=(t0, 0),
                  disjoint_read_write_regions=True,
              ),
              common.block_update(
                  res_acc,
                  new_r_tile,
                  index=(t0, 0),
                  disjoint_read_write_regions=True,
              ),
              common.block_update(
                  aux_acc,
                  aux_tile,
                  index=(t0, 0),
                  disjoint_read_write_regions=True,
              ),
          )
        if res_init is not None:
          assert new_r_tile is not None
          out_acc, res_acc = carry
          new_r_tile = common.pin_2d_layout(
              common.color_memory(new_r_tile, "vmem", is_output=True)
          )
          return (
              common.block_update(
                  out_acc,
                  out_tile,
                  index=(t0, 0),
                  disjoint_read_write_regions=True,
              ),
              common.block_update(
                  res_acc,
                  new_r_tile,
                  index=(t0, 0),
                  disjoint_read_write_regions=True,
              ),
          )
        if aux_init is not None:
          assert aux_tile is not None
          out_acc, aux_acc = carry
          aux_tile = common.pin_2d_layout(
              common.color_memory(aux_tile, "vmem", is_output=True)
          )
          return (
              common.block_update(
                  out_acc,
                  out_tile,
                  index=(t0, 0),
                  disjoint_read_write_regions=True,
              ),
              common.block_update(
                  aux_acc,
                  aux_tile,
                  index=(t0, 0),
                  disjoint_read_write_regions=True,
              ),
          )
        return common.block_update(
            carry, out_tile, index=(t0, 0), disjoint_read_write_regions=True
        )

      if res_init is not None and aux_init is not None:
        init_carry = (out_init, res_init, aux_init)
      elif res_init is not None:
        init_carry = (out_init, res_init)
      elif aux_init is not None:
        init_carry = (out_init, aux_init)
      else:
        init_carry = out_init

      res_carry = common.pipelined_loop(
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
      if res_init is not None and aux_init is not None:
        return res_carry[0], res_carry[1], res_carry[2]
      if res_init is not None:
        return res_carry[0], res_carry[1], None
      if aux_init is not None:
        return res_carry[0], None, res_carry[1]
      return res_carry, None, None

  if (
      not use_pipeline
      and residual is not None
      and quantize_activation
      and (w_s is None or w_s.ndim != 2)
      and total_act_bytes >= common.MIN_PIPELINE_ACTIVATION_BYTES
  ):

    @common.scoped_fusion(
        scoped_vmem_limit_kib=vmem_kib,
        buffering_level=2,
        allow_split=True,
    )
    def _pass1_nql(x_in: Any, r_in: Any, nw_in: Any) -> Any:
      new_r, var_s, max_sw_s, _ = common.rmsnorm_fp8_quant_pass1_vmem(
          x_in, r_in, nw_in, None, weight_offset=weight_offset
      )
      return new_r, var_s, max_sw_s

    @common.scoped_fusion(
        scoped_vmem_limit_kib=vmem_kib,
        buffering_level=2,
        allow_split=True,
    )
    def _pass2_nql(
        new_r: Any,
        nw_in: Any,
        var_s: Any,
        max_sw_s: Any,
        wq_in: Any,
        ws_in: Any,
        b_in: Any,
        aw_in: Any,
        aws_in: Any,
    ) -> Any:
      x_q, x_s, _, _, inv_rms = common.rmsnorm_fp8_quant_pass2_vmem(
          new_r,
          nw_in,
          var_s,
          max_sw_s,
          None,
          wq_in.dtype,
          eps=eps,
          weight_offset=weight_offset,
          return_h_norm=False,
      )
      out_t = common.fp8_scaled_dot_vmem(
          x_q, x_s, wq_in, ws_in, new_r.dtype, bias=b_in
      )
      aux_t = (
          common.aux_linear_via_inv_rms_vmem(
              new_r,
              nw_in,
              inv_rms,
              aw_in,
              aws_in,
              weight_offset=weight_offset,
              quantize_activation=aux_quantize_activation,
          )
          if aw_in is not None
          else None
      )
      return out_t, aux_t

    new_res, var_s, max_sw_s = _pass1_nql(x, residual, norm_w)
    out_act, aux_act = _pass2_nql(
        new_res, norm_w, var_s, max_sw_s, w_q, w_s, bias, aux_w, aux_w_s
    )
    return out_act, new_res, aux_act

  @common.scoped_fusion(
      scoped_vmem_limit_kib=vmem_kib,
      buffering_level=2,
      allow_split=True,
  )
  def _flat_norm_quant_linear(
      x_in: Any,
      r_in: Any,
      nw_in: Any,
      wq_in: Any,
      ws_in: Any,
      b_in: Any,
      aw_in: Any,
      aws_in: Any,
  ) -> Any:
    return _norm_quant_linear_tile_body(
        x_in,
        r_in,
        nw_in,
        wq_in,
        ws_in,
        b_in,
        aw_in,
        aws_in,
        eps=eps,
        weight_offset=weight_offset,
        quantize_activation=quantize_activation,
        aux_quantize_activation=aux_quantize_activation,
    )

  return _flat_norm_quant_linear(
      x, residual, norm_w, w_q, w_s, bias, aux_w, aux_w_s
  )


def fp8_quant_linear(
    x: jax.Array,
    w_q: jax.Array,
    w_s: jax.Array | None,
    *,
    gate: jax.Array | None = None,
    bias: jax.Array | None = None,
    quantize_activation: bool = True,
    vmem_kib: int = common.DEFAULT_VMEM_KIB,
    tile_m_override: int | None = None,
    buffering_level_override: int | None = None,
    use_pipeline_override: bool | None = None,
) -> jax.Array:
  """Tiled `(optional * sigmoid(gate)) + DynamicFP8Quant + Linear` in VMEM."""
  num_tokens, in_dim = x.shape
  out_dim = w_q.shape[1]
  elem_bytes = jnp.dtype(x.dtype).itemsize

  weight_bytes = w_q.size * jnp.dtype(w_q.dtype).itemsize
  total_act_bytes = num_tokens * (in_dim + out_dim) * elem_bytes
  use_pipeline = (
      use_pipeline_override
      if use_pipeline_override is not None
      else (
          total_act_bytes >= common.MIN_PIPELINE_ACTIVATION_BYTES
          and weight_bytes <= common.MAX_PINNED_WEIGHT_BYTES
      )
  )

  if use_pipeline:
    dma_bytes_per_token = (
        in_dim * elem_bytes * (2 if gate is not None else 1)
        + out_dim * elem_bytes
    )
    scratch_bytes_per_token = in_dim * (
        1 if quantize_activation else elem_bytes
    )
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
      x_in = common.pin_2d_layout(x)
      g_in = common.pin_2d_layout(gate) if gate is not None else None
      out_init = common.pin_2d_layout(
          jnp.empty((num_tokens, out_dim), dtype=x.dtype)
      )
      wq_v = common.color_memory(w_q, "vmem", is_output=False)
      ws_v = (
          common.color_memory(w_s, "vmem", is_output=False)
          if w_s is not None
          else None
      )
      bias_v = (
          common.color_memory(bias, "vmem", is_output=False)
          if bias is not None
          else None
      )

      def _body(step: jax.Array, out_acc: jax.Array) -> jax.Array:
        t0 = step * tile_m
        x_tile = common.block_slice(
            x_in,
            index=(t0, 0),
            block_shape=(tile_m, in_dim),
            immediate_revisiting=True,
        )
        if g_in is not None:
          g_tile = common.block_slice(
              g_in,
              index=(t0, 0),
              block_shape=(tile_m, in_dim),
              immediate_revisiting=True,
          )
          x_tile = (
              x_tile.astype(jnp.float32)
              * jax.nn.sigmoid(g_tile.astype(jnp.float32))
          ).astype(x.dtype)
        y_tile = common.linear_quant_or_bf16_vmem(
            x_tile,
            wq_v,
            ws_v,
            quantize_activation=quantize_activation,
            bias=bias_v,
        )
        y_tile = common.pin_2d_layout(
            common.color_memory(y_tile, "vmem", is_output=True)
        )
        return common.block_update(
            out_acc, y_tile, index=(t0, 0), disjoint_read_write_regions=True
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
  def _flat_quant_linear(
      x_in: Any, g_in: Any, wq_in: Any, ws_in: Any, b_in: Any
  ) -> Any:
    if g_in is not None:
      x_in = (
          x_in.astype(jnp.float32) * jax.nn.sigmoid(g_in.astype(jnp.float32))
      ).astype(x_in.dtype)
    return common.linear_quant_or_bf16_vmem(
        x_in,
        wq_in,
        ws_in,
        quantize_activation=quantize_activation,
        bias=b_in,
    )

  return _flat_quant_linear(x, gate, w_q, w_s, bias)


jax_k_add_rmsnorm_fp8_quant_pipelined = add_rmsnorm_fp8_quant_pipelined
jax_k_add_rmsnorm_fp8_linear = add_rmsnorm_fp8_linear
jax_k_fp8_quant_linear = fp8_quant_linear
