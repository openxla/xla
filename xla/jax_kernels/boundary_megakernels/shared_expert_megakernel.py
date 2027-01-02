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

"""Expanded boundary plain JAX megakernel for SharedExpert and MoE Epilogue.

Expands the VMEM boundary across the entire SharedExpert MLP plus sigmoid gate
(and optional routed MoE combine):
  Read `x` once into VMEM ->
    Single VPU pass: `absmax(x)` and `sg_logit = sum(x * w_sg)` (eliminating
    the 1/128th MXU utilization `N=1` dot general) ->
    `FP8Quant(x) @ w_gu` -> `SwiGLU` -> `FP8Quant(h) @ w_dn` ->
    `* sigmoid(sg_logit)` (+ optional `+ routed_out`) -> Write `out` once.

Small loop invariant weights (`w_gu` 1 MiB, `w_dn` 0.5 MiB, `w_sg` 8 KiB) are
pinned in VMEM across double buffered `M=256` tiles so `f8[M, H]` (`64 MiB` at
16K tokens) never materializes in HBM and zero DMA stalls occur.
"""

from typing import Any

import jax
import jax.numpy as jnp

from xla.jax_kernels.boundary_megakernels import common


def _shared_expert_tile_body(
    x_tile: jax.Array,
    w_gu_q: jax.Array,
    w_gu_s: jax.Array | None,
    w_dn_q: jax.Array,
    w_dn_s: jax.Array | None,
    w_sg: jax.Array | None,
    routed_tile: jax.Array | None,
    *,
    quantize_activation: bool,
    prefer_vpu_gate: bool,
) -> jax.Array:
  """Executes SharedExpert GateUp + SwiGLU + Down + SigmoidGate in VMEM."""
  out_dtype = x_tile.dtype
  f_local = w_dn_q.shape[0]
  use_vpu_gate = (
      prefer_vpu_gate
      and w_sg is not None
      and (w_sg.ndim == 1 or w_sg.shape[-1] == 1)
  )

  if (
      quantize_activation
      and (w_gu_s is None or w_gu_s.ndim != 2)
      and use_vpu_gate
  ):
    assert w_sg is not None
    x_q, x_s, sg_logit = common.per_token_fp8_quant_with_gate_vmem(
        x_tile, w_sg, w_gu_q.dtype
    )
    gu = common.fp8_scaled_dot_vmem(x_q, x_s, w_gu_q, w_gu_s, out_dtype)
    sg = jax.nn.sigmoid(sg_logit)
  else:
    gu = common.linear_quant_or_bf16_vmem(
        x_tile, w_gu_q, w_gu_s, quantize_activation=quantize_activation
    )
    if w_sg is not None:
      if use_vpu_gate:
        sg_logit = jnp.sum(
            x_tile.astype(jnp.float32)
            * jnp.reshape(w_sg.astype(jnp.float32), (1, -1)),
            axis=-1,
            keepdims=True,
        )
      else:
        sg_logit = jax.lax.dot_general(
            x_tile,
            w_sg,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
      sg = jax.nn.sigmoid(sg_logit)
    else:
      sg = None

  # SwiGLU wholly in VMEM: [bm, 2*F_local] -> [bm, F_local].
  gate = gu[:, :f_local].astype(jnp.float32)
  up = gu[:, f_local:].astype(jnp.float32)
  h = (gate * jax.lax.logistic(gate) * up).astype(out_dtype)

  # Down projection: [bm, F_local] @ [F_local, H] -> [bm, H].
  dn = common.linear_quant_or_bf16_vmem(
      h, w_dn_q, w_dn_s, quantize_activation=quantize_activation
  )

  if sg is not None:
    dn_f32 = dn.astype(jnp.float32) * sg
    if routed_tile is not None:
      return (dn_f32 + routed_tile.astype(jnp.float32)).astype(out_dtype)
    return dn_f32.astype(out_dtype)
  if routed_tile is not None:
    return (dn.astype(jnp.float32) + routed_tile.astype(jnp.float32)).astype(
        out_dtype
    )
  return dn


def shared_expert_mlp_megakernel(
    x: jax.Array,
    w_gu_q: jax.Array,
    w_gu_s: jax.Array | None,
    w_dn_q: jax.Array,
    w_dn_s: jax.Array | None,
    w_sg: jax.Array | None = None,
    routed_out: jax.Array | None = None,
    *,
    quantize_activation: bool = True,
    prefer_vpu_gate: bool = True,
    vmem_kib: int = common.DEFAULT_VMEM_KIB,
    tile_m_override: int | None = None,
    buffering_level_override: int | None = None,
    use_pipeline_override: bool | None = None,
) -> jax.Array:
  """Fuses SharedExpert MLP (+ sigmoid gate + optional routed add) in VMEM."""
  num_tokens, hidden_size = x.shape
  f_local = w_dn_q.shape[0]
  elem_bytes = jnp.dtype(x.dtype).itemsize

  weight_bytes = (
      w_gu_q.size * jnp.dtype(w_gu_q.dtype).itemsize
      + w_dn_q.size * jnp.dtype(w_dn_q.dtype).itemsize
      + (w_sg.size * jnp.dtype(w_sg.dtype).itemsize if w_sg is not None else 0)
  )
  total_act_bytes = num_tokens * hidden_size * elem_bytes
  use_pipeline = (
      use_pipeline_override
      if use_pipeline_override is not None
      else (
          total_act_bytes >= common.MIN_PIPELINE_ACTIVATION_BYTES
          and weight_bytes <= common.MAX_PINNED_WEIGHT_BYTES
      )
  )

  if use_pipeline:
    dma_bytes_per_token = hidden_size * elem_bytes * (
        3 if routed_out is not None else 2
    )
    scratch_bytes_per_token = hidden_size + 4 * f_local * elem_bytes
    if tile_m_override is not None:
      tile_m = tile_m_override
      buf_lvl = buffering_level_override or 2
    else:
      # Cap tile_m at 256 so double buffered DMA overlaps completely with MXU
      # compute (zero dynamic_slice or dynamic_update_slice wait stalls).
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
      routed_in = (
          common.pin_2d_layout(routed_out) if routed_out is not None else None
      )
      out_init = common.pin_2d_layout(
          jnp.empty((num_tokens, hidden_size), dtype=x.dtype)
      )
      # Pin only the 2D projection weights in VMEM; leave tiny 1D vectors
      # uncolored so XLA MSA places them without small chunk copy start overlap
      # under 24 MiB scoped VMEM.
      w_gu_q_v = common.color_memory(w_gu_q, "vmem", is_output=False)
      w_dn_q_v = common.color_memory(w_dn_q, "vmem", is_output=False)

      def _body(step: jax.Array, out_acc: jax.Array) -> jax.Array:
        t0 = step * tile_m
        x_tile = common.block_slice(
            x_in,
            index=(t0, 0),
            block_shape=(tile_m, hidden_size),
            immediate_revisiting=True,
        )
        r_tile = (
            common.block_slice(
                routed_in,
                index=(t0, 0),
                block_shape=(tile_m, hidden_size),
                immediate_revisiting=True,
            )
            if routed_in is not None
            else None
        )
        y_tile = _shared_expert_tile_body(
            x_tile,
            w_gu_q_v,
            w_gu_s,
            w_dn_q_v,
            w_dn_s,
            w_sg,
            r_tile,
            quantize_activation=quantize_activation,
            prefer_vpu_gate=prefer_vpu_gate,
        )
        y_tile = common.pin_2d_layout(
            common.color_memory(y_tile, "vmem", is_output=True)
        )
        return common.block_update(
            out_acc,
            y_tile,
            index=(t0, 0),
            disjoint_read_write_regions=True,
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
  def _flat_shared_expert(
      x_in: Any,
      wguq: Any,
      wgus: Any,
      wdnq: Any,
      wdns: Any,
      wsg: Any,
      r_in: Any,
  ) -> Any:
    return _shared_expert_tile_body(
        x_in,
        wguq,
        wgus,
        wdnq,
        wdns,
        wsg,
        r_in,
        quantize_activation=quantize_activation,
        prefer_vpu_gate=prefer_vpu_gate,
    )

  return _flat_shared_expert(
      x, w_gu_q, w_gu_s, w_dn_q, w_dn_s, w_sg, routed_out
  )


def _add_rmsnorm_shared_expert_tile_body(
    x_tile: jax.Array,
    res_tile: jax.Array | None,
    norm_w: jax.Array | None,
    w_gu_q: jax.Array,
    w_gu_s: jax.Array | None,
    w_dn_q: jax.Array,
    w_dn_s: jax.Array | None,
    w_sg: jax.Array | None,
    *,
    eps: float,
    weight_offset: float,
    quantize_activation: bool,
    prefer_vpu_gate: bool,
) -> tuple[jax.Array, jax.Array | None, jax.Array]:
  """Fuses `(Add+)RMSNorm + FP8Quant + SharedExpert + SigmoidGate` in VMEM."""
  out_dtype = x_tile.dtype
  f_local = w_dn_q.shape[0]
  use_vpu_gate = (
      prefer_vpu_gate
      and w_sg is not None
      and (w_sg.ndim == 1 or w_sg.shape[-1] == 1 or w_sg.shape[0] == 1)
  )

  if quantize_activation and (w_gu_s is None or w_gu_s.ndim != 2):
    x_q, x_s, new_r, h_norm, sg_logit, _ = (
        common.rmsnorm_fp8_quant_with_vpu_gate_vmem(
            x_tile,
            res_tile,
            norm_w,
            w_sg if use_vpu_gate else None,
            w_gu_q.dtype,
            eps=eps,
            weight_offset=weight_offset,
            return_h_norm=True,
        )
    )
    assert h_norm is not None
    gu = common.fp8_scaled_dot_vmem(x_q, x_s, w_gu_q, w_gu_s, out_dtype)
    if w_sg is not None and sg_logit is None:
      w_sg_2d = (
          w_sg.reshape(-1, 1) if w_sg.ndim == 1 or w_sg.shape[0] == 1 else w_sg
      )
      sg_logit = jax.lax.dot_general(
          h_norm,
          w_sg_2d,
          dimension_numbers=(((1,), (0,)), ((), ())),
          preferred_element_type=jnp.float32,
      )
    sg = jax.nn.sigmoid(sg_logit) if sg_logit is not None else None
  else:
    if res_tile is not None:
      h_norm, new_r = common.add_rms_norm_vmem(
          x_tile, res_tile, norm_w, eps, weight_offset=weight_offset
      )
    else:
      h_norm = common.rms_norm_vmem(
          x_tile, norm_w, eps, weight_offset=weight_offset
      )
      new_r = None
    gu = common.linear_quant_or_bf16_vmem(
        h_norm, w_gu_q, w_gu_s, quantize_activation=quantize_activation
    )
    if w_sg is not None:
      if use_vpu_gate:
        sg_logit = jnp.sum(
            h_norm.astype(jnp.float32)
            * jnp.reshape(w_sg.astype(jnp.float32), (1, -1)),
            axis=-1,
            keepdims=True,
        )
      else:
        w_sg_2d = (
            w_sg.reshape(-1, 1)
            if w_sg.ndim == 1 or w_sg.shape[0] == 1
            else w_sg
        )
        sg_logit = jax.lax.dot_general(
            h_norm,
            w_sg_2d,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
      sg = jax.nn.sigmoid(sg_logit)
    else:
      sg = None

  gate = gu[:, :f_local].astype(jnp.float32)
  up = gu[:, f_local:].astype(jnp.float32)
  h = (gate * jax.lax.logistic(gate) * up).astype(out_dtype)
  dn = common.linear_quant_or_bf16_vmem(
      h, w_dn_q, w_dn_s, quantize_activation=quantize_activation
  )
  if sg is not None:
    dn = (dn.astype(jnp.float32) * sg).astype(out_dtype)
  return h_norm, new_r, dn


def add_rmsnorm_shared_expert_megakernel(
    x: jax.Array,
    residual: jax.Array | None,
    norm_w: jax.Array | None,
    w_gu_q: jax.Array,
    w_gu_s: jax.Array | None,
    w_dn_q: jax.Array,
    w_dn_s: jax.Array | None,
    w_sg: jax.Array | None = None,
    *,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    quantize_activation: bool = True,
    prefer_vpu_gate: bool = True,
    vmem_kib: int = common.DEFAULT_VMEM_KIB,
    tile_m_override: int | None = None,
    buffering_level_override: int | None = None,
    use_pipeline_override: bool | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array]:
  """Fuses `post_attention_layernorm + SharedExpert + SigmoidGate` in VMEM.

  Returns `(h_norm, new_residual, shared_expert_out)` from one streaming pass
  over `(x, residual)`, keeping `x_q` and SwiGLU intermediates wholly in VMEM
  and eliminating redundant HBM reads of `h_norm` by `SharedExpert`.
  """
  num_tokens, hidden_size = x.shape
  f_local = w_dn_q.shape[0]
  elem_bytes = jnp.dtype(x.dtype).itemsize

  weight_bytes = (
      w_gu_q.size * jnp.dtype(w_gu_q.dtype).itemsize
      + w_dn_q.size * jnp.dtype(w_dn_q.dtype).itemsize
      + (w_sg.size * jnp.dtype(w_sg.dtype).itemsize if w_sg is not None else 0)
      + (
          norm_w.size * jnp.dtype(norm_w.dtype).itemsize
          if norm_w is not None
          else 0
      )
  )
  use_pipeline = (
      use_pipeline_override if use_pipeline_override is not None else False
  )

  if use_pipeline:
    # DMA per token: read x (+ res), write h_norm (+ new_res) + se_out.
    dma_bytes_per_token = hidden_size * elem_bytes * (
        5 if residual is not None else 3
    )
    scratch_bytes_per_token = hidden_size + 4 * f_local * elem_bytes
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
          min_tile_for_double_buffer=128,
          max_tile=256,
      )
      if buffering_level_override is not None:
        buf_lvl = buffering_level_override

    if tile_m < num_tokens and (num_tokens % tile_m) == 0:
      num_tiles = num_tokens // tile_m
      x_in = common.pin_2d_layout(x)
      res_in = common.pin_2d_layout(residual) if residual is not None else None
      h_init = common.pin_2d_layout(
          jnp.empty((num_tokens, hidden_size), dtype=x.dtype)
      )
      se_init = common.pin_2d_layout(
          jnp.empty((num_tokens, hidden_size), dtype=x.dtype)
      )
      res_init = (
          common.pin_2d_layout(
              jnp.empty((num_tokens, hidden_size), dtype=x.dtype)
          )
          if residual is not None
          else None
      )

      # Pin only the 2D projection weights in VMEM; leave tiny 1D vectors
      # (norm_w, scales, gate) uncolored so XLA MSA places them without small
      # chunk copy start overlap under 24 MiB scoped VMEM.
      w_gu_q_v = common.color_memory(w_gu_q, "vmem", is_output=False)
      w_dn_q_v = common.color_memory(w_dn_q, "vmem", is_output=False)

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
        h_tile, new_r_tile, se_tile = _add_rmsnorm_shared_expert_tile_body(
            x_tile,
            r_tile,
            norm_w,
            w_gu_q_v,
            w_gu_s,
            w_dn_q_v,
            w_dn_s,
            w_sg,
            eps=eps,
            weight_offset=weight_offset,
            quantize_activation=quantize_activation,
            prefer_vpu_gate=prefer_vpu_gate,
        )
        h_tile = common.pin_2d_layout(
            common.color_memory(h_tile, "vmem", is_output=True)
        )
        se_tile = common.pin_2d_layout(
            common.color_memory(se_tile, "vmem", is_output=True)
        )
        if res_init is not None:
          assert new_r_tile is not None
          h_acc, r_acc, se_acc = carry
          new_r_tile = common.pin_2d_layout(
              common.color_memory(new_r_tile, "vmem", is_output=True)
          )
          return (
              common.block_update(
                  h_acc, h_tile, index=(t0, 0), disjoint_read_write_regions=True
              ),
              common.block_update(
                  r_acc,
                  new_r_tile,
                  index=(t0, 0),
                  disjoint_read_write_regions=True,
              ),
              common.block_update(
                  se_acc,
                  se_tile,
                  index=(t0, 0),
                  disjoint_read_write_regions=True,
              ),
          )
        h_acc, se_acc = carry
        return (
            common.block_update(
                h_acc, h_tile, index=(t0, 0), disjoint_read_write_regions=True
            ),
            common.block_update(
                se_acc, se_tile, index=(t0, 0), disjoint_read_write_regions=True
            ),
        )

      init_carry = (
          (h_init, res_init, se_init)
          if res_init is not None
          else (h_init, se_init)
      )
      out_carry = common.pipelined_loop(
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
      if res_init is not None:
        return out_carry[0], out_carry[1], out_carry[2]
      return out_carry[0], None, out_carry[1]

  @common.scoped_fusion(
      scoped_vmem_limit_kib=vmem_kib,
      buffering_level=2,
      allow_split=True,
  )
  def _flat_add_rmsnorm_shared_expert(
      x_in: Any,
      r_in: Any,
      nw_in: Any,
      wguq: Any,
      wgus: Any,
      wdnq: Any,
      wdns: Any,
      wsg: Any,
  ) -> Any:
    return _add_rmsnorm_shared_expert_tile_body(
        x_in,
        r_in,
        nw_in,
        wguq,
        wgus,
        wdnq,
        wdns,
        wsg,
        eps=eps,
        weight_offset=weight_offset,
        quantize_activation=quantize_activation,
        prefer_vpu_gate=prefer_vpu_gate,
    )

  return _flat_add_rmsnorm_shared_expert(
      x, residual, norm_w, w_gu_q, w_gu_s, w_dn_q, w_dn_s, w_sg
  )


jax_k_shared_expert_mlp_megakernel = shared_expert_mlp_megakernel
jax_k_add_rmsnorm_shared_expert_megakernel = (
    add_rmsnorm_shared_expert_megakernel
)
