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

"""TPU7x numerical parity and HLO invariant tests for boundary megakernels."""

from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from xla.jax_kernels.boundary_megakernels import attn_prologue_megakernel
from xla.jax_kernels.boundary_megakernels import common
from xla.jax_kernels.boundary_megakernels import gdn_epilogue_megakernel
from xla.jax_kernels.boundary_megakernels import lm_head_megakernel
from xla.jax_kernels.boundary_megakernels import norm_quant_linear_megakernel
from xla.jax_kernels.boundary_megakernels import shared_expert_megakernel
from xla.jax_kernels.fused_conv1d_gdn import champion as gdn_champion


def _unfused_fp8_linear(
    x: jax.Array, w_q: jax.Array, w_s: jax.Array
) -> jax.Array:
  """Unfused dynamic per token FP8 quantized linear reference."""
  x_q, x_s = common.per_token_fp8_quant_vmem(x, w_q.dtype, axis=-1)
  out = jax.lax.dot_general(
      x_q,
      w_q,
      dimension_numbers=(((1,), (0,)), ((), ())),
      preferred_element_type=jnp.float32,
  ).astype(jnp.float32)
  out = out * x_s * jnp.expand_dims(w_s, 0)
  return out.astype(x.dtype)


def _quantize_w(w: jax.Array) -> tuple[jax.Array, jax.Array]:
  abs_max = jnp.max(jnp.abs(w.astype(jnp.float32)), axis=0)
  scale = jnp.where(abs_max == 0, 1.0, abs_max / 448.0).astype(jnp.float32)
  w_q = jnp.clip(
      w.astype(jnp.float32) / scale[None, :], -448.0, 448.0
  ).astype(jnp.float8_e4m3fn)
  return w_q, scale


def _check_parity(
    actual: Any, expected: Any, *, atol: float, rtol: float
) -> dict[str, Any]:
  a = np.asarray(actual, dtype=np.float32)
  e = np.asarray(expected, dtype=np.float32)
  diff = np.abs(a - e)
  max_abs = float(np.max(diff))
  denom = float(np.linalg.norm(e)) + 1e-12
  rel_l2 = float(np.linalg.norm(a - e)) / denom
  ok = bool(np.allclose(a, e, rtol=rtol, atol=atol))
  return {"max_abs_diff": max_abs, "rel_l2": rel_l2, "allclose": ok}


class BoundaryMegakernelsTest(parameterized.TestCase):
  """TPU7x parity and HLO verification for all 5 boundary megakernels."""

  @parameterized.named_parameters(
      ("dec16_nk_pipe", 16, 4096, 31040, False, True, False),
      ("dec4_kn_pipe_bias", 4, 4096, 31104, True, True, True),
      ("dec16_kn_flat", 16, 4096, 31104, True, False, False),
      ("dec4_nk_flat_bias", 4, 4096, 31040, False, False, True),
  )
  def test_lm_head_megakernel(
      self,
      num_tokens: int,
      hidden_size: int,
      vocab_size: int,
      weight_transposed_kn: bool,
      use_pipeline: bool,
      with_bias: bool,
  ):
    ks = jax.random.split(jax.random.PRNGKey(8500 + num_tokens + vocab_size), 3)
    x = (0.3 * jax.random.normal(ks[0], (num_tokens, hidden_size))).astype(
        jnp.bfloat16
    )
    w_nk = (0.04 * jax.random.normal(ks[1], (vocab_size, hidden_size))).astype(
        jnp.bfloat16
    )
    w_in = jnp.transpose(w_nk) if weight_transposed_kn else w_nk
    bias = (
        (0.05 * jax.random.normal(ks[2], (vocab_size,))).astype(jnp.bfloat16)
        if with_bias
        else None
    )

    @jax.jit
    def _ref(xi, wi, bi):
      acc = jax.lax.dot_general(
          xi,
          wi,
          dimension_numbers=(((1,), (1,)), ((), ())),
          preferred_element_type=jnp.float32,
      )
      if bi is not None:
        acc = acc + jnp.reshape(bi.astype(jnp.float32), (1, -1))
      return acc.astype(xi.dtype)

    @jax.jit
    def _mega(xi, wi, bi):
      return lm_head_megakernel.lm_head_linear(
          xi,
          wi,
          bi,
          weight_transposed_kn=weight_transposed_kn,
          use_pipeline=use_pipeline,
      )

    ref_out = _ref(x, w_nk, bias).block_until_ready()
    got_out = _mega(x, w_in, bias).block_until_ready()
    p = _check_parity(got_out, ref_out, atol=2e-2, rtol=2e-2)
    self.assertLess(p["rel_l2"], 1e-2, msg=f"LM head parity failed: {p}")

  @parameterized.named_parameters(
      ("prefill_16k_routed_pipe", 16384, 4096, 128, True, True),
      ("prefill_16k_standalone_pipe", 16384, 4096, 128, False, True),
      ("decode_16_routed", 16, 4096, 128, True, False),
  )
  def test_shared_expert_mlp_megakernel(
      self,
      num_tokens: int,
      hidden_size: int,
      f_local: int,
      with_routed: bool,
      use_pipe: bool,
  ):
    ks = jax.random.split(
        jax.random.PRNGKey(7001 + num_tokens + int(with_routed)), 7
    )
    x = (0.3 * jax.random.normal(ks[0], (num_tokens, hidden_size))).astype(
        jnp.bfloat16
    )
    w_gu_q, w_gu_s = _quantize_w(
        0.04 * jax.random.normal(ks[1], (hidden_size, 2 * f_local))
    )
    w_dn_q, w_dn_s = _quantize_w(
        0.04 * jax.random.normal(ks[2], (f_local, hidden_size))
    )
    w_sg = (0.04 * jax.random.normal(ks[3], (hidden_size, 1))).astype(
        jnp.bfloat16
    )
    routed = (
        0.3 * jax.random.normal(ks[4], (num_tokens, hidden_size))
    ).astype(jnp.bfloat16)

    @jax.jit
    def _ref(x_, wguq, wgus, wdnq, wdns, wsg, r_):
      gu = _unfused_fp8_linear(x_, wguq, wgus)
      gate = gu[:, :f_local].astype(jnp.float32)
      up = gu[:, f_local:].astype(jnp.float32)
      h = (jax.nn.silu(gate) * up).astype(x_.dtype)
      dn = _unfused_fp8_linear(h, wdnq, wdns)
      sg = jax.nn.sigmoid(
          jax.lax.dot_general(
              x_,
              wsg,
              dimension_numbers=(((1,), (0,)), ((), ())),
              preferred_element_type=jnp.float32,
          )
      )
      se = (dn.astype(jnp.float32) * sg).astype(x_.dtype)
      if with_routed:
        return (se.astype(jnp.float32) + r_.astype(jnp.float32)).astype(
            x_.dtype
        )
      return se

    @jax.jit
    def _mega(x_, wguq, wgus, wdnq, wdns, wsg, r_):
      return shared_expert_megakernel.shared_expert_mlp_megakernel(
          x_,
          wguq,
          wgus,
          wdnq,
          wdns,
          w_sg=wsg,
          routed_out=r_ if with_routed else None,
          use_pipeline_override=use_pipe,
      )

    ref_out = _ref(
        x, w_gu_q, w_gu_s, w_dn_q, w_dn_s, w_sg, routed
    ).block_until_ready()
    got_out = _mega(
        x, w_gu_q, w_gu_s, w_dn_q, w_dn_s, w_sg, routed
    ).block_until_ready()
    p = _check_parity(got_out, ref_out, atol=5e-2, rtol=2e-2)
    self.assertTrue(p["allclose"], msg=f"SharedExpert parity failed: {p}")

  @parameterized.named_parameters(
      ("pre_4k_flat", 4096, False, True),
      ("pre_4k_pipe", 4096, True, True),
      ("dec_16_flat", 16, False, True),
      ("dec_16_w8a16", 16, False, False),
  )
  def test_add_rmsnorm_shared_expert_megakernel(
      self, num_tokens: int, use_pipe: bool, quant_act: bool
  ):
    h_dim, f_local = 4096, 128
    ks = jax.random.split(
        jax.random.PRNGKey(8100 + num_tokens + int(use_pipe)), 7
    )
    x = (0.3 * jax.random.normal(ks[0], (num_tokens, h_dim))).astype(
        jnp.bfloat16
    )
    res = (0.3 * jax.random.normal(ks[1], (num_tokens, h_dim))).astype(
        jnp.bfloat16
    )
    nw = (0.1 * jax.random.normal(ks[2], (h_dim,))).astype(jnp.bfloat16)
    w_gu_q, w_gu_s = _quantize_w(
        0.05 * jax.random.normal(ks[3], (h_dim, 2 * f_local))
    )
    w_dn_q, w_dn_s = _quantize_w(
        0.05 * jax.random.normal(ks[4], (f_local, h_dim))
    )
    w_sg = (0.05 * jax.random.normal(ks[5], (1, h_dim))).astype(jnp.bfloat16)

    @jax.jit
    def _ref(xi, ri, nwi, wguq, wgus, wdnq, wdns, wsg):
      h_n, new_r = common.add_rms_norm_vmem(
          xi, ri, nwi, 1e-6, weight_offset=1.0
      )
      gu = common.linear_quant_or_bf16_vmem(
          h_n, wguq, wgus, quantize_activation=quant_act
      )
      h = (
          jax.nn.silu(gu[:, :f_local].astype(jnp.float32))
          * gu[:, f_local:].astype(jnp.float32)
      ).astype(jnp.bfloat16)
      dn = common.linear_quant_or_bf16_vmem(
          h, wdnq, wdns, quantize_activation=quant_act
      )
      sg = jax.nn.sigmoid(
          jax.lax.dot_general(
              h_n,
              wsg,
              dimension_numbers=(((1,), (1,)), ((), ())),
              preferred_element_type=jnp.float32,
          )
      )
      return h_n, new_r, (dn.astype(jnp.float32) * sg).astype(jnp.bfloat16)

    @jax.jit
    def _mega(xi, ri, nwi, wguq, wgus, wdnq, wdns, wsg):
      return shared_expert_megakernel.add_rmsnorm_shared_expert_megakernel(
          xi,
          ri,
          nwi,
          wguq,
          wgus,
          wdnq,
          wdns,
          wsg,
          eps=1e-6,
          weight_offset=1.0,
          quantize_activation=quant_act,
          use_pipeline_override=use_pipe,
      )

    rh, rr, rs = jax.block_until_ready(
        _ref(x, res, nw, w_gu_q, w_gu_s, w_dn_q, w_dn_s, w_sg)
    )
    gh, gr, gs = jax.block_until_ready(
        _mega(x, res, nw, w_gu_q, w_gu_s, w_dn_q, w_dn_s, w_sg)
    )
    self.assertLess(_check_parity(gh, rh, atol=2e-2, rtol=2e-2)["rel_l2"], 1e-2)
    self.assertLess(_check_parity(gr, rr, atol=2e-2, rtol=2e-2)["rel_l2"], 1e-2)
    self.assertLess(_check_parity(gs, rs, atol=8e-2, rtol=5e-2)["rel_l2"], 5e-2)

  @parameterized.named_parameters(
      ("gdn_inproj_pre16k_flat", 16384, 4096, 2560, 16, 1.0, False, None),
      ("gdn_inproj_pre4k_twostage", 4096, 4096, 2560, 16, 1.0, True, None),
      ("qkv_pre16k", 16384, 6144, 1792, 0, 0.0, False, None),
      ("small_w_pipe", 4096, 2048, 1024, 16, 1.0, False, True),
      ("gated_oproj_pre16k_flat", 16384, 1024, 4096, -1, 0.0, False, False),
      ("gated_oproj_pre4k_pipe", 4096, 1024, 4096, -1, 0.0, False, True),
      ("qkv_dec16", 16, 6144, 1792, 0, 0.0, False, None),
  )
  def test_norm_quant_linear_megakernel(
      self,
      num_tokens: int,
      hidden_size: int,
      out_dim: int,
      aux_dim: int,
      weight_offset: float,
      two_stage: bool,
      use_pipe: bool | None,
  ):
    ks = jax.random.split(
        jax.random.PRNGKey(7100 + num_tokens + out_dim + max(aux_dim, 0)), 6
    )
    x = (0.3 * jax.random.normal(ks[0], (num_tokens, hidden_size))).astype(
        jnp.bfloat16
    )
    w_q, w_s = _quantize_w(
        0.04 * jax.random.normal(ks[3], (hidden_size, out_dim))
    )

    if aux_dim == -1:
      gate = (
          0.3 * jax.random.normal(ks[1], (num_tokens, hidden_size))
      ).astype(jnp.bfloat16)

      @jax.jit
      def _ref_g(x_, g_, wq_, ws_):
        xg = (
            x_.astype(jnp.float32) * jax.nn.sigmoid(g_.astype(jnp.float32))
        ).astype(x_.dtype)
        return _unfused_fp8_linear(xg, wq_, ws_)

      @jax.jit
      def _mega_g(x_, g_, wq_, ws_):
        return norm_quant_linear_megakernel.fp8_quant_linear(
            x_, wq_, ws_, gate=g_, use_pipeline_override=use_pipe
        )

      b_out = _ref_g(x, gate, w_q, w_s).block_until_ready()
      m_out = _mega_g(x, gate, w_q, w_s).block_until_ready()
      p = _check_parity(m_out, b_out, atol=5e-2, rtol=2e-2)
      self.assertTrue(p["allclose"], msg=f"Gated o_proj parity failed: {p}")
      return

    res = (0.3 * jax.random.normal(ks[1], (num_tokens, hidden_size))).astype(
        jnp.bfloat16
    )
    nw = (0.1 * jax.random.normal(ks[2], (hidden_size,))).astype(jnp.bfloat16)
    aux_w = (
        (0.04 * jax.random.normal(ks[4], (hidden_size, aux_dim))).astype(
            jnp.bfloat16
        )
        if aux_dim > 0
        else None
    )

    @jax.jit
    def _ref(x_, r_, nw_, wq_, ws_, aw_):
      h_n, new_r = common.add_rms_norm_vmem(
          x_, r_, nw_, 1e-6, weight_offset=weight_offset
      )
      out = _unfused_fp8_linear(h_n, wq_, ws_)
      if aux_dim > 0:
        aux = jax.lax.dot_general(
            h_n,
            aw_,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(x_.dtype)
        return out, new_r, aux
      return out, new_r

    @jax.jit
    def _mega(x_, r_, nw_, wq_, ws_, aw_):
      out, new_r, aux = norm_quant_linear_megakernel.add_rmsnorm_fp8_linear(
          x_,
          r_,
          nw_,
          wq_,
          ws_,
          eps=1e-6,
          weight_offset=weight_offset,
          aux_w=aw_ if aux_dim > 0 else None,
          two_stage_pipeline=two_stage,
          use_pipeline_override=use_pipe,
      )
      if aux_dim > 0:
        return out, new_r, aux
      return out, new_r

    b_out = jax.block_until_ready(_ref(x, res, nw, w_q, w_s, aux_w))
    m_out = jax.block_until_ready(_mega(x, res, nw, w_q, w_s, aux_w))
    p_out = _check_parity(m_out[0], b_out[0], atol=2.5e-1, rtol=5e-2)
    p_res = _check_parity(m_out[1], b_out[1], atol=1e-2, rtol=1e-2)
    self.assertLess(p_out["rel_l2"], 0.025, msg=f"Out rel_l2: {p_out}")
    self.assertTrue(p_res["allclose"], msg=f"Res parity: {p_res}")
    if aux_dim > 0:
      p_aux = _check_parity(m_out[2], b_out[2], atol=5e-2, rtol=2e-2)
      self.assertLess(p_aux["rel_l2"], 0.02, msg=f"Aux rel_l2: {p_aux}")

  @parameterized.named_parameters(
      ("super_480b_pre16k", 16384, 6144, 12, 1, 128, 128, False, 0.0, True, False, False, None, False),
      ("super_397b_pre16k_mrope", 16384, 4096, 4, 1, 256, 64, True, 1.0, True, False, False, (11, 11, 10), True),
      ("qkv_rope_pre16k_branch", 16384, 6144, 12, 1, 128, 128, False, 0.0, False, True, False, None, False),
      ("qkv_rope_pre4k_pipe_split", 4096, 4096, 4, 1, 256, 64, True, 1.0, False, False, True, (11, 11, 10), False),
  )
  def test_attn_prologue_megakernel(
      self,
      num_tokens: int,
      hidden_size: int,
      hq: int,
      hkv: int,
      head_dim: int,
      rotary_dim: int,
      attn_output_gate: bool,
      norm_offset: float,
      include_norm_qkv: bool,
      fuse_branch: bool,
      pipeline_qkv_split: bool,
      mrope_section: tuple[int, ...] | None,
      mrope_interleaved: bool,
  ):
    ks = jax.random.split(
        jax.random.PRNGKey(7200 + num_tokens + hidden_size + int(fuse_branch)),
        8,
    )
    q_size = hq * head_dim
    kv_size = hkv * head_dim
    qkv_dim = q_size * (2 if attn_output_gate else 1) + 2 * kv_size

    pos_1d = jnp.arange(num_tokens, dtype=jnp.int32) % 4096
    positions = (
        jnp.stack([pos_1d, (pos_1d + 3) % 4096, (pos_1d + 7) % 4096], axis=0)
        if mrope_section is not None
        else pos_1d
    )
    angles = jax.random.uniform(ks[4], (4096, rotary_dim // 2)) * 6.28
    cos_sin = jnp.concatenate(
        [jnp.cos(angles), jnp.sin(angles)], axis=-1
    ).astype(jnp.bfloat16)
    qn_w = (0.1 * jax.random.normal(ks[5], (head_dim,))).astype(jnp.bfloat16)
    kn_w = (0.1 * jax.random.normal(ks[6], (head_dim,))).astype(jnp.bfloat16)

    if not include_norm_qkv:
      qkv = (0.3 * jax.random.normal(ks[0], (num_tokens, qkv_dim))).astype(
          jnp.bfloat16
      )

      @jax.jit
      def _base_qkv(qkv_, pos, cs, qnw, knw):
        cos_a, sin_a = common.mrope_cos_sin_vmem(
            pos,
            cs,
            rotary_dim,
            qkv_.dtype,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
        )
        return attn_prologue_megakernel._qkv_split_norm_rope_tile(
            qkv_,
            cos_a,
            sin_a,
            qnw,
            knw,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            eps=1e-6,
            norm_weight_offset=norm_offset,
            attn_output_gate=attn_output_gate,
            is_neox_style=True,
        )

      @jax.jit
      def _mega_qkv(qkv_, pos, cs, qnw, knw):
        return attn_prologue_megakernel.qkv_norm_rope(
            qkv_,
            pos,
            cs,
            qnw,
            knw,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            eps=1e-6,
            norm_weight_offset=norm_offset,
            attn_output_gate=attn_output_gate,
            is_neox_style=True,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
            fuse_branch=fuse_branch,
            pipeline_qkv_split=pipeline_qkv_split,
        )

      b_out = jax.block_until_ready(
          _base_qkv(qkv, positions, cos_sin, qn_w, kn_w)
      )
      m_out = jax.block_until_ready(
          _mega_qkv(qkv, positions, cos_sin, qn_w, kn_w)
      )
    else:
      x = (0.3 * jax.random.normal(ks[0], (num_tokens, hidden_size))).astype(
          jnp.bfloat16
      )
      res = (0.3 * jax.random.normal(ks[1], (num_tokens, hidden_size))).astype(
          jnp.bfloat16
      )
      in_nw = (0.1 * jax.random.normal(ks[2], (hidden_size,))).astype(
          jnp.bfloat16
      )
      w_q, w_s = _quantize_w(
          0.04 * jax.random.normal(ks[3], (hidden_size, qkv_dim))
      )

      @jax.jit
      def _base_super(x_, r_, inw, wq, ws, pos, cs, qnw, knw):
        h_n, new_r = common.add_rms_norm_vmem(
            x_, r_, inw, 1e-6, weight_offset=norm_offset
        )
        qkv_l = _unfused_fp8_linear(h_n, wq, ws)
        cos_a, sin_a = common.mrope_cos_sin_vmem(
            pos,
            cs,
            rotary_dim,
            qkv_l.dtype,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
        )
        q_o, k_o, v_o, g_o = attn_prologue_megakernel._qkv_split_norm_rope_tile(
            qkv_l,
            cos_a,
            sin_a,
            qnw,
            knw,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            eps=1e-6,
            norm_weight_offset=norm_offset,
            attn_output_gate=attn_output_gate,
            is_neox_style=True,
        )
        return q_o, k_o, v_o, g_o, new_r

      @jax.jit
      def _mega_super(x_, r_, inw, wq, ws, pos, cs, qnw, knw):
        return attn_prologue_megakernel.add_rmsnorm_qkv_norm_rope(
            x_,
            r_,
            inw,
            wq,
            ws,
            pos,
            cs,
            qnw,
            knw,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            eps=1e-6,
            input_norm_offset=norm_offset,
            qk_norm_offset=norm_offset,
            attn_output_gate=attn_output_gate,
            is_neox_style=True,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
        )

      b_out = jax.block_until_ready(
          _base_super(x, res, in_nw, w_q, w_s, positions, cos_sin, qn_w, kn_w)
      )
      m_out = jax.block_until_ready(
          _mega_super(x, res, in_nw, w_q, w_s, positions, cos_sin, qn_w, kn_w)
      )

    for idx, label in enumerate(("Q", "K", "V")):
      p = _check_parity(m_out[idx], b_out[idx], atol=2.5e-1, rtol=5e-2)
      self.assertTrue(p["allclose"], msg=f"{label} parity failed: {p}")

  @parameterized.named_parameters(
      ("pre8k_cutA", 8192, 1, 2, 8, 128, 128, 4096, "cutA"),
      ("pre8k_cutB", 8192, 1, 2, 8, 128, 128, 4096, "cutB"),
      ("pre4k_standalone_pipe", 4096, 1, 2, 8, 128, 128, 4096, "cutC"),
      ("dec16_fallback", 16, 16, 2, 8, 128, 128, 4096, "cutB"),
  )
  def test_gdn_neighborhood_megakernel(
      self,
      num_tokens: int,
      num_seqs: int,
      n_kq: int,
      n_v: int,
      d_k: int,
      d_v: int,
      hidden_size: int,
      cut_mode: str,
  ):
    ks = jax.random.split(
        jax.random.PRNGKey(7300 + num_tokens + len(cut_mode)), 11
    )
    dim_qkv = 2 * n_kq * d_k + n_v * d_v
    v_dim = n_v * d_v
    kernel_size = 4
    max_reqs = 16
    num_blocks = 17

    qkv = (0.2 * jax.random.normal(ks[0], (num_tokens, dim_qkv))).astype(
        jnp.bfloat16
    )
    b_in = (0.2 * jax.random.normal(ks[1], (num_tokens, n_v))).astype(
        jnp.bfloat16
    )
    a_in = (0.2 * jax.random.normal(ks[2], (num_tokens, n_v))).astype(
        jnp.bfloat16
    )
    z_in = (0.2 * jax.random.normal(ks[3], (num_tokens, v_dim))).astype(
        jnp.bfloat16
    )
    conv_state = (
        0.1 * jax.random.normal(ks[4], (num_blocks, kernel_size - 1, dim_qkv))
    ).astype(jnp.bfloat16)
    rec_state = (
        0.05 * jax.random.normal(ks[5], (num_blocks, n_v, d_k, d_v))
    ).astype(jnp.bfloat16)
    conv_w = (0.2 * jax.random.normal(ks[6], (dim_qkv, 1, kernel_size))).astype(
        jnp.float32
    )
    a_log = (-0.5 + 0.1 * jax.random.normal(ks[7], (n_v,))).astype(jnp.float32)
    dt_bias = (0.1 * jax.random.normal(ks[8], (n_v,))).astype(jnp.float32)
    norm_w = (1.0 + 0.1 * jax.random.normal(ks[9], (d_v,))).astype(jnp.float32)
    w_o_q, w_o_s = _quantize_w(
        0.04 * jax.random.normal(ks[10], (v_dim, hidden_size))
    )

    if num_seqs == 1:
      q_loc = jnp.asarray(
          [0, num_tokens] + [num_tokens] * (max_reqs - 1), dtype=jnp.int32
      )
      s_idx = jnp.arange(1, max_reqs + 1, dtype=jnp.int32)
      dist = jnp.asarray([0, 1, 1], dtype=jnp.int32)
      s_lens = jnp.asarray([num_tokens] + [0] * (max_reqs - 1), dtype=jnp.int32)
    else:
      q_loc = jnp.arange(max_reqs + 1, dtype=jnp.int32)
      s_idx = jnp.arange(1, max_reqs + 1, dtype=jnp.int32)
      dist = jnp.asarray([num_seqs, num_seqs, num_seqs], dtype=jnp.int32)
      s_lens = jnp.full((max_reqs,), 128, dtype=jnp.int32)

    @jax.jit
    def _ref(
        qkv_, b_, a_, z_, cs_, rs_, cw_, al_, dt_, nw_, woq_, wos_, ql_, si_, di_, sl_
    ):
      (nc, nr_s), core_out = gdn_champion.fused_conv1d_gdn_jax_k(
          qkv_,
          b_,
          a_,
          cs_,
          rs_,
          cw_,
          None,
          al_,
          dt_,
          ql_,
          si_,
          di_,
          sl_,
          n_kq=n_kq,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          kernel_size=kernel_size,
      )
      gated = common.rms_norm_gated_vmem(
          core_out.reshape(num_tokens, n_v, d_v),
          z_.reshape(num_tokens, n_v, d_v),
          nw_,
          eps=1e-6,
      ).reshape(num_tokens, v_dim)
      return nc, nr_s, _unfused_fp8_linear(gated, woq_, wos_)

    @jax.jit
    def _mega(
        qkv_, b_, a_, z_, cs_, rs_, cw_, al_, dt_, nw_, woq_, wos_, ql_, si_, di_, sl_
    ):
      if cut_mode == "cutC":
        (nc, nr_s), core_out = gdn_champion.fused_conv1d_gdn_jax_k(
            qkv_,
            b_,
            a_,
            cs_,
            rs_,
            cw_,
            None,
            al_,
            dt_,
            ql_,
            si_,
            di_,
            sl_,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
        )
        out = gdn_epilogue_megakernel.gdn_norm_gate_fp8_out_proj(
            core_out,
            z_,
            nw_,
            woq_,
            wos_,
            num_v_heads=n_v,
            head_v_dim=d_v,
            eps=1e-6,
            use_pipeline_override=True,
        )
        return nc, nr_s, out
      (nc, nr_s), out = gdn_epilogue_megakernel.fused_conv1d_gdn_with_epilogue(
          qkv_,
          b_,
          a_,
          z_,
          cs_,
          rs_,
          cw_,
          None,
          al_,
          dt_,
          nw_,
          woq_,
          wos_,
          ql_,
          si_,
          di_,
          sl_,
          n_kq=n_kq,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          kernel_size=kernel_size,
          fuse_out_proj_in_loop=(cut_mode == "cutA"),
      )
      return nc, nr_s, out

    args = (
        qkv, b_in, a_in, z_in, conv_state, rec_state, conv_w, a_log, dt_bias,
        norm_w, w_o_q, w_o_s, q_loc, s_idx, dist, s_lens,
    )
    b_out = jax.block_until_ready(_ref(*args))
    m_out = jax.block_until_ready(_mega(*args))
    p_out = _check_parity(m_out[2], b_out[2], atol=8e-2, rtol=3e-2)
    p_conv = _check_parity(m_out[0], b_out[0], atol=1e-3, rtol=1e-3)
    p_rec = _check_parity(m_out[1], b_out[1], atol=5e-2, rtol=2e-2)
    self.assertTrue(p_out["allclose"], msg=f"Out parity failed: {p_out}")
    self.assertTrue(p_conv["allclose"], msg=f"Conv parity failed: {p_conv}")
    self.assertTrue(p_rec["allclose"], msg=f"Rec parity failed: {p_rec}")

  @parameterized.named_parameters(
      ("cut_b_compact_fp8", False),
      ("cut_a_fused_out_proj", True),
  )
  def test_gdn_epilogue_padded_prefill_zeros_trailing_rows(
      self, fuse_out_proj_in_loop: bool
  ):
    num_tokens = 1024
    valid_tokens = 300
    max_reqs = 16
    n_kq, n_v, d_k, d_v = 2, 4, 128, 128
    hidden_size = 512
    kernel_size = 4
    v_dim = n_v * d_v
    dim_qkv = 2 * n_kq * d_k + v_dim
    ks = jax.random.split(jax.random.PRNGKey(901), 12)
    qkv = (0.3 * jax.random.normal(ks[0], (num_tokens, dim_qkv))).astype(
        jnp.bfloat16
    )
    b_in = (0.3 * jax.random.normal(ks[1], (num_tokens, n_v))).astype(
        jnp.bfloat16
    )
    a_in = (0.3 * jax.random.normal(ks[2], (num_tokens, n_v))).astype(
        jnp.bfloat16
    )
    z_in = (0.3 * jax.random.normal(ks[3], (num_tokens, n_v, d_v))).astype(
        jnp.bfloat16
    )
    conv_state = jnp.zeros(
        (max_reqs + 1, kernel_size - 1, dim_qkv), dtype=jnp.float32
    )
    rec_state = jnp.zeros((max_reqs + 1, n_v, d_k, d_v), dtype=jnp.float32)
    conv_w = (0.2 * jax.random.normal(ks[4], (dim_qkv, 1, kernel_size))).astype(
        jnp.float32
    )
    a_log = (-0.5 + 0.1 * jax.random.normal(ks[5], (n_v,))).astype(jnp.float32)
    dt_bias = (0.1 * jax.random.normal(ks[6], (n_v,))).astype(jnp.float32)
    norm_w = (1.0 + 0.1 * jax.random.normal(ks[7], (d_v,))).astype(jnp.float32)
    w_o_q, w_o_s = _quantize_w(
        0.04 * jax.random.normal(ks[8], (v_dim, hidden_size))
    )
    q_loc = jnp.asarray(
        [0, valid_tokens] + [valid_tokens] * (max_reqs - 1), dtype=jnp.int32
    )
    s_idx = jnp.arange(1, max_reqs + 1, dtype=jnp.int32)
    dist = jnp.asarray([0, 1, 1], dtype=jnp.int32)
    s_lens = jnp.asarray(
        [valid_tokens] + [0] * (max_reqs - 1), dtype=jnp.int32
    )

    @jax.jit
    def _run(
        qkv_, b_, a_, z_, cs_, rs_, cw_, al_, dt_, nw_, woq_, wos_, ql_, si_, di_, sl_
    ):
      # Allocate an int32(-1) buffer (0xFFFFFFFF -> fp8/bf16 NaNs) beforehand.
      poison = jnp.full((num_tokens, v_dim), -1, dtype=jnp.int32)
      (nc, nr_s), out = gdn_epilogue_megakernel.fused_conv1d_gdn_with_epilogue(
          qkv_,
          b_,
          a_,
          z_,
          cs_,
          rs_,
          cw_,
          None,
          al_,
          dt_,
          nw_,
          woq_,
          wos_,
          ql_,
          si_,
          di_,
          sl_,
          n_kq=n_kq,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          kernel_size=kernel_size,
          fuse_out_proj_in_loop=fuse_out_proj_in_loop,
      )
      return nc, nr_s, out, jnp.sum(poison[:1, :1])

    @jax.jit
    def _ref(
        qkv_, b_, a_, z_, cs_, rs_, cw_, al_, dt_, nw_, woq_, wos_, ql_, si_, di_, sl_
    ):
      (nc, nr_s), core_out = gdn_champion.fused_conv1d_gdn_jax_k(
          qkv_,
          b_,
          a_,
          cs_,
          rs_,
          cw_,
          None,
          al_,
          dt_,
          ql_,
          si_,
          di_,
          sl_,
          n_kq=n_kq,
          n_v=n_v,
          d_k=d_k,
          d_v=d_v,
          kernel_size=kernel_size,
      )
      gated = common.rms_norm_gated_vmem(
          core_out.reshape(num_tokens, n_v, d_v),
          z_.reshape(num_tokens, n_v, d_v),
          nw_,
          eps=1e-6,
      ).reshape(num_tokens, v_dim)
      return nc, nr_s, _unfused_fp8_linear(gated, woq_, wos_)

    args = (
        qkv, b_in, a_in, z_in, conv_state, rec_state, conv_w, a_log, dt_bias,
        norm_w, w_o_q, w_o_s, q_loc, s_idx, dist, s_lens,
    )
    nc, nr_s, out, _ = jax.block_until_ready(_run(*args))
    ref_nc, ref_nr_s, ref_out = jax.block_until_ready(_ref(*args))
    out_np = np.asarray(out, np.float32)
    self.assertTrue(np.all(np.isfinite(out_np)))
    np.testing.assert_array_equal(out_np[valid_tokens:], 0.0)
    p_out = _check_parity(
        out[:valid_tokens], ref_out[:valid_tokens], atol=8e-2, rtol=3e-2
    )
    p_conv = _check_parity(nc, ref_nc, atol=1e-3, rtol=1e-3)
    p_rec = _check_parity(nr_s, ref_nr_s, atol=5e-2, rtol=2e-2)
    self.assertTrue(p_out["allclose"], msg=f"Out parity failed: {p_out}")
    self.assertTrue(p_conv["allclose"], msg=f"Conv parity failed: {p_conv}")
    self.assertTrue(p_rec["allclose"], msg=f"Rec parity failed: {p_rec}")

  def test_hlo_invariants(self):
    x = jax.ShapeDtypeStruct((16384, 4096), jnp.bfloat16)
    w_gu_q = jax.ShapeDtypeStruct((4096, 256), jnp.float8_e4m3fn)
    w_gu_s = jax.ShapeDtypeStruct((256,), jnp.float32)
    w_dn_q = jax.ShapeDtypeStruct((128, 4096), jnp.float8_e4m3fn)
    w_dn_s = jax.ShapeDtypeStruct((4096,), jnp.float32)
    w_sg = jax.ShapeDtypeStruct((4096, 1), jnp.bfloat16)

    se_hlo = jax.jit(
        lambda a, b, c, d, e, f: shared_expert_megakernel.shared_expert_mlp_megakernel(
            a, b, c, d, e, w_sg=f, use_pipeline_override=True
        )
    ).lower(x, w_gu_q, w_gu_s, w_dn_q, w_dn_s, w_sg).as_text()
    self.assertIn("@xla_color_next_input_vmem", se_hlo)
    self.assertIn("@xla_color_prev_output_vmem", se_hlo)
    self.assertIn('xla_coloring_hint = "true"', se_hlo)
    self.assertIn('xla_pipeline_loop_carried_dus = "true"', se_hlo)
    self.assertIn('scoped_vmem_limit_kib = "24576"', se_hlo)
    for line in se_hlo.splitlines():
      if "xla_color_" in line:
        self.assertNotIn("operand_layouts", line)
        self.assertNotIn("result_layouts", line)

    x_lm = jax.ShapeDtypeStruct((16, 4096), jnp.bfloat16)
    w_lm = jax.ShapeDtypeStruct((4096, 31104), jnp.bfloat16)
    lm_hlo = jax.jit(
        lambda a, b: lm_head_megakernel.lm_head_linear(
            a, b, weight_transposed_kn=True, use_pipeline=False
        )
    ).lower(x_lm, w_lm).as_text()
    self.assertIn("MAXIMAL_FUSE", lm_hlo)
    self.assertIn('scoped_vmem_limit_kib = "24576"', lm_hlo)


if __name__ == "__main__":
  absltest.main()
