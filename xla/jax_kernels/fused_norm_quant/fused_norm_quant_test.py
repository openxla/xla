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

"""TPU7x numerical parity and HLO invariant tests for fused_norm_quant."""

import re

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from xla.jax_kernels.fused_norm_quant import champion
from xla.jax_kernels.fused_norm_quant import configs
from xla.jax_kernels.fused_norm_quant import reference


class FusedNormQuantTest(parameterized.TestCase):

  @parameterized.named_parameters(
      *[(cfg.name, cfg) for cfg in configs.TARGET_SHAPES]
  )
  def test_add_rmsnorm_fp8_quant_variants(self, cfg: configs.NormQuantConfig):
    x, residual, weight = configs.make_inputs(cfg, seed=42)
    eps = 1e-6

    @jax.jit
    def v0_baseline(a, r, w):
      return reference.baseline_add_norm_quant(
          a, r, w, eps, cfg.weight_offset
      )

    @jax.jit
    def v1_quant_fusion_only(a, r, w):
      h_norm, new_res = champion.fused_add_rms_norm(
          a, r, w, eps, weight_offset=cfg.weight_offset, use_fusion=False
      )
      x_q, x_scale = champion.per_token_fp8_quant(h_norm, jnp.float8_e4m3fn)
      return x_q, x_scale, new_res

    @jax.jit
    def v2a_two_fusions(a, r, w):
      h_norm, new_res = champion.fused_add_rms_norm(
          a, r, w, eps, weight_offset=cfg.weight_offset, use_fusion=True
      )
      x_q, x_scale = champion.per_token_fp8_quant(h_norm, jnp.float8_e4m3fn)
      return x_q, x_scale, new_res

    @jax.jit
    def v2b_single_fusion(a, r, w):
      return champion.fused_add_rms_norm_fp8_quant(
          a, r, w, eps, weight_offset=cfg.weight_offset
      )

    @jax.jit
    def v3_pipelined(a, r, w):
      return champion.fused_add_rms_norm_fp8_quant_pipelined(
          a, r, w, eps, weight_offset=cfg.weight_offset
      )

    ref_q, ref_s, ref_res = jax.block_until_ready(
        v0_baseline(x, residual, weight)
    )
    ref_deq = np.asarray(ref_q.astype(jnp.float32) * ref_s)
    ref_res_np = np.asarray(ref_res.astype(jnp.float32))

    for name, fn in [
        ("v1_quant_fusion_only", v1_quant_fusion_only),
        ("v2a_two_fusions", v2a_two_fusions),
        ("v2b_single_fusion", v2b_single_fusion),
        ("v3_pipelined", v3_pipelined),
    ]:
      cand_q, cand_s, cand_res = jax.block_until_ready(fn(x, residual, weight))
      np.testing.assert_allclose(
          np.asarray(cand_res.astype(jnp.float32)),
          ref_res_np,
          rtol=1e-2,
          atol=1e-2,
          err_msg=f"{name} residual mismatch",
      )
      np.testing.assert_allclose(
          np.asarray(cand_s),
          np.asarray(ref_s),
          rtol=1e-2,
          atol=1e-4,
          err_msg=f"{name} scale mismatch",
      )
      cand_deq = np.asarray(cand_q.astype(jnp.float32) * cand_s)
      max_abs_diff = float(np.max(np.abs(cand_deq - ref_deq)))
      mean_abs_diff = float(np.mean(np.abs(cand_deq - ref_deq)))
      self.assertLess(
          mean_abs_diff,
          1e-2,
          f"{name} mean dequant diff too high: {mean_abs_diff}",
      )
      self.assertLess(
          max_abs_diff,
          0.5,
          f"{name} max dequant diff too high: {max_abs_diff}",
      )

  def test_standalone_add_rms_norm_and_rms_norm_parity(self):
    t, h = 16384, 6144
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(7), 3)
    x = jax.random.normal(k1, (t, h), dtype=jnp.bfloat16)
    residual = jax.random.normal(k2, (t, h), dtype=jnp.bfloat16)
    weight = jax.random.normal(k3, (h,), dtype=jnp.bfloat16) * 0.1 + 1.0

    ref_h, ref_r = jax.block_until_ready(
        jax.jit(reference.baseline_fused_add_rms_norm)(x, residual, weight)
    )
    for pipelined in (False, True):
      ch, cr = jax.block_until_ready(
          jax.jit(
              lambda a, r, w, p=pipelined: champion.fused_add_rms_norm(
                  a, r, w, 1e-6, use_fusion=True, pipelined=p
              )
          )(x, residual, weight)
      )
      np.testing.assert_allclose(
          np.asarray(ch.astype(jnp.float32)),
          np.asarray(ref_h.astype(jnp.float32)),
          rtol=1e-2,
          atol=1e-2,
      )
      np.testing.assert_allclose(
          np.asarray(cr.astype(jnp.float32)),
          np.asarray(ref_r.astype(jnp.float32)),
          rtol=1e-2,
          atol=1e-2,
      )

    ref_norm = jax.block_until_ready(
        jax.jit(reference.baseline_rms_norm)(x, weight)
    )
    for pipelined in (False, True):
      got_norm = jax.block_until_ready(
          jax.jit(
              lambda a, w, p=pipelined: champion.rms_norm(
                  a, w, 1e-6, use_fusion=True, pipelined=p
              )
          )(x, weight)
      )
      np.testing.assert_allclose(
          np.asarray(got_norm.astype(jnp.float32)),
          np.asarray(ref_norm.astype(jnp.float32)),
          rtol=1e-2,
          atol=1e-2,
      )

    q_ref, s_ref = jax.block_until_ready(
        jax.jit(reference.baseline_quantize_tensor)(ref_norm)
    )
    q_got, s_got = jax.block_until_ready(
        jax.jit(champion.rms_norm_fp8_quant)(x, weight)
    )
    np.testing.assert_allclose(
        np.asarray(s_got), np.asarray(s_ref), rtol=1e-2, atol=1e-4
    )
    mean_diff = float(
        np.mean(
            np.abs(
                np.asarray(q_got.astype(jnp.float32) * s_got)
                - np.asarray(q_ref.astype(jnp.float32) * s_ref)
            )
        )
    )
    self.assertLess(mean_diff, 1e-2)

  def test_standalone_per_token_fp8_quant_parity(self):
    t, h = 16384, 6144
    x = jax.random.normal(jax.random.PRNGKey(9), (t, h), dtype=jnp.bfloat16)
    rq, rs = jax.block_until_ready(
        jax.jit(reference.baseline_quantize_tensor)(x)
    )
    ref_deq = np.asarray(rq.astype(jnp.float32) * rs)
    for pipelined in (False, True):
      q, s = jax.block_until_ready(
          jax.jit(
              lambda a, p=pipelined: champion.per_token_fp8_quant(
                  a, jnp.float8_e4m3fn, pipelined=p
              )
          )(x)
      )
      np.testing.assert_allclose(
          np.asarray(s), np.asarray(rs), rtol=1e-2, atol=1e-4
      )
      mean_diff = float(
          np.mean(np.abs(np.asarray(q.astype(jnp.float32) * s) - ref_deq))
      )
      self.assertLess(mean_diff, 1e-2)

  def test_add_rmsnorm_fp8_quant_with_matmul_e2e(self):
    t, h, n = 16384, 6144, 1536
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(11), 5)
    x = jax.random.normal(k1, (t, h), dtype=jnp.bfloat16)
    residual = jax.random.normal(k2, (t, h), dtype=jnp.bfloat16)
    weight = jax.random.normal(k3, (h,), dtype=jnp.bfloat16) * 0.1 + 1.0
    w_q = jax.random.normal(k4, (h, n), dtype=jnp.bfloat16).astype(
        jnp.float8_e4m3fn
    )
    w_scale = (
        jnp.abs(jax.random.normal(k5, (n,), dtype=jnp.float32)) * 0.1 + 0.01
    )

    @jax.jit
    def ref_e2e(a, r, w, wq, ws):
      h_norm, new_r = reference.baseline_fused_add_rms_norm(a, r, w, 1e-6, 0.0)
      x_q, x_s = reference.baseline_quantize_tensor(h_norm, wq.dtype)
      out = jax.lax.dot_general(
          x_q,
          wq,
          dimension_numbers=(((1,), (0,)), ((), ())),
          preferred_element_type=jnp.float32,
      )
      return (out * x_s * jnp.expand_dims(ws, 0)).astype(a.dtype), new_r

    @jax.jit
    def flat_e2e(a, r, w, wq, ws):
      x_q, x_s, new_r = champion.fused_add_rms_norm_fp8_quant(a, r, w, 1e-6)
      out = jax.lax.dot_general(
          x_q,
          wq,
          dimension_numbers=(((1,), (0,)), ((), ())),
          preferred_element_type=jnp.float32,
      )
      return (out * x_s * jnp.expand_dims(ws, 0)).astype(a.dtype), new_r

    @jax.jit
    def pipe_e2e(a, r, w, wq, ws):
      x_q, x_s, new_r = champion.fused_add_rms_norm_fp8_quant_pipelined(
          a, r, w, 1e-6
      )
      out = jax.lax.dot_general(
          x_q,
          wq,
          dimension_numbers=(((1,), (0,)), ((), ())),
          preferred_element_type=jnp.float32,
      )
      return (out * x_s * jnp.expand_dims(ws, 0)).astype(a.dtype), new_r

    @jax.jit
    def mega_e2e(a, r, w, wq, ws):
      return champion.fused_add_rms_norm_quant_matmul(a, r, w, wq, ws, 1e-6)

    ro, rr = jax.block_until_ready(ref_e2e(x, residual, weight, w_q, w_scale))
    ro_np = np.asarray(ro.astype(jnp.float32))
    rr_np = np.asarray(rr.astype(jnp.float32))
    for name, fn in [
        ("flat", flat_e2e),
        ("pipe", pipe_e2e),
        ("mega", mega_e2e),
    ]:
      co, cr = jax.block_until_ready(fn(x, residual, weight, w_q, w_scale))
      np.testing.assert_allclose(
          np.asarray(cr.astype(jnp.float32)),
          rr_np,
          rtol=1e-2,
          atol=1e-2,
          err_msg=f"{name} residual mismatch",
      )
      co_np = np.asarray(co.astype(jnp.float32))
      rel_l2 = float(
          np.linalg.norm(co_np - ro_np) / max(float(np.linalg.norm(ro_np)), 1e-6)
      )
      self.assertLess(rel_l2, 2e-2, f"{name} matmul rel_l2={rel_l2} too high")

  def test_zero_row_quantization_safety(self):
    x = jnp.zeros((16, 256), dtype=jnp.bfloat16)
    x_q, scale = jax.block_until_ready(jax.jit(champion.per_token_fp8_quant)(x))
    self.assertFalse(bool(jnp.any(jnp.isnan(x_q.astype(jnp.float32)))))
    self.assertFalse(bool(jnp.any(jnp.isnan(scale))))
    np.testing.assert_allclose(np.asarray(scale), np.ones((16, 1), np.float32))
    np.testing.assert_allclose(
        np.asarray(x_q.astype(jnp.float32)), np.zeros((16, 256), np.float32)
    )

  def test_xla_quantized_matmul_and_quantize_utils_parity(self):
    t, k, n = 64, 512, 256
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(123), 3)
    x = jax.random.normal(k1, (t, k), dtype=jnp.bfloat16)
    w_q = jax.random.normal(k2, (k, n), dtype=jnp.bfloat16).astype(
        jnp.float8_e4m3fn
    )
    w_scale = (
        jnp.abs(jax.random.normal(k3, (n,), dtype=jnp.float32)) * 0.1 + 0.01
    )

    @jax.jit
    def ref_matmul(a, w, ws):
      x_q, x_s = reference.baseline_quantize_tensor(a, w.dtype)
      out = jax.lax.dot_general(
          x_q,
          w,
          dimension_numbers=(((1,), (0,)), ((), ())),
          preferred_element_type=jnp.float32,
      )
      return (out * x_s * jnp.expand_dims(ws, 0)).astype(a.dtype)

    ref_out = np.asarray(ref_matmul(x, w_q, w_scale).astype(jnp.float32))
    got_out = np.asarray(
        jax.jit(champion.xla_quantized_matmul)(x, w_q, w_scale).astype(
            jnp.float32
        )
    )
    np.testing.assert_allclose(got_out, ref_out, rtol=5e-2, atol=5e-2)

    q_common, s_common = jax.jit(
        lambda a: champion.quantize_tensor_common(
            jnp.float8_e4m3fn, a, axis=-1
        )
    )(x)
    q_ref, s_ref = jax.jit(reference.baseline_quantize_tensor)(x)
    self.assertEqual(s_common.shape, (t,))
    np.testing.assert_allclose(
        np.asarray(s_common), np.asarray(s_ref[:, 0]), rtol=1e-2, atol=1e-4
    )
    mean_diff = float(
        np.mean(
            np.abs(
                np.asarray(q_common.astype(jnp.float32) * s_common[:, None])
                - np.asarray(q_ref.astype(jnp.float32) * s_ref)
            )
        )
    )
    self.assertLess(mean_diff, 1e-2)

    q_blk, s_blk = jax.jit(
        lambda a: champion.quantize_tensor_util(
            a, jnp.float8_e4m3fn, block_size=128
        )
    )(x)
    self.assertEqual(q_blk.shape, x.shape)
    self.assertEqual(s_blk.shape, (k // 128, 1, t))

  def test_rms_norm_gated_parity(self):
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(321), 3)
    x = jax.random.normal(k1, (64, 512), dtype=jnp.bfloat16)
    z = jax.random.normal(k2, (64, 512), dtype=jnp.bfloat16)
    w = jax.random.normal(k3, (512,), dtype=jnp.bfloat16) * 0.1 + 1.0

    got_2d = jax.jit(
        lambda a, gate, wt: champion.rms_norm_gated(
            a, gate, wt, 1e-6, group_size=128, norm_before_gate=True
        )
    )(x, z, w)
    ref_2d = jax.jit(
        lambda a, gate, wt: reference.baseline_rms_norm_gated(
            a, gate, wt, 1e-6, group_size=128, norm_before_gate=True
        )
    )(x, z, w)
    np.testing.assert_allclose(
        np.asarray(got_2d.astype(jnp.float32)),
        np.asarray(ref_2d.astype(jnp.float32)),
        rtol=1e-2,
        atol=1e-2,
    )

    k4, k5, k6 = jax.random.split(jax.random.PRNGKey(909), 3)
    x3 = jax.random.normal(k4, (16384, 8, 128), dtype=jnp.bfloat16)
    z3 = jax.random.normal(k5, (16384, 8, 128), dtype=jnp.bfloat16)
    w3 = jax.random.normal(k6, (128,), dtype=jnp.bfloat16) * 0.1 + 1.0
    got_3d = jax.jit(
        lambda a, gate, wt: champion.rms_norm_gated(
            a, gate, wt, 1e-6, group_size=None, norm_before_gate=True
        )
    )(x3, z3, w3)
    ref_3d = jax.jit(
        lambda a, gate, wt: reference.baseline_rms_norm_gated(
            a, gate, wt, 1e-6, group_size=None, norm_before_gate=True
        )
    )(x3, z3, w3)
    np.testing.assert_allclose(
        np.asarray(got_3d.astype(jnp.float32)),
        np.asarray(ref_3d.astype(jnp.float32)),
        rtol=1e-2,
        atol=1e-2,
    )

  def test_hlo_invariants(self):
    x = jax.ShapeDtypeStruct((16384, 4096), jnp.bfloat16)
    r = jax.ShapeDtypeStruct((16384, 4096), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((4096,), jnp.bfloat16)

    flat_hlo = jax.jit(champion.fused_add_rms_norm_fp8_quant).lower(
        x, r, w
    ).as_text()
    self.assertIn("MAXIMAL_FUSE", flat_hlo)
    self.assertIn('scoped_vmem_limit_kib = "32768"', flat_hlo)

    pipe_hlo = jax.jit(champion.fused_add_rms_norm_fp8_quant_pipelined).lower(
        x, r, w
    ).as_text()
    self.assertIn("@xla_color_next_input_vmem", pipe_hlo)
    self.assertIn("@xla_color_prev_output_vmem", pipe_hlo)
    self.assertIn('xla_coloring_hint = "true"', pipe_hlo)
    self.assertIn('xla_post_fusion_pipelined_loop = "true"', pipe_hlo)
    self.assertIn('xla_pipeline_loop_carried_dus = "true"', pipe_hlo)
    self.assertIn('xla_disjoint_read_write_regions = "true"', pipe_hlo)
    self.assertNotIn("ColorInputToHBM", pipe_hlo)
    # Every coloring custom call must remain layout free (no operand/result layouts).
    for line in pipe_hlo.splitlines():
      if "xla_color_" in line:
        self.assertNotIn("operand_layouts", line)
        self.assertNotIn("result_layouts", line)

    wq = jax.ShapeDtypeStruct((4096, 1536), jnp.float8_e4m3fn)
    ws = jax.ShapeDtypeStruct((1536,), jnp.float32)
    mega_hlo = jax.jit(champion.fused_add_rms_norm_quant_matmul).lower(
        x, r, w, wq, ws
    ).as_text()
    self.assertIn('ColorInputToHBM = "false"', mega_hlo)
    self.assertTrue(
        bool(re.search(r"xla_disable_while_loop_copies", mega_hlo))
    )


if __name__ == "__main__":
  absltest.main()
