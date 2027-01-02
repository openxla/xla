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

"""Unit and Hypothesis correctness tests for jax_k GMM and gmm_v2 kernels."""

import dataclasses
import functools
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import hypothesis
from hypothesis import strategies as st
import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
import numpy as np

from xla.jax_kernels import gmm
from xla.jax_kernels.gmm import champion
from xla.jax_kernels.gmm import configs
from xla.jax_kernels.gmm import reference


class GmmKernelsTest(absltest.TestCase):

  @hypothesis.given(
      expert_counts=st.lists(
          st.sampled_from([0, 15, 32, 49, 64]), min_size=2, max_size=5
      ),
      k_dim=st.sampled_from([40, 64]),
      n_dim=st.sampled_from([40, 64]),
  )
  @hypothesis.settings(max_examples=12, deadline=None)
  def test_0_gmm_active_tile_pipeline_hypothesis(
      self, expert_counts: list[int], k_dim: int, n_dim: int
  ):
    num_experts = len(expert_counts)
    m_total = sum(expert_counts)
    if m_total == 0:
      expert_counts[0] = 24
      m_total = 24
    key = jax.random.PRNGKey(2026)
    kx, kw = jax.random.split(key)
    x = jax.random.normal(kx, (m_total, k_dim), dtype=jnp.float32)
    w = jax.random.normal(kw, (num_experts, k_dim, n_dim), dtype=jnp.float32)
    group_starts = jnp.array(
        [0] + list(np.cumsum(expert_counts)), dtype=jnp.int32
    )
    out = jnp.zeros((m_total, n_dim), dtype=jnp.float32)
    actual = jax.jit(
        champion.gmm_active_tile_pipeline,
        static_argnames=("tile_m", "tile_k", "tile_n"),
    )(
        x, w, group_starts, out, tile_m=32, tile_k=32, tile_n=32
    ).block_until_ready()
    expected_chunks = []
    for e, count in enumerate(expert_counts):
      start = int(group_starts[e])
      end = int(group_starts[e + 1])
      if count > 0:
        expected_chunks.append(jnp.matmul(x[start:end], w[e]))
    expected = (
        jnp.concatenate(expected_chunks, axis=0)
        if expected_chunks
        else jnp.zeros_like(out)
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)

  def test_1_ragged_dot_forward_zeroes_rows_past_group_sizes(self):
    m, k, n, g = (4096, 256, 256, 8)
    kx, kw = jax.random.split(jax.random.PRNGKey(7))
    scale = jnp.asarray(max(k, 1) ** (-0.25), dtype=jnp.bfloat16)
    lhs = jax.random.normal(kx, (m, k), dtype=jnp.bfloat16) * scale
    rhs = jax.random.normal(kw, (g, k, n), dtype=jnp.bfloat16) * scale
    spec = gmm.bulk_slot_meta_spec(m, k, n, g)
    assert spec is not None
    tile_m, split_m, max_slots = spec

    def fwd_impl(a, b, gs):
      ends = jnp.cumsum(jnp.maximum(gs, 0), dtype=jnp.int32)
      starts = ends - jnp.maximum(gs, 0)
      slot_meta = gmm.build_slot_meta(
          jnp.clip(starts, 0, split_m),
          jnp.clip(ends, 0, split_m),
          tile_m,
          max_slots,
          m // 8,
      )
      return gmm.ragged_dot_forward_kernel(a, b, gs, slot_meta)

    fwd = jax.jit(fwd_impl)
    full = [m // g] * g
    partial = [m // g - 37 * (i % 3) for i in range(g)]
    partial[5] = 0
    for counts in (partial, [0] * g, full):
      group_sizes = jnp.array(counts, dtype=jnp.int32)
      actual = np.asarray(fwd(lhs, rhs, group_sizes), np.float32)
      expected = np.asarray(
          jax.lax.ragged_dot(
              lhs, rhs, group_sizes, preferred_element_type=jnp.float32
          ).astype(jnp.bfloat16),
          np.float32,
      )
      covered = sum(counts)
      np.testing.assert_allclose(
          actual[:covered], expected[:covered], rtol=1e-2, atol=1e-2
      )
      np.testing.assert_array_equal(actual[covered:], 0.0)

  def test_2_ragged_dot_jax_k_vs_ref(self):
    for m, k, n, g in ((4096, 256, 256, 8), (4096, 512, 512, 8)):
      for dist in ("uniform", "zipf", "empty_heavy"):
        lhs, rhs, group_sizes = configs.make_gmm_inputs(
            m, k, n, g, distribution=dist
        )
        for return_residuals in (False, True):
          jax_k_res = jax.jit(
              champion.ragged_dot_jax_k, static_argnames=("return_residuals",)
          )(lhs, rhs, group_sizes, return_residuals=return_residuals)
          ref_res = jax.jit(
              reference.gmm_reference, static_argnames=("return_residuals",)
          )(lhs, rhs, group_sizes, return_residuals=return_residuals)
          jax_k_out = jax_k_res[0] if return_residuals else jax_k_res
          ref_out = ref_res[0] if return_residuals else ref_res
          np.testing.assert_allclose(
              np.asarray(jax_k_out, np.float32),
              np.asarray(ref_out, np.float32),
              rtol=1e-2,
              atol=1e-2,
          )
          if return_residuals:
            np.testing.assert_array_equal(
                np.asarray(jax_k_res[1], np.float32),
                np.asarray(jax_k_out, np.float32),
            )

  def test_4_dispatch_branches_m8_async_m_buckets_and_packed_wb(self):
    # M=8 async K sliced VMEM carry path.
    m8, k8, n8, g8 = (8, 4096, 4096, 8)
    kx8, kw8 = jax.random.split(jax.random.PRNGKey(801))
    scale8 = jnp.asarray(k8 ** (-0.25), dtype=jnp.bfloat16)
    lhs8 = jax.random.normal(kx8, (m8, k8), dtype=jnp.bfloat16) * scale8
    rhs8 = jax.random.normal(kw8, (g8, k8, n8), dtype=jnp.bfloat16) * scale8
    for counts8 in ([1] * g8, [3, 0, 2, 0, 1, 0, 2, 0]):
      gs8 = jnp.array(counts8, dtype=jnp.int32)
      for return_residuals in (False, True):
        jax_k_res8 = jax.jit(
            champion.ragged_dot_jax_k, static_argnames=("return_residuals",)
        )(lhs8, rhs8, gs8, return_residuals=return_residuals)
        ref_res8 = jax.jit(
            reference.gmm_reference, static_argnames=("return_residuals",)
        )(lhs8, rhs8, gs8, return_residuals=return_residuals)
        jax_k_out8 = jax_k_res8[0] if return_residuals else jax_k_res8
        ref_out8 = ref_res8[0] if return_residuals else ref_res8
        np.testing.assert_allclose(
            np.asarray(jax_k_out8, np.float32),
            np.asarray(ref_out8, np.float32),
            rtol=1e-2,
            atol=1e-2,
        )

    bucket_cfg = configs.RaggedDotTilingConfig(
        mt=512, kt=512, nt=512, m_buckets=(256, 384)
    )
    m_b, k_b, n_b, g_b = (4096, 512, 512, 8)
    kxb, kw_b = jax.random.split(jax.random.PRNGKey(802))
    scale_b = jnp.asarray(k_b ** (-0.25), dtype=jnp.bfloat16)
    lhs_b = jax.random.normal(kxb, (m_b, k_b), dtype=jnp.bfloat16) * scale_b
    rhs_b = (
        jax.random.normal(kw_b, (g_b, k_b, n_b), dtype=jnp.bfloat16) * scale_b
    )
    gs_b = jnp.array([200, 320, 480, 0, 768, 900, 628, 800], dtype=jnp.int32)
    out_b = jax.jit(
        lambda a, b, gs: champion.ragged_dot_jax_k(a, b, gs, cfg=bucket_cfg)
    )(lhs_b, rhs_b, gs_b)
    ref_b = jax.jit(reference.gmm_reference)(lhs_b, rhs_b, gs_b)
    np.testing.assert_allclose(
        np.asarray(out_b, np.float32),
        np.asarray(ref_b, np.float32),
        rtol=1e-2,
        atol=1e-2,
    )

    for m, k, n, g, return_residuals in (
        (4096, 4096, 4096, 8, True),
        (131072, 4096, 1536, 128, False),
        (131072, 7168, 512, 256, False),
    ):
      k1, k2 = jax.random.split(jax.random.PRNGKey(803 + m + k + n + g))
      scale = jnp.asarray(k ** (-0.25), dtype=jnp.bfloat16)
      lhs = jax.random.normal(k1, (m, k), dtype=jnp.bfloat16) * scale
      rhs = jax.random.normal(k2, (g, k, n), dtype=jnp.bfloat16) * scale
      jit_jax_k = jax.jit(
          champion.ragged_dot_jax_k, static_argnames=("return_residuals",)
      )
      jit_ref = jax.jit(
          reference.gmm_reference, static_argnames=("return_residuals",)
      )
      for dist in ("uniform", "zipf"):
        gs = jnp.asarray(
            configs.generate_group_sizes(m=m, num_groups=g, distribution=dist),
            dtype=jnp.int32,
        )
        jax_k_res = jit_jax_k(lhs, rhs, gs, return_residuals=return_residuals)
        ref_res = jit_ref(lhs, rhs, gs, return_residuals=return_residuals)
        jax_k_out = jax_k_res[0] if return_residuals else jax_k_res
        ref_out = ref_res[0] if return_residuals else ref_res
        np.testing.assert_allclose(
            np.asarray(jax_k_out, np.float32),
            np.asarray(ref_out, np.float32),
            rtol=1e-2,
            atol=1e-2,
        )
        if return_residuals:
          np.testing.assert_array_equal(
              np.asarray(jax_k_res[1], np.float32),
              np.asarray(jax_k_out, np.float32),
          )

  def test_3_hlo_invariants(self):
    m, k, n, g = (4096, 512, 512, 8)
    lhs = jnp.ones((m, k), dtype=jnp.bfloat16)
    rhs = jnp.ones((g, k, n), dtype=jnp.bfloat16)
    group_sizes = jnp.array([m // g] * g, dtype=jnp.int32)
    jit_fn = jax.jit(
        champion.ragged_dot_jax_k, static_argnames=("return_residuals",)
    )
    lowered = jit_fn.lower(lhs, rhs, group_sizes, return_residuals=False)
    hlo_pre = lowered.as_text()
    self.assertNotIn("ragged-dot", hlo_pre)
    self.assertNotIn("pallas_call", hlo_pre)
    self.assertIn("stablehlo.while", hlo_pre)
    self.assertIn("xla_disable_while_loop_copies", hlo_pre)
    self.assertIn("xla_color_", hlo_pre)
    self.assertIn('xla_coloring_hint = "true"', hlo_pre)
    for line in hlo_pre.splitlines():
      if "xla_color_" in line:
        self.assertNotIn("operand_layouts", line)
        self.assertNotIn("result_layouts", line)
    compiled = lowered.compile()
    hlo_opt = compiled.as_text()
    self.assertIsNotNone(hlo_opt)
    self.assertTrue("while" in hlo_opt or "unrolled" in hlo_opt)

  def test_5_medium_m_bar_transpose_rhs(self):
    for m, k, n, g in ((8192, 1536, 6144, 128), (8192, 6144, 1536, 128)):
      cfg = configs.RaggedDotTilingConfig.from_shapes(m, k, n, g)
      self.assertEqual(cfg, configs.RaggedDotTilingConfig(mt=128, kt=k, nt=n))
      lhs, rhs, group_sizes = configs.make_gmm_inputs(
          m, k, n, g, distribution="uniform"
      )
      gs_zipf = jnp.asarray(
          configs.generate_group_sizes(m=m, num_groups=g, distribution="zipf"),
          dtype=jnp.int32,
      )
      rhs_t = jnp.copy(jnp.swapaxes(rhs, 1, 2))
      jax.block_until_ready((rhs_t, gs_zipf))
      jit_ref = jax.jit(reference.gmm_reference)
      ref_uniform = np.asarray(jit_ref(lhs, rhs, group_sizes), np.float32)
      ref_zipf = np.asarray(jit_ref(lhs, rhs, gs_zipf), np.float32)
      for transpose_rhs in (False, True):
        rhs_in = rhs_t if transpose_rhs else rhs
        for return_residuals in (False, True):
          jit_jax_k = jax.jit(
              champion.ragged_dot_jax_k,
              static_argnames=("return_residuals", "transpose_rhs"),
          )
          for gs_in, expected_np in (
              (group_sizes, ref_uniform),
              (gs_zipf, ref_zipf),
          ):
            jax_k_res = jit_jax_k(
                lhs,
                rhs_in,
                gs_in,
                return_residuals=return_residuals,
                transpose_rhs=transpose_rhs,
            )
            jax.block_until_ready(jax_k_res)
            jax_k_out = jax_k_res[0] if return_residuals else jax_k_res
            np.testing.assert_allclose(
                np.asarray(jax_k_out, np.float32),
                expected_np,
                rtol=1e-2,
                atol=1e-2,
            )
            if return_residuals:
              np.testing.assert_array_equal(
                  np.asarray(jax_k_res[1], np.float32),
                  np.asarray(jax_k_out, np.float32),
              )

  def _assert_matches_ragged_dot(self, actual, lhs, rhs, group_sizes):
    expected = jax.lax.ragged_dot(
        lhs, rhs, group_sizes, preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(actual, np.float32),
        np.asarray(expected, np.float32),
        rtol=2e-2,
        atol=2e-2,
    )

  def test_6_more_than_256_groups(self):
    rng = np.random.default_rng(0)
    for m, k, n, g in ((8192, 1024, 1024, 512), (4096, 512, 1024, 512)):
      lhs, rhs, uniform_sizes = configs.make_gmm_inputs(m, k, n, g)
      live = rng.choice(g, size=g // 3, replace=False)
      live[0] = g - 1
      probs = rng.zipf(1.5, size=live.size).astype(np.float64)
      probs /= probs.sum()
      picks = rng.choice(live, size=m, p=probs)
      skewed_sizes = jnp.asarray(np.bincount(picks, minlength=g), jnp.int32)
      self.assertGreater(int(jnp.sum(skewed_sizes[g // 2 :])), 0)
      for group_sizes in (uniform_sizes, skewed_sizes):
        actual = jax.jit(champion.ragged_dot_jax_k)(lhs, rhs, group_sizes)
        self._assert_matches_ragged_dot(actual, lhs, rhs, group_sizes)

  def test_7_packed_wb_non8_aligned_dual_out(self):
    m, k, n, g = (8192, 512, 512, 128)
    lhs, rhs, _ = configs.make_gmm_inputs(m, k, n, g, distribution="uniform")
    rng = np.random.default_rng(7)
    partial_counts = rng.multinomial(m - 300, np.ones(g) / g).astype(np.int32)
    partial_counts[0] += 133
    full_counts = rng.multinomial(m, np.ones(g) / g).astype(np.int32)
    jit_jax_k = jax.jit(
        champion.ragged_dot_jax_k, static_argnames=("return_residuals",)
    )
    jit_ref = jax.jit(
        reference.gmm_reference, static_argnames=("return_residuals",)
    )
    for counts in (partial_counts, full_counts):
      gs = jnp.asarray(counts, dtype=jnp.int32)
      covered = int(np.sum(counts))
      for return_residuals in (False, True):
        jax_k_res = jit_jax_k(lhs, rhs, gs, return_residuals=return_residuals)
        ref_res = jit_ref(lhs, rhs, gs, return_residuals=return_residuals)
        jax_k_out = jax_k_res[0] if return_residuals else jax_k_res
        ref_out = ref_res[0] if return_residuals else ref_res
        np.testing.assert_allclose(
            np.asarray(jax_k_out[:covered], np.float32),
            np.asarray(ref_out[:covered], np.float32),
            rtol=1e-2,
            atol=1e-2,
        )
        np.testing.assert_array_equal(np.asarray(jax_k_out[covered:]), 0.0)
        if return_residuals:
          np.testing.assert_array_equal(
              np.asarray(jax_k_res[1], np.float32),
              np.asarray(jax_k_out, np.float32),
          )


@dataclasses.dataclass(frozen=True)
class _TileSizes:
  tile_m: int
  tile_k: int
  tile_n: int


def _supports_fp4() -> bool:
  kind = jax.devices()[0].device_kind
  return "v6" not in kind and "v5" not in kind


def _run_gmm_v2_jax_k(case: configs.GmmV2Case, **kwargs: Any) -> jax.Array:
  fn = jax.jit(
      lambda lhs, rhs, gs, go, rs, rb, **kw: champion.gmm_v2_jax_k(
          lhs,
          rhs,
          gs,
          rhs_scale=rs,
          rhs_bias=rb,
          group_offset=go,
          fuse_act=case.fuse_act,
          **kw,
      ),
      static_argnames=tuple(
          k for k in kwargs if k not in ("lhs_scale", "partial_sum")
      ),
  )
  return fn(
      case.lhs,
      case.rhs,
      case.group_sizes,
      case.group_offset,
      case.rhs_scale,
      case.rhs_bias,
      **kwargs,
  )


class GmmV2Test(parameterized.TestCase):

  def _rel_l2(
      self,
      actual: jax.Array,
      expected: jax.Array,
      rows: np.ndarray | None = None,
  ) -> float:
    act = np.asarray(actual.astype(jnp.float32))
    exp = np.asarray(expected.astype(jnp.float32))
    if rows is not None:
      act = act[rows]
      exp = exp[rows]
    self.assertFalse(np.isnan(act).any(), "NaN in actual output")
    self.assertFalse(np.isinf(act).any(), "Inf in actual output")
    denom = max(float(np.linalg.norm(exp)), 1e-8)
    return float(np.linalg.norm(act - exp) / denom)

  def _check_case(
      self,
      case: configs.GmmV2Case,
      name: str,
      *,
      ref_tol: float = 2.5e-2,
      **kwargs: Any,
  ) -> None:
    actual = _run_gmm_v2_jax_k(case, **kwargs)
    zero_init = kwargs.get("zero_initialize", True)
    ref = reference.gmm_v2_reference_f32(
        case.lhs,
        case.rhs,
        case.group_sizes,
        case.group_offset,
        case.rhs_scale,
        case.rhs_bias,
        fuse_act=case.fuse_act,
        maybe_quantize_lhs=kwargs.get("maybe_quantize_lhs", True),
        transpose_rhs=kwargs.get("transpose_rhs", False),
        lhs_scale=kwargs.get("lhs_scale"),
        partial_sum=kwargs.get("partial_sum"),
        zero_initialize=zero_init,
    )
    _, valid_jax = configs.row_local_group(
        case.lhs.shape[0],
        case.group_sizes,
        case.group_offset,
        case.rhs.shape[0],
    )
    rows_defined = zero_init or kwargs.get("partial_sum") is not None
    rows = None if rows_defined else np.asarray(valid_jax)
    err = self._rel_l2(actual, ref, rows=rows)
    self.assertLessEqual(
        err, ref_tol, f"{name}: rel_l2 vs f32={err:.5f} > {ref_tol}"
    )

  @parameterized.product(
      model=tuple(configs.GMM_V2_MODELS),
      which=("gmm1", "gmm2"),
  )
  def test_gmm_v2_per_channel(self, model: str, which: str):
    m = configs.GMM_V2_MODELS[model]
    if m.rhs_dtype == jnp.float4_e2m1fn and not _supports_fp4():
      return
    case = configs.make_gmm_v2_case(
        m, which=which, scale_mode="per_channel", shard=1
    )
    self._check_case(case, f"{model}/{which}/per_channel")

  @parameterized.product(
      model=(
          "g64_h2560_i640_fp8",
          "g16_h2048_i768_nvfp4",
          "g16_h2048_i768_fp8",
          "g20_h6144_i2560_fp8",
          "g64_h4096_i1024_fp8",
          "g256_h6144_i128_fp8",
          "g64_h6144_i512_fp8",
      ),
      which=("gmm1", "gmm2"),
  )
  def test_gmm_v2_subchannel(self, model: str, which: str):
    m = configs.GMM_V2_MODELS[model]
    if m.rhs_dtype == jnp.float4_e2m1fn and not _supports_fp4():
      return
    case = configs.make_gmm_v2_case(
        m, which=which, scale_mode="subchannel", shard=2, seed=3
    )
    self._check_case(case, f"{model}/{which}/subchannel_{m.subchannel}")

  def test_gmm_v2_glm52_agentx_buckets(self):
    tp16 = configs.GMM_V2_MODELS["g256_h6144_i128_fp8"]
    ep4 = configs.GMM_V2_MODELS["g64_h6144_i512_fp8"]
    rng = np.random.default_rng(42)
    for which in ("gmm1", "gmm2"):
      for tok in (16, 512):
        case_tp = configs.make_gmm_v2_case(
            tp16,
            which=which,
            scale_mode="per_channel",
            shard=0,
            num_tokens=tok,
            num_pad_rows=0,
            seed=42,
        )
        gs_tp = rng.multinomial(
            tok * tp16.topk, np.ones(tp16.num_experts) / tp16.num_experts
        ).astype(np.int32)
        case_tp = dataclasses.replace(case_tp, group_sizes=jnp.asarray(gs_tp))
        self._check_case(
            case_tp,
            f"glm52_tp16/{which}/tok{tok}",
            zero_initialize=False,
        )
      case_ep = configs.make_gmm_v2_case(
          ep4,
          which=which,
          scale_mode="per_channel",
          shard=1,
          num_tokens=2048,
          num_pad_rows=0,
          seed=42,
      )
      gs_ep = rng.multinomial(
          2048 * ep4.topk, np.ones(ep4.num_experts) / ep4.num_experts
      ).astype(np.int32)
      case_ep = dataclasses.replace(case_ep, group_sizes=jnp.asarray(gs_ep))
      self._check_case(
          case_ep,
          f"glm52_ep4/{which}/tok2048",
          zero_initialize=False,
      )
      case_tp_8k = configs.make_gmm_v2_case(
          tp16,
          which=which,
          scale_mode="per_channel",
          shard=0,
          num_tokens=8192,
          num_pad_rows=0,
          seed=42,
      )
      gs_8k = rng.multinomial(
          8192 * tp16.topk, np.ones(tp16.num_experts) / tp16.num_experts
      ).astype(np.int32)
      case_tp_8k = dataclasses.replace(
          case_tp_8k, group_sizes=jnp.asarray(gs_8k)
      )
      self._check_case(
          case_tp_8k,
          f"glm52_tp16/{which}/tok8192",
          zero_initialize=False,
      )

  def test_gmm_v2_large_m_split_tail_zero_init_and_padding(self):
    m = configs.GMM_V2_MODELS["g64_h2560_i640_fp8"]
    for which in ("gmm1", "gmm2"):
      case = configs.make_gmm_v2_case(
          m,
          which=which,
          scale_mode="subchannel",
          shard=1,
          num_tokens=1024,
          num_pad_rows=24,
          seed=21,
      )
      self.assertGreaterEqual(case.lhs.shape[0], 4096)
      self._check_case(case, f"h2560/{which}/tok1024_split_tail")

  def test_gmm_v2_subchannel_256_and_large_m(self):
    m = configs.GMM_V2_MODELS["g64_h2560_i640_fp8"]
    for which in ("gmm1", "gmm2"):
      case_256 = configs.make_gmm_v2_case(
          m, which=which, scale_mode="subchannel_256", shard=1, seed=9
      )
      self._check_case(case_256, f"h2560/{which}/subchannel_256")
      case_prefill = configs.make_gmm_v2_case(
          m,
          which=which,
          scale_mode="subchannel",
          shard=1,
          num_tokens=256,
          seed=12,
      )
      self._check_case(case_prefill, f"h2560/{which}/tok256")

  @parameterized.product(which=("gmm1", "gmm2"), num_tokens=(64, 1024))
  def test_gmm_v2_hot_expert_routing(self, which, num_tokens):
    m = configs.GMM_V2_MODELS["g64_h2560_i640_fp8"]
    case = configs.make_gmm_v2_case(
        m,
        which=which,
        scale_mode="subchannel",
        shard=1,
        num_tokens=num_tokens,
        seed=21,
        routing="hot",
    )
    gs = np.asarray(case.group_sizes)
    self.assertGreaterEqual(gs.max(), int(0.9 * gs.sum()))
    self._check_case(case, f"h2560/{which}/hot/tok{num_tokens}")

  def test_gmm_v2_bias_lhs_scale_and_partial_sum(self):
    m480 = configs.GMM_V2_MODELS["g20_h6144_i2560_fp8"]
    case_bias = configs.make_gmm_v2_case(
        m480,
        which="gmm1",
        scale_mode="per_channel",
        shard=m480.num_experts // m480.local_experts - 1,
        with_bias=True,
        seed=5,
    )
    self._check_case(case_bias, "h6144/gmm1/last_shard_bias")

    m397 = configs.GMM_V2_MODELS["g64_h4096_i1024_fp8"]
    case_lscale = configs.make_gmm_v2_case(
        m397, which="gmm1", scale_mode="per_channel", shard=2
    )
    lhs_scale = jnp.full((1, 1), 4.0 / 448.0, jnp.float32)
    self._check_case(case_lscale, "h4096/gmm1/lhs_scale", lhs_scale=lhs_scale)

    m2560 = configs.GMM_V2_MODELS["g64_h2560_i640_fp8"]
    case_ps = configs.make_gmm_v2_case(
        m2560, which="gmm2", scale_mode="subchannel", shard=1, with_bias=True
    )
    ps = 0.25 * jax.random.normal(
        jax.random.PRNGKey(77),
        (case_ps.lhs.shape[0], case_ps.rhs.shape[2]),
        jnp.bfloat16,
    )
    self._check_case(
        case_ps, "h2560/gmm2/partial_sum_zero_init", partial_sum=ps
    )
    self._check_case(
        case_ps,
        "h2560/gmm2/partial_sum_preserve",
        partial_sum=ps,
        zero_initialize=False,
    )
    case_ps_big = configs.make_gmm_v2_case(
        m2560, which="gmm2", scale_mode="subchannel", shard=1, num_tokens=512
    )
    ps_big = 0.25 * jax.random.normal(
        jax.random.PRNGKey(78),
        (case_ps_big.lhs.shape[0], case_ps_big.rhs.shape[2]),
        jnp.bfloat16,
    )
    self._check_case(
        case_ps_big,
        "h2560/gmm2/partial_sum_preserve_split_tail",
        partial_sum=ps_big,
        zero_initialize=False,
    )

  def test_gmm_v2_tile_meta_does_not_wrap(self):
    m = configs.GMM_V2_MODELS["g32_h2048_i512_fp8"]
    case = configs.make_gmm_v2_case(
        m, which="gmm2", scale_mode="none", shard=0, num_tokens=512, seed=4
    )
    gs = np.zeros(m.num_experts, np.int32)
    gs[0] = 3000
    gs[1] = case.lhs.shape[0] - 3000
    case = dataclasses.replace(
        case,
        group_sizes=jnp.asarray(gs),
        group_offset=jnp.asarray([0], jnp.int32),
        lhs=jnp.nan_to_num(case.lhs),
    )
    self._check_case(
        case,
        "h2048/gmm2/tile_m_2048",
        ref_tol=2e-2,
        tile_info=(2048, 512, 256),
    )

    g = 1100
    k = n = 128
    keys = jax.random.split(jax.random.PRNGKey(5), 2)
    many = configs.GmmV2Case(
        lhs=jax.random.normal(keys[0], (2 * g, k), jnp.bfloat16),
        rhs=(
            jax.random.normal(keys[1], (g, k, n), jnp.float32) / np.sqrt(k)
        ).astype(jnp.bfloat16),
        group_sizes=jnp.full((g,), 2, jnp.int32),
        group_offset=jnp.asarray([0], jnp.int32),
        rhs_scale=None,
        rhs_bias=None,
        fuse_act=None,
    )
    self._check_case(many, "g1100/bf16", ref_tol=2e-2)

  def test_gmm_v2_k_split_respects_rhs_quant_block(self):
    m = configs.GmmV2ModelConfig(3072, 256, 4, 4, 1, jnp.float8_e4m3fn, 384)
    case = configs.make_gmm_v2_case(
        m, which="gmm1", scale_mode="subchannel", shard=0, num_tokens=512
    )
    self._check_case(
        case,
        "h3072/gmm1/subchannel_384_k_split",
        vmem_limit_bytes=2 * 1024 * 1024,
    )

  @parameterized.parameters(
      "gelu",
      "gelu_tanh",
      "swigluoai",
      "silu_and_mul_with_clamp",
      "situ:2.0:none",
  )
  def test_gmm_v2_gated_activations(self, act: str):
    m = configs.GMM_V2_MODELS["g64_h2560_i640_fp8"]
    case = dataclasses.replace(
        configs.make_gmm_v2_case(
            m, which="gmm1", scale_mode="per_channel", shard=1, seed=31
        ),
        fuse_act=act,
    )
    self._check_case(case, f"h2560/gmm1/{act}")

  def test_gmm_v2_unaligned_shapes_int_and_transposed_quant(self):
    keys = jax.random.split(jax.random.PRNGKey(6), 3)
    g, mm, k, n = 3, 101, 200, 330
    rhs_q = (jax.random.normal(keys[1], (g, k, n)) * 16).astype(
        jnp.float8_e4m3fn
    )
    scale = jax.random.uniform(keys[2], (g, 1, 1, n), jnp.float32, 0.5, 1.5)
    scale = scale / (np.sqrt(k) * 16.0)
    unaligned = configs.GmmV2Case(
        lhs=jax.random.normal(keys[0], (mm, k), jnp.bfloat16),
        rhs=rhs_q,
        group_sizes=jnp.asarray([40, 0, 61], jnp.int32),
        group_offset=jnp.asarray([0], jnp.int32),
        rhs_scale=scale,
        rhs_bias=None,
        fuse_act=None,
    )
    self._check_case(unaligned, "unaligned/fp8")

    k, n = 512, 256
    w_int = jax.random.randint(keys[1], (g, k, n), -7, 8, jnp.int32)
    scale = jax.random.uniform(keys[2], (g, 1, 1, n), jnp.float32, 0.5, 1.5)
    scale = scale / (np.sqrt(k) * 4.0)
    lhs = jax.random.normal(keys[0], (256, k), jnp.bfloat16)
    gs = jnp.asarray([100, 56, 100], jnp.int32)
    case_i8 = configs.GmmV2Case(
        lhs=lhs,
        rhs=w_int.astype(jnp.int8),
        group_sizes=gs,
        group_offset=jnp.asarray([0], jnp.int32),
        rhs_scale=scale,
        rhs_bias=None,
        fuse_act=None,
    )
    self._check_case(case_i8, "int8")
    w_i4 = w_int.astype(jnp.int4)
    packed = jnp.swapaxes(
        jax.lax.bitcast_convert_type(
            jnp.reshape(jnp.swapaxes(w_i4, 1, 2), (g, n, k // 8, 8)),
            jnp.int32,
        ),
        1,
        2,
    )
    actual = _run_gmm_v2_jax_k(
        dataclasses.replace(case_i8, rhs=packed), rhs_quant_dtype=jnp.int4
    )
    expected = _run_gmm_v2_jax_k(case_i8)
    np.testing.assert_allclose(
        np.asarray(actual, np.float32),
        np.asarray(expected, np.float32),
        rtol=1e-2,
        atol=1e-2,
    )

    m = configs.GMM_V2_MODELS["g16_h2048_i768_fp8"]
    case_q = configs.make_gmm_v2_case(
        m, which="gmm2", scale_mode="per_channel", shard=1, seed=13
    )
    case_qt = dataclasses.replace(case_q, rhs=jnp.swapaxes(case_q.rhs, 1, 2))
    self._check_case(
        case_qt,
        "h2048/gmm2/fp8_transpose",
        transpose_rhs=True,
    )

  def test_gmm_v2_callable_and_explicit_tile_info(self):
    m = configs.GMM_V2_MODELS["g64_h2560_i640_fp8"]
    case = configs.make_gmm_v2_case(
        m, which="gmm1", scale_mode="subchannel", shard=1
    )

    def calculate_tiling(*args, **kwargs):
      del args, kwargs
      return (64, 1280, 640)

    def _safe_calculate_tiling(*args, **kwargs):
      return calculate_tiling(*args, **kwargs)

    self._check_case(
        case,
        "h2560/gmm1/calculate_tiling",
        tile_info=calculate_tiling,
    )
    self._check_case(
        case,
        "h2560/gmm1/safe_calculate_tiling",
        tile_info=_safe_calculate_tiling,
    )
    self._check_case(
        case,
        "h2560/gmm1/custom_request_tile_fn",
        tile_info=lambda req: (64, 1280, 640),
    )
    self._check_case(
        case,
        "h2560/gmm1/custom_legacy_tile_fn",
        tile_info=lambda dims, lhs_c, rhs_c, lim, **kw: (64, 1280, 640),
    )

    m480 = configs.GMM_V2_MODELS["g20_h6144_i2560_fp8"]
    case480 = configs.make_gmm_v2_case(
        m480, which="gmm2", scale_mode="per_channel", shard=4
    )
    self._check_case(
        case480,
        "h6144/gmm2/tile_info_tuple_32_512_256",
        tile_info=(32, 512, 256),
    )
    self._check_case(
        case480,
        "h6144/gmm2/tile_sizes_32_512_256",
        tile_info=_TileSizes(tile_m=32, tile_k=512, tile_n=256),
    )

  def test_gmm_v2_no_lhs_quant_bf16_transpose_empty_and_wrapper(self):
    m30 = configs.GMM_V2_MODELS["g16_h2048_i768_fp8"]
    case_nq = configs.make_gmm_v2_case(
        m30, which="gmm2", scale_mode="per_channel", shard=1
    )
    self._check_case(
        case_nq, "h2048/gmm2/no_lhs_quant", maybe_quantize_lhs=False
    )

    m2560 = configs.GMM_V2_MODELS["g64_h2560_i640_fp8"]
    case_nz = configs.make_gmm_v2_case(
        m2560, which="gmm1", scale_mode="subchannel", shard=3
    )
    self._check_case(case_nz, "h2560/gmm1/no_zero_init", zero_initialize=False)

    via_ragged = jax.jit(
        lambda a, b, gs, go, rs: champion.ragged_dot_jax_k(
            a,
            b,
            gs,
            rhs_scale=rs,
            group_offset=go,
            zero_initialize=False,
            fuse_act="silu",
        )
    )(
        case_nz.lhs,
        case_nz.rhs,
        case_nz.group_sizes,
        case_nz.group_offset,
        case_nz.rhs_scale,
    )
    via_v2 = _run_gmm_v2_jax_k(case_nz, zero_initialize=False)
    _, valid = configs.row_local_group(
        case_nz.lhs.shape[0],
        case_nz.group_sizes,
        case_nz.group_offset,
        case_nz.rhs.shape[0],
    )
    rows = np.asarray(valid)
    np.testing.assert_array_equal(
        np.asarray(via_ragged[rows], np.float32),
        np.asarray(via_v2[rows], np.float32),
    )

    m35 = configs.GMM_V2_MODELS["g32_h2048_i512_fp8"]
    case_bf16 = configs.make_gmm_v2_case(
        m35, which="gmm2", scale_mode="none", shard=0, seed=7
    )
    self._check_case(case_bf16, "h2048/gmm2/bf16", ref_tol=2e-2)
    case_t = dataclasses.replace(
        configs.make_gmm_v2_case(
            m35, which="gmm2", scale_mode="none", shard=1, seed=11
        ),
        rhs=jnp.swapaxes(case_bf16.rhs, 1, 2),
    )
    self._check_case(
        case_t,
        "h2048/gmm2/bf16_transpose",
        ref_tol=2e-2,
        transpose_rhs=True,
    )

    case_empty = configs.make_gmm_v2_case(
        m2560, which="gmm2", scale_mode="subchannel", shard=1
    )
    gs = np.asarray(case_empty.group_sizes).copy()
    lo = m2560.local_experts
    gs[0] += int(gs[lo : 2 * lo].sum())
    gs[lo : 2 * lo] = 0
    case_empty = dataclasses.replace(case_empty, group_sizes=jnp.asarray(gs))
    act_empty = np.asarray(_run_gmm_v2_jax_k(case_empty).astype(jnp.float32))
    self.assertFalse(np.isnan(act_empty).any())
    np.testing.assert_array_equal(act_empty, np.zeros_like(act_empty))

  @parameterized.named_parameters(
      ("single_loop", 64, 1),
      ("bulk_and_tail", 1024, 2),
  )
  def test_gmm_v2_hlo_invariants(self, num_tokens, expected_loops):
    m = configs.GMM_V2_MODELS["g64_h2560_i640_fp8"]
    case = configs.make_gmm_v2_case(
        m, which="gmm1", scale_mode="subchannel", shard=1, num_tokens=num_tokens
    )
    lowered = jax.jit(
        lambda a, b, gs, go, rs: champion.gmm_v2_jax_k(
            a,
            b,
            gs,
            rhs_scale=rs,
            group_offset=go,
            zero_initialize=False,
            fuse_act="silu",
        )
    ).lower(
        case.lhs, case.rhs, case.group_sizes, case.group_offset, case.rhs_scale
    )
    hlo_text = lowered.as_text()
    self.assertNotIn("pallas_call", hlo_text)
    self.assertIn("stablehlo.while", hlo_text)
    self.assertIn("xla_disable_while_loop_copies", hlo_text)
    self.assertIn("xla_color_", hlo_text)
    self.assertIn('xla_coloring_hint = "true"', hlo_text)
    for line in hlo_text.splitlines():
      if "xla_color_" in line:
        self.assertNotIn("operand_layouts", line)
        self.assertNotIn("result_layouts", line)
    self.assertEqual(hlo_text.count("stablehlo.while"), expected_loops)

  def test_gmm_v2_tile_meta_invariants(self):
    rng = np.random.default_rng(1)
    for g_local, g_total, size_m, tile_m in (
        (20, 160, 640, 32),
        (64, 512, 640, 16),
        (64, 512, 1280, 128),
        (3, 3, 48, 48),
    ):
      gs = rng.multinomial(size_m - 5, np.ones(g_total) / g_total)
      gs[1] = 0
      gs_tail = np.zeros(g_total, dtype=np.int32)
      gs_tail[-1] = 5
      gs_tail[-2] = 7
      gs_tail[-3] = 9
      gs_tail[0] = size_m - 21
      for gs_vec in (gs, gs_tail, gs_tail[::-1]):
        for g0 in (0, g_total - g_local, g_local % max(1, g_total - g_local)):
          padded_m = max(-(-size_m // 8) * 8, tile_m)
          meta = champion.build_gmm_v2_tile_meta(
              jnp.asarray(gs_vec, jnp.int32),
              jnp.asarray(g0, jnp.int32),
              num_local_groups=g_local,
              size_m=size_m,
              padded_m=padded_m,
              tile_m=tile_m,
          )
          total, tiles_jax = champion.unpack_gmm_v2_tile_meta(meta)
          tiles = np.asarray(tiles_jax)[:total]
          hits = np.zeros(size_m, np.int32)
          ends = np.cumsum(gs_vec)
          for g, row_start, lo, hi in tiles:
            self.assertGreaterEqual(lo, row_start)
            self.assertLessEqual(hi, row_start + tile_m)
            self.assertLessEqual(row_start + tile_m, padded_m)
            self.assertGreaterEqual(lo, ends[g0 + g] - gs_vec[g0 + g])
            self.assertLessEqual(hi, ends[g0 + g])
            hits[lo:hi] += 1
          starts = ends - gs_vec
          expected = np.zeros(size_m, np.int32)
          expected[starts[g0] : ends[g0 + g_local - 1]] = 1
          np.testing.assert_array_equal(hits, expected)

  def test_gmm_v2_shard_map_expert_parallel(self):
    devices = jax.devices()
    ep_size = len(devices)
    base_m = configs.GMM_V2_MODELS["g64_h2560_i640_fp8"]
    g_total = max(ep_size * 4, min(base_m.num_experts, ep_size * 16))
    g_local = g_total // ep_size
    model = configs.GmmV2ModelConfig(
        hidden=base_m.hidden,
        intermediate=base_m.intermediate,
        num_experts=g_total,
        local_experts=g_local,
        topk=base_m.topk,
        rhs_dtype=base_m.rhs_dtype,
        subchannel=base_m.subchannel,
    )
    size_m = 64 * model.topk
    rng = np.random.default_rng(42)
    gs = jnp.asarray(
        rng.multinomial(size_m - 16, np.ones(g_total) / g_total), jnp.int32
    )
    k0, k1, k2 = jax.random.split(jax.random.PRNGKey(101), 3)
    lhs = configs.make_gmm_v2_lhs(k0, size_m, model.hidden, num_pad_rows=16)

    mesh = Mesh(np.array(devices), ("ep",))
    w_sharding = NamedSharding(mesh, P("ep", None, None))
    s_sharding = NamedSharding(mesh, P("ep", None, None, None))
    w1, s1 = configs.make_gmm_v2_weights(
        k1, model, g_total, model.hidden, 2 * model.intermediate, "subchannel"
    )
    w2, s2 = configs.make_gmm_v2_weights(
        k2, model, g_total, model.intermediate, model.hidden, "subchannel"
    )
    w1_s = jax.device_put(w1, w_sharding)
    s1_s = jax.device_put(s1, s_sharding)
    w2_s = jax.device_put(w2, w_sharding)
    s2_s = jax.device_put(s2, s_sharding)

    @jax.jit
    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(
            P(None, None),
            P("ep", None, None),
            P("ep", None, None, None),
            P("ep", None, None),
            P("ep", None, None, None),
            P(None),
        ),
        out_specs=P(None, None),
        check_vma=False,
    )
    def run_ep(x, w1_loc, s1_loc, w2_loc, s2_loc, group_sizes):
      ep_idx = jax.lax.axis_index("ep")
      g_off = jnp.reshape(ep_idx * jnp.int32(g_local), (1,))
      mid = champion.gmm_v2_jax_k(
          x,
          w1_loc,
          group_sizes,
          rhs_scale=s1_loc,
          group_offset=g_off,
          zero_initialize=False,
          fuse_act="silu",
      )
      out_loc = champion.gmm_v2_jax_k(
          mid,
          w2_loc,
          group_sizes,
          rhs_scale=s2_loc,
          group_offset=g_off,
          zero_initialize=True,
          fuse_act=None,
      )
      return jax.lax.psum(out_loc, axis_name="ep")

    actual_out = run_ep(lhs, w1_s, s1_s, w2_s, s2_s, gs)
    mid_ref = reference.gmm_v2_reference_f32(
        lhs,
        w1,
        gs,
        jnp.asarray([0], jnp.int32),
        s1,
        None,
        fuse_act="silu",
        zero_initialize=True,
    ).astype(jnp.bfloat16)
    ref_out = reference.gmm_v2_reference_f32(
        mid_ref,
        w2,
        gs,
        jnp.asarray([0], jnp.int32),
        s2,
        None,
        fuse_act=None,
        zero_initialize=True,
    )
    err = self._rel_l2(actual_out, ref_out)
    self.assertLessEqual(err, 2.5e-2)

  def test_single_local_group(self):
    keys = jax.random.split(jax.random.PRNGKey(9100), 3)
    m, k, n = 512, 512, 256
    lhs = jax.random.normal(keys[0], (m, k), jnp.bfloat16)
    rhs = (jax.random.normal(keys[1], (1, k, n)) * 16).astype(jnp.float8_e4m3fn)
    scale = jax.random.uniform(keys[2], (1, 1, 1, n), jnp.float32, 0.5, 1.5) / (
        np.sqrt(k) * 16.0
    )
    case = configs.GmmV2Case(
        lhs=lhs,
        rhs=rhs,
        group_sizes=jnp.asarray([m], jnp.int32),
        group_offset=jnp.asarray([0], jnp.int32),
        rhs_scale=scale,
        rhs_bias=None,
        fuse_act=None,
    )
    self._check_case(case, "single_local_group")


if __name__ == "__main__":
  absltest.main()
