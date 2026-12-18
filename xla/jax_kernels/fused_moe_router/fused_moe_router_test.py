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

"""TPU7x parity and HLO tests for plain JAX fused MoE router kernels."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from xla.jax_kernels import fused_moe_router
from xla.jax_kernels.fused_moe_router import champion
from xla.jax_kernels.fused_moe_router import configs
from xla.jax_kernels.fused_moe_router import reference


class FusedMoeRouterTest(parameterized.TestCase):

  def test_package_exports(self):
    self.assertIs(
        fused_moe_router.FusedMoeRouterConfig, configs.FusedMoeRouterConfig
    )
    self.assertTrue(callable(fused_moe_router.jax_k_select_experts))
    self.assertTrue(callable(fused_moe_router.jax_k_counting_sort_permute))
    self.assertTrue(callable(fused_moe_router.jax_k_vmem_single_sort_permute))
    self.assertTrue(callable(fused_moe_router.jax_k_sc_scatter_permute))
    self.assertTrue(callable(fused_moe_router.jax_k_single_sort_permutation))
    self.assertTrue(callable(fused_moe_router.jax_k_expert_histogram))
    self.assertTrue(callable(fused_moe_router.jax_k_moe_permute_and_group_sizes))

  @parameterized.named_parameters(
      dict(
          testcase_name="decode_30b_480b",
          t=16,
          e=128,
          k=8,
          dtype_name="float32",
      ),
      dict(
          testcase_name="decode_397b",
          t=16,
          e=512,
          k=10,
          dtype_name="float32",
      ),
      dict(
          testcase_name="decode_397b_bf16",
          t=16,
          e=512,
          k=10,
          dtype_name="bfloat16",
      ),
      dict(
          testcase_name="decode_397b_c4_bf16",
          t=4,
          e=512,
          k=10,
          dtype_name="bfloat16",
      ),
      dict(
          testcase_name="prefill_30b_480b",
          t=16384,
          e=128,
          k=8,
          dtype_name="float32",
      ),
      dict(
          testcase_name="prefill_397b",
          t=16384,
          e=512,
          k=10,
          dtype_name="float32",
      ),
      dict(
          testcase_name="prefill_30b_bf16",
          t=16384,
          e=128,
          k=8,
          dtype_name="bfloat16",
      ),
      dict(
          testcase_name="prefill_397b_8k_bf16",
          t=8192,
          e=512,
          k=10,
          dtype_name="bfloat16",
      ),
      dict(
          testcase_name="prefill_397b_bf16",
          t=16384,
          e=512,
          k=10,
          dtype_name="bfloat16",
      ),
  )
  def test_select_experts_parity(
      self, t: int, e: int, k: int, dtype_name: str
  ):
    dtype = jnp.bfloat16 if dtype_name == "bfloat16" else jnp.float32
    logits = jax.random.normal(jax.random.PRNGKey(42), (t, e), dtype=dtype)

    ref_fn = jax.jit(
        lambda x: reference.reference_select_experts(x, k, renormalize=True)
    )
    cand_fn = jax.jit(
        lambda x: champion.jax_k_select_experts(x, k, renormalize=True)
    )
    rw, ri = ref_fn(logits)
    nw, ni = cand_fn(logits)
    jax.block_until_ready((rw, ri, nw, ni))

    if dtype == jnp.float32:
      np.testing.assert_array_equal(np.asarray(ni), np.asarray(ri))
      np.testing.assert_allclose(
          np.asarray(nw), np.asarray(rw), rtol=1e-5, atol=1e-5
      )
    else:
      np.testing.assert_allclose(
          np.asarray(nw, dtype=np.float32),
          np.asarray(rw, dtype=np.float32),
          rtol=2e-2,
          atol=2e-2,
      )

  def test_select_experts_padding_and_scoring(self):
    logits = jax.random.normal(
        jax.random.PRNGKey(7), (640, 128), dtype=jnp.float32
    )
    w, idx = jax.jit(
        lambda x, nv: champion.jax_k_select_experts(
            x, 8, renormalize=True, num_valid_tokens=nv
        )
    )(logits, jnp.int32(500))
    jax.block_until_ready((w, idx))
    np.testing.assert_array_equal(np.asarray(w[500:]), 0.0)
    self.assertTrue(np.all(np.asarray(idx[500:]) >= 0))
    self.assertTrue(np.all(np.asarray(idx[500:]) < 128))

    for scoring_fn in ("sigmoid", "sqrtsoftplus"):
      cw, ci = jax.jit(
          lambda x, sf=scoring_fn: champion.jax_k_select_experts(
              x, 4, renormalize=True, scoring_fn=sf
          )
      )(logits[:32])
      rw, ri = jax.jit(
          lambda x, sf=scoring_fn: reference.reference_select_experts(
              x, 4, renormalize=True, scoring_fn=sf
          )
      )(logits[:32])
      np.testing.assert_array_equal(np.asarray(ci), np.asarray(ri))
      np.testing.assert_allclose(
          np.asarray(cw), np.asarray(rw), rtol=1e-5, atol=1e-5
      )

  @parameterized.named_parameters(
      dict(testcase_name="decode_30b_480b", t=16, e=128, k=8),
      dict(testcase_name="decode_397b", t=16, e=512, k=10),
      dict(testcase_name="prefill_30b_480b", t=16384, e=128, k=8),
      dict(testcase_name="prefill_397b", t=16384, e=512, k=10),
  )
  def test_permute_and_group_sizes_variants(self, t: int, e: int, k: int):
    topk_indices = jax.random.randint(
        jax.random.PRNGKey(99), (t, k), 0, e, dtype=jnp.int32
    )

    rs, rr, rt, rg = jax.jit(
        lambda idx: reference.reference_permute_and_group_sizes(idx, e)
    )(topk_indices)
    rs_np, rr_np, rt_np, rg_np = (
        np.asarray(rs),
        np.asarray(rr),
        np.asarray(rt),
        np.asarray(rg),
    )

    for name, fn in [
        (
            "counting",
            jax.jit(lambda idx: champion.jax_k_counting_sort_permute(idx, e)),
        ),
        (
            "vmem_single_sort",
            jax.jit(
                lambda idx: champion.jax_k_vmem_single_sort_permute(idx, e)
            ),
        ),
        (
            "sc_scatter",
            jax.jit(lambda idx: champion.jax_k_sc_scatter_permute(idx, e)),
        ),
        (
            "dispatch",
            jax.jit(
                lambda idx: champion.jax_k_moe_permute_and_group_sizes(idx, e)
            ),
        ),
    ]:
      cs, cr, ct, cg = fn(topk_indices)
      jax.block_until_ready((cs, cr, ct, cg))
      np.testing.assert_array_equal(
          np.asarray(cs), rs_np, err_msg=f"{name} sorted"
      )
      np.testing.assert_array_equal(
          np.asarray(cr), rr_np, err_msg=f"{name} revert"
      )
      np.testing.assert_array_equal(
          np.asarray(ct), rt_np, err_msg=f"{name} tok"
      )
      np.testing.assert_array_equal(
          np.asarray(cg), rg_np, err_msg=f"{name} groups"
      )

    flat = topk_indices.reshape(-1)
    flat_bits = max(1, (flat.shape[0] - 1).bit_length())
    ps, pr, pt = jax.jit(
        lambda keys: champion.jax_k_single_sort_permutation(keys, k, flat_bits)
    )(flat)
    hist = jax.jit(lambda keys: champion.jax_k_expert_histogram(keys, e))(flat)
    jax.block_until_ready((ps, pr, pt, hist))
    np.testing.assert_array_equal(np.asarray(ps), rs_np)
    np.testing.assert_array_equal(np.asarray(pr), rr_np)
    np.testing.assert_array_equal(np.asarray(pt), rt_np)
    np.testing.assert_array_equal(np.asarray(hist), rg_np)

  def test_hlo_invariants(self):
    decode_idx = jnp.zeros((16, 10), dtype=jnp.int32)
    hlo_decode = (
        jax.jit(
            lambda idx: champion.jax_k_vmem_single_sort_permute(idx, 512)
        )
        .lower(decode_idx)
        .as_text()
    )
    self.assertNotIn("pallas_call", hlo_decode)
    self.assertIn("MAXIMAL_FUSE", hlo_decode)
    self.assertIn("scoped_vmem_limit_kib", hlo_decode)

    prefill_idx = jnp.zeros((1024, 10), dtype=jnp.int32)
    hlo_prefill = (
        jax.jit(lambda idx: champion.jax_k_sc_scatter_permute(idx, 512))
        .lower(prefill_idx)
        .as_text()
    )
    self.assertNotIn("pallas_call", hlo_prefill)
    self.assertIn("sparseoffload", hlo_prefill)


if __name__ == "__main__":
  absltest.main()
