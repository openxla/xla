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

"""Unit and TPU7x correctness tests for plain JAX ragged_gather_reduce."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from xla.jax_kernels import ragged_gather_reduce
from xla.jax_kernels.ragged_gather_reduce import champion
from xla.jax_kernels.ragged_gather_reduce import configs
from xla.jax_kernels.ragged_gather_reduce import reference


class RaggedGatherReduceTest(parameterized.TestCase):

  def test_package_exports(self):
    self.assertIs(
        ragged_gather_reduce.RaggedGatherReduceTiling,
        configs.RaggedGatherReduceTiling,
    )
    self.assertTrue(callable(ragged_gather_reduce.jax_k_ragged_gather_reduce))
    self.assertTrue(callable(ragged_gather_reduce.ragged_gather_reduce))
    self.assertTrue(
        callable(ragged_gather_reduce.reference_ragged_gather_reduce)
    )

  @parameterized.named_parameters(
      dict(
          testcase_name="decode_t16_k10_h4096_bf16",
          num_tokens=16,
          k=10,
          hidden=4096,
          dtype=jnp.bfloat16,
          active_mode="ep8",
          poison_nans=True,
      ),
      dict(
          testcase_name="mid_t300_k8_h512_bf16_unaligned_tokens",
          num_tokens=300,
          k=8,
          hidden=512,
          dtype=jnp.bfloat16,
          active_mode="ep8",
          poison_nans=True,
      ),
      dict(
          testcase_name="mid_t640_k10_h1024_f32",
          num_tokens=640,
          k=10,
          hidden=1024,
          dtype=jnp.float32,
          active_mode="ep8",
          poison_nans=True,
      ),
      dict(
          testcase_name="prefill_t2048_k10_h4096_bf16_ep8",
          num_tokens=2048,
          k=10,
          hidden=4096,
          dtype=jnp.bfloat16,
          active_mode="ep8",
          poison_nans=True,
      ),
      dict(
          testcase_name="prefill_t2048_k8_h6144_bf16_skewed",
          num_tokens=2048,
          k=8,
          hidden=6144,
          dtype=jnp.bfloat16,
          active_mode="skewed_first_block",
          poison_nans=True,
      ),
      dict(
          testcase_name="prefill_t1024_k8_h2048_all_false",
          num_tokens=1024,
          k=8,
          hidden=2048,
          dtype=jnp.bfloat16,
          active_mode="all_false",
          poison_nans=True,
      ),
      dict(
          testcase_name="prefill_t1024_k8_h2048_all_true",
          num_tokens=1024,
          k=8,
          hidden=2048,
          dtype=jnp.bfloat16,
          active_mode="all_true",
          poison_nans=False,
      ),
      dict(
          testcase_name="prefill_t1024_k8_h2048_multi_window_per_block",
          num_tokens=1024,
          k=8,
          hidden=2048,
          dtype=jnp.bfloat16,
          active_mode="dense_half",
          poison_nans=True,
      ),
  )
  def test_matches_reference(
      self,
      num_tokens: int,
      k: int,
      hidden: int,
      dtype: jnp.dtype,
      active_mode: str,
      poison_nans: bool,
  ):
    input_size = num_tokens * k
    rng = np.random.default_rng(42)
    x_np = rng.normal(0.0, 0.5, size=(input_size, hidden)).astype(np.float32)
    idx_np = rng.permutation(input_size).astype(np.int32)
    w_np = rng.uniform(0.05, 0.5, size=(input_size,)).astype(np.float32)

    if active_mode == "ep8":
      start, end = input_size // 8, input_size // 4
      mask_np = (idx_np >= start) & (idx_np < end)
    elif active_mode == "skewed_first_block":
      tok = np.arange(input_size) // k
      mask_np = tok < 512
    elif active_mode == "all_false":
      mask_np = np.zeros((input_size,), dtype=bool)
    elif active_mode == "all_true":
      mask_np = np.ones((input_size,), dtype=bool)
    elif active_mode == "dense_half":
      mask_np = (np.arange(input_size) % 2) == 0
    else:
      raise ValueError(f"Unknown active_mode={active_mode}")

    # Poison inactive rows of `x` with NaN and out of bounds indices in
    # invalid mask slots to verify strict NaN safety.
    if poison_nans:
      valid_src = set(idx_np[mask_np].tolist())
      invalid_rows = np.array(
          [r for r in range(input_size) if r not in valid_src], dtype=np.int32
      )
      if invalid_rows.size > 0:
        x_np[invalid_rows] = np.nan
      idx_np = np.where(mask_np, idx_np, -7)

    x = jnp.asarray(x_np, dtype=dtype)
    indices = jnp.asarray(idx_np, dtype=jnp.int32)
    weights = jnp.asarray(w_np, dtype=jnp.bfloat16)
    mask = jnp.asarray(mask_np, dtype=jnp.bool_)

    # Force prefill path even on mid sized shapes to exercise compaction,
    # rolled gather, and pipelined MXU combine thoroughly.
    tiling = (
        configs.RaggedGatherReduceTiling(
            block_tokens=256,
            window_rows=128,
            small_token_threshold=64,
            small_vmem_bytes=128 * 1024,
        )
        if num_tokens >= 256
        else None
    )

    fn = jax.jit(
        lambda a, b, c, d: champion.jax_k_ragged_gather_reduce(
            a, b, c, d, k, tunable_params=tiling
        )
    )
    actual = np.asarray(fn(x, indices, weights, mask).block_until_ready())
    expected = np.asarray(
        reference.reference_ragged_gather_reduce(
            x, indices, weights, mask, k
        ).block_until_ready()
    )
    self.assertEqual(actual.shape, (num_tokens, hidden))
    self.assertEqual(actual.dtype, x.dtype)
    self.assertFalse(np.isnan(actual).any(), "Output contains NaNs!")
    np.testing.assert_allclose(
        actual.astype(np.float32),
        expected.astype(np.float32),
        atol=2e-2,
        rtol=2e-2,
    )

  def test_hlo_invariants(self):
    num_tokens, k, hidden = 2048, 10, 4096
    input_size = num_tokens * k
    x = jnp.zeros((input_size, hidden), dtype=jnp.bfloat16)
    indices = jnp.zeros((input_size,), dtype=jnp.int32)
    weights = jnp.ones((input_size,), dtype=jnp.bfloat16)
    mask = jnp.ones((input_size,), dtype=jnp.bool_)
    fn = jax.jit(
        lambda a, b, c, d: champion.jax_k_ragged_gather_reduce(a, b, c, d, k)
    )
    hlo_pre = fn.lower(x, indices, weights, mask).as_text()
    self.assertNotIn("pallas_call", hlo_pre)
    self.assertIn("stablehlo.while", hlo_pre)
    self.assertIn("xla_disable_while_loop_copies", hlo_pre)
    self.assertIn("xla_pipeline_loop_carried_dus", hlo_pre)
    if jax.default_backend() == "tpu":
      self.assertIn("xla_color_prev_output_smem", hlo_pre)
      self.assertIn("xla_color_next_input_vmem", hlo_pre)
      self.assertIn("xla_coloring_hint", hlo_pre)


if __name__ == "__main__":
  absltest.main()
