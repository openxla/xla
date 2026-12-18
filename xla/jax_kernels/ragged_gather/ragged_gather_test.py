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

"""Unit, Hypothesis, and HLO tests for plain JAX ragged gather."""

import functools

from absl.testing import absltest
import hypothesis
from hypothesis import strategies as st
import jax
import jax.numpy as jnp
import numpy as np

from xla.jax_kernels import ragged_gather
from xla.jax_kernels.ragged_gather import champion
from xla.jax_kernels.ragged_gather import configs
from xla.jax_kernels.ragged_gather import reference


def _ragged_gather_sliced(
    x: jax.Array,
    indices: jax.Array,
    start: jax.Array,
    end: jax.Array,
    *,
    slice_rows: int,
) -> jax.Array:
  """Runs plain JAX ragged gather followed by an active row dynamic slice."""
  return jax.lax.dynamic_slice_in_dim(
      champion.jax_k_ragged_gather(x, indices, start, end),
      jax.lax.reshape(start, ()),
      slice_rows,
      axis=0,
  )


class RaggedGatherKernelTest(absltest.TestCase):
  """Tests numerical and HLO parity of plain JAX ragged gather."""

  def test_package_exports(self):
    self.assertIs(
        ragged_gather.RaggedGatherShapeConfig,
        configs.RaggedGatherShapeConfig,
    )
    self.assertTrue(callable(ragged_gather.make_ragged_gather_inputs))
    self.assertTrue(callable(ragged_gather.jax_k_ragged_gather))
    self.assertTrue(callable(ragged_gather.ragged_gather))
    self.assertTrue(callable(ragged_gather.ragged_gather_2d_kernel))
    self.assertTrue(callable(ragged_gather.ragged_gather_reference))
    self.assertGreaterEqual(len(ragged_gather.TARGET_SHAPES), 10)

  @hypothesis.given(
      rank=st.sampled_from([2, 3]),
      src_rows=st.sampled_from([64, 128, 256]),
      out_rows=st.sampled_from([128, 256, 512]),
      k=st.sampled_from([128, 256]),
      dtype=st.sampled_from([jnp.bfloat16, jnp.float32]),
  )
  @hypothesis.settings(max_examples=8, deadline=None)
  def test_ragged_gather_shapes_and_dtypes(
      self,
      rank: int,
      src_rows: int,
      out_rows: int,
      k: int,
      dtype: jnp.dtype,
  ):
    x_shape = (src_rows, k) if rank == 2 else (src_rows, 2, k // 2)
    key = jax.random.PRNGKey(src_rows + out_rows + k + rank)
    kx, ki = jax.random.split(key)
    x = jax.random.normal(kx, x_shape, dtype=dtype)
    indices = jax.random.randint(ki, (out_rows,), 0, src_rows, dtype=jnp.int32)
    start = jnp.int32(out_rows // 4)
    end = jnp.int32((3 * out_rows) // 4)

    jit_fn = jax.jit(champion.jax_k_ragged_gather)
    actual = jit_fn(x, indices, start, end).block_until_ready()
    expected = reference.ragged_gather_reference(x, indices, start, end)

    self.assertEqual(actual.shape, (out_rows, *x_shape[1:]))
    self.assertEqual(actual.dtype, dtype)
    s_i = int(start)
    e_i = int(end)
    np.testing.assert_array_equal(
        np.asarray(actual[s_i:e_i]),
        np.asarray(expected[s_i:e_i]),
    )

  def test_edge_cases_odd_unaligned_and_empty_ranges(self):
    key = jax.random.PRNGKey(123)
    kx, ki = jax.random.split(key)
    # Non block aligned out_rows (700) and non block aligned [start, end) bounds
    x = jax.random.normal(kx, (192, 256), dtype=jnp.bfloat16)
    indices = jax.random.randint(ki, (700,), 0, 192, dtype=jnp.int32)
    jit_fn = jax.jit(champion.jax_k_ragged_gather)

    for s_val, e_val in [(0, 700), (17, 531), (256, 257), (300, 300)]:
      s = jnp.int32(s_val)
      e = jnp.int32(e_val)
      actual = jit_fn(x, indices, s, e).block_until_ready()
      self.assertEqual(actual.shape, (700, 256))
      if s_val < e_val:
        expected = reference.ragged_gather_reference(x, indices, s, e)
        np.testing.assert_array_equal(
            np.asarray(actual[s_val:e_val]),
            np.asarray(expected[s_val:e_val]),
        )
        jit_sliced = jax.jit(
            functools.partial(_ragged_gather_sliced, slice_rows=e_val - s_val)
        )
        out_sliced = jit_sliced(x, indices, s, e).block_until_ready()
        np.testing.assert_array_equal(
            np.asarray(out_sliced),
            np.asarray(expected[s_val:e_val]),
        )

    # Odd hidden dimension K=160 (not a multiple of 128) against reference.py
    x_odd = jax.random.normal(kx, (50, 160), dtype=jnp.float32)
    idx_odd = jax.random.randint(ki, (95,), 0, 50, dtype=jnp.int32)
    out_odd = jit_fn(
        x_odd, idx_odd, jnp.int32(11), jnp.int32(73)
    ).block_until_ready()
    exp_odd = reference.ragged_gather_reference(
        x_odd, idx_odd, jnp.int32(11), jnp.int32(73)
    )
    np.testing.assert_array_equal(
        np.asarray(out_odd[11:73]),
        np.asarray(exp_odd[11:73]),
    )
    jit_odd_sliced = jax.jit(
        functools.partial(_ragged_gather_sliced, slice_rows=62)
    )
    out_odd_sliced = jit_odd_sliced(
        x_odd, idx_odd, jnp.int32(11), jnp.int32(73)
    ).block_until_ready()
    np.testing.assert_array_equal(
        np.asarray(out_odd_sliced),
        np.asarray(exp_odd[11:73]),
    )

  def test_hlo_lowering_and_reference_parity(self):
    for cfg in (configs.TARGET_SHAPES[2], configs.TARGET_SHAPES[9]):
      x, indices, start, end = configs.make_ragged_gather_inputs(cfg)

      jit_2d = jax.jit(champion.ragged_gather_2d_kernel)
      hlo_2d = jit_2d.lower(x, indices, start, end).as_text()
      self.assertIn("stablehlo.select", hlo_2d)
      self.assertIn("stablehlo.gather", hlo_2d)

      jit_fn = jax.jit(champion.jax_k_ragged_gather)
      hlo_fn = jit_fn.lower(x, indices, start, end).as_text()
      self.assertIn("stablehlo.select", hlo_fn)
      self.assertIn("stablehlo.gather", hlo_fn)

      out_fn = jit_fn(x, indices, start, end).block_until_ready()
      out_ref = reference.ragged_gather_reference(x, indices, start, end)
      s_i, e_i = cfg.start_offset, cfg.end_offset
      np.testing.assert_array_equal(
          np.asarray(out_fn[s_i:e_i]),
          np.asarray(out_ref[s_i:e_i]),
      )

      jit_sliced = jax.jit(
          functools.partial(_ragged_gather_sliced, slice_rows=cfg.active_rows)
      )
      compiled_hlo = (
          jit_sliced.lower(x, indices, start, end).compile().as_text()
      )
      assert compiled_hlo is not None
      if jax.default_backend() == "tpu":
        self.assertIn("cross_buffer_slice", compiled_hlo)
      out_sliced = jit_sliced(x, indices, start, end).block_until_ready()
      np.testing.assert_array_equal(
          np.asarray(out_sliced),
          np.asarray(out_ref[s_i:e_i]),
      )


if __name__ == "__main__":
  absltest.main()
