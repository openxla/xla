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

"""Correctness tests for the plain JAX RPA prefill kernel."""

import dataclasses
import itertools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from xla.jax_kernels import rpa_prefill
from xla.jax_kernels.rpa_prefill import reference as baseline
from xla.jax_kernels.rpa_prefill import champion
from xla.jax_kernels.rpa_prefill import champion_page_major
from xla.jax_kernels.rpa_prefill import configs


def _run(
    case: configs.PrefillCase, sm_scale: float, **kwargs
) -> tuple[jax.Array, jax.Array, configs.PrefillInputs]:
  inputs = configs.make_inputs(case)
  if case.page_major:
    cache = inputs.kv_cache.copy()
    out, cache = champion_page_major.rpa_prefill_page_major_jax_k(
        inputs.q,
        inputs.k,
        inputs.v,
        cache,
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
        sm_scale=sm_scale,
        **case.kernel_options(),
        **kwargs,
    )
    return out, cache, inputs
  cache = champion.place_kv_cache(
      champion.kv_cache_from_5d(inputs.kv_cache, case.num_kv_heads)
  )
  out, cache = champion.rpa_prefill_jax_k(
      inputs.q,
      inputs.k,
      inputs.v,
      cache,
      inputs.kv_lens,
      inputs.page_indices,
      inputs.cu_q_lens,
      inputs.distribution,
      sm_scale=sm_scale,
      **case.kernel_options(),
      **kwargs,
  )
  return out, champion.kv_cache_to_5d(cache), inputs


def _bits(x: jax.Array | np.ndarray) -> np.ndarray:
  """The raw bits of `x`, so NaN payloads and signed zeros compare too."""
  arr = np.asarray(x)
  return arr.view(np.dtype(f"uint{8 * arr.dtype.itemsize}"))


def _model_case_params() -> list[dict[str, str]]:
  return [
      dict(
          testcase_name=f"_{shape}_{case}",
          shape_name=shape,
          case_name=case,
      )
      for shape, case in itertools.product(
          configs.MODEL_SHAPES, configs.MODEL_CASES
      )
  ]


class RpaPrefillJaxKTest(parameterized.TestCase):

  def _assert_matches(
      self,
      case: configs.PrefillCase,
      sm_scale: float | None = None,
      **kwargs,
  ) -> None:
    """Runs `case` and checks the output and cache against the reference."""
    sm_scale = case.head_dim**-0.5 if sm_scale is None else sm_scale
    out, cache, inputs = _run(case, sm_scale, **kwargs)
    ref_out, ref_cache = baseline.reference(
        inputs, sm_scale, **case.kernel_options()
    )
    t = case.num_tokens
    out = np.asarray(out[:t], np.float32)
    ref_out = np.asarray(ref_out[:t], np.float32)
    print(
        f"{self.id()}: max abs error {np.max(np.abs(out - ref_out)):.4g},"
        f" max abs ref {np.max(np.abs(ref_out)):.4g}"
    )
    np.testing.assert_allclose(out, ref_out, atol=2e-2, rtol=2e-2)
    np.testing.assert_array_equal(_bits(cache), _bits(ref_cache))

  def _assert_matches_production(
      self,
      case: configs.PrefillCase,
      sm_scale: float | None = None,
      **kwargs,
  ) -> None:
    """Checks `case` against the float32 reference."""
    sm_scale = case.head_dim**-0.5 if sm_scale is None else sm_scale
    out, cache, inputs = _run(case, sm_scale, **kwargs)
    ref_out, ref_cache = baseline.reference(
        inputs, sm_scale, **case.kernel_options()
    )
    t = case.num_tokens
    out_np = np.asarray(out[:t], np.float32)
    ref_np = np.asarray(ref_out[:t], np.float32)
    np.testing.assert_array_equal(
        np.isfinite(out_np), True, err_msg="Kernel output is not finite"
    )
    np.testing.assert_allclose(
        out_np, ref_np, atol=3e-2 * case.kv_amplitude, rtol=3e-2
    )
    np.testing.assert_array_equal(_bits(cache), _bits(ref_cache))

  def _assert_ignores_stale_values(
      self, case: configs.PrefillCase, **kwargs
  ) -> None:
    """Checks that NaN in slots outside every window or sequence is ignored.

    The output must be finite and bit identical to the output without them,
    and the cache must match the reference bit for bit.

    Args:
      case: The problem, without `stale_value`.
      **kwargs: plain JAX only options.
    """
    sm_scale = case.head_dim**-0.5
    clean, _, _ = _run(case, sm_scale, **kwargs)
    stale_case = dataclasses.replace(case, stale_value=float("nan"))
    out, cache, inputs = _run(stale_case, sm_scale, **kwargs)
    t = case.num_tokens
    np.testing.assert_array_equal(
        np.isfinite(np.asarray(out[:t], np.float32)),
        True,
        err_msg="plain JAX output is not finite with NaN in stale slots",
    )
    np.testing.assert_array_equal(_bits(out[:t]), _bits(clean[:t]))
    _, ref_cache = baseline.reference(inputs, sm_scale, **case.kernel_options())
    np.testing.assert_array_equal(_bits(cache), _bits(ref_cache))

  @parameterized.named_parameters(
      ("gqa8_hd128_aligned", 64, 8, 128, 256, 2048),
      ("gqa2_hd256_unaligned", 8, 4, 256, 256, 1000),
      ("mqa_hd128_short_ctx", 16, 1, 128, 256, 300),
      ("gqa32_hd256", 64, 2, 256, 256, 4096),
      ("q_equals_kv", 8, 2, 128, 256, 256),
  )
  def test_matches_reference(self, nq, nkv, hd, q_len, kv_len):
    self._assert_matches(
        configs.PrefillCase(nq, nkv, hd, q_len, kv_len, num_pages=128)
    )

  @parameterized.named_parameters(
      # Ragged q lengths, including ones that do not fill a row group.
      ("ragged", 32, 4, 128, (256, 96, 384, 40), (2048, 300, 1500, 40)),
      ("hd256_gqa", 64, 8, 256, (128, 256), (4096, 900)),
      ("mqa", 16, 1, 128, (200, 56, 256), (700, 56, 2048)),
      # Each short chunk crosses a page boundary, so the batch updates two
      # pages per sequence: more than its tokens fill.
      ("chunks_cross_pages", 16, 2, 128, (16, 16, 16, 16), (136,) * 4),
  )
  def test_multiple_sequences(self, nq, nkv, hd, q_lens, kv_lens):
    self._assert_matches(
        configs.PrefillCase(nq, nkv, hd, q_lens, kv_lens, num_pages=160),
        max_rows_per_group=1024,
    )

  @parameterized.named_parameters(
      ("single_seq", 32, 4, 128, 256, 2000),
      ("ragged_hd256", 16, 2, 256, (200, 56, 256), (700, 56, 2048)),
      ("mqa_unaligned", 16, 1, 128, (96, 160), (1000, 160)),
  )
  def test_async_kv(self, nq, nkv, hd, q_lens, kv_lens):
    # Forces the async KV prefetch pipeline, normally used for long sequences.
    self._assert_matches(
        configs.PrefillCase(nq, nkv, hd, q_lens, kv_lens, num_pages=160),
        async_kv=True,
        max_rows_per_group=1024,
    )

  @parameterized.named_parameters(
      # kv_len <= page_size: the page table has a single column.
      ("full_page", 16, 2, 128, 128, 128, None),
      ("partial_page", 16, 2, 128, 24, 100, None),
      ("ragged", 32, 4, 128, (24, 100, 7), (100, 128, 60), None),
      ("hd256", 8, 4, 256, 64, 64, None),
      # One page in use in a wider table padded with -1.
      ("wide_table", 16, 2, 128, (24, 100), (100, 128), 4),
  )
  def test_single_page_sequences(self, nq, nkv, hd, q_lens, kv_lens, width):
    self._assert_matches(
        configs.PrefillCase(
            nq,
            nkv,
            hd,
            q_lens,
            kv_lens,
            num_pages=32,
            table_width=width,
            unused_page=-1,
        )
    )

  @parameterized.named_parameters(
      ("single_seq", 32, 4, 128, 256, 1500, 24, {}),
      ("ragged", 16, 2, 128, (200, 56, 256), (700, 56, 2048), 21, {}),
      (
          "async_kv",
          16,
          1,
          128,
          (96, 160),
          (1000, 160),
          24,
          dict(async_kv=True),
      ),
  )
  def test_padded_page_table(self, nq, nkv, hd, q_lens, kv_lens, width, kwargs):
    # Serving stacks size the table for the maximum model length and pad the
    # unused entries with -1.
    self._assert_matches(
        configs.PrefillCase(
            nq,
            nkv,
            hd,
            q_lens,
            kv_lens,
            num_pages=160,
            table_width=width,
            unused_page=-1,
        ),
        max_rows_per_group=1024,
        **kwargs,
    )

  def test_default_plan_picks_16_pages_per_block(self):
    case = configs.PrefillCase(32, 4, 128, 256, 4096, num_pages=64)
    plan = champion.make_plan(
        (case.num_tokens, case.num_q_heads, case.head_dim),
        (2, case.num_kv_heads, case.num_pages, case.page_size, case.head_dim),
        case.num_seqs * case.pages_per_seq,
        case.num_seqs,
    )
    self.assertEqual(plan.pages_per_block, 16)
    self._assert_matches(case)

  @parameterized.named_parameters(
      ("sync", 32, 4, 128, 256, 3000, {}),
      ("async_kv", 32, 4, 128, 256, 3000, dict(async_kv=True)),
      ("hd256_ragged", 16, 2, 256, (128, 200), (2500, 4096), {}),
  )
  def test_16_pages_per_block(self, nq, nkv, hd, q_lens, kv_lens, kwargs):
    self._assert_matches(
        configs.PrefillCase(nq, nkv, hd, q_lens, kv_lens, num_pages=80),
        pages_per_block=16,
        **kwargs,
    )

  @parameterized.parameters(1, 2, 7, 16, 24, 48, 136, 256)
  def test_page_sizes(self, page_size):
    # Two sequences whose page count is not a multiple of pages_per_block, so
    # the page table is padded inside the kernel.
    self._assert_matches(
        configs.PrefillCase(
            16,
            2,
            128,
            (100, 37),
            (300, 37),
            page_size=page_size,
            num_pages=400 if page_size == 1 else 200,
        ),
        max_rows_per_group=1024,
    )

  @parameterized.named_parameters(
      ("ragged_hd128", 16, 2, 128, (2, 9, 2, 9), (8, 15, 8, 15), {}),
      ("single_seq_hd128", 16, 2, 128, 16, 21, {}),
      (
          "ragged_hd256_ppb2",
          16,
          2,
          256,
          (2, 9, 2, 9),
          (8, 15, 8, 15),
          dict(pages_per_block=2),
      ),
  )
  def test_sublane_unaligned_page_size_small_tables(
      self, nq, nkv, hd, q_lens, kv_lens, kwargs
  ):
    self._assert_matches(
        configs.PrefillCase(
            nq, nkv, hd, q_lens, kv_lens, page_size=7, num_pages=64
        ),
        **kwargs,
    )

  @parameterized.named_parameters(
      ("4mib_hd128_even", 32, 32, 128, 256, 256, 256, 8),
      ("4mib_hd256_even", 16, 16, 256, 256, 256, 256, 8),
      ("4mib_hd128_odd", 32, 32, 128, 512, 512, 256, 8),
      ("2mib_multi_group", 32, 32, 128, 512, 512, 128, 16),
  )
  def test_large_pages_and_multi_group_scatter(
      self, nq, nkv, hd, q_len, kv_len, page_size, num_pages
  ):
    self._assert_matches(
        configs.PrefillCase(
            nq, nkv, hd, q_len, kv_len, page_size=page_size, num_pages=num_pages
        )
    )

  @parameterized.named_parameters(
      ("single_seq", 128, 1, 128, 1025, 2048),
      ("ragged", 64, 2, 256, (512, 513), (2048, 2048)),
  )
  def test_odd_token_counts(self, nq, nkv, hd, q_lens, kv_lens):
    self._assert_matches(
        configs.PrefillCase(nq, nkv, hd, q_lens, kv_lens, num_pages=64)
    )

  def test_single_page_cache(self):
    self._assert_matches(
        configs.PrefillCase(16, 2, 128, 24, 100, page_size=128, num_pages=1)
    )

  def test_schedule_positional_and_keyword(self):
    case = configs.PrefillCase(16, 2, 128, (96, 40), (300, 160), num_pages=16)
    inputs = configs.make_inputs(case)
    sm_scale = case.head_dim**-0.5
    cache0 = champion.place_kv_cache(
        champion.kv_cache_from_5d(inputs.kv_cache)
    )
    sched = rpa_prefill.rpa_prefill_schedule(
        inputs.q,
        cache0,
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
    )
    ref_out, ref_cache = baseline.reference(inputs, sm_scale)
    out_pos, cache_pos = champion.rpa_prefill_jax_k(
        inputs.q,
        inputs.k,
        inputs.v,
        champion.place_kv_cache(champion.kv_cache_from_5d(inputs.kv_cache)),
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
        sched,
        sm_scale=sm_scale,
    )
    out_kw, cache_kw = champion.rpa_prefill_jax_k(
        inputs.q,
        inputs.k,
        inputs.v,
        champion.place_kv_cache(champion.kv_cache_from_5d(inputs.kv_cache)),
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
        schedule=sched,
        sm_scale=sm_scale,
    )
    for out, cache in ((out_pos, cache_pos), (out_kw, cache_kw)):
      np.testing.assert_allclose(
          np.asarray(out, np.float32),
          np.asarray(ref_out, np.float32),
          atol=2e-2,
          rtol=2e-2,
      )
      np.testing.assert_array_equal(
          np.asarray(champion.kv_cache_to_5d(cache)), np.asarray(ref_cache)
      )

  def test_long_prefill_heuristics(self):
    # q_per_kv <= 8 and num_tokens >= 1024: pages_per_block=4.
    case = configs.PrefillCase(16, 2, 128, 1024, 2048, num_pages=32)
    plan = champion.make_plan(
        (case.num_tokens, case.num_q_heads, case.head_dim),
        (2, case.num_kv_heads, case.num_pages, case.page_size, case.head_dim),
        case.num_seqs * case.pages_per_seq,
        case.num_seqs,
    )
    self.assertEqual(plan.pages_per_block, 4)
    self._assert_matches(case, async_kv=False)
    self._assert_matches(case, async_kv=True)

    # q_per_kv >= 64, single sequence, num_tokens == pages_per_seq * page_size.
    case_gqa64 = configs.PrefillCase(64, 1, 128, 1024, 1024, num_pages=16)
    plan_gqa64 = champion.make_plan(
        (case_gqa64.num_tokens, case_gqa64.num_q_heads, case_gqa64.head_dim),
        (
            2,
            case_gqa64.num_kv_heads,
            case_gqa64.num_pages,
            case_gqa64.page_size,
            case_gqa64.head_dim,
        ),
        case_gqa64.num_seqs * case_gqa64.pages_per_seq,
        case_gqa64.num_seqs,
    )
    self.assertEqual(plan_gqa64.pages_per_block, 4)
    self._assert_matches(case_gqa64)

  def test_kv_loop_hints_override(self):
    case = configs.PrefillCase(16, 2, 128, 128, 1024, num_pages=16)
    inputs = configs.make_inputs(case)
    cache = champion.place_kv_cache(
        champion.kv_cache_from_5d(inputs.kv_cache)
    )
    args = (
        inputs.q,
        inputs.k,
        inputs.v,
        cache,
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
    )

    def levels_lines(**kwargs):
      hlo = (
          champion._jitted_rpa_prefill(False, cache.sharding, **kwargs)
          .lower(*args)
          .as_text()
      )
      return [
          l
          for l in hlo.splitlines()
          if "xla_while_loop_async_pipelining_levels" in l
      ]

    default_lines = levels_lines()
    self.assertNotEmpty(default_lines)
    for line in default_lines:
      self.assertIn("stablehlo.while", line)
      self.assertIn('xla_while_loop_async_pipelining_levels = "0"', line)

    # Without the hint, `buffering_level` sets the unroll factor instead.
    hints = champion.PipelinerOptions()
    for line in levels_lines(kv_loop_hints=hints):
      self.assertNotIn('xla_while_loop_async_pipelining_levels = "0"', line)
    self._assert_matches(case, kv_loop_hints=hints)

  @parameterized.named_parameters(
      ("sync_single", (128,), (300,), {}),
      ("sync_ragged", (96, 40), (300, 150), {}),
      ("async_ragged", (96, 40), (300, 150), dict(async_kv=True)),
  )
  def test_nan_poisoned_stale_kv_slots(self, q_lens, kv_lens, kwargs):
    case = configs.PrefillCase(
        16,
        2,
        128,
        q_lens,
        kv_lens,
        num_pages=16,
        table_width=4,
        unused_page=-1,
        stale_value=float("nan"),
    )
    sm_scale = case.head_dim**-0.5
    out, cache, inputs = _run(case, sm_scale, **kwargs)
    self.assertTrue(np.isfinite(np.asarray(out, np.float32)).all())
    ref_out, ref_cache = baseline.reference(inputs, sm_scale)
    np.testing.assert_allclose(
        np.asarray(out, np.float32),
        np.asarray(ref_out, np.float32),
        atol=2e-2,
        rtol=2e-2,
    )
    np.testing.assert_array_equal(np.asarray(cache), np.asarray(ref_cache))

  def test_cache_sharding_and_traced_call(self):
    case = configs.PrefillCase(16, 2, 128, 64, 256, num_pages=8)
    inputs = configs.make_inputs(case)
    sm_scale = case.head_dim**-0.5
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[-1])
    placed = champion.place_kv_cache(
        champion.kv_cache_from_5d(inputs.kv_cache), sharding
    )
    self.assertEqual(placed.sharding, sharding)

    @jax.jit
    def wrapped(q, k, v, cache, kv_lens, page_indices, cu_q_lens, dist):
      return champion.rpa_prefill_jax_k(
          q,
          k,
          v,
          cache,
          kv_lens,
          page_indices,
          cu_q_lens,
          dist,
          sm_scale=sm_scale,
      )

    out, new_cache = wrapped(
        inputs.q,
        inputs.k,
        inputs.v,
        placed,
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
    )
    ref_out, ref_cache = baseline.reference(inputs, sm_scale)
    np.testing.assert_allclose(
        np.asarray(out, np.float32),
        np.asarray(ref_out, np.float32),
        atol=2e-2,
        rtol=2e-2,
    )
    np.testing.assert_array_equal(
        np.asarray(champion.kv_cache_to_5d(new_cache)),
        np.asarray(ref_cache),
    )

  def test_fewer_sequences_than_capacity(self):
    case = configs.PrefillCase(16, 2, 128, (128, 128, 128), (512, 256, 300))
    inputs = configs.make_inputs(case)
    # Only the first two sequences are live; the third's tokens are padding.
    inputs = dataclasses.replace(
        inputs, distribution=jnp.asarray([0, 0, 2], jnp.int32)
    )
    cache = champion.place_kv_cache(
        champion.kv_cache_from_5d(inputs.kv_cache)
    )
    out, cache = champion.rpa_prefill_jax_k(
        inputs.q,
        inputs.k,
        inputs.v,
        cache,
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
        sm_scale=0.1,
    )
    ref_out, ref_cache = baseline.reference(inputs, 0.1)
    np.testing.assert_allclose(
        np.asarray(out[:256], np.float32),
        np.asarray(ref_out[:256], np.float32),
        atol=2e-2,
        rtol=2e-2,
    )
    np.testing.assert_array_equal(
        np.asarray(champion.kv_cache_to_5d(cache)), np.asarray(ref_cache)
    )

  @parameterized.parameters(1, 2, 4)
  def test_block_and_row_group_sizes(self, pages_per_block):
    self._assert_matches(
        configs.PrefillCase(32, 4, 128, 256, 1500, num_pages=64),
        0.1,
        pages_per_block=pages_per_block,
        max_rows_per_group=512,
    )

  @parameterized.named_parameters(
      ("f32", 128, jnp.float32, jnp.float32),
      ("f16", 128, jnp.float16, jnp.float16),
      ("f32_cache", 128, jnp.bfloat16, jnp.float32),
      ("int8_cache", 128, jnp.bfloat16, jnp.int8),
  )
  def test_rejects_unsupported_cache(self, page_size, dtype, cache_dtype):
    case = configs.PrefillCase(
        16, 2, 128, 16, 16, page_size=page_size, num_pages=32, dtype=dtype
    )
    inputs = configs.make_inputs(case)
    cache = configs.pack_kv_cache_5d(inputs.kv_cache.astype(cache_dtype))
    with self.assertRaisesRegex(ValueError, "must"):
      champion.rpa_prefill_jax_k(
          inputs.q,
          inputs.k,
          inputs.v,
          champion.kv_cache_from_5d(cache, case.num_kv_heads),
          inputs.kv_lens,
          inputs.page_indices,
          inputs.cu_q_lens,
          inputs.distribution,
      )

  def test_check_dtypes(self):
    bf16 = jnp.zeros((8, 128), jnp.bfloat16)
    fp8 = bf16.astype(jnp.float8_e4m3fn)
    champion.check_dtypes(bf16, bf16, bf16, bf16)
    champion.check_dtypes(bf16, fp8, fp8, fp8)
    with self.assertRaisesRegex(ValueError, "kv_cache"):
      champion.check_dtypes(bf16, bf16, bf16, bf16.astype(jnp.float32))
    with self.assertRaisesRegex(ValueError, "bfloat16"):
      champion.check_dtypes(bf16.astype(jnp.float16), bf16, bf16, bf16)

  @parameterized.named_parameters(
      # New keys and values in a dtype other than the cache's.
      ("k_v_bf16_cache_fp8", "bf16", "bf16", "bf16", "fp8"),
      ("v_mismatch", "bf16", "fp8", "bf16", "fp8"),
      ("fp8_q", "fp8", "fp8", "fp8", "fp8"),
      # Other 8 bit formats.
      ("e5m2", "bf16", "e5m2", "e5m2", "e5m2"),
      ("int8", "bf16", "int8", "int8", "int8"),
  )
  def test_check_dtypes_rejects(self, q, k, v, kv_cache):
    dtypes = dict(
        bf16=jnp.bfloat16,
        fp8=jnp.float8_e4m3fn,
        e5m2=jnp.float8_e5m2,
        int8=jnp.int8,
    )
    args = [jnp.zeros((8, 128), dtypes[d]) for d in (q, k, v, kv_cache)]
    with self.assertRaisesRegex(ValueError, "float8_e4m3fn"):
      champion.check_dtypes(*args)

  def test_rejects_ambiguous_or_mismatched_fp8_cache(self):
    head_major = jnp.zeros((2, 3, 4, 16, 128), jnp.float8_e4m3fn)
    pallas = champion.kv_cache_to_5d(head_major)
    # Two words hold 3 or 4 heads.
    with self.assertRaisesRegex(ValueError, "num_kv_heads is required"):
      champion.kv_cache_from_5d(pallas)
    with self.assertRaisesRegex(ValueError, "does not hold"):
      champion.kv_cache_from_5d(pallas, 5)
    # A cache with more KV heads than the new keys.
    case = configs.PrefillCase(
        12, 3, 128, 16, 16, num_pages=4, kv_dtype=jnp.float8_e4m3fn
    )
    inputs = configs.make_inputs(case)
    with self.assertRaisesRegex(ValueError, "KV heads"):
      champion.rpa_prefill_jax_k(
          inputs.q,
          inputs.k,
          inputs.v,
          champion.kv_cache_from_5d(inputs.kv_cache, 4),
          inputs.kv_lens,
          inputs.page_indices,
          inputs.cu_q_lens,
          inputs.distribution,
      )

  def test_rejects_non_positive_sliding_window(self):
    case = configs.PrefillCase(16, 2, 128, 16, 16, num_pages=4)
    inputs = configs.make_inputs(case)
    with self.assertRaisesRegex(ValueError, "sliding_window"):
      champion.rpa_prefill_jax_k(
          inputs.q,
          inputs.k,
          inputs.v,
          champion.kv_cache_from_5d(inputs.kv_cache),
          inputs.kv_lens,
          inputs.page_indices,
          inputs.cu_q_lens,
          inputs.distribution,
          sliding_window=0,
      )

  @parameterized.named_parameters(_model_case_params())
  def test_model_shapes_fp8(self, shape_name, case_name):
    self._assert_matches_production(configs.model_case(shape_name, case_name))

  @parameterized.named_parameters(
      # Production picks chunks from the 16 sequence slots, not the live ones.
      ("qwen3_vl_8b_prod_1k", "qwen3_vl_8b_prod_1k", 64),
      ("qwen3_vl_8b_prod_4k_warmup", "qwen3_vl_8b_prod_4k_warmup", 256),
  )
  def test_production_cases(self, name, tokens_per_chunk):
    batch = configs.PRODUCTION_CASES[name]
    case = configs.production_case(name)
    plan = champion.make_plan(
        (batch.padded_tokens, case.num_q_heads, case.head_dim),
        (2, case.num_kv_heads, case.num_pages, case.page_size, case.head_dim),
        batch.max_num_seqs * batch.table_width,
        batch.max_num_seqs,
    )
    self.assertEqual(plan.tokens_per_chunk, tokens_per_chunk)
    self.assertEqual(plan.pages_per_block, 16)
    self.assertTrue(plan.async_kv)
    self.assertTrue(plan.chunk_outer)
    self._assert_matches_production(case)
    # NaN in the padding rows of q, k and v and in stale cache slots must not
    # reach the live outputs or the cache.
    self._assert_ignores_stale_values(dataclasses.replace(case, unused_page=-1))

  @parameterized.named_parameters(
      dict(
          testcase_name=f"_{shape}_{name}",
          shape=shape,
          q_lens=q_lens,
          kv_lens=kv_lens,
      )
      for shape, (name, q_lens, kv_lens) in itertools.product(
          ("gemma4_26b_sliding", "qwen35_35b"),
          (
              # Prompts of about the window's length, and much longer.
              ("prompt_w", 1024, 1024),
              ("prompt_w_minus_1", 1023, 1023),
              ("prompt_w_plus_1", 1025, 1025),
              ("prompt_3w_plus_5", 3077, 3077),
              # Chunks after context inside the window, ending at its edge,
              # crossing it, starting at it, and far past it.
              ("chunk_inside", 256, 768),
              ("chunk_to_edge", 256, 1024),
              ("chunk_across", 256, 1156),
              ("chunk_at_edge", 512, 1536),
              ("chunk_outside", 256, 6000),
              ("long_chunk_across", 2000, 2900),
              ("ragged", (1025, 256, 100, 600), (1025, 1300, 5000, 1700)),
          ),
      )
  )
  def test_sliding_window_edges(self, shape, q_lens, kv_lens):
    # Window 1024 on both shapes; Qwen3.5 has no window of its own.
    case = dataclasses.replace(
        configs.model_case(shape, "prompt_2k"),
        q_lens=q_lens,
        kv_lens=kv_lens,
        sliding_window=1024,
        num_pages=64,
    )
    self._assert_matches_production(case)

  @parameterized.named_parameters(
      # make_plan picks async_kv for these chunks (at least 64 tokens), so the
      # synchronous cases pass async_kv=False explicitly.
      ("w1", 1, {}),
      ("w7_sync", 7, dict(async_kv=False)),
      ("w7_async", 7, dict(async_kv=True)),
      ("w100_sync", 100, dict(async_kv=False)),
      ("w100_async", 100, dict(async_kv=True)),
      ("w256_sync_ppb1", 256, dict(async_kv=False, pages_per_block=1)),
      ("w256_ppb1", 256, dict(pages_per_block=1)),
      ("w300_sync_ppb2", 300, dict(async_kv=False, pages_per_block=2)),
      ("w300_async_ppb2", 300, dict(async_kv=True, pages_per_block=2)),
      ("w2048_sync", 2048, dict(async_kv=False)),
      ("w2048", 2048, {}),
      ("w5000", 5000, {}),
  )
  def test_sliding_window_sizes_bf16(self, window, kwargs):
    # bf16 cache, page size 128: the window does not depend on fp8.
    case = configs.PrefillCase(
        16,
        2,
        128,
        (300, 64, 777, 128),
        (300, 1900, 1500, 4000),
        num_pages=100,
        sliding_window=window,
    )
    self._assert_matches_production(case, max_rows_per_group=1024, **kwargs)
    self._assert_ignores_stale_values(case, max_rows_per_group=1024, **kwargs)

  @parameterized.named_parameters(
      ("single_seq_sync", 256, 3000, dict(async_kv=False)),
      ("single_seq_async", 256, 3000, dict(async_kv=True)),
      ("ragged_sync", (128, 300, 64), (2000, 300, 3000), dict(async_kv=False)),
      ("ragged_async", (128, 300, 64), (2000, 300, 3000), dict(async_kv=True)),
  )
  def test_sliding_window_stale_values_fp8(self, q_lens, kv_lens, kwargs):
    case = configs.PrefillCase(
        16,
        2,
        256,
        q_lens,
        kv_lens,
        page_size=256,
        num_pages=40,
        table_width=16,
        unused_page=-1,
        kv_dtype=jnp.float8_e4m3fn,
        sliding_window=700,
        k_scale=0.75,
        v_scale=1.25,
    )
    self._assert_ignores_stale_values(case, **kwargs)

  @parameterized.named_parameters(
      ("sync_single", (128,), (300,), {}),
      ("sync_ragged", (96, 40), (300, 150), {}),
      ("async_ragged", (96, 40), (300, 150), dict(async_kv=True)),
  )
  def test_stale_kv_slots_fp8(self, q_lens, kv_lens, kwargs):
    case = configs.PrefillCase(
        16,
        1,
        128,
        q_lens,
        kv_lens,
        num_pages=16,
        table_width=4,
        unused_page=-1,
        kv_dtype=jnp.float8_e4m3fn,
        k_scale=0.75,
        v_scale=1.25,
    )
    self._assert_ignores_stale_values(case, **kwargs)

  @parameterized.named_parameters(
      # Unset scales, as when serving passes none.
      ("no_scales", dict(k_scale=None, v_scale=None)),
      ("unit_scales", dict(k_scale=1.0, v_scale=1.0)),
      # Keys and values that saturate e4m3's range of +-448. Scores reach the
      # hundreds here: folding the score scale into a bf16 q instead of
      # scaling the f32 scores made the error 15x production's.
      ("near_range", dict(kv_amplitude=80.0)),
      # Quantized q, inside e4m3's range and clipped to it.
      ("q_scale", dict(q_scale=0.02)),
      ("q_scale_clipped", dict(q_scale=0.005)),
      ("q_scale_window", dict(q_scale=0.02, sliding_window=300)),
      # Small pages, and an odd KV head count with half a padding word.
      ("page_size_16", dict(page_size=16, num_pages=600)),
      ("three_kv_heads", dict(num_q_heads=12, num_kv_heads=3)),
  )
  def test_fp8_options(self, fields):
    case = dataclasses.replace(
        configs.model_case("qwen35_35b", "ragged_4"),
        q_lens=(256, 100, 384, 40),
        kv_lens=(2048, 1000, 3000, 40),
        num_pages=40,
    )
    for hd in (128, 256):
      with self.subTest(head_dim=hd):
        self._assert_matches_production(
            dataclasses.replace(case, head_dim=hd, **fields)
        )

  def _plan(self, case: configs.PrefillCase) -> champion.RpaPrefillPlan:
    """make_plan's default plan for `case`, as rpa_prefill_jax_k picks it."""
    num_slots = (
        case.num_seqs if case.max_num_seqs is None else case.max_num_seqs
    )
    rows = case.num_tokens if case.padded_tokens is None else case.padded_tokens
    return champion.make_plan(
        (rows, case.num_q_heads, case.head_dim),
        (2, case.num_kv_heads, case.num_pages, case.page_size, case.head_dim),
        num_slots * case.pages_per_seq,
        num_slots,
        sliding_window=case.sliding_window,
    )

  @parameterized.named_parameters(
      ("bf16", {}),
      (
          "fp8",
          dict(kv_dtype=jnp.float8_e4m3fn, k_scale=0.75, v_scale=1.25),
      ),
  )
  def test_sliding_window_short_chunks(self, fields):
    # Chunks under 64 tokens: make_plan keeps the synchronous KV loop, whose
    # partially masked left edge blocks run before the unmasked blocks.
    case = configs.PrefillCase(
        16,
        2,
        128,
        (32, 24, 16),
        (2000, 300, 3000),
        page_size=128,
        num_pages=60,
        unused_page=-1,
        sliding_window=700,
        **fields,
    )
    self.assertFalse(self._plan(case).async_kv)
    self._assert_matches_production(case)
    self._assert_ignores_stale_values(case)

  @parameterized.named_parameters(
      # One sequence: q is quantized once before the loop (chunk_outer False).
      ("single_seq", 256, 2048, False, None),
      ("single_seq_window", 256, 2048, False, 300),
      # 1024 tokens over four slots: 256 token chunks, so the chunk loop takes
      # the power of two cascade (tokens per chunk a multiple of 16).
      (
          "pow2_chunks",
          (256, 100, 384, 284),
          (2048, 1000, 3000, 284),
          True,
          None,
      ),
      (
          "pow2_chunks_window",
          (256, 100, 384, 284),
          (2048, 1000, 3000, 284),
          True,
          300,
      ),
  )
  def test_q_scale_paths(self, q_lens, kv_lens, chunk_outer, window):
    case = dataclasses.replace(
        configs.model_case("qwen35_35b", "ragged_4"),
        q_lens=q_lens,
        kv_lens=kv_lens,
        num_pages=40,
        q_scale=0.02,
        sliding_window=window,
    )
    for hd in (128, 256):
      with self.subTest(head_dim=hd):
        hd_case = dataclasses.replace(case, head_dim=hd)
        plan = self._plan(hd_case)
        self.assertEqual(plan.chunk_outer, chunk_outer)
        if chunk_outer:
          self.assertEqual(plan.tokens_per_chunk % 16, 0)
        self._assert_matches_production(hd_case)

  def test_q_scale_window_single_seq_bf16_rounding(self):
    # plain JAX's error is slightly above production's here (0.028 against 0.025,
    # max abs reference 1.29): plain JAX rounds the softmax weights to bf16 before
    # the PV dot, RPA v3 keeps them f32. Within the reference tolerance.
    self._assert_matches_production(
        dataclasses.replace(
            configs.model_case("qwen35_35b", "ragged_4"),
            q_lens=300,
            kv_lens=2048,
            num_pages=40,
            q_scale=0.02,
            sliding_window=300,
        )
    )

  @parameterized.named_parameters(
      ("nkv1", 1, 1), ("nkv2", 2, 1), ("nkv3", 3, 2), ("nkv8", 8, 4)
  )
  def test_fp8_layout_round_trip(self, nkv, expected_words):
    head_major = jnp.asarray(
        np.random.default_rng(nkv).standard_normal((2, nkv, 5, 16, 128)),
        jnp.float8_e4m3fn,
    )
    pallas = champion.kv_cache_to_5d(head_major)
    self.assertEqual(pallas.shape, (5, 16, expected_words, 4, 128))
    # Each word holds k0, v0, k1, v1 of two heads; padding is zero.
    flat = np.asarray(pallas).reshape(5, 16, 4 * expected_words, 128)
    np.testing.assert_array_equal(
        _bits(flat[3, 7, 2 * (nkv - 1)]), _bits(head_major[0, nkv - 1, 3, 7])
    )
    np.testing.assert_array_equal(
        _bits(flat[3, 7, 2 * (nkv - 1) + 1]),
        _bits(head_major[1, nkv - 1, 3, 7]),
    )
    self.assertFalse(_bits(flat[:, :, 2 * nkv :]).any())
    np.testing.assert_array_equal(
        _bits(champion.kv_cache_from_5d(pallas, nkv)), _bits(head_major)
    )
    # The test inputs pack the same way.
    np.testing.assert_array_equal(
        _bits(configs.pack_kv_cache_5d(head_major.transpose(2, 3, 1, 0, 4))),
        _bits(pallas),
    )

  def test_window_plan_gathers_fewer_pages(self):
    plan = champion.make_plan((256, 16, 256), (2, 8, 100, 256, 256), 64, 1)
    self.assertEqual(plan.gather_pages, plan.page_table_len)
    self.assertEqual(plan.pages_per_block, 8)
    windowed = dataclasses.replace(plan, sliding_window=1024)
    # The window's 1023 earlier keys and the 256 new tokens span
    # ceil(1279 / 256) = 5 pages, plus 1 for a start partway into a page: 6
    # pages, rounded up to whole blocks of 8.
    self.assertEqual(windowed.gather_pages, 8)

  def test_window_plan_caps_chunks_and_prefetches(self):
    shape = ((8192, 16, 256), (2, 8, 40, 256, 256), 32, 1)
    plan = champion.make_plan(*shape)
    self.assertEqual(plan.tokens_per_chunk, 2048)
    windowed = champion.make_plan(*shape, sliding_window=1024)
    self.assertEqual(windowed.sliding_window, 1024)
    self.assertEqual(windowed.tokens_per_chunk, 1024)
    self.assertTrue(windowed.async_kv)
    # Short sequences prefetch too, which they do not without a window.
    short = ((3072, 16, 256), (2, 8, 40, 256, 256), 24, 2)
    self.assertFalse(champion.make_plan(*short).async_kv)
    self.assertTrue(champion.make_plan(*short, sliding_window=1024).async_kv)

  def test_make_plan_validates_shapes(self):
    with self.assertRaisesRegex(ValueError, "head_dim"):
      champion.make_plan((16, 16, 128), (2, 2, 32, 128, 256), 16, 1)
    with self.assertRaisesRegex(ValueError, "head_dim"):
      champion.make_plan((16, 16, 64), (2, 2, 32, 128, 64), 16, 1)
    with self.assertRaisesRegex(ValueError, "num_q_heads"):
      champion.make_plan((16, 15, 128), (2, 4, 32, 128, 128), 16, 1)
    with self.assertRaisesRegex(ValueError, "num_page_indices"):
      champion.make_plan((16, 16, 128), (2, 2, 32, 128, 128), 15, 4)

  def test_smaller_chunk_and_odd_token_plan(self):
    self.assertEqual(champion._smaller_chunk(1024), 512)
    self.assertEqual(champion._smaller_chunk(1025), 1024)
    self.assertEqual(champion._smaller_chunk(513), 512)
    plan = champion.make_plan((1025, 128, 128), (2, 1, 32, 128, 128), 16, 1)
    self.assertLessEqual(plan.rows_per_group, 4096)
    self.assertEqual(plan.tokens_per_chunk, 32)

  def test_update_page_groups(self):
    self.assertEqual(champion.update_page_groups(3, 2), [(0, 2), (1, 2)])
    self.assertEqual(
        champion.update_page_groups(5, 2), [(0, 2), (2, 2), (3, 2)]
    )
    self.assertEqual(
        champion.update_page_groups(9, 4), [(0, 3), (3, 3), (6, 3)]
    )
    self.assertEqual(
        champion.update_page_groups(10, 4), [(0, 4), (4, 4), (8, 2)]
    )
    for num_pages in range(2, 20):
      for max_group in (2, 3, 4, 8):
        groups = champion.update_page_groups(num_pages, max_group)
        covered = set()
        for first, count in groups:
          self.assertGreaterEqual(count, 2)
          self.assertLessEqual(count, max_group)
          self.assertGreaterEqual(first, 0)
          self.assertLessEqual(first + count, num_pages)
          covered.update(range(first, first + count))
        self.assertEqual(covered, set(range(num_pages)))

  def test_smem_for_loop(self):
    def kernel(table: jax.Array, n: jax.Array) -> jax.Array:
      table = champion._jax_k_color(jnp.maximum(table, 0), 'smem', is_output=False)

      def body(i, acc):
        return acc + champion.smem_scalar(table, i)

      return champion.smem_for_loop(1, n[0], jnp.int32(0), body)

    table = jnp.arange(8, dtype=jnp.int32) * 3
    n = jnp.array([6], dtype=jnp.int32)
    self.assertEqual(int(jax.jit(kernel)(table, n)), sum(range(3, 18, 3)))
    hlo = jax.jit(kernel).lower(table, n).as_text()
    self.assertIn("stablehlo.while", hlo)
    # The scalar slice inside the loop body is colored, not just tagged.
    self.assertEqual(hlo.count("xla_color_next_input_smem"), 2)

  def test_num_update_pages_covers_page_crossing_chunks(self):
    # Four 16 token chunks starting 8 tokens into a page touch 8 pages.
    plan = champion.make_plan((64, 16, 128), (2, 2, 64, 128, 128), 8, 4)
    self.assertGreaterEqual(plan.num_update_pages, 8)
    # Never more pages than the page tables hold.
    plan = champion.make_plan((64, 16, 128), (2, 2, 64, 128, 128), 4, 4)
    self.assertEqual(plan.num_update_pages, 4)

  def test_page_table_len_is_at_least_two(self):
    plan = champion.make_plan((24, 16, 128), (2, 2, 32, 128, 128), 1, 1)
    self.assertEqual((plan.pages_per_seq, plan.pages_per_block), (1, 1))
    self.assertEqual(plan.page_table_len, 2)
    plan = champion.make_plan((24, 16, 128), (2, 2, 32, 128, 128), 38, 2)
    self.assertEqual((plan.pages_per_seq, plan.pages_per_block), (19, 8))
    self.assertEqual(plan.page_table_len, 24)

  def test_layout_round_trip(self):
    cache = jnp.arange(4 * 8 * 3 * 2 * 128).reshape(4, 8, 3, 2, 128)
    head_major = champion.kv_cache_from_5d(cache)
    self.assertEqual(head_major.shape, (2, 3, 4, 8, 128))
    np.testing.assert_array_equal(head_major[1, 2, 3, 5], cache[3, 5, 2, 1])
    np.testing.assert_array_equal(
        champion.kv_cache_to_5d(head_major), cache
    )

  def test_page_major_plan_validation(self):
    with self.assertRaisesRegex(ValueError, "num_kv_heads is required"):
      champion_page_major.make_page_major_plan(
          (16, 4, 128), (4, 16, 1, 4, 128), 4, 1
      )
    with self.assertRaisesRegex(ValueError, "does not hold"):
      champion_page_major.make_page_major_plan(
          (16, 8, 128), (4, 16, 1, 4, 128), 4, 1, num_kv_heads=4
      )

  def test_page_major_and_mixed_distribution_wrapper(self):
    # Standard 5D page_major (bf16, odd page_size=7, 1 head and multi head fp8,
    # sliding window, and explicit schedule) plus mixed distribution
    # [decode_end, decode_end, mixed_end] via champion_page_major.
    bf16_case = configs.PrefillCase(
        16, 2, 128, (96, 40), (300, 160), num_pages=16, page_major=True
    )
    self._assert_matches(bf16_case)
    odd_ps_case = configs.PrefillCase(
        16, 2, 128, (9, 5), (21, 12), page_size=7, num_pages=16, page_major=True
    )
    self._assert_matches(odd_ps_case)
    for shape in ("qwen35_397b_tp8", "qwen35_35b", "gemma4_26b_sliding"):
      self._assert_matches_production(
          configs.model_case(shape, "two_prompts", page_major=True)
      )
    odd_kvh_case = dataclasses.replace(
        configs.model_case("qwen35_35b", "ragged_4", page_major=True),
        num_q_heads=12,
        num_kv_heads=3,
        q_lens=(128, 64),
        kv_lens=(512, 300),
        num_pages=16,
    )
    odd_inputs = configs.make_inputs(odd_kvh_case)
    pm_sched = champion_page_major.rpa_prefill_page_major_schedule(
        odd_inputs.q,
        odd_inputs.kv_cache,
        odd_inputs.kv_lens,
        odd_inputs.page_indices,
        odd_inputs.cu_q_lens,
        odd_inputs.distribution,
        num_kv_heads=3,
    )
    self._assert_matches_production(odd_kvh_case, schedule=pm_sched)

    mixed_case = dataclasses.replace(
        configs.model_case("qwen35_397b_tp8", "ragged_4"),
        q_lens=(1, 1, 97, 45),
        kv_lens=(260, 515, 301, 145),
        padded_tokens=160,
        num_pages=24,
    )
    inputs = configs.make_inputs(mixed_case)
    sm_scale = mixed_case.head_dim**-0.5
    # Simulate decode having already populated tokens [0, 2) and their KV slots;
    # prefill runs only sequences [2, 4).
    dist = jnp.asarray([2, 2, 4], jnp.int32)
    sentinel_q = inputs.q.at[:2].set(jnp.bfloat16(7.5))
    tail_inputs = configs.PrefillInputs(
        q=inputs.q[2:144],
        k=inputs.k[2:144],
        v=inputs.v[2:144],
        kv_cache=inputs.kv_cache,
        kv_lens=inputs.kv_lens[2:],
        page_indices=inputs.page_indices[2 * mixed_case.pages_per_seq :],
        cu_q_lens=inputs.cu_q_lens[2:] - 2,
        distribution=jnp.asarray([0, 0, 2], jnp.int32),
    )
    ref_out, ref_cache = baseline.reference(
        tail_inputs, sm_scale, **mixed_case.kernel_options()
    )

    init_cache = inputs.kv_cache.copy()

    @jax.jit(donate_argnums=(3,))
    def run_mixed(q, k, v, c, kv_lens, page_indices, cu_q_lens, d):
      return champion_page_major.ragged_paged_attention_prefill_jax_k(
          q,
          k,
          v,
          c,
          kv_lens,
          page_indices,
          cu_q_lens,
          d,
          sm_scale=sm_scale,
          **mixed_case.kernel_options(),
      )

    out, updated = run_mixed(
        sentinel_q,
        inputs.k,
        inputs.v,
        init_cache,
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        dist,
    )
    np.testing.assert_array_equal(_bits(out[:2]), _bits(sentinel_q[:2]))
    np.testing.assert_array_equal(_bits(out[144:]), _bits(sentinel_q[144:]))
    np.testing.assert_allclose(
        np.asarray(out[2:144], np.float32),
        np.asarray(ref_out, np.float32),
        atol=3e-2,
        rtol=3e-2,
    )
    np.testing.assert_array_equal(_bits(updated), _bits(ref_cache))

  def test_distribution_decode_prefix_consistency(self):
    # Head major `champion.update_tables` must include `[0, distribution[2])`
    # to match `_rpa_prefill_kernel` (`skip_decode_prefix=False`).
    hm_case = configs.PrefillCase(
        16, 2, 128, (1, 1, 16, 16), (17, 17, 32, 32), num_pages=16
    )
    hm_inputs = configs.make_inputs(hm_case)
    dist = jnp.asarray([2, 2, 4], jnp.int32)
    hm_cache = champion.kv_cache_from_5d(hm_inputs.kv_cache)
    hm_plan = champion.make_plan(
        hm_inputs.q.shape,
        hm_cache.shape,
        hm_inputs.page_indices.shape[0],
        hm_inputs.kv_lens.shape[0],
    )
    _, _, hm_tokens = champion.update_tables(
        hm_inputs.kv_lens,
        hm_inputs.page_indices,
        hm_inputs.cu_q_lens,
        dist,
        hm_cache.shape[2],
        hm_plan,
    )
    hm_token_set = set(np.asarray(hm_tokens).tolist())
    self.assertIn(0, hm_token_set)
    self.assertIn(1, hm_token_set)

    # Page major `rpa_prefill_page_major_jax_k` skips `[0, distribution[0])` in
    # both KV writeback and attention: verify it compiles/runs cleanly on a
    # mixed distribution and that `_rpa_prefill_page_major_kernel` does not
    # default to `skip_decode_prefix=False`.
    pm_sig = champion_page_major._rpa_prefill_page_major_jax_k.__kwdefaults__
    self.assertNotIn("skip_decode_prefix", pm_sig or {})
    pm_case = dataclasses.replace(
        configs.model_case("qwen35_397b_tp8", "ragged_4"),
        q_lens=(1, 1, 97, 45),
        kv_lens=(260, 515, 301, 145),
        padded_tokens=160,
        num_pages=24,
    )
    pm_inputs = configs.make_inputs(pm_case)
    sm_scale = pm_case.head_dim**-0.5
    tail_inputs = configs.PrefillInputs(
        q=pm_inputs.q[2:144],
        k=pm_inputs.k[2:144],
        v=pm_inputs.v[2:144],
        kv_cache=pm_inputs.kv_cache,
        kv_lens=pm_inputs.kv_lens[2:],
        page_indices=pm_inputs.page_indices[2 * pm_case.pages_per_seq :],
        cu_q_lens=pm_inputs.cu_q_lens[2:] - 2,
        distribution=jnp.asarray([0, 0, 2], jnp.int32),
    )
    ref_out, ref_cache = baseline.reference(
        tail_inputs, sm_scale, **pm_case.kernel_options()
    )
    out, updated = champion_page_major.rpa_prefill_page_major_jax_k(
        pm_inputs.q,
        pm_inputs.k,
        pm_inputs.v,
        pm_inputs.kv_cache.copy(),
        pm_inputs.kv_lens,
        pm_inputs.page_indices,
        pm_inputs.cu_q_lens,
        dist,
        sm_scale=sm_scale,
        **pm_case.kernel_options(),
    )
    np.testing.assert_allclose(
        np.asarray(out[2:144], np.float32),
        np.asarray(ref_out, np.float32),
        atol=3e-2,
        rtol=3e-2,
    )
    np.testing.assert_array_equal(_bits(updated), _bits(ref_cache))

  def test_page_major_wrapper_out_dtype_handling(self):
    case = configs.PrefillCase(
        16, 2, 128, (32, 32), (64, 64), num_pages=8, page_major=True
    )
    inputs = configs.make_inputs(case)
    sm_scale = case.head_dim**-0.5
    dist = jnp.asarray([1, 1, 2], jnp.int32)
    for out_dtype, expected in (
        ("bfloat16", jnp.bfloat16),
        (jnp.float32, jnp.float32),
        ("float32", jnp.float32),
    ):
      with self.subTest(out_dtype=out_dtype):

        @jax.jit(donate_argnums=(3,))
        def run(q, k, v, c, kv_lens, page_indices, cu_q_lens, d, dt=out_dtype):
          return champion_page_major.ragged_paged_attention_prefill_jax_k(
              q,
              k,
              v,
              c,
              kv_lens,
              page_indices,
              cu_q_lens,
              d,
              sm_scale=sm_scale,
              out_dtype=dt,
          )

        out, _ = run(
            inputs.q,
            inputs.k,
            inputs.v,
            inputs.kv_cache.copy(),
            inputs.kv_lens,
            inputs.page_indices,
            inputs.cu_q_lens,
            dist,
        )
        self.assertEqual(out.dtype, jnp.dtype(expected))

  def test_page_major_rejects_head_major_schedule(self):
    case = configs.PrefillCase(
        16, 2, 128, (32, 32), (64, 64), num_pages=8, page_major=True
    )
    inputs = configs.make_inputs(case)
    hm_cache = champion.kv_cache_from_5d(inputs.kv_cache)
    hm_sched = champion.rpa_prefill_schedule(
        inputs.q,
        hm_cache,
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
    )
    with self.assertRaisesRegex(ValueError, "2-tuple"):
      champion_page_major.rpa_prefill_page_major_jax_k(
          inputs.q,
          inputs.k,
          inputs.v,
          inputs.kv_cache.copy(),
          inputs.kv_lens,
          inputs.page_indices,
          inputs.cu_q_lens,
          inputs.distribution,
          schedule=hm_sched,
      )

  def test_update_tables_clamps_unused_page_upper_bound(self):
    total_pages = 8
    case = configs.PrefillCase(
        16, 2, 128, (32, 32), (64, 64), num_pages=total_pages, page_major=True
    )
    inputs = configs.make_inputs(case)
    empty_dist = jnp.asarray([0, 0, 0], jnp.int32)
    oob_page_indices = jnp.full_like(inputs.page_indices, total_pages)
    pm_pages, _ = champion_page_major.rpa_prefill_page_major_schedule(
        inputs.q,
        inputs.kv_cache,
        inputs.kv_lens,
        oob_page_indices,
        inputs.cu_q_lens,
        empty_dist,
    )
    self.assertTrue(np.all(np.asarray(pm_pages) < total_pages))
    self.assertTrue(np.all(np.asarray(pm_pages) >= 0))

    hm_cache = champion.kv_cache_from_5d(inputs.kv_cache)
    hm_pages, _, _ = champion.rpa_prefill_schedule(
        inputs.q,
        hm_cache,
        inputs.kv_lens,
        oob_page_indices,
        inputs.cu_q_lens,
        empty_dist,
    )
    self.assertTrue(np.all(np.asarray(hm_pages) < total_pages))
    self.assertTrue(np.all(np.asarray(hm_pages) >= 0))

  def test_page_major_coexists_with_cross_buffer_slice_rewriter(self):
    case = configs.model_case("qwen35_397b_tp8", "ragged_4", page_major=True)
    case = dataclasses.replace(
        case, q_lens=(97, 45), kv_lens=(301, 145), num_pages=16
    )
    inputs = configs.make_inputs(case)
    sm_scale = case.head_dim**-0.5
    ref_out, ref_cache = baseline.reference(
        inputs, sm_scale, **case.kernel_options()
    )

    @jax.jit(donate_argnums=(3,))
    def run(q, k, v, c, kv_lens, page_indices, cu_q_lens, dist):
      return champion_page_major._rpa_prefill_page_major_jax_k(  # pylint: disable=protected-access
          q,
          k,
          v,
          c,
          kv_lens,
          page_indices,
          cu_q_lens,
          dist,
          sm_scale=sm_scale,
          **case.kernel_options(),
      )

    lowered = run.lower(
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.kv_cache.copy(),
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
    )
    self.assertIn("collapsed_slice_dims = [0, 1]", lowered.as_text("stablehlo"))
    out, updated = lowered.compile()(
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.kv_cache.copy(),
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
    )
    t = case.num_tokens
    np.testing.assert_allclose(
        np.asarray(out[:t], np.float32),
        np.asarray(ref_out[:t], np.float32),
        atol=3e-2,
        rtol=3e-2,
    )
    np.testing.assert_array_equal(_bits(updated), _bits(ref_cache))

  @parameterized.named_parameters(
      ("mixed_15dec_1tail_no_full_pages", (1,) * 15 + (15,), 1024),
      ("mixed_15dec_1prefill_full_pages", (1,) * 15 + (600,), 1024),
  )
  def test_page_major_preserve_false_zeros_trailing_padding(
      self, q_lens, padded_tokens
  ):
    kv_lens = tuple(300 + 37 * i for i in range(15)) + (q_lens[-1] + 256,)
    case = dataclasses.replace(
        configs.model_case("qwen35_397b_tp8", "ragged_4", page_major=True),
        q_lens=q_lens,
        kv_lens=kv_lens,
        padded_tokens=padded_tokens,
        num_pages=64,
    )
    inputs = configs.make_inputs(case)
    sm_scale = case.head_dim**-0.5
    ref_out, ref_cache = baseline.reference(
        inputs, sm_scale, **case.kernel_options()
    )
    dist_all = jnp.asarray([0, 0, len(q_lens)], dtype=jnp.int32)

    @jax.jit(donate_argnums=(3,))
    def run(q, k, v, c, kv_l, page_idx, cu_q, dist):
      # Preallocate an int32(-1) buffer (0xFFFFFFFF == bf16 NaN) before RPA so
      # any uninitialized HBM output allocation would expose NaNs in padding.
      poison = jnp.full(q.shape, -1, dtype=jnp.int32)
      out, new_c = champion_page_major.ragged_paged_attention_prefill_jax_k(
          q,
          k,
          v,
          c,
          kv_l,
          page_idx,
          cu_q,
          dist,
          sm_scale=sm_scale,
          preserve_non_prefill_queries=False,
          **case.kernel_options(),
      )
      return out, new_c, jnp.sum(poison[:1, :1, :1])

    out, updated, _ = run(
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.kv_cache.copy(),
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        dist_all,
    )
    end_tok = case.num_tokens
    out_np = np.asarray(out, np.float32)
    self.assertTrue(np.all(np.isfinite(out_np)))
    np.testing.assert_array_equal(out_np[end_tok:], 0.0)
    np.testing.assert_allclose(
        out_np[:end_tok],
        np.asarray(ref_out[:end_tok], np.float32),
        atol=3e-2,
        rtol=3e-2,
    )
    np.testing.assert_array_equal(_bits(updated), _bits(ref_cache))


if __name__ == "__main__":
  absltest.main()
