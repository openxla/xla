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

"""Correctness tests for the plain JAX 4D head major and 5D page major RPA v3 decode kernels.

Every case runs reference RPA v3 and plain JAX on the same inputs and checks:
  * the updated caches are bitwise equal,
  * the outputs match reference within the bf16 tolerance of its accumulators,
  * for the small edge cases, the outputs also match an independent float32
    NumPy reference.
"""

import dataclasses
import functools
import math
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from xla.jax_kernels import rpa_decode
from xla.jax_kernels.rpa_decode import reference as baseline
from xla.jax_kernels.rpa_decode import champion_head_major
from xla.jax_kernels.rpa_decode import champion_page_major
from xla.jax_kernels.rpa_decode import configs

# reference accumulates the softmax denominator and the output in bf16. The
# edge cases (signed inputs, short sequences) leave it further from the f32
# reference, which is checked tightly instead.
_REF_ATOL = 0.02
_REF_RTOL = 0.02
_EDGE_REF_ATOL = 0.05
_EDGE_REF_RTOL = 0.05
# plain JAX accumulates in f32 and rounds the output to bf16 once.
_REFERENCE_ATOL = 0.01
_REFERENCE_RTOL = 0.01

_Config = configs.RpaDecodeBenchmarkConfig

# Shapes outside the benchmark sweep: several KV blocks per sequence (online
# softmax carry across blocks, several chunks), ragged lengths with a large
# value in every unread cache slot, signed inputs, inactive (kv_len 0) slots,
# and a softmax scale.
# Fixed lengths around page (256) and KV block boundaries, odd and even. With
# 2048 token blocks, every length up to 2048 leaves the second block entirely
# past kv_len; with 512 token blocks, several trailing blocks are empty.
_BOUNDARY_KV_LENS = (1, 255, 256, 257, 2047, 2048, 2049, 4096)
_FIXED_LENS_BLOCKS = _Config(
    num_seqs=8, kv_len=4096, kv_block_pages=8, fixed_kv_lens=_BOUNDARY_KV_LENS
)
_FIXED_LENS_SMALL_BLOCKS = _Config(
    num_seqs=8,
    kv_len=4096,
    kv_block_pages=2,
    signed_inputs=True,
    fixed_kv_lens=_BOUNDARY_KV_LENS,
)
_FIXED_LENS_PADDED = _Config(
    num_seqs=10,
    kv_len=4096,
    num_padded_seqs=2,
    fixed_kv_lens=_BOUNDARY_KV_LENS,
)

_EDGE_CONFIGS = (
    _Config(num_seqs=4, kv_len=4096, kv_block_pages=4, signed_inputs=True),
    _Config(num_seqs=4, kv_len=4096, ragged=True, signed_inputs=True),
    _Config(
        num_seqs=16,
        kv_len=4096,
        kv_block_pages=8,
        ragged=True,
        signed_inputs=True,
    ),
    _Config(num_seqs=8, kv_len=2048, kv_block_pages=2, ragged=True),
    _Config(
        num_seqs=8,
        kv_len=2048,
        kv_block_pages=8,
        ragged=True,
        num_padded_seqs=3,
    ),
    _Config(num_seqs=4, kv_len=4096, sm_scale=1.0 / math.sqrt(128)),
    # Ragged lengths across many chunks.
    _Config(num_seqs=128, kv_len=4096, ragged=True),
    _FIXED_LENS_BLOCKS,
    _FIXED_LENS_SMALL_BLOCKS,
    _FIXED_LENS_PADDED,
)
_NAMED_EDGE_CONFIGS = tuple((c.name, c) for c in _EDGE_CONFIGS)

_PAGE_MAJOR_5D_CONFIGS = (
    # Qwen3.5 397B per shard shape in bf16.
    _Config(
        num_seqs=4,
        kv_len=9216,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=256,
        signed_inputs=True,
        sm_scale=1.0 / math.sqrt(256),
        fixed_kv_lens=(1050, 2049, 4100, 8193),
    ),
    # Qwen3.5 397B per shard shape in f8e4m3fn with explicit q/k/v scales.
    _Config(
        num_seqs=4,
        kv_len=9216,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=256,
        kv_dtype=jnp.float8_e4m3fn,
        signed_inputs=True,
        sm_scale=1.0 / math.sqrt(256),
        q_scale=0.5,
        k_scale=0.25,
        v_scale=0.75,
        fixed_kv_lens=(1050, 2049, 4100, 8193),
    ),
    # Qwen3.5 397B per shard shape in f8e4m3fn without q_scale (bf16 x fp8 dot).
    _Config(
        num_seqs=6,
        kv_len=9216,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=256,
        kv_dtype=jnp.float8_e4m3fn,
        signed_inputs=True,
        num_padded_seqs=2,
        sm_scale=1.0 / math.sqrt(256),
        k_scale=0.25,
        v_scale=0.75,
        fixed_kv_lens=(1, 256, 4608, 9216),
    ),
    # Non divisible block size (36 pages per seq with 16 pages per block).
    _Config(
        num_seqs=4,
        kv_len=9216,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=256,
        kv_dtype=jnp.float8_e4m3fn,
        kv_block_pages=16,
        signed_inputs=True,
        sm_scale=1.0 / math.sqrt(256),
        q_scale=0.5,
        k_scale=0.25,
        v_scale=0.75,
        fixed_kv_lens=(255, 257, 4096, 9216),
    ),
    # Two KV heads sharing one packed f8e4m3fn lane group (H = 2, HP = 1,
    # KVP = 4).
    _Config(
        num_seqs=4,
        kv_len=4096,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=256,
        kv_dtype=jnp.float8_e4m3fn,
        signed_inputs=True,
        sm_scale=1.0 / math.sqrt(256),
        k_scale=0.25,
        v_scale=0.75,
        fixed_kv_lens=(1, 257, 2049, 4096),
    ),
    # Multi head 5D f8e4m3fn cache (H = 4, HP = 2, KVP = 4).
    _Config(
        num_seqs=8,
        kv_len=4096,
        kv_dtype=jnp.float8_e4m3fn,
        kv_block_pages=8,
        ragged=True,
        signed_inputs=True,
        q_scale=0.5,
        k_scale=0.5,
        v_scale=0.5,
    ),
)
_NAMED_PAGE_MAJOR_5D_CONFIGS = tuple(
    (c.name, c) for c in _PAGE_MAJOR_5D_CONFIGS
)

# The production c=64 E2E tuning (7 pages per sequence per step, 8 sequences per
# step, 2 way interleave) on short and ragged lengths. Most page slots of a
# step are past kv_len, so the kernel skips their gathers (`-1` rows) and must
# mask the stale VMEM they leave behind. Covers a single token, both sides of a
# page edge, full length, a whole group of 8 short sequences (only the warm up
# steps fill the buffers), and padded slots.
_QWEN35_RAGGED_KV_LENS = (
    1,
    2,
    3,
    200,
    1,
    128,
    255,
    256,
    257,
    511,
    4096,
    4097,
    9215,
    9216,
    6944,
    8582,
)
_QWEN35_RAGGED_CONFIG = _Config(
    num_seqs=18,
    num_padded_seqs=2,
    kv_len=9216,
    num_q_heads=4,
    num_kv_heads=1,
    head_dim=256,
    kv_dtype=jnp.float8_e4m3fn,
    signed_inputs=True,
    sm_scale=1.0 / math.sqrt(256),
    fixed_kv_lens=_QWEN35_RAGGED_KV_LENS,
)
_NAMED_RAGGED_TUNING_CONFIGS = (
    (
        "c64_tuning_56_pages",
        dataclasses.replace(
            _QWEN35_RAGGED_CONFIG,
            jax_k_tuning=configs.QWEN35_397B_C64_E2E_TUNING,
        ),
    ),
    (
        "c64_tuning_48_pages",
        dataclasses.replace(
            _QWEN35_RAGGED_CONFIG,
            jax_k_tuning=dataclasses.replace(
                configs.QWEN35_397B_C64_E2E_TUNING,
                pages_per_kv_block=48,
                seq_batch=4,
                max_kv_vmem_kib=24 * 1024,
            ),
        ),
    ),
    (
        "c64_tuning_36_pages",
        dataclasses.replace(
            _QWEN35_RAGGED_CONFIG,
            jax_k_tuning=dataclasses.replace(
                configs.QWEN35_397B_C64_E2E_TUNING,
                pages_per_kv_block=36,
                seq_batch=4,
                max_kv_vmem_kib=18 * 1024,
            ),
        ),
    ),
    (
        "c64_tuning_12_pages",
        dataclasses.replace(
            _QWEN35_RAGGED_CONFIG,
            jax_k_tuning=dataclasses.replace(
                configs.QWEN35_397B_C64_E2E_TUNING,
                pages_per_kv_block=12,
                seq_batch=4,
                max_kv_vmem_kib=6 * 1024,
            ),
        ),
    ),
)


@functools.partial(jax.jit, static_argnames=("atol", "rtol"))
def _diff_stats(
    actual: jax.Array, expected: jax.Array, atol: float, rtol: float
) -> dict[str, jax.Array]:
  """Error statistics computed on device."""
  a = actual.astype(jnp.float32)
  e = expected.astype(jnp.float32)
  diff = jnp.abs(a - e)
  return {
      "rmse": jnp.sqrt(jnp.mean(diff**2)),
      "max_abs": jnp.max(diff),
      "all_close": jnp.all(jnp.isclose(a, e, atol=atol, rtol=rtol)),
  }


@jax.jit
def _num_cache_mismatches(actual: jax.Array, expected: jax.Array) -> jax.Array:
  """Number of elements that differ bitwise (NaN equals NaN)."""
  a = actual.astype(jnp.float32)
  e = expected.astype(jnp.float32)
  same = (a == e) | (jnp.isnan(a) & jnp.isnan(e))
  return jnp.sum(~same)


def _reference_outputs(inputs: configs.RpaDecodeInputs) -> np.ndarray:
  """Float32 NumPy decode attention of every active sequence."""
  config = inputs.config
  h = config.num_kv_heads
  x = config.num_q_heads // h
  ps = config.page_size
  n = config.pages_per_seq
  kv_dtype = config.effective_kv_dtype
  kv_lens = np.asarray(inputs.kv_lens)
  page_indices = np.asarray(inputs.page_indices)
  # Gather on the host: a device gather of the cache is rewritten into a cross
  # buffer slice under the test's XLA flags, which does not lower.
  cache = np.asarray(inputs.kv_cache_head_major)
  q = np.asarray(inputs.q, dtype=np.float32)
  k_new = np.asarray(inputs.k, dtype=np.float32)
  v_new = np.asarray(inputs.v, dtype=np.float32)
  logit_scale = (
      config.sm_scale
      * (config.q_scale if config.q_scale is not None else 1.0)
      * (config.k_scale if config.k_scale is not None else 1.0)
  )
  outputs = []
  for seq in range(config.num_active_seqs):
    kv_len = int(kv_lens[seq])
    pages = page_indices[seq * n : seq * n + configs.cdiv(kv_len, ps)]
    # [2H, pages, PS, D] -> [2H, tokens, D], then drop the tail.
    kv = (
        cache[:, pages]
        .astype(np.float32)
        .reshape(2 * h, -1, config.head_dim)[:, :kv_len]
    )
    k, v = kv[:h].copy(), kv[h:].copy()
    k[:, kv_len - 1] = k_new[seq]
    v[:, kv_len - 1] = v_new[seq]
    q_seq = q[seq].reshape(h, x, config.head_dim)
    if config.q_scale is not None:
      finfo = jnp.finfo(kv_dtype)
      q_scaled = np.clip(
          q_seq / config.q_scale, float(finfo.min), float(finfo.max)
      )
      q_seq = np.asarray(
          jnp.asarray(q_scaled).astype(kv_dtype), dtype=np.float32
      )
    logits = np.einsum("hxd,htd->hxt", q_seq, k) * logit_scale
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    out = np.einsum("hxt,htd->hxd", probs, v)
    if config.v_scale is not None:
      out = out * config.v_scale
    outputs.append(out.reshape(config.num_q_heads, -1))
  return np.stack(outputs)


def _make_qwen35_bucket_problem(
    *,
    num_tokens: int,
    max_num_seqs: int = 256,
    pages_per_seq: int = 36,
    page_size: int = 256,
    total_num_pages: int = 512,
    q_lens: list[int],
    kv_lens_active: list[int],
    distribution: tuple[int, int, int],
    kv_dtype: Any = jnp.float8_e4m3fn,
    q_scale: float | None = 0.5,
    k_scale: float | None = 0.25,
    v_scale: float | None = 0.75,
    seed: int = 42,
):
  """Builds a Qwen3.5 397B per shard ragged paged attention test batch."""
  hq, h, d = 4, 1, 256
  packing = configs.get_dtype_packing(kv_dtype)
  hp = configs.align_to(2 * h, packing) // packing

  rng = np.random.default_rng(seed)
  num_reqs = len(q_lens)
  assert len(kv_lens_active) == num_reqs
  assert sum(q_lens) <= num_tokens
  assert total_num_pages >= num_reqs * pages_per_seq + 8

  all_pages = rng.permutation(total_num_pages).astype(np.int32)
  page_table = np.zeros((max_num_seqs, pages_per_seq), dtype=np.int32)
  cursor = 0
  for i in range(num_reqs):
    page_table[i] = all_pages[cursor : cursor + pages_per_seq]
    cursor += pages_per_seq
  # Unused sequence rows hold 0 (matching serving BlockTable).

  kv_lens_np = np.zeros((max_num_seqs,), dtype=np.int32)
  kv_lens_np[:num_reqs] = np.asarray(kv_lens_active, dtype=np.int32)

  cu_q_np = np.zeros((max_num_seqs + 1,), dtype=np.int32)
  running = 0
  for i, ql in enumerate(q_lens):
    running += ql
    cu_q_np[i + 1] = running
  cu_q_np[num_reqs + 1 :] = running

  key_cache, key_q, key_k, key_v = jax.random.split(jax.random.key(seed), 4)
  kv_cache = jax.random.uniform(
      key_cache,
      (total_num_pages, page_size, hp, packing, d),
      dtype=jnp.float32,
      minval=-1.0,
      maxval=1.0,
  ).astype(kv_dtype)
  if hp * packing > 2 * h:
    lane_mask = (jnp.arange(hp * packing) < 2 * h).reshape(1, 1, hp, packing, 1)
    kv_cache = jnp.where(lane_mask, kv_cache, jnp.zeros((), dtype=kv_dtype))

  q = jax.random.uniform(
      key_q, (num_tokens, hq, d), dtype=jnp.float32, minval=-1.0, maxval=1.0
  ).astype(jnp.bfloat16)
  k = jax.random.uniform(
      key_k, (num_tokens, h, d), dtype=jnp.float32, minval=-1.0, maxval=1.0
  ).astype(kv_dtype)
  v = jax.random.uniform(
      key_v, (num_tokens, h, d), dtype=jnp.float32, minval=-1.0, maxval=1.0
  ).astype(kv_dtype)

  return (
      q,
      k,
      v,
      kv_cache,
      jnp.asarray(kv_lens_np),
      jnp.asarray(page_table.reshape(-1)),
      jnp.asarray(cu_q_np),
      jnp.asarray(distribution, dtype=jnp.int32),
      dict(
          sm_scale=1.0 / math.sqrt(d),
          q_scale=q_scale,
          k_scale=k_scale,
          v_scale=v_scale,
      ),
  )


class RpaDecodeTest(parameterized.TestCase):

  def _check_output(
      self,
      tag: str,
      actual: jax.Array,
      expected: jax.Array,
      config: configs.RpaDecodeBenchmarkConfig,
      atol: float,
      rtol: float,
  ) -> None:
    stats = jax.device_get(_diff_stats(actual, expected, atol, rtol))
    print(
        f"{tag} [{config.name}]: shape={actual.shape}"
        f" RMSE={stats['rmse']:.6f} max_abs_diff={stats['max_abs']:.6f}"
    )
    self.assertTrue(bool(stats["all_close"]))

  def _run_and_check(
      self,
      config: configs.RpaDecodeBenchmarkConfig,
      *,
      use_scatter_kv_cache_update: bool = True,
      check_reference: bool = False,
  ) -> None:
    inputs = configs.make_rpa_decode_inputs(config)
    ref_out, ref_cache = baseline.run_reference_rpa_v3(
        inputs, inputs.kv_cache_5d.copy()
    )
    actual_out, actual_cache = champion_head_major.run_rpa_v3_head_major_jax_k(
        inputs,
        inputs.kv_cache_head_major.copy(),
        use_scatter_kv_cache_update=use_scatter_kv_cache_update,
    )
    num_active = config.num_active_seqs

    num_mismatches = int(
        _num_cache_mismatches(
            configs.to_page_major(actual_cache, num_kv_heads=config.num_kv_heads),
            configs.to_page_major(
                ref_cache, num_kv_heads=config.num_kv_heads
            ),
        )
    )
    print(f"kv_cache [{config.name}]: mismatching elements: {num_mismatches}")
    self.assertEqual(num_mismatches, 0)

    actual_active = actual_out[:num_active]
    if check_reference:
      expected = _reference_outputs(inputs)
      actual = np.asarray(actual_active, dtype=np.float32)
      print(
          f"output vs f32 reference [{config.name}]:"
          f" max_abs_diff={np.max(np.abs(actual - expected)):.6f}"
      )
      np.testing.assert_allclose(
          actual, expected, atol=_REFERENCE_ATOL, rtol=_REFERENCE_RTOL
      )
      atol, rtol = _EDGE_REF_ATOL, _EDGE_REF_RTOL
    else:
      atol, rtol = _REF_ATOL, _REF_RTOL
    self._check_output(
        "output vs reference",
        actual_active,
        ref_out[:num_active],
        config,
        atol,
        rtol,
    )

  def _run_and_check_5d(
      self,
      config: configs.RpaDecodeBenchmarkConfig,
      *,
      check_reference: bool = True,
  ) -> None:
    inputs = configs.make_rpa_decode_inputs(config)
    ref_out, ref_cache = baseline.run_reference_rpa_v3(
        inputs, inputs.kv_cache_5d.copy()
    )
    actual_out, actual_cache = champion_page_major.run_rpa_v3_page_major_jax_k(
        inputs, inputs.kv_cache_5d.copy()
    )
    num_active = config.num_active_seqs

    num_mismatches = int(_num_cache_mismatches(actual_cache, ref_cache))
    print(
        f"kv_cache_5d [{config.name}]: mismatching elements: {num_mismatches}"
    )
    self.assertEqual(num_mismatches, 0)

    actual_active = actual_out[:num_active]
    if check_reference:
      expected = _reference_outputs(inputs)
      actual = np.asarray(actual_active, dtype=np.float32)
      print(
          f"output_5d vs f32 reference [{config.name}]:"
          f" max_abs_diff={np.max(np.abs(actual - expected)):.6f}"
      )
      np.testing.assert_allclose(
          actual, expected, atol=_REFERENCE_ATOL, rtol=_REFERENCE_RTOL
      )
    self._check_output(
        "output_5d vs reference",
        actual_active,
        ref_out[:num_active],
        config,
        _EDGE_REF_ATOL,
        _EDGE_REF_RTOL,
    )

  @parameterized.named_parameters(*configs.NAMED_RPA_DECODE_CONFIGS)
  def test_decode_matches_reference(
      self, config: configs.RpaDecodeBenchmarkConfig
  ):
    # The f32 reference gathers the cache on the host; skip it for the
    # multi GiB caches of the larger shapes.
    if config.num_seqs > 16:
      self.skipTest('Multi GiB host reference skipped for large num_seqs')
    self._run_and_check(config, check_reference=True)

  @parameterized.named_parameters(*_NAMED_EDGE_CONFIGS)
  def test_edge_case_matches_reference_and_reference(
      self, config: configs.RpaDecodeBenchmarkConfig
  ):
    self._run_and_check(config, check_reference=True)

  @parameterized.named_parameters(*_NAMED_PAGE_MAJOR_5D_CONFIGS)
  def test_page_major_5d_configs(
      self, config: configs.RpaDecodeBenchmarkConfig
  ):
    self._run_and_check_5d(config, check_reference=True)

  @parameterized.named_parameters(*_NAMED_RAGGED_TUNING_CONFIGS)
  def test_page_major_ragged_with_production_tuning(
      self, config: configs.RpaDecodeBenchmarkConfig
  ):
    self._run_and_check_5d(config, check_reference=True)

  def test_ragged_tuning_configs_cover_skipped_pages(self):
    # Guards the ragged production tuning cases against edits that would stop
    # them from skipping pages.
    config = _QWEN35_RAGGED_CONFIG
    seq_batch = configs.QWEN35_397B_C64_E2E_TUNING.seq_batch
    assert seq_batch is not None
    kv_lens = configs.make_kv_lens(config)
    used = [configs.cdiv(n, config.page_size) for n in kv_lens]
    # A whole group of seq_batch sequences that each read one page.
    self.assertTrue(
        any(
            all(u == 1 for u in used[g : g + seq_batch])
            for g in range(0, config.num_active_seqs, seq_batch)
        )
    )
    # Sequences that read every page, and lengths on both sides of a page edge.
    self.assertIn(config.pages_per_seq, used)
    self.assertTrue(
        any(n % config.page_size == 0 and n + 1 in kv_lens for n in kv_lens)
    )
    self.assertEqual(kv_lens[-config.num_padded_seqs :], [0, 0])

  @parameterized.named_parameters(
      ("token_write_back", True),
      ("group_write_back", False),
  )
  def test_extra_cache_heads_are_untouched(
      self, use_scatter_kv_cache_update: bool
  ):
    # Inactive slots must not write past the 2H heads the kernel uses.
    config = _Config(
        num_seqs=8,
        kv_len=2048,
        kv_block_pages=8,
        ragged=True,
        num_padded_seqs=3,
    )
    inputs = configs.make_rpa_decode_inputs(config)
    extra = jnp.ones((2,) + inputs.kv_cache_head_major.shape[1:], jnp.bfloat16)
    cache = jnp.concatenate([inputs.kv_cache_head_major, extra], axis=0)
    _, ref_cache = baseline.run_reference_rpa_v3(
        inputs, inputs.kv_cache_5d.copy()
    )
    # Compile for the 2H head cache first, in the same process, so the
    # executable cache must tell the two cache shapes apart.
    champion_head_major.run_rpa_v3_head_major_jax_k(
        inputs,
        inputs.kv_cache_head_major.copy(),
        use_scatter_kv_cache_update=use_scatter_kv_cache_update,
    )
    actual_out, actual_cache = champion_head_major.run_rpa_v3_head_major_jax_k(
        inputs, cache, use_scatter_kv_cache_update=use_scatter_kv_cache_update
    )
    # Inactive slots produce zero rows (not NaN).
    self.assertTrue(
        bool(jnp.all(actual_out[config.num_active_seqs : config.num_seqs] == 0))
    )
    h2 = 2 * config.num_kv_heads
    self.assertEqual(
        int(
            _num_cache_mismatches(
                configs.to_page_major(actual_cache[:h2]),
                configs.to_page_major(ref_cache),
            )
        ),
        0,
    )
    self.assertTrue(bool(jnp.array_equal(actual_cache[h2:], extra)))

  def test_public_kernel_compiles_with_public_options(self):
    config = _Config(num_seqs=4, kv_len=4096)
    inputs = configs.make_rpa_decode_inputs(config)
    args = (
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.kv_cache_head_major.copy(),
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
    )
    lowered = jax.jit(
        rpa_decode.rpa_v3_head_major_jax_k,
        static_argnames=("max_kv_len", "pages_per_kv_block"),
    ).lower(
        *args,
        max_kv_len=config.kv_len,
        pages_per_kv_block=config.pages_per_kv_block,
    )
    while_body = lowered.as_text().split("stablehlo.while")[1]
    self.assertIn("xla_color_prev_output_vmem", while_body)
    self.assertIn("xla_color_prev_output_smem", while_body)
    exe = lowered.compile(
        compiler_options=rpa_decode.compiler_options(config.kv_len)
    )
    out, _ = exe(*args)
    np.testing.assert_allclose(
        np.asarray(out, dtype=np.float32),
        _reference_outputs(inputs),
        atol=_REFERENCE_ATOL,
        rtol=_REFERENCE_RTOL,
    )

  @parameterized.named_parameters(
      ("t1_active1", 1, 1, 512),
      ("t16_active4_exact_9693_pages", 16, 4, 9693),
      ("t32_active12", 32, 12, 600),
      ("t64_active32", 64, 32, 1300),
  )
  def test_wrapper_token_buckets_qwen35(
      self, num_tokens: int, num_active: int, total_num_pages: int
  ):
    rng = np.random.default_rng(100 + num_tokens)
    kv_lens_active = rng.integers(1, 9217, size=num_active).tolist()
    (
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        scale_kwargs,
    ) = _make_qwen35_bucket_problem(
        num_tokens=num_tokens,
        total_num_pages=total_num_pages,
        q_lens=[1] * num_active,
        kv_lens_active=kv_lens_active,
        distribution=(num_active, num_active, num_active),
    )

    ref_out, ref_cache = baseline.reference_rpa_v3(
        q,
        k,
        v,
        kv_cache.copy(),
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
        **scale_kwargs,
    )

    wrapped = jax.jit(
        functools.partial(
            rpa_decode.ragged_paged_attention_decode_jax_k, **scale_kwargs
        ),
        donate_argnames=("kv_cache",),
    )
    exe = wrapped.lower(
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
    ).compile(
        compiler_options=rpa_decode.compiler_options(9216, page_major=True)
    )
    actual_out, actual_cache = exe(
        q,
        k,
        v,
        kv_cache.copy(),
        kv_lens,
        page_indices,
        cu_q_lens,
        distribution,
    )

    self.assertEqual(int(_num_cache_mismatches(actual_cache, ref_cache)), 0)
    stats = jax.device_get(
        _diff_stats(
            actual_out, ref_out, _EDGE_REF_ATOL, _EDGE_REF_RTOL
        )
    )
    print(
        f"bucket T={num_tokens} active={num_active} pages={total_num_pages}:"
        f" RMSE={stats['rmse']:.6f} max_abs={stats['max_abs']:.6f}"
    )
    self.assertTrue(bool(stats["all_close"]))
    # Inactive rows >= distribution[0] must preserve raw queries verbatim.
    if num_active < num_tokens:
      self.assertEqual(
          int(_num_cache_mismatches(actual_out[num_active:], q[num_active:])), 0
      )

  @parameterized.named_parameters(
      ("pure_decode", "pure_decode"),
      ("pure_prefill", "pure_prefill"),
      ("mixed_decode_and_prefill", "mixed_decode_and_prefill"),
  )
  def test_wrapper_distribution_and_rpam_chaining(self, mode: str):
    if mode == "pure_decode":
      q_lens = [1, 1, 1, 1]
      kv_lens_active = [1050, 2049, 4100, 8193]
      distribution = (4, 4, 4)
    elif mode == "pure_prefill":
      q_lens = [8, 8]
      kv_lens_active = [512, 1024]
      distribution = (0, 0, 2)
    else:
      # 3 decode requests (1 token each) + 1 chunked prefill request (13 tokens)
      q_lens = [1, 1, 1, 13]
      kv_lens_active = [513, 1025, 2049, 1500]
      distribution = (3, 3, 4)

    (
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        dist_arr,
        scale_kwargs,
    ) = _make_qwen35_bucket_problem(
        num_tokens=16,
        q_lens=q_lens,
        kv_lens_active=kv_lens_active,
        distribution=distribution,
    )

    actual_jit = jax.jit(
        functools.partial(
            rpa_decode.ragged_paged_attention_decode_jax_k, **scale_kwargs
        ),
        donate_argnames=("kv_cache",),
    )
    actual_exe = actual_jit.lower(
        q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist_arr
    ).compile(
        compiler_options=rpa_decode.compiler_options(9216, page_major=True)
    )

    if mode == "pure_prefill":
      # Also verify [0, 2, 2] explicitly leaves q and kv_cache untouched.
      dist_022 = jnp.asarray((0, 2, 2), dtype=jnp.int32)
      out_022, cache_022 = actual_exe(
          q, k, v, kv_cache.copy(), kv_lens, page_indices, cu_q_lens, dist_022
      )
      self.assertEqual(int(_num_cache_mismatches(out_022, q)), 0)
      self.assertEqual(int(_num_cache_mismatches(cache_022, kv_cache)), 0)

    q_mid, cache_mid = actual_exe(
        q, k, v, kv_cache.copy(), kv_lens, page_indices, cu_q_lens, dist_arr
    )
    if mode == "pure_prefill":
      self.assertEqual(int(_num_cache_mismatches(q_mid, q)), 0)
      self.assertEqual(int(_num_cache_mismatches(cache_mid, kv_cache)), 0)
    elif mode == "mixed_decode_and_prefill":
      # Prefill rows [3:16] must remain untouched equal to raw q[3:16].
      self.assertEqual(int(_num_cache_mismatches(q_mid[3:], q[3:])), 0)

    # Verify decode prefix outputs and cache updates match the reference.
    if mode == "pure_decode":
      chained_out, chained_cache = q_mid, cache_mid
    elif mode == "pure_prefill":
      chained_out, chained_cache = baseline.reference_rpa_v3(
          q_mid, k, v, cache_mid, kv_lens, page_indices, cu_q_lens,
          dist_arr, **scale_kwargs,
      )
    else:
      # Mixed: decode rows [0:3] came from plain JAX; compute remaining prefill row via reference.
      prefill_out, chained_cache = baseline.reference_rpa_v3(
          q_mid, k, v, cache_mid, kv_lens, page_indices, cu_q_lens,
          dist_arr, **scale_kwargs,
      )
      chained_out = prefill_out.at[:3].set(q_mid[:3])
    full_ref_out, full_ref_cache = baseline.reference_rpa_v3(
        q,
        k,
        v,
        kv_cache.copy(),
        kv_lens,
        page_indices,
        cu_q_lens,
        dist_arr,
        **scale_kwargs,
    )

    self.assertEqual(
        int(_num_cache_mismatches(chained_cache, full_ref_cache)), 0
    )
    total_valid_tokens = sum(q_lens)
    stats = jax.device_get(
        _diff_stats(
            chained_out[:total_valid_tokens],
            full_ref_out[:total_valid_tokens],
            _EDGE_REF_ATOL,
            _EDGE_REF_RTOL,
        )
    )
    print(
        f"chained [{mode}]: RMSE={stats['rmse']:.6f}"
        f" max_abs={stats['max_abs']:.6f}"
    )
    self.assertTrue(bool(stats["all_close"]))

  def test_update_kv_cache_false_and_unsupported_features(self):
    (
        q,
        k,
        v,
        kv_cache,
        kv_lens,
        page_indices,
        cu_q_lens,
        dist_arr,
        scale_kwargs,
    ) = _make_qwen35_bucket_problem(
        num_tokens=4,
        q_lens=[1, 1, 1, 1],
        kv_lens_active=[256, 512, 1024, 2048],
        distribution=(4, 4, 4),
    )

    with self.assertRaisesRegex(NotImplementedError, "sliding_window"):
      rpa_decode.ragged_paged_attention_decode_jax_k(
          q,
          k,
          v,
          kv_cache,
          kv_lens,
          page_indices,
          cu_q_lens,
          dist_arr,
          sliding_window=128,
      )
    with self.assertRaisesRegex(NotImplementedError, "soft_cap"):
      rpa_decode.ragged_paged_attention_decode_jax_k(
          q,
          k,
          v,
          kv_cache,
          kv_lens,
          page_indices,
          cu_q_lens,
          dist_arr,
          soft_cap=30.0,
      )

    no_update_fn = jax.jit(
        functools.partial(
            rpa_decode.ragged_paged_attention_decode_jax_k,
            update_kv_cache=False,
            **scale_kwargs,
        )
    )
    exe = no_update_fn.lower(
        q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist_arr
    ).compile(
        compiler_options=rpa_decode.compiler_options(9216, page_major=True)
    )
    # Fill VMEM with 0xFF bytes (`f8e4m3fn` and `bf16` NaN) before running so
    # any uninitialized gather buffer slot surfaces deterministically.
    poison_fn = jax.jit(
        lambda x: jnp.bitwise_or(
            x, jnp.full((12 * 1024 * 1024,), jnp.int32(-1))
        )
    )
    poison_fn(jnp.int32(-1)).block_until_ready()
    # Pass all NaN k/v to prove neither stage splices or scatters new tokens.
    k_unused = jnp.full_like(k, jnp.nan)
    v_unused = jnp.full_like(v, jnp.nan)
    out_no_update, cache_after = exe(
        q,
        k_unused,
        v_unused,
        kv_cache.copy(),
        kv_lens,
        page_indices,
        cu_q_lens,
        dist_arr,
    )
    self.assertEqual(int(_num_cache_mismatches(cache_after, kv_cache)), 0)
    self.assertFalse(bool(jnp.any(jnp.isnan(out_no_update))))

    cache_np = np.asarray(kv_cache, dtype=np.float32)
    page_np = np.asarray(page_indices)
    q_np = np.asarray(q, dtype=np.float32)
    finfo = jnp.finfo(kv_cache.dtype)
    logit_scale = (
        scale_kwargs["sm_scale"]
        * scale_kwargs["q_scale"]
        * scale_kwargs["k_scale"]
    )
    ref_rows = []
    for seq, kv_len in enumerate([256, 512, 1024, 2048]):
      pages = page_np[seq * 36 : seq * 36 + configs.cdiv(kv_len, 256)]
      kv_seq = cache_np[pages, :, 0, :2, :].reshape(-1, 2, 256)[:kv_len]
      q_scaled = np.clip(
          q_np[seq] / scale_kwargs["q_scale"],
          float(finfo.min),
          float(finfo.max),
      )
      q_quant = np.asarray(
          jnp.asarray(q_scaled).astype(kv_cache.dtype), dtype=np.float32
      )
      logits = (q_quant @ kv_seq[:, 0, :].T) * logit_scale
      probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
      probs /= probs.sum(axis=-1, keepdims=True)
      ref_rows.append((probs @ kv_seq[:, 1, :]) * scale_kwargs["v_scale"])
    np.testing.assert_allclose(
        np.asarray(out_no_update, dtype=np.float32),
        np.stack(ref_rows),
        atol=_REFERENCE_ATOL,
        rtol=_REFERENCE_RTOL,
    )

  def test_outer_jit_step_fun_impl_compile_budgets(self):
    scale_kwargs = dict(
        sm_scale=1.0 / math.sqrt(256),
        q_scale=0.5,
        k_scale=0.25,
        v_scale=0.75,
    )

    @functools.partial(
        jax.jit,
        donate_argnames=("kv_cache",),
        static_argnames=("pages_per_kv_block",),
    )
    def step_fn(
        q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist,
        *, pages_per_kv_block: int | None = None,
    ):
      return rpa_decode.ragged_paged_attention_decode_jax_k(
          q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist,
          pages_per_kv_block=pages_per_kv_block,
          **scale_kwargs,
      )

    (
        q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist_mixed, _
    ) = _make_qwen35_bucket_problem(
        num_tokens=16,
        q_lens=[1, 1, 1, 13],
        kv_lens_active=[513, 1025, 2049, 1500],
        distribution=(3, 3, 4),
    )
    ref_out, ref_cache = baseline.reference_rpa_v3(
        q, k, v, kv_cache.copy(), kv_lens, page_indices, cu_q_lens,
        jnp.asarray((3, 3, 3), dtype=jnp.int32), **scale_kwargs,
    )
    for scoped_kib, ppb in (("24576", None), ("24576", 2)):
      exe = step_fn.lower(
          q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist_mixed,
          pages_per_kv_block=ppb,
      ).compile(compiler_options={"xla_tpu_scoped_vmem_limit_kib": scoped_kib})
      out, new_cache = exe(
          q, k, v, kv_cache.copy(), kv_lens, page_indices, cu_q_lens, dist_mixed
      )
      self.assertEqual(int(_num_cache_mismatches(new_cache, ref_cache)), 0)
      stats = jax.device_get(
          _diff_stats(out[:3], ref_out[:3], _EDGE_REF_ATOL, _EDGE_REF_RTOL)
      )
      self.assertTrue(bool(stats["all_close"]))
      self.assertEqual(int(_num_cache_mismatches(out[3:], q[3:])), 0)

  def test_fixed_lengths_cover_boundary_cases(self):
    # Guards the fixed length edge cases against edits that would stop them
    # from exercising the cases they exist for.
    for config in (_FIXED_LENS_BLOCKS, _FIXED_LENS_SMALL_BLOCKS):
      block_tokens = config.pages_per_kv_block * config.page_size
      num_blocks = config.kv_len // block_tokens
      kv_lens = configs.make_kv_lens(config)
      # Some sequence leaves at least one whole KV block past its length.
      self.assertTrue(
          any(n <= (num_blocks - 1) * block_tokens for n in kv_lens)
      )
      # Odd lengths, and lengths on both sides of a page and a block edge.
      self.assertTrue(any(n % 2 for n in kv_lens))
      for edge_size in (config.page_size, block_tokens):
        self.assertTrue(
            any(
                n % edge_size == 0 and n + 1 in kv_lens
                for n in kv_lens
                if n < config.kv_len
            ),
            f"no lengths on both sides of a {edge_size} token edge",
        )
    self.assertEqual(configs.make_kv_lens(_FIXED_LENS_PADDED)[-2:], [0, 0])

  def test_mismatched_v_raises(self):
    config = _Config(num_seqs=4, kv_len=4096)
    inputs = configs.make_rpa_decode_inputs(config)
    with self.assertRaisesRegex(ValueError, "v shape"):
      jax.jit(
          rpa_decode.rpa_v3_head_major_jax_k,
          static_argnames=("max_kv_len", "pages_per_kv_block"),
      ).lower(
          inputs.q,
          inputs.k,
          inputs.v[:, :1],
          inputs.kv_cache_head_major,
          inputs.kv_lens,
          inputs.page_indices,
          inputs.cu_q_lens,
          max_kv_len=config.kv_len,
          pages_per_kv_block=config.pages_per_kv_block,
      )

  @parameterized.named_parameters(
      ("single_sequence", dict(num_seqs=1), {}, "num_seqs"),
      (
          "zero_kv_heads",
          dict(num_q_heads=8, num_kv_heads=0),
          {},
          "num_kv_heads",
      ),
      (
          "single_kv_head_4d",
          dict(num_q_heads=8, num_kv_heads=1),
          {},
          "num_kv_heads",
      ),
      (
          "block_not_dividing_4d",
          dict(kv_len=1280, kv_block_pages=4),
          {},
          "must divide",
      ),
      ("single_page_blocks", dict(kv_block_pages=1), {}, "pages_per_kv_block"),
      (
          "block_not_multiple_of_8",
          dict(kv_len=72, page_size=12, kv_block_pages=3),
          {},
          "multiple of 8",
      ),
      (
          "odd_page_size_group_write_back",
          dict(kv_len=1020, page_size=255, kv_block_pages=2),
          dict(use_scatter_kv_cache_update=False),
          "KV_SCATTER_GROUP_SIZE",
      ),
      ("uneven_gqa", dict(num_q_heads=6), {}, "multiple of num_kv_heads"),
      ("too_few_tokens", {}, dict(num_tokens=3), "tokens"),
      ("short_page_table", {}, dict(pages_per_seq=2), "page_indices"),
      ("zero_max_kv_len", {}, dict(max_kv_len=0), "max_kv_len"),
      (
          "invalid_5d_packing",
          {},
          dict(kv_cache_shape=(500, 256, 2, 4, 128)),
          "packing",
      ),
      (
          "group_write_back_5d",
          {},
          dict(
              kv_cache_shape=(500, 256, 4, 2, 128),
              use_scatter_kv_cache_update=False,
          ),
          "4D",
      ),
  )
  def test_unsupported_shapes_raise(self, overrides, call_overrides, message):
    config = dataclasses.replace(
        _Config(num_seqs=4, kv_len=1024, kv_block_pages=4), **overrides
    )
    num_tokens = call_overrides.get("num_tokens", config.num_seqs)
    pages_per_seq = call_overrides.get("pages_per_seq", config.pages_per_seq)
    kv_cache_shape = call_overrides.get(
        "kv_cache_shape",
        (
            2 * max(1, config.num_kv_heads),
            config.num_pages,
            config.page_size,
            config.head_dim,
        ),
    )
    with self.assertRaisesRegex(ValueError, message):
      configs.make_rpa_dims(
          jnp.zeros(
              (num_tokens, config.num_q_heads, config.head_dim),
              dtype=jnp.bfloat16,
          ),
          jnp.zeros(
              (num_tokens, config.num_kv_heads, config.head_dim),
              dtype=jnp.bfloat16,
          ),
          jnp.zeros(kv_cache_shape, dtype=jnp.bfloat16),
          jnp.zeros((config.num_seqs * pages_per_seq,), jnp.int32),
          num_seqs=config.num_seqs,
          max_kv_len=call_overrides.get("max_kv_len", config.kv_len),
          pages_per_kv_block=config.kv_block_pages or 4,
          use_scatter_kv_cache_update=call_overrides.get(
              "use_scatter_kv_cache_update", True
          ),
      )

  @parameterized.named_parameters(
      ("s4_kv4096", _Config(num_seqs=4, kv_len=4096)),
      # Several KV blocks and chunks, ragged (odd and even) lengths.
      ("ppb8_ragged_signed", _EDGE_CONFIGS[2]),
      # Inactive (kv_len 0) slots.
      ("ppb8_ragged_pad3", _EDGE_CONFIGS[4]),
      # Odd lengths (the new token is the first of its group) and blocks
      # entirely past kv_len.
      ("ppb8_fixedlens", _FIXED_LENS_BLOCKS),
      ("pad2_fixedlens", _FIXED_LENS_PADDED),
  )
  def test_group_kv_cache_update_matches_reference(
      self, config: configs.RpaDecodeBenchmarkConfig
  ):
    self._run_and_check(
        config, use_scatter_kv_cache_update=False, check_reference=True
    )

  def test_qwen35_397b_c64_e2e_benchmark_config(self):
    cfg = configs.QWEN35_397B_C64_E2E_BENCHMARK_CONFIG
    self.assertEqual(cfg.num_seqs, 64)
    self.assertEqual(cfg.kv_len, 9216)
    self.assertEqual(cfg.num_pages, 10315)
    self.assertEqual(cfg.pages_per_seq, 36)
    self.assertEqual(
        cfg.pages_per_kv_block,
        configs.default_pages_per_kv_block(
            36,
            kv_dtype=jnp.float8_e4m3fn,
            num_kv_heads=1,
            head_dim=256,
            page_size=256,
            page_major=True,
        ),
    )
    self.assertEqual(cfg.num_q_heads, 4)
    self.assertEqual(cfg.num_kv_heads, 1)
    self.assertEqual(cfg.head_dim, 256)
    self.assertTrue(cfg.page_major)
    self.assertTrue(cfg.signed_inputs)
    self.assertTrue(cfg.use_default_ref_d_block_sizes)
    self.assertIsNone(cfg.ref_d_block_sizes)
    self.assertIsNone(cfg.q_scale)
    self.assertIsNone(cfg.k_scale)
    self.assertIsNone(cfg.v_scale)
    self.assertEqual(cfg.scoped_vmem_limit_kib, 32768)
    self.assertEqual(cfg.vmem_scavenging_mode, "SAFE")
    self.assertEqual(cfg.jax_k_tuning, configs.QWEN35_397B_C64_E2E_TUNING)
    assert cfg.jax_k_tuning is not None
    self.assertEqual(cfg.jax_k_tuning.pages_per_kv_block, 56)
    self.assertEqual(cfg.jax_k_tuning.seq_batch, 8)
    self.assertEqual(cfg.jax_k_tuning.max_kv_vmem_kib, 28 * 1024)
    self.assertEqual(cfg.jax_k_tuning.helper_scoped_vmem_kib, 4096)
    self.assertEqual(cfg.jax_k_tuning.pv_max_k_tiles, 4608)
    self.assertEqual(cfg.jax_k_tuning.interleave_way, 2)
    self.assertEqual(cfg.jax_k_tuning.q_vmem_max_kib, 1024)
    self.assertIn("/pages_per_kv_block=56/", cfg.describe())
    opts = cfg.compiler_options
    self.assertEqual(opts["xla_tpu_scoped_vmem_limit_kib"], "32768")
    self.assertEqual(opts["xla_tpu_vmem_scavenging_mode"], "SAFE")
    self.assertIsNotNone(cfg.fixed_kv_lens)
    assert cfg.fixed_kv_lens is not None
    self.assertLen(cfg.fixed_kv_lens, 64)
    self.assertTrue(all(6944 <= n <= 8582 for n in cfg.fixed_kv_lens))

  def test_qwen35_397b_c64_e2e_stacked_layers_compile(self):
    # Three decoder layers, so MSA places the kernels next to model ops.
    cfg = configs.QWEN35_397B_C64_E2E_BENCHMARK_CONFIG
    num_layers = 3
    hidden = cfg.num_q_heads * cfg.head_dim
    kv_dtype = cfg.effective_kv_dtype

    def step_fn(h, kv_caches, weights, kv_lens, page_indices, cu_q_lens, dist):
      new_caches = []
      for kv_cache, (wq, wk, wv, wo, w1, w2) in zip(kv_caches, weights):
        q = (h @ wq).reshape(cfg.num_seqs, cfg.num_q_heads, cfg.head_dim)
        k = (h @ wk).astype(kv_dtype).reshape(cfg.num_seqs, 1, cfg.head_dim)
        v = (h @ wv).astype(kv_dtype).reshape(cfg.num_seqs, 1, cfg.head_dim)
        out, kv_cache = champion_page_major.ragged_paged_attention_decode_jax_k(
            q,
            k,
            v,
            kv_cache,
            kv_lens,
            page_indices,
            cu_q_lens,
            dist,
            sm_scale=cfg.sm_scale,
            tuning=cfg.jax_k_tuning,
        )
        new_caches.append(kv_cache)
        h = h + out.reshape(cfg.num_seqs, hidden) @ wo
        h = h + jax.nn.gelu(h @ w1) @ w2
      return h, new_caches

    def spec(shape, dtype=jnp.bfloat16):
      return jax.ShapeDtypeStruct(shape, dtype)

    layer_weights = (
        spec((hidden, hidden)),
        spec((hidden, cfg.head_dim)),
        spec((hidden, cfg.head_dim)),
        spec((hidden, hidden)),
        spec((hidden, 4 * hidden)),
        spec((4 * hidden, hidden)),
    )
    cache_spec = spec(
        (cfg.num_pages, cfg.page_size, 1, 4, cfg.head_dim), kv_dtype
    )
    jax.jit(step_fn, donate_argnums=(1,)).lower(
        spec((cfg.num_seqs, hidden)),
        [cache_spec] * num_layers,
        [layer_weights] * num_layers,
        spec((cfg.num_seqs,), jnp.int32),
        spec((cfg.num_seqs * cfg.pages_per_seq,), jnp.int32),
        spec((cfg.num_seqs + 1,), jnp.int32),
        spec((3,), jnp.int32),
    ).compile(compiler_options=cfg.compiler_options)

  def test_qwen35_397b_c64_e2e_vmem_headroom(self):
    # Full model compilation reserves 32768 KiB of scoped VMEM for surrounding
    # ops, leaving 31.94 MiB for pinned buffers. Compiling with 34816 KiB
    # scoped VMEM enforces at least 2 MiB of pinned VMEM headroom.
    cfg = configs.QWEN35_397B_C64_E2E_BENCHMARK_CONFIG
    kv_dtype = cfg.effective_kv_dtype

    def spec(shape, dtype=jnp.bfloat16):
      return jax.ShapeDtypeStruct(shape, dtype)

    headroom_options = dict(
        cfg.compiler_options,
        xla_tpu_scoped_vmem_limit_kib=str(32768 + 2048),
    )
    jax.jit(
        champion_page_major.ragged_paged_attention_decode_jax_k,
        static_argnames=("sm_scale", "tuning"),
        donate_argnames=("kv_cache",),
    ).lower(
        spec((cfg.num_seqs, cfg.num_q_heads, cfg.head_dim)),
        spec((cfg.num_seqs, cfg.num_kv_heads, cfg.head_dim), kv_dtype),
        spec((cfg.num_seqs, cfg.num_kv_heads, cfg.head_dim), kv_dtype),
        spec((cfg.num_pages, cfg.page_size, 1, 4, cfg.head_dim), kv_dtype),
        spec((cfg.num_seqs,), jnp.int32),
        spec((cfg.num_seqs * cfg.pages_per_seq,), jnp.int32),
        spec((cfg.num_seqs + 1,), jnp.int32),
        spec((3,), jnp.int32),
        sm_scale=cfg.sm_scale,
        tuning=cfg.jax_k_tuning,
    ).compile(
        compiler_options=headroom_options
    )

  def test_wrapper_inactive_slots_inside_decode_prefix(self):
    # The decode prefix covers kv_len 0 slots, here a whole bundle of them, so
    # the pipeline runs steps that read no page.
    cfg = dataclasses.replace(
        _QWEN35_RAGGED_CONFIG,
        num_seqs=24,
        num_padded_seqs=8,
        jax_k_tuning=configs.QWEN35_397B_C64_E2E_TUNING,
    )
    inputs = configs.make_rpa_decode_inputs(cfg)
    _, ref_cache = baseline.run_reference_rpa_v3(
        inputs, inputs.kv_cache_5d.copy()
    )
    exe = (
        jax.jit(
            champion_page_major.ragged_paged_attention_decode_jax_k,
            static_argnames=("sm_scale", "tuning"),
            donate_argnames=("kv_cache",),
        )
        .lower(
            inputs.q,
            inputs.k,
            inputs.v,
            inputs.kv_cache_5d,
            inputs.kv_lens,
            inputs.page_indices,
            inputs.cu_q_lens,
            inputs.distribution,
            sm_scale=cfg.sm_scale,
            tuning=cfg.jax_k_tuning,
        )
        .compile(compiler_options=cfg.compiler_options)
    )
    actual_out, actual_cache = exe(
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.kv_cache_5d.copy(),
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        jnp.full((3,), cfg.num_seqs, jnp.int32),
    )
    self.assertEqual(int(_num_cache_mismatches(actual_cache, ref_cache)), 0)
    actual_out = np.asarray(actual_out, dtype=np.float32)
    np.testing.assert_allclose(
        actual_out[: cfg.num_active_seqs],
        _reference_outputs(inputs),
        atol=_REFERENCE_ATOL,
        rtol=_REFERENCE_RTOL,
    )
    np.testing.assert_array_equal(actual_out[cfg.num_active_seqs :], 0.0)

  def test_page_major_tuning_keyword_overrides_match_reference(self):
    cfg = configs.RpaDecodeBenchmarkConfig(
        num_seqs=8,
        kv_len=1024,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim=256,
        page_size=256,
        dtype=jnp.bfloat16,
        kv_dtype=jnp.float8_e4m3fn,
        ragged=True,
        signed_inputs=True,
        sm_scale=1.0 / math.sqrt(256),
        page_major=True,
    )
    inputs = configs.make_rpa_decode_inputs(cfg)
    jitted = jax.jit(
        champion_page_major.ragged_paged_attention_decode_jax_k,
        static_argnames=(
            "sm_scale",
            "pages_per_kv_block",
            *champion_page_major.JAX_K_PAGE_MAJOR_TUNING_ARGNAMES,
        ),
        donate_argnames=("kv_cache",),
    )
    exe = jitted.lower(
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.kv_cache_5d,
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
        sm_scale=cfg.sm_scale,
        pages_per_kv_block=4,
        seq_batch=2,
        helper_scoped_vmem_kib=1024,
        pv_max_k_tiles=1024,
        interleave_way=2,
        q_vmem_max_kib=128,
    ).compile(compiler_options=cfg.compiler_options)
    actual_out, _ = exe(
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.kv_cache_5d.copy(),
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
    )
    expected = _reference_outputs(inputs)
    np.testing.assert_allclose(
        np.asarray(actual_out[: cfg.num_active_seqs], dtype=np.float32),
        expected,
        atol=_REFERENCE_ATOL,
        rtol=_REFERENCE_RTOL,
    )

  @parameterized.named_parameters(
      (
          "qwen3_4b_fp8_h4_d128",
          16,
          4,
          128,
          jnp.float8_e4m3fn,
      ),
      (
          "qwen3_0_6b_fp8_h4_d128",
          8,
          4,
          128,
          jnp.float8_e4m3fn,
      ),
      (
          "qwen35_4b_fp8_h2_d256",
          8,
          2,
          256,
          jnp.float8_e4m3fn,
      ),
      (
          "odd_h3_fp8_d128",
          6,
          3,
          128,
          jnp.float8_e4m3fn,
      ),
      (
          "bf16_h4_d128",
          16,
          4,
          128,
          jnp.bfloat16,
      ),
  )
  def test_batched_multi_kv_head_matches_reference_and_reference(
      self,
      num_q_heads: int,
      num_kv_heads: int,
      head_dim: int,
      kv_dtype: Any,
  ):
    cfg = _Config(
        num_seqs=16,
        kv_len=4096,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=256,
        dtype=jnp.bfloat16,
        kv_dtype=kv_dtype,
        ragged=True,
        signed_inputs=True,
        sm_scale=1.0 / math.sqrt(head_dim),
        page_major=True,
    )
    inputs = configs.make_rpa_decode_inputs(cfg)
    dims = configs.make_rpa_dims(
        inputs.q,
        inputs.k,
        inputs.kv_cache_5d,
        inputs.page_indices,
        cfg.num_seqs,
        cfg.kv_len,
        pages_per_kv_block=champion_page_major._default_5d_pages_per_step(
            cfg.num_seqs,
            cfg.kv_len // cfg.page_size,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            page_size=cfg.page_size,
            kv_dtype=kv_dtype,
        ),
    )
    seq_batch, ppb_seq = champion_page_major._select_batched_1head_split(
        dims, cfg.kv_len
    )
    self.assertGreater(seq_batch, 0)
    self.assertGreater(ppb_seq, 0)
    self._run_and_check_5d(cfg, check_reference=True)

  def test_batched_multi_kv_head_update_kv_cache_false(self):
    cfg = _Config(
        num_seqs=8,
        kv_len=2048,
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=128,
        page_size=256,
        dtype=jnp.bfloat16,
        kv_dtype=jnp.float8_e4m3fn,
        ragged=True,
        signed_inputs=True,
        sm_scale=1.0 / math.sqrt(128),
        page_major=True,
    )
    inputs = configs.make_rpa_decode_inputs(cfg)
    # Prepopulate cache with the new token via reference.
    ref_out, populated_cache = baseline.reference_rpa_v3(
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.kv_cache_5d.copy(),
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
        sm_scale=cfg.sm_scale,
    )
    jitted = jax.jit(
        champion_page_major.ragged_paged_attention_decode_jax_k,
        static_argnames=("sm_scale", "update_kv_cache"),
        donate_argnames=("kv_cache",),
    )
    exe = jitted.lower(
        inputs.q,
        inputs.k,
        inputs.v,
        populated_cache,
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
        sm_scale=cfg.sm_scale,
        update_kv_cache=False,
    ).compile(compiler_options=cfg.compiler_options)
    actual_out, actual_cache = exe(
        inputs.q,
        inputs.k,
        inputs.v,
        populated_cache.copy(),
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
    )
    np.testing.assert_array_equal(
        np.asarray(actual_cache.view(jnp.uint8)),
        np.asarray(populated_cache.view(jnp.uint8)),
    )
    np.testing.assert_allclose(
        np.asarray(actual_out[: cfg.num_active_seqs], dtype=np.float32),
        np.asarray(ref_out[: cfg.num_active_seqs], dtype=np.float32),
        atol=_EDGE_REF_ATOL,
        rtol=_EDGE_REF_RTOL,
    )

  def test_outer_jit_cond_while_multi_kv_head_zero_kv_pool_copy(self):
    # Simulates vLLM's decode vs prefill cond + plain JAX pipelined while loop on
    # a Qwen3-4B-shaped FP8 KV pool and verifies Fix 2a + Fix 2b leave zero
    # full KV pool relayout copies in the compiled HLO.
    cfg = _Config(
        num_seqs=16,
        kv_len=9216,
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=128,
        page_size=256,
        min_num_pages=640,
        dtype=jnp.bfloat16,
        kv_dtype=jnp.float8_e4m3fn,
        ragged=True,
        signed_inputs=True,
        sm_scale=1.0 / math.sqrt(128),
        page_major=True,
    )
    inputs = configs.make_rpa_decode_inputs(cfg)

    @functools.partial(jax.jit, donate_argnames=("kv_cache",))
    def step_fn(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist):
      return jax.lax.cond(
          dist[0] > 0,
          lambda args: rpa_decode.ragged_paged_attention_decode_jax_k(
              *args, sm_scale=cfg.sm_scale
          ),
          lambda args: (args[0], args[3]),
          (q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, dist),
      )

    exe = step_fn.lower(
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.kv_cache_5d,
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
    ).compile(compiler_options=cfg.compiler_options)
    hlo_text = exe.as_text()
    self.assertIsNotNone(hlo_text)
    assert hlo_text is not None
    pool_shape_str = (
        f"f8e4m3fn[{','.join(str(d) for d in inputs.kv_cache_5d.shape)}]"
    )
    full_pool_copies = [
        line.strip()
        for line in hlo_text.splitlines()
        if pool_shape_str in line and " copy(" in line
    ]
    self.assertEmpty(
        full_pool_copies,
        f"Expected 0 full KV-pool relayout copies, found: {full_pool_copies}",
    )

  def test_two_branch_cond_multi_layer_multi_kv_head_zero_kv_copies(self):
    # Mirrors vLLM + kernel_swap: per layer `cond(mixed, decode)` where both
    # branches run the plain JAX decode kernel and the mixed branch additionally
    # reads and writes cache pages with plain JAX ops. Neither the full pool
    # nor any gathered KV block may be relayouted.
    cfg = _Config(
        num_seqs=16,
        kv_len=9216,
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=128,
        page_size=256,
        min_num_pages=640,
        dtype=jnp.bfloat16,
        kv_dtype=jnp.float8_e4m3fn,
        ragged=True,
        signed_inputs=True,
        sm_scale=1.0 / math.sqrt(128),
        page_major=True,
    )
    inputs = configs.make_rpa_decode_inputs(cfg)
    num_pages, page_size, hp, kvp, d = inputs.kv_cache_5d.shape

    def _decode(args):
      return rpa_decode.ragged_paged_attention_decode_jax_k(
          *args, sm_scale=cfg.sm_scale
      )

    def _mixed(args):
      out, cache = _decode(args)
      page_indices = args[5]

      def _page_body(p, carry):
        o_acc, c_buf = carry
        page = jnp.clip(page_indices[p], 0, num_pages - 1)
        page_kv = jax.lax.dynamic_slice(
            c_buf, (page, 0, 0, 0, 0), (1, page_size, hp, kvp, d)
        ).reshape(page_size, hp * kvp, d)
        o_acc = o_acc + jnp.sum(page_kv.astype(jnp.float32), axis=(0, 1))
        c_buf = jax.lax.dynamic_update_slice(
            c_buf, page_kv[:1].reshape(1, 1, hp, kvp, d), (page, 0, 0, 0, 0)
        )
        return o_acc, c_buf

      o_acc, cache = jax.lax.fori_loop(
          0, 4, _page_body, (jnp.zeros((d,), jnp.float32), cache)
      )
      return out + o_acc.astype(out.dtype)[None, None, :], cache

    @functools.partial(jax.jit, donate_argnames=("caches",))
    def step_fn(q, k, v, caches, kv_lens, page_indices, cu_q_lens, dist):
      outs, new_caches = [], []
      for cache in caches:
        out, cache = jax.lax.cond(
            dist[0] < dist[2],
            _mixed,
            _decode,
            (q, k, v, cache, kv_lens, page_indices, cu_q_lens, dist),
        )
        outs.append(out)
        new_caches.append(cache)
      return outs, tuple(new_caches)

    caches = (
        inputs.kv_cache_5d,
        jnp.array(inputs.kv_cache_5d, copy=True),
    )
    exe = step_fn.lower(
        inputs.q,
        inputs.k,
        inputs.v,
        caches,
        inputs.kv_lens,
        inputs.page_indices,
        inputs.cu_q_lens,
        inputs.distribution,
    ).compile(compiler_options=cfg.compiler_options)
    hlo_text = exe.as_text()
    assert hlo_text is not None
    block_suffix = f",{page_size},{hp},{kvp},{d}]"
    kv_copies = [
        line.strip()[:240]
        for line in hlo_text.splitlines()
        if " copy(" in line
        and line.strip().split(" = ", 1)[-1].startswith("f8e4m3fn[")
        and block_suffix in line.split(" copy(", 1)[0]
    ]
    self.assertEmpty(
        kv_copies,
        f"Expected 0 KV pool / KV block relayout copies, found: {kv_copies}",
    )

  def test_vllm_shard_map_named_sharding_zero_kv_copies(self):
    # Mirrors vLLM step_fn_impl on Qwen3-4B (TP=2): NamedSharding without
    # explicit Layout, out_shardings, donate_argnames, shard_map, and per layer
    # jax.lax.cond(_mixed_tail, _decode_only).
    devices = jax.devices()
    if len(devices) < 2:
      self.skipTest("Requires at least 2 TPU devices for TP=2 shard_map.")
    cfg = _Config(
        num_seqs=16,
        kv_len=9216,
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=128,
        page_size=256,
        min_num_pages=640,
        dtype=jnp.bfloat16,
        kv_dtype=jnp.float8_e4m3fn,
        ragged=True,
        signed_inputs=True,
        sm_scale=1.0 / math.sqrt(128),
        page_major=True,
    )
    inputs = configs.make_rpa_decode_inputs(cfg)
    mesh = jax.sharding.Mesh(np.array(devices[:2]), ("model",))
    P = jax.sharding.PartitionSpec
    q_global = jax.device_put(
        jnp.concatenate([inputs.q, inputs.q], axis=1),
        jax.sharding.NamedSharding(mesh, P(None, "model", None)),
    )
    k_global = jax.device_put(
        jnp.concatenate([inputs.k, inputs.k], axis=1),
        jax.sharding.NamedSharding(mesh, P(None, "model", None)),
    )
    v_global = jax.device_put(
        jnp.concatenate([inputs.v, inputs.v], axis=1),
        jax.sharding.NamedSharding(mesh, P(None, "model", None)),
    )
    kv_sharding = jax.sharding.NamedSharding(mesh, P(None, None, "model"))
    kv0 = jax.device_put(
        jnp.concatenate([inputs.kv_cache_5d, inputs.kv_cache_5d], axis=2),
        kv_sharding,
    )
    kv1 = jax.device_put(
        jnp.concatenate([inputs.kv_cache_5d, inputs.kv_cache_5d], axis=2),
        kv_sharding,
    )
    rep = jax.sharding.NamedSharding(mesh, P())
    kl_g = jax.device_put(inputs.kv_lens, rep)
    pi_g = jax.device_put(inputs.page_indices, rep)
    cq_g = jax.device_put(inputs.cu_q_lens, rep)
    dist_g = jax.device_put(inputs.distribution, rep)
    num_pages, page_size, hp, kvp, d = inputs.kv_cache_5d.shape

    def _decode(args):
      return rpa_decode.ragged_paged_attention_decode_jax_k(
          *args, sm_scale=cfg.sm_scale
      )

    def _mixed(args):
      out, cache = _decode(args)
      page_indices = args[5]

      def _page_body(p, carry):
        o_acc, c_buf = carry
        page = jnp.clip(page_indices[p], 0, num_pages - 1)
        page_kv = jax.lax.dynamic_slice(
            c_buf, (page, 0, 0, 0, 0), (1, page_size, hp, kvp, d)
        ).reshape(page_size, hp * kvp, d)
        o_acc = o_acc + jnp.sum(page_kv.astype(jnp.float32), axis=(0, 1))
        c_buf = jax.lax.dynamic_update_slice(
            c_buf, page_kv[:1].reshape(1, 1, hp, kvp, d), (page, 0, 0, 0, 0)
        )
        return o_acc, c_buf

      o_acc, cache = jax.lax.fori_loop(
          0, 4, _page_body, (jnp.zeros((d,), jnp.float32), cache)
      )
      return out + o_acc.astype(out.dtype)[None, None, :], cache

    @jax.jit
    @functools.partial(
        jax.shard_map,
        mesh=mesh,
        in_specs=(
            P(None, "model", None),
            P(None, "model", None),
            P(None, "model", None),
            P(None, None, "model"),
            P(),
            P(),
            P(),
            P(),
        ),
        out_specs=(P(None, "model", None), P(None, None, "model")),
        check_vma=False,
    )
    def _layer_attn(q, k, v, cache, kv_lens, page_indices, cu_q_lens, dist):
      return jax.lax.cond(
          dist[0] < dist[2],
          _mixed,
          _decode,
          (q, k, v, cache, kv_lens, page_indices, cu_q_lens, dist),
      )

    caches = tuple(
        jax.device_put(
            jnp.concatenate([inputs.kv_cache_5d, inputs.kv_cache_5d], axis=2),
            kv_sharding,
        )
        for _ in range(4)
    )
    cache_shardings = jax.tree.map(lambda c: c.sharding, caches)
    hidden_sharding = jax.sharding.NamedSharding(mesh, P(None, "model", None))

    @functools.partial(
        jax.jit,
        out_shardings=(cache_shardings, hidden_sharding),
        donate_argnames=("caches",),
    )
    def step_fn(q, k, v, caches, kv_lens, page_indices, cu_q_lens, dist):
      new_caches = []
      acc = q
      for cache in caches:
        acc, cache = _layer_attn(
            acc, k, v, cache, kv_lens, page_indices, cu_q_lens, dist
        )
        new_caches.append(cache)
      return tuple(new_caches), acc

    vllm_opts: dict[str, Any] = dict(cfg.compiler_options)
    vllm_opts.update({
        "xla_tpu_all_gather_collective_matmul_mode": "post_spmd_conservative",
        "xla_tpu_reduce_scatter_collective_matmul_mode": (
            "post_spmd_conservative"
        ),
        "xla_tpu_use_minor_sharding_for_major_trivial_input": "true",
        "xla_tpu_scoped_vmem_limit_kib": "24576",
        "xla_while_loop_unroll_count": "0",
    })
    exe = step_fn.lower(
        q_global, k_global, v_global, caches, kl_g, pi_g, cq_g, dist_g
    ).compile(compiler_options=vllm_opts)
    hlo_text = exe.as_text()
    assert hlo_text is not None
    block_suffix = f",{page_size},{hp},{kvp},{d}]"
    kv_copies = [
        line.strip()[:240]
        for line in hlo_text.splitlines()
        if " copy(" in line
        and line.strip().split(" = ", 1)[-1].startswith("f8e4m3fn[")
        and block_suffix in line.split(" copy(", 1)[0]
    ]
    self.assertEmpty(
        kv_copies,
        f"Expected 0 KV pool / KV block relayout copies, found: {kv_copies}",
    )


if __name__ == "__main__":
  absltest.main()
