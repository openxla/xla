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

"""Unit and Hypothesis correctness tests for plain JAX Fused Conv1D GDN kernels."""

import functools
import re
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import hypothesis
from hypothesis import strategies as st
import jax
import jax.numpy as jnp
import numpy as np

from xla.jax_kernels import fused_conv1d_gdn
from xla.jax_kernels.fused_conv1d_gdn import reference as baseline
from xla.jax_kernels.fused_conv1d_gdn import champion
from xla.jax_kernels.fused_conv1d_gdn import configs

STATIC_ARGNAMES = (
    "n_kq",
    "n_v",
    "d_k",
    "d_v",
    "kernel_size",
    "num_spec_tokens",
)

LOCAL_ATTENTION_CASES = (
    dict(
        testcase_name="prefill_2048",
        max_reqs=1,
        lengths=[2048],
        q_loc=[0, 2048],
        distribution=[0, 1, 1],
    ),
    dict(
        testcase_name="prefill_8192",
        max_reqs=1,
        lengths=[8192],
        q_loc=[0, 8192],
        distribution=[0, 0, 3],
    ),
    dict(
        testcase_name="mixed",
        max_reqs=3,
        lengths=[256, 128, 128],
        q_loc=[0, 256, 384, 512],
        distribution=[0, 3, 3],
    ),
    dict(
        testcase_name="decode_only",
        max_reqs=64,
        lengths=[1] * 64,
        q_loc=list(range(65)),
        distribution=[64, 64, 64],
    ),
    dict(
        testcase_name="mixed_prefill_decode",
        max_reqs=11,
        lengths=[1] * 8 + [128, 128, 256],
        q_loc=[0, 1, 2, 3, 4, 5, 6, 7, 8, 136, 264, 520],
        distribution=[8, 11, 11],
    ),
    dict(
        testcase_name="padded_mixed_prefill",
        max_reqs=16,
        lengths=[128, 64, 32, 16, 8],
        q_loc=[0, 128, 192, 224, 240, 248] + [1] * 11,
        distribution=[0, 5, 5],
    ),
    dict(
        testcase_name="padded_decode_only",
        max_reqs=512,
        lengths=[1] * 64,
        q_loc=list(range(65)) + [1] * 448,
        distribution=[64, 64, 64],
    ),
    dict(
        testcase_name="long_context",
        max_reqs=2,
        lengths=[65536, 65536],
        q_loc=[0, 65536, 131072],
        distribution=[0, 2, 2],
    ),
    dict(
        testcase_name="long_context_ragged",
        max_reqs=2,
        lengths=[1, 131071],
        q_loc=[0, 1, 131072],
        distribution=[0, 2, 2],
    ),
)

SPEC_CASES = (
    dict(
        testcase_name="spec_windows",
        spec_lengths=(5, 3, 1),
        read_offsets=(2, 0, 4),
        prefill_lengths=(),
    ),
    dict(
        testcase_name="spec_windows_padded",
        spec_lengths=(5, 1, 3, 2, 4),
        read_offsets=(0, 1, 2, 3, 4),
        prefill_lengths=(),
    ),
    dict(
        testcase_name="spec_and_prefill",
        spec_lengths=(5, 2),
        read_offsets=(3, 1),
        prefill_lengths=(64,),
    ),
)


class GdnKernelsTest(parameterized.TestCase):

  def _assert_matches_reference(self, kwargs: dict[str, Any], label: str):
    jax_k_fn = jax.jit(
        champion.fused_conv1d_gdn_jax_k, static_argnames=STATIC_ARGNAMES
    )
    (actual_conv, actual_rec), actual_out = jax_k_fn(**kwargs)
    (ref_conv, ref_rec), ref_out = baseline.fused_conv1d_gdn_reference(**kwargs)

    self.assertEqual(actual_out.dtype, ref_out.dtype)
    self.assertEqual(actual_conv.dtype, ref_conv.dtype)
    self.assertEqual(actual_rec.dtype, ref_rec.dtype)

    np.testing.assert_allclose(
        np.asarray(actual_out, dtype=np.float32),
        np.asarray(ref_out, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
        err_msg=f"Output mismatch vs reference on {label}",
    )
    np.testing.assert_allclose(
        np.asarray(actual_conv, dtype=np.float32),
        np.asarray(ref_conv, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
        err_msg=f"Conv state mismatch vs reference on {label}",
    )
    np.testing.assert_allclose(
        np.asarray(actual_rec, dtype=np.float32),
        np.asarray(ref_rec, dtype=np.float32),
        rtol=1e-2,
        atol=1e-2,
        err_msg=f"Recurrent state mismatch vs reference on {label}",
    )

  @parameterized.named_parameters(*LOCAL_ATTENTION_CASES)
  def test_0_local_attention_cases_vs_reference(
      self,
      max_reqs: int,
      lengths: list[int],
      q_loc: list[int],
      distribution: list[int],
  ):
    cfg = configs.GdnBenchmarkConfig(
        name="local_case",
        lengths=tuple(lengths),
        max_reqs=max_reqs,
        distribution=(distribution[0], distribution[1], distribution[2]),
        n_kq=2,
        n_v=8,
        d_k=128,
        d_v=128,
        kernel_size=4,
        dtype=jnp.float32,
        state_dtype=jnp.float32,
    )
    kwargs = configs.make_gdn_inputs(jax.random.PRNGKey(42), cfg)
    kwargs["query_start_loc"] = jnp.asarray(q_loc, dtype=jnp.int32)
    kwargs["seq_lens"] = jnp.asarray(
        kwargs["query_start_loc"][1 : max_reqs + 1]
        - kwargs["query_start_loc"][:max_reqs],
        dtype=jnp.int32,
    )
    self._assert_matches_reference(kwargs, f"local_{max_reqs}_{len(lengths)}")

  @parameterized.named_parameters(
      *[(cfg.name, cfg) for cfg in configs.GDN_BENCHMARK_CONFIGS]
  )
  def test_1_benchmark_configs_vs_reference(self, cfg: configs.GdnBenchmarkConfig):
    kwargs = configs.make_gdn_inputs(jax.random.PRNGKey(101), cfg)
    self._assert_matches_reference(kwargs, cfg.name)

  def test_2_continuation_and_stale_slot_isolation(self):
    cfg_fresh = configs.GdnBenchmarkConfig(
        name="stale_check",
        lengths=(64, 64),
        context_lens=0,
        n_kq=2,
        n_v=8,
        dtype=jnp.float32,
        state_dtype=jnp.float32,
    )
    kwargs_stale = configs.make_gdn_inputs(jax.random.PRNGKey(202), cfg_fresh)
    kwargs_zero = dict(kwargs_stale)
    kwargs_zero["conv_state"] = jnp.zeros_like(kwargs_stale["conv_state"])
    kwargs_zero["recurrent_state"] = jnp.zeros_like(
        kwargs_stale["recurrent_state"]
    )

    jax_k_fn = jax.jit(
        champion.fused_conv1d_gdn_jax_k, static_argnames=STATIC_ARGNAMES
    )
    (conv_s, rec_s), out_s = jax_k_fn(**kwargs_stale)
    (conv_z, rec_z), out_z = jax_k_fn(**kwargs_zero)

    np.testing.assert_allclose(out_s, out_z, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(conv_s[1:3], conv_z[1:3], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rec_s[1:3], rec_z[1:3], rtol=1e-5, atol=1e-5)

    # Continuation prefill: 2 chunks of 64 tokens vs 1 shot of 128 tokens.
    cfg_full = configs.GdnBenchmarkConfig(
        name="cont_full",
        lengths=(128,),
        context_lens=0,
        n_kq=2,
        n_v=8,
        dtype=jnp.float32,
        state_dtype=jnp.float32,
    )
    kw_full = configs.make_gdn_inputs(jax.random.PRNGKey(303), cfg_full)
    kw_full["conv_state"] = jnp.zeros_like(kw_full["conv_state"])
    kw_full["recurrent_state"] = jnp.zeros_like(kw_full["recurrent_state"])
    (conv_full, rec_full), out_full = jax_k_fn(**kw_full)

    kw_a = dict(kw_full)
    kw_a["qkv"] = kw_full["qkv"][:64]
    kw_a["b"] = kw_full["b"][:64]
    kw_a["a"] = kw_full["a"][:64]
    kw_a["query_start_loc"] = jnp.array([0, 64], dtype=jnp.int32)
    kw_a["seq_lens"] = jnp.array([64], dtype=jnp.int32)
    (conv_a, rec_a), out_a = jax_k_fn(**kw_a)

    kw_b = dict(kw_full)
    kw_b["qkv"] = kw_full["qkv"][64:]
    kw_b["b"] = kw_full["b"][64:]
    kw_b["a"] = kw_full["a"][64:]
    kw_b["conv_state"] = conv_a
    kw_b["recurrent_state"] = rec_a
    kw_b["query_start_loc"] = jnp.array([0, 64], dtype=jnp.int32)
    kw_b["seq_lens"] = jnp.array([128], dtype=jnp.int32)
    (conv_b, rec_b), out_b = jax_k_fn(**kw_b)

    np.testing.assert_allclose(out_a, out_full[:64], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(out_b, out_full[64:], rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(conv_b, conv_full, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(rec_b, rec_full, rtol=1e-2, atol=1e-2)

  @parameterized.named_parameters(*SPEC_CASES)
  def test_3_speculative_verify_and_read_offsets_vs_reference(
      self,
      spec_lengths: tuple[int, ...],
      read_offsets: tuple[int, ...],
      prefill_lengths: tuple[int, ...],
  ):
    lengths = tuple(spec_lengths) + tuple(prefill_lengths)
    num_spec_seqs = len(spec_lengths)
    ctx_lens = tuple([16] * num_spec_seqs + [0] * len(prefill_lengths))
    ro_tuple = tuple(read_offsets) + (0,) * len(prefill_lengths)
    cfg = configs.GdnBenchmarkConfig(
        name="spec_verify",
        lengths=lengths,
        context_lens=ctx_lens,
        num_decode_seqs=num_spec_seqs,
        num_spec_tokens=4,
        read_offsets=ro_tuple,
        n_kq=2,
        n_v=8,
        dtype=jnp.float32,
        state_dtype=jnp.float32,
    )
    kwargs = configs.make_gdn_inputs(jax.random.PRNGKey(404), cfg)
    self._assert_matches_reference(kwargs, f"spec_{lengths}")

  def test_3b_split_read_write_state_slots_and_isolation(self):
    jax_k_fn = jax.jit(
        champion.fused_conv1d_gdn_jax_k, static_argnames=STATIC_ARGNAMES
    )
    cfg_full = configs.GdnBenchmarkConfig(
        name="split_slots",
        lengths=(64,),
        context_lens=0,
        max_reqs=2,
        n_kq=2,
        n_v=8,
        dtype=jnp.float32,
        state_dtype=jnp.float32,
    )
    kw_full = configs.make_gdn_inputs(jax.random.PRNGKey(415), cfg_full)
    kw_full["conv_state"] = jnp.zeros_like(kw_full["conv_state"])
    kw_full["recurrent_state"] = jnp.zeros_like(kw_full["recurrent_state"])
    kw_full["query_start_loc"] = jnp.array([0, 64], dtype=jnp.int32)
    kw_full["state_indices"] = jnp.array([1], dtype=jnp.int32)
    kw_full["read_state_indices"] = jnp.array([1], dtype=jnp.int32)
    kw_full["read_offsets"] = jnp.array([0], dtype=jnp.int32)
    kw_full["distribution"] = jnp.array([0, 1, 1], dtype=jnp.int32)
    kw_full["seq_lens"] = jnp.array([64], dtype=jnp.int32)
    (_, _), out_ref = jax_k_fn(**kw_full)

    kw_a = dict(kw_full)
    kw_a["qkv"] = kw_full["qkv"][:32]
    kw_a["b"] = kw_full["b"][:32]
    kw_a["a"] = kw_full["a"][:32]
    kw_a["query_start_loc"] = jnp.array([0, 32], dtype=jnp.int32)
    kw_a["seq_lens"] = jnp.array([32], dtype=jnp.int32)
    (conv_a, rec_a), _ = jax_k_fn(**kw_a)

    kw_b = dict(kw_full)
    kw_b["qkv"] = kw_full["qkv"][32:]
    kw_b["b"] = kw_full["b"][32:]
    kw_b["a"] = kw_full["a"][32:]
    kw_b["conv_state"] = conv_a
    kw_b["recurrent_state"] = rec_a
    kw_b["query_start_loc"] = jnp.array([0, 32], dtype=jnp.int32)
    kw_b["state_indices"] = jnp.array([2], dtype=jnp.int32)
    kw_b["read_state_indices"] = jnp.array([1], dtype=jnp.int32)
    kw_b["seq_lens"] = jnp.array([64], dtype=jnp.int32)
    (conv_b, rec_b), out_b = jax_k_fn(**kw_b)

    np.testing.assert_allclose(out_b, out_ref[32:], rtol=1e-2, atol=1e-2)
    np.testing.assert_array_equal(conv_b[1], conv_a[1])
    np.testing.assert_array_equal(rec_b[1], rec_a[1])

    # Security isolation: NaN in slot 2 must not corrupt sequence 0 (slot 1).
    cfg_sec = configs.GdnBenchmarkConfig(
        name="sec_iso",
        lengths=(128, 128),
        context_lens=0,
        n_kq=2,
        n_v=8,
        dtype=jnp.float32,
        state_dtype=jnp.float32,
    )
    kw_clean = configs.make_gdn_inputs(jax.random.PRNGKey(416), cfg_sec)
    kw_clean["conv_state"] = jnp.zeros_like(kw_clean["conv_state"])
    kw_clean["recurrent_state"] = jnp.zeros_like(kw_clean["recurrent_state"])
    (_, _), out_clean = jax_k_fn(**kw_clean)

    kw_mal = dict(kw_clean)
    kw_mal["recurrent_state"] = kw_clean["recurrent_state"].at[2].set(jnp.nan)
    (_, _), out_mal = jax_k_fn(**kw_mal)
    np.testing.assert_allclose(out_mal[:128], out_clean[:128], rtol=0, atol=0)

  @hypothesis.given(
      dtype=st.sampled_from([jnp.bfloat16, jnp.float32]),
      has_bias=st.sampled_from([False, True]),
      context_len=st.sampled_from([0, 64]),
  )
  @hypothesis.settings(max_examples=4, deadline=None)
  def test_4_hypothesis_vs_reference(
      self, dtype: Any, has_bias: bool, context_len: int
  ):
    cfg = configs.GdnBenchmarkConfig(
        name="hyp",
        lengths=(128,),
        context_lens=context_len,
        n_kq=2,
        n_v=8,
        dtype=dtype,
        state_dtype=dtype,
    )
    kwargs = configs.make_gdn_inputs(
        jax.random.PRNGKey(505 + context_len), cfg, has_bias=has_bias
    )
    self._assert_matches_reference(kwargs, f"hyp_{dtype}_{has_bias}")

  @parameterized.named_parameters(
      dict(testcase_name="bucket64_tokens1024", seed=0),
      dict(testcase_name="bucket64_tokens1024_b", seed=1),
      dict(testcase_name="bucket64_tokens1024_c", seed=2),
      dict(testcase_name="bucket64_tokens1024_d", seed=3),
      dict(
          testcase_name="bucket32_nv16", seed=4, max_num_seqs=32, n_kq=4, n_v=16
      ),
      dict(testcase_name="bucket32_nkq4", seed=5, max_num_seqs=32, n_kq=4),
      dict(testcase_name="f32_states", seed=6, state_dtype=jnp.float32),
      dict(testcase_name="spec_window_3", seed=7, num_spec_tokens=3),
  )
  def test_7_random_serving_steps_vs_reference(self, seed: int, **overrides: Any):
    cfg = configs.make_serving_step_config(seed, **overrides)
    kwargs = configs.make_gdn_inputs(jax.random.PRNGKey(800 + seed), cfg)
    self._assert_matches_reference(kwargs, cfg.name)

  @parameterized.named_parameters(
      dict(testcase_name="decode", seed=10, max_num_batched_tokens=32),
      dict(testcase_name="mixed", seed=11),
  )
  def test_8_unused_pool_slots_untouched(self, seed: int, **overrides: Any):
    cfg = configs.make_serving_step_config(seed, **overrides)
    kwargs = configs.make_gdn_inputs(jax.random.PRNGKey(900 + seed), cfg)
    num_seqs = cfg.num_seqs
    window = cfg.num_spec_tokens + 1
    used = np.zeros(cfg.num_blocks, dtype=bool)
    for s in np.asarray(kwargs["state_indices"])[:num_seqs]:
      used[s : s + window] = True
    conv_in = np.asarray(kwargs["conv_state"])
    rec_in = np.asarray(kwargs["recurrent_state"])
    jax_k_fn = jax.jit(
        champion.fused_conv1d_gdn_jax_k, static_argnames=STATIC_ARGNAMES
    )
    (conv_out, rec_out), _ = jax_k_fn(**kwargs)
    np.testing.assert_array_equal(np.asarray(conv_out)[~used], conv_in[~used])
    np.testing.assert_array_equal(np.asarray(rec_out)[~used], rec_in[~used])

  @parameterized.named_parameters(
      dict(testcase_name="decode_8", lengths=(1,) * 8),
      dict(testcase_name="decode_16", lengths=(1,) * 16),
      dict(testcase_name="decode_64", lengths=(1,) * 64),
      dict(testcase_name="decode_7_prefill_2048", lengths=(1,) * 7 + (2048,)),
  )
  def test_6_donated_conv_state_keeps_input_layout(
      self, lengths: tuple[int, ...]
  ):
    # Serving feeds each step's donated state into the next step, so the output
    # layout must match XLA's default entry layout for every pool size.
    cfg = configs.GdnBenchmarkConfig(
        name="donate", lengths=lengths, context_lens=64
    )
    kwargs = configs.make_gdn_inputs(jax.random.PRNGKey(707), cfg)
    in_layout = getattr(kwargs["conv_state"], "format").layout
    jax_k_fn = jax.jit(
        champion.fused_conv1d_gdn_jax_k,
        static_argnames=STATIC_ARGNAMES,
        donate_argnames=("conv_state", "recurrent_state"),
    )
    (new_conv, _), _ = jax_k_fn(**kwargs)
    self.assertEqual(getattr(new_conv, "format").layout, in_layout)

  def test_6b_general_path_keeps_conv_layout_without_relayout(self):
    # Spec verify takes the general kernel. With 16 slots XLA's default conv
    # layout is transposed, so the kernel must emit it directly instead of
    # leaving XLA to relayout the whole donated conv state in HBM.
    cfg = configs.GdnBenchmarkConfig(
        name="general_layout",
        lengths=(3, 2, 1),
        context_lens=64,
        num_spec_tokens=4,
        conv_dtype=jnp.float32,
        pool_slots=16,
    )
    kwargs = configs.make_gdn_inputs(jax.random.PRNGKey(708), cfg)
    jax_k_fn = jax.jit(
        champion.fused_conv1d_gdn_jax_k,
        static_argnames=STATIC_ARGNAMES,
        donate_argnames=("conv_state", "recurrent_state"),
    )
    hlo = jax_k_fn.lower(**kwargs).compile().as_text() or ""
    hbm_relayout = r"\n  %copy[.0-9]* = f32\[16,3,1536\]\{2,0,1:T\([0-9,]*\)\}"
    self.assertEmpty(re.findall(hbm_relayout, hlo))

  def test_5_hlo_invariants(self):
    cfg = configs.GDN_BENCHMARK_CONFIGS[0]
    kwargs = configs.make_gdn_inputs(jax.random.PRNGKey(606), cfg)
    jax_k_fn = jax.jit(
        fused_conv1d_gdn.fused_conv1d_gdn_jax_k, static_argnames=STATIC_ARGNAMES
    )
    lowered = jax_k_fn.lower(**kwargs)
    hlo_text = lowered.as_text()
    self.assertNotIn("pallas_call", hlo_text)
    self.assertNotIn("tpu_custom_call", hlo_text)

  def test_9_decode_updates_donated_pool_in_place(self):
    # A bucket whose rows tile the pool reads each tile from the loop carry, so
    # XLA must not copy the whole recurrent pool in or out of the loop.
    cfg = configs.GdnBenchmarkConfig(
        name="pool_in_place",
        lengths=(1,) * 64,
        context_lens=64,
        state_dtype=jnp.bfloat16,
        conv_dtype=jnp.float32,
        pool_slots=257,
    )
    kwargs = configs.make_gdn_inputs(jax.random.PRNGKey(909), cfg)
    jax_k_fn = jax.jit(
        champion.fused_conv1d_gdn_jax_k,
        static_argnames=STATIC_ARGNAMES,
        donate_argnames=("conv_state", "recurrent_state"),
    )
    hlo = jax_k_fn.lower(**kwargs).compile().as_text() or ""
    # Copies that are roots of in place aliased fusions are not real copies.
    pool_copy = r"\n  %copy[.0-9]* = bf16\[257,8,(?:16,8,)?128(?:,128)?\]"
    self.assertEmpty(re.findall(pool_copy, hlo))

  def test_10_scattered_decode_padded_bucket_matches_reference(self):
    # Padded decode bucket where batch_size > max_reqs and state_indices are
    # noncontiguous (typical serving layout after vLLM condense).
    cfg_small = configs.GdnBenchmarkConfig(
        name="scattered_decode_c4",
        lengths=(1,) * 16,
        max_reqs=8,
        distribution=(4, 4, 4),
        context_lens=64,
        dtype=jnp.bfloat16,
        state_dtype=jnp.bfloat16,
        conv_dtype=jnp.bfloat16,
        pool_slots=9,
    )
    kwargs = configs.make_gdn_inputs(jax.random.PRNGKey(1010), cfg_small)
    kwargs["query_start_loc"] = jnp.array(
        [0, 1, 2, 3, 4, 4, 4, 4, 4], dtype=jnp.int32
    )
    kwargs["state_indices"] = jnp.array(
        [7, 2, 5, 1, 0, 0, 0, 0], dtype=jnp.int32
    )
    kwargs["read_state_indices"] = kwargs["state_indices"]
    kwargs["seq_lens"] = jnp.array([65, 129, 1, 33, 0, 0, 0, 0], dtype=jnp.int32)
    self._assert_matches_reference(kwargs, "scattered_decode_c4")

    # Large pool scattered decode routed to tiled _scattered_decode_jax_k_kernel.
    cfg_large = configs.GdnBenchmarkConfig(
        name="scattered_decode_large_pool",
        lengths=(1,) * 16,
        max_reqs=16,
        distribution=(12, 12, 12),
        context_lens=64,
        dtype=jnp.bfloat16,
        state_dtype=jnp.bfloat16,
        conv_dtype=jnp.bfloat16,
        pool_slots=65,
    )
    kwargs_lg = configs.make_gdn_inputs(jax.random.PRNGKey(1011), cfg_large)
    kwargs_lg["query_start_loc"] = jnp.array(
        list(range(13)) + [12, 12, 12, 12], dtype=jnp.int32
    )
    kwargs_lg["state_indices"] = jnp.array(
        [61, 14, 53, 3, 42, 27, 8, 59, 19, 36, 48, 2, 0, 0, 0, 0],
        dtype=jnp.int32,
    )
    kwargs_lg["read_state_indices"] = kwargs_lg["state_indices"]
    kwargs_lg["seq_lens"] = jnp.array(
        [65, 1, 33, 97, 17, 1, 49, 81, 113, 25, 41, 73, 0, 0, 0, 0],
        dtype=jnp.int32,
    )
    self._assert_matches_reference(kwargs_lg, "scattered_decode_large_pool")

  def test_11_ragged_multi_prefill_zero_output_loop_copy(self):
    cfg = configs.GdnBenchmarkConfig(
        name="ragged_prefill_2seq",
        lengths=(1,) * 4096,
        max_reqs=8,
        distribution=(0, 2, 2),
        context_lens=0,
        dtype=jnp.bfloat16,
        state_dtype=jnp.bfloat16,
        conv_dtype=jnp.bfloat16,
        pool_slots=9,
    )
    kwargs = configs.make_gdn_inputs(jax.random.PRNGKey(1111), cfg)
    kwargs["query_start_loc"] = jnp.array(
        [0, 1900, 3950, 3950, 3950, 3950, 3950, 3950, 3950], dtype=jnp.int32
    )
    kwargs["state_indices"] = jnp.array(
        [6, 2, 0, 0, 0, 0, 0, 0], dtype=jnp.int32
    )
    kwargs["read_state_indices"] = kwargs["state_indices"]
    kwargs["seq_lens"] = jnp.array(
        [1900, 2050, 0, 0, 0, 0, 0, 0], dtype=jnp.int32
    )
    self._assert_matches_reference(kwargs, "ragged_prefill_2seq")

    jax_k_fn = jax.jit(
        champion.fused_conv1d_gdn_jax_k,
        static_argnames=STATIC_ARGNAMES,
        donate_argnames=("conv_state", "recurrent_state"),
    )
    hlo = jax_k_fn.lower(**kwargs).compile().as_text() or ""
    out_copy = r"\n  %copy[.0-9]* = bf16\[4096,1024\]"
    self.assertEmpty(re.findall(out_copy, hlo))

  def test_12_mid_serving_buckets_compile_and_match_reference(self):
    # Serving precompile buckets 64, 128, 256 with max_reqs=8 and pool_slots=16.
    for batch_size in (64, 128, 256):
      cfg = configs.GdnBenchmarkConfig(
          name=f"mid_bucket_{batch_size}",
          lengths=(1,) * batch_size,
          max_reqs=8,
          distribution=(4, 4, 4),
          context_lens=64,
          dtype=jnp.bfloat16,
          state_dtype=jnp.bfloat16,
          conv_dtype=jnp.bfloat16,
          pool_slots=16,
      )
      kwargs = configs.make_gdn_inputs(
          jax.random.PRNGKey(1200 + batch_size), cfg
      )
      kwargs["query_start_loc"] = jnp.array(
          [0, 1, 2, 3, 4, 4, 4, 4, 4], dtype=jnp.int32
      )
      kwargs["state_indices"] = jnp.array(
          [11, 2, 7, 1, 0, 0, 0, 0], dtype=jnp.int32
      )
      kwargs["read_state_indices"] = kwargs["state_indices"]
      kwargs["seq_lens"] = jnp.array(
          [65, 33, 1, 17, 0, 0, 0, 0], dtype=jnp.int32
      )
      self._assert_matches_reference(kwargs, f"mid_bucket_{batch_size}")

  def test_13_multi_layer_mid_buckets_outlining(self):
    # Multi layer stacked GDN matching 397B c=4 (pool=9, reqs=4) and c=16
    # (pool=17, reqs=16) mid serving buckets with donated states.
    num_layers = 4
    specs = [
        (
            "c4_64_nb9",
            64,
            4,
            9,
            [0, 1, 2, 42, 64],
            [3, 7, 5, 1],
            [2, 2, 4],
            [20, 25, 40, 22],
        ),
        (
            "c16_128_nb17",
            128,
            16,
            17,
            [0, 1, 2, 3, 4, 68, 128] + [128] * 10,
            [1, 5, 9, 13, 15, 2] + [0] * 10,
            [4, 4, 6],
            [15, 16, 17, 18, 64, 100] + [0] * 10,
        ),
    ]
    for name, batch_size, max_reqs, pool_slots, ql, si, dist, sl in specs:
      cfg = configs.GdnBenchmarkConfig(
          name=name,
          lengths=(1,) * batch_size,
          n_kq=2,
          n_v=8,
          d_k=128,
          d_v=128,
          max_reqs=max_reqs,
          distribution=(dist[0], dist[1], dist[2]),
          context_lens=64,
          dtype=jnp.bfloat16,
          state_dtype=jnp.bfloat16,
          conv_dtype=jnp.bfloat16,
          pool_slots=pool_slots,
      )
      kw = configs.make_gdn_inputs(jax.random.PRNGKey(1300 + batch_size), cfg)
      kw["query_start_loc"] = jnp.array(ql, dtype=jnp.int32)
      kw["state_indices"] = jnp.array(si, dtype=jnp.int32)
      kw["read_state_indices"] = kw["state_indices"]
      kw["distribution"] = jnp.array(dist, dtype=jnp.int32)
      kw["seq_lens"] = jnp.array(sl, dtype=jnp.int32)

      convs = tuple(
          jnp.array(kw["conv_state"], copy=True) for _ in range(num_layers)
      )
      recs = tuple(
          jnp.array(kw["recurrent_state"], copy=True) for _ in range(num_layers)
      )

      @functools.partial(
          jax.jit,
          donate_argnums=(3, 4),
          compiler_options={
              "xla_tpu_scoped_vmem_limit_kib": "24576",
              "xla_while_loop_unroll_count": "0",
          },
      )
      def _stack(
          qkv_a,
          b_a,
          a_a,
          c_list,
          r_list,
          cw,
          cb,
          al,
          dt,
          q_l,
          s_i,
          d_i,
          s_l,
          r_i,
          r_o,
      ):
        acc = jnp.zeros(
            (batch_size, kw["n_v"] * kw["d_v"]), dtype=jnp.bfloat16
        )
        ncs, nrs = [], []
        for l_idx in range(num_layers):
          (nc, nrec), out_l = champion.fused_conv1d_gdn_jax_k(
              qkv=qkv_a,
              b=b_a,
              a=a_a,
              conv_state=c_list[l_idx],
              recurrent_state=r_list[l_idx],
              conv_weight=cw,
              conv_bias=cb,
              a_log=al,
              dt_bias=dt,
              query_start_loc=q_l,
              state_indices=s_i,
              distribution=d_i,
              seq_lens=s_l,
              read_state_indices=r_i,
              read_offsets=r_o,
              n_kq=kw["n_kq"],
              n_v=kw["n_v"],
              d_k=kw["d_k"],
              d_v=kw["d_v"],
              kernel_size=kw["kernel_size"],
          )
          ncs.append(nc)
          nrs.append(nrec)
          acc = acc + out_l
        return tuple(ncs), tuple(nrs), acc

      res = _stack(
          kw["qkv"],
          kw["b"],
          kw["a"],
          convs,
          recs,
          kw["conv_weight"],
          kw["conv_bias"],
          kw["a_log"],
          kw["dt_bias"],
          kw["query_start_loc"],
          kw["state_indices"],
          kw["distribution"],
          kw["seq_lens"],
          kw["read_state_indices"],
          kw["read_offsets"],
      )
      jax.block_until_ready(res)

  def test_large_pool_batch_size_exceeds_max_reqs_vs_reference(self):
    # Regression test for Qwen3.5-4B (TP=2, n_v=16, max_reqs=16, num_tokens=32):
    # recurrent_state pool > 8 MiB (small_pool=False) with max_reqs < batch_size
    # < chunk_size must not trace _vectorized_decode_jax_k_kernel with
    # batch_size > max_reqs.
    cfg = configs.GdnBenchmarkConfig(
        name="qwen35_4b_num_tokens_32_max_reqs_16",
        lengths=(1,) * 16,
        max_reqs=16,
        distribution=(16, 16, 16),
        n_kq=8,
        n_v=16,
        d_k=128,
        d_v=128,
        kernel_size=4,
        dtype=jnp.bfloat16,
        state_dtype=jnp.bfloat16,
    )
    kw = configs.make_gdn_inputs(jax.random.PRNGKey(909), cfg)
    # Pad token dimension from 16 -> 32 while keeping max_reqs=16 (query_start_loc
    # shape (17,)) , matches vLLM's num_tokens=32 bucket for max_num_seqs=16.
    kw["qkv"] = jnp.pad(kw["qkv"], ((0, 16), (0, 0)))
    kw["b"] = jnp.pad(kw["b"], ((0, 16), (0, 0)))
    kw["a"] = jnp.pad(kw["a"], ((0, 16), (0, 0)))
    # Ensure recurrent_state pool > 8 MiB (small_pool=False).
    self.assertGreater(kw["recurrent_state"].nbytes, 8 * 1024 * 1024)
    self._assert_matches_reference(kw, "large_pool_batch_gt_max_reqs")


if __name__ == "__main__":
  absltest.main()

