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

"""Benchmark configs and inputs for RPA prefill over one or more sequences."""

import dataclasses
import math
import random
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass(frozen=True)
class PrefillCase:
  """A prefill problem over one or more sequences.

  Attributes:
    num_q_heads: Query heads.
    num_kv_heads: KV heads; must divide `num_q_heads`.
    head_dim: Size of each head.
    q_lens: New tokens per sequence; a single int means one sequence.
    kv_lens: Total KV length per sequence, new tokens included.
    page_size: Tokens per cache page.
    num_pages: Pages in the KV cache.
    dtype: Element type of q, and of k, v and the cache unless `kv_dtype` is
      set.
    seed: Seed for the random inputs.
    table_width: Page table width per sequence; by default just enough for the
      longest sequence. Serving stacks size it for the maximum model length.
    unused_page: Page table entry past the pages a sequence uses.
    stale_value: When set, fills every cache slot that no sequence holds, so the
      kernel must never let stale cache contents reach the output. With
      `sliding_window`, also the slots a sequence holds before the window of its
      first new token. Also fills the padding rows of q, k and v past the live
      tokens (see `padded_tokens`).
    kv_dtype: Element type of k, v and the cache when it differs from `dtype`.
      An 8 bit type quantizes them as standard serving does with `k_scale` and
      `v_scale`.
    kv_amplitude: Factor on the keys and values before quantization; large
      values reach the range of an 8 bit type.
    sliding_window: RPA v3 option of the case.
    q_scale: RPA v3 option of the case.
    k_scale: RPA v3 option of the case; also quantizes the keys.
    v_scale: RPA v3 option of the case; also quantizes the values.
    max_num_seqs: Sequence slots (`kv_lens` length); by default the live
      sequences. Serving stacks pass their maximum batch size. Unused slots have
      `kv_len` 0 and repeat the last `cu_q_lens` entry.
    padded_tokens: Rows of q, k and v; by default `num_tokens`. Serving stacks
      pad the batch to a token bucket. Rows past the live tokens are random
      padding that no output or cache slot may depend on.
    page_major: Runs plain JAX directly on the 5D page major cache instead of
      converting to the head major layout.
  """

  num_q_heads: int
  num_kv_heads: int
  head_dim: int
  q_lens: int | tuple[int, ...]
  kv_lens: int | tuple[int, ...]
  page_size: int = 128
  num_pages: int = 1000
  dtype: Any = jnp.bfloat16
  seed: int = 1234
  table_width: int | None = None
  unused_page: int = 0
  stale_value: float | None = None
  kv_dtype: Any = None
  kv_amplitude: float = 1.0
  sliding_window: int | None = None
  q_scale: float | None = None
  k_scale: float | None = None
  v_scale: float | None = None
  max_num_seqs: int | None = None
  padded_tokens: int | None = None
  page_major: bool = False

  def kernel_options(self) -> dict[str, Any]:
    """RPA v3 options of the case that are set, as keyword arguments."""
    return {
        name: getattr(self, name)
        for name in ("sliding_window", "q_scale", "k_scale", "v_scale")
        if getattr(self, name) is not None
    }

  @property
  def q_lens_tuple(self) -> tuple[int, ...]:
    return (self.q_lens,) if isinstance(self.q_lens, int) else self.q_lens

  @property
  def kv_lens_tuple(self) -> tuple[int, ...]:
    return (self.kv_lens,) if isinstance(self.kv_lens, int) else self.kv_lens

  @property
  def num_seqs(self) -> int:
    return len(self.q_lens_tuple)

  @property
  def num_tokens(self) -> int:
    return sum(self.q_lens_tuple)

  @property
  def pages_per_seq(self) -> int:
    if self.table_width is not None:
      return self.table_width
    return math.ceil(max(self.kv_lens_tuple) / self.page_size)


@dataclasses.dataclass(frozen=True)
class PrefillInputs:
  """RPA v3 arguments.

  Attributes:
    q: `[num_tokens, num_q_heads, head_dim]` queries of the new tokens.
    k: `[num_tokens, num_kv_heads, head_dim]` keys of the new tokens.
    v: `[num_tokens, num_kv_heads, head_dim]` values of the new tokens.
    kv_cache: Paged cache in the packed 5D layout, `[pages, page_size,
      num_kv_heads, 2, head_dim]` for bf16 (see `pack_kv_cache_5d`).
    kv_lens: `[num_seqs]` total KV length per sequence.
    page_indices: Flat `[num_seqs * pages_per_seq]` page table.
    cu_q_lens: `[num_seqs + 1]` cumulative query lengths.
    distribution: The `[3]` RPA distribution; entry 2 is the sequence count.
  """

  q: jax.Array
  k: jax.Array
  v: jax.Array
  kv_cache: jax.Array
  kv_lens: jax.Array
  page_indices: jax.Array
  cu_q_lens: jax.Array
  distribution: jax.Array


def make_inputs(case: PrefillCase) -> PrefillInputs:
  """Builds RPA v3 inputs for `case`.

  Values are standard normal and values of new tokens are doubled. Zero mean
  inputs give each query a distinct, peaked attention distribution, so masking
  and paging bugs move the output by far more than the test tolerance. Each
  sequence gets its own sorted random subset of the pages; page table entries
  past a sequence's pages are `case.unused_page`, and cache slots no sequence
  holds are `case.stale_value` when set. With an 8 bit `case.kv_dtype`, keys
  and values are quantized like standard serving `quantize_kv`.

  Args:
    case: The problem description.

  Returns:
    The RPA v3 arguments.
  """
  rng = np.random.default_rng(case.seed)

  def normal(shape: tuple[int, ...]) -> jax.Array:
    return jnp.asarray(
        rng.standard_normal(size=shape, dtype=np.float32), case.dtype
    )

  q_lens, kv_lens = case.q_lens_tuple, case.kv_lens_tuple
  if len(q_lens) != len(kv_lens) or any(
      q > kv for q, kv in zip(q_lens, kv_lens)
  ):
    raise ValueError(f"Bad sequence lengths {q_lens=} {kv_lens=}.")
  t, hd, ps, pps = (
      case.num_tokens,
      case.head_dim,
      case.page_size,
      case.pages_per_seq,
  )
  if pps * ps < max(kv_lens):
    raise ValueError(f"{pps} pages of {ps} tokens do not hold {kv_lens=}.")
  num_slots = case.num_seqs if case.max_num_seqs is None else case.max_num_seqs
  rows = t if case.padded_tokens is None else case.padded_tokens
  if num_slots < case.num_seqs or rows < t:
    raise ValueError(f"{case} has fewer slots or rows than live ones.")
  q = normal((t, case.num_q_heads, hd))
  k = normal((t, case.num_kv_heads, hd))
  v = normal((t, case.num_kv_heads, hd)) * 2
  kv_cache = normal((case.num_pages, ps, case.num_kv_heads, 2, hd))
  if rows > t:
    # Drawn last, so the live inputs match the unpadded case.
    q, k, v = (
        jnp.concatenate([x, normal((rows - t, *x.shape[1:]))])
        for x in (q, k, v)
    )
  if case.kv_amplitude != 1:
    k, v, kv_cache = (x * case.kv_amplitude for x in (k, v, kv_cache))
  if case.kv_dtype is not None:
    k = quantize_kv(k, case.kv_dtype, case.k_scale)
    v = quantize_kv(v, case.kv_dtype, case.v_scale)
    kv_cache = jnp.stack(
        [
            quantize_kv(kv_cache[..., 0, :], case.kv_dtype, case.k_scale),
            quantize_kv(kv_cache[..., 1, :], case.kv_dtype, case.v_scale),
        ],
        axis=3,
    )
  if case.stale_value is not None and rows > t:
    q, k, v = (x.at[t:].set(case.stale_value) for x in (q, k, v))
  kv_cache = np.array(kv_cache)
  pages = list(range(case.num_pages))
  random.Random(case.seed).shuffle(pages)
  page_indices = np.full((num_slots, pps), case.unused_page, np.int32)
  held = np.zeros((case.num_pages * ps,), bool)
  for s, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
    used = math.ceil(kv_len / ps)
    page_indices[s, :used] = sorted(pages[:used])
    slots = page_indices[s, :used, None] * ps + np.arange(ps)
    first = 0
    if case.sliding_window is not None:
      first = max(0, kv_len - q_len - case.sliding_window + 1)
    held[slots.reshape(-1)[first:kv_len]] = True
    pages = pages[used:]
  if case.stale_value is not None:
    kv_cache = kv_cache.reshape(case.num_pages * ps, -1)
    kv_cache[~held] = case.stale_value
    kv_cache = kv_cache.reshape(case.num_pages, ps, case.num_kv_heads, 2, hd)
  return PrefillInputs(
      q=q,
      k=k,
      v=v,
      kv_cache=pack_kv_cache_5d(jnp.asarray(kv_cache)),
      kv_lens=jnp.asarray(
          kv_lens + (0,) * (num_slots - case.num_seqs), jnp.int32
      ),
      page_indices=jnp.asarray(page_indices.reshape(-1)),
      cu_q_lens=jnp.asarray(
          np.cumsum((0, *q_lens, *(0,) * (num_slots - case.num_seqs))),
          jnp.int32,
      ),
      distribution=jnp.asarray([0, 0, case.num_seqs], jnp.int32),
  )


def quantize_kv(x: jax.Array, dtype: Any, scale: float | None) -> jax.Array:
  """standard serving static per tensor `quantize_kv` of one tensor.

  Args:
    x: Keys or values.
    dtype: Floating point dtype to quantize to, such as `float8_e4m3fn`.
    scale: Dequantization scale; `x` is divided by it. None means 1.

  Returns:
    `x / scale` clipped to the finite range of `dtype` and cast to `dtype`.
  """
  info = jnp.finfo(dtype)
  return jnp.clip(
      x / (1.0 if scale is None else scale), float(info.min), float(info.max)
  ).astype(dtype)


def pack_kv_cache_5d(kv: jax.Array) -> jax.Array:
  """Packs `[pages, page_size, kvh, 2, hd]` into the 5D packed RPA v3 layout.

  bf16 is already in that layout. 8 bit keys and values are packed four to a
  32 bit word, `[pages, page_size, ceil(kvh / 2), 4, hd]`, in the order
  `k0, v0, k1, v1, ...`, and a half empty last word is zero padded, as
  RPA v3's `merge_kv` does.

  Args:
    kv: Keys at index 0 and values at index 1 of axis 3.

  Returns:
    The 5D packed layout cache.
  """
  if jnp.dtype(kv.dtype).itemsize != 1:
    return kv
  pages, page_size, nkv, _, hd = kv.shape
  words = -(-nkv // 2)
  kv = jnp.reshape(kv, (pages, page_size, 2 * nkv, hd))
  kv = jnp.pad(kv, ((0, 0), (0, 0), (0, 4 * words - 2 * nkv), (0, 0)))
  return jnp.reshape(kv, (pages, page_size, words, 4, hd))


def unpack_kv_cache_5d(kv: jax.Array, num_kv_heads: int) -> jax.Array:
  """Inverse of `pack_kv_cache_5d`."""
  if jnp.dtype(kv.dtype).itemsize != 1:
    return kv
  pages, page_size, words, packing, hd = kv.shape
  kv = jnp.reshape(kv, (pages, page_size, words * packing, hd))
  return jnp.reshape(
      kv[:, :, : 2 * num_kv_heads], (pages, page_size, num_kv_heads, 2, hd)
  )


# (q_heads, kv_heads, head_dim, max_model_len): the q_bfloat16_kv_bfloat16,
# page_size 128, TPU v7 shapes of standard serving block configs.
SHAPES = tuple(
    (q, kv, hd, mml)
    for q, kv, hd in (
        (128, 16, 128),
        (128, 1, 128),
        (64, 2, 256),
        (64, 8, 128),
        (64, 8, 256),
        (32, 4, 256),
    )
    for mml in (1024, 2048, 4096, 8192)
)

Q_LEN = 256

# Ragged multi sequence prefill: per sequence (q_len, kv_len as a fraction of
# max_model_len). The q_len 384 sequence spans a partial row group.
MULTI_SEQ_LAYOUT = ((256, 1.0), (128, 0.5), (384, 1.0), (256, 0.25))


def multi_seq_lens(
    max_model_len: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
  """Returns `(q_lens, kv_lens)` of the multi sequence benchmark case."""
  q_lens = tuple(q for q, _ in MULTI_SEQ_LAYOUT)
  kv_lens = tuple(max(q, int(max_model_len * f)) for q, f in MULTI_SEQ_LAYOUT)
  return q_lens, kv_lens


@dataclasses.dataclass(frozen=True)
class ModelShape:
  """Per chip attention shape of a served model.

  Attributes:
    num_q_heads: Query heads per chip.
    num_kv_heads: KV heads per chip.
    head_dim: Size of each head.
    sliding_window: Window of the model's sliding window layers, or None.
  """

  num_q_heads: int
  num_kv_heads: int
  head_dim: int
  sliding_window: int | None = None


# Attention layers of the fp8 KV cache serving configs under
# serving model configs, per chip: the heads of the model's HF
# config.json divided by the attention TP size of its torchtpu.yaml (8 / attn
# DP size with enable_dp_attention, else tensor_parallel_size), and KV heads
# replicated when fewer than the TP size. All use --kv_cache_dtype=fp8 and
# --block_size=256.
MODEL_SHAPES = {
    # Qwen3.5-35B-A3B-FP8, attn DP 8: 16 q / 2 kv heads, head_dim 256.
    "qwen35_35b": ModelShape(16, 2, 256),
    # Qwen3.5-397B-A17B-FP8, attn DP 8: 32 q / 2 kv heads.
    "qwen35_397b_dp8": ModelShape(32, 2, 256),
    # Qwen3.5-397B-A17B-FP8, attn DP 4 with TP 2.
    "qwen35_397b_tp2_dp4": ModelShape(16, 1, 256),
    # Qwen3.5-397B-A17B-FP8, TP 8: 32 q / 2 kv heads, replicated to 1 per chip.
    "qwen35_397b_tp8": ModelShape(4, 1, 256),
    # Qwen3.5-4B, TP 2: 16 q / 4 kv heads.
    "qwen35_4b": ModelShape(8, 2, 256),
    # Qwen3.8 Flash Next FP8, attn DP 8: 24 q / 2 kv heads.
    "qwen38_flash": ModelShape(24, 2, 256),
    # Qwen3-Coder-30B-A3B-Instruct-FP8, TP 8: 32 q / 4 kv heads, head_dim 128.
    "qwen3_coder_30b": ModelShape(4, 1, 128),
    # Qwen3-Coder-480B-A35B-Instruct-FP8, TP 8: 96 q / 8 kv heads.
    "qwen3_coder_480b": ModelShape(12, 1, 128),
    # Qwen3-VL-8B-Instruct and Qwen3-4B, TP 2: 32 q / 8 kv heads.
    "qwen3_vl_8b": ModelShape(16, 4, 128),
    # Qwen2.5-VL-3B-Instruct, TP 2: 16 q / 2 kv heads, head_dim 128.
    "qwen25_vl_3b": ModelShape(8, 1, 128),
    # Qwen3-0.6B, TP 1: 16 q / 8 kv heads.
    "qwen3_0_6b": ModelShape(16, 8, 128),
    # gemma-4-31B-it, attn DP 4 with TP 2. Sliding layers: 32 q / 16 kv heads,
    # head_dim 256, window 1024. Global layers: 4 kv heads, head_dim 512.
    "gemma4_31b_sliding": ModelShape(16, 8, 256, 1024),
    "gemma4_31b_global": ModelShape(16, 2, 512),
    # gemma-4-26B-A4B-it, attn DP 4 with TP 2. Sliding layers: 16 q / 8 kv
    # heads, window 1024. Global layers: 2 kv heads, head_dim 512.
    "gemma4_26b_sliding": ModelShape(8, 4, 256, 1024),
    "gemma4_26b_global": ModelShape(8, 1, 512),
}

# Prefill batches run on every model shape: `(q_lens, kv_lens)`.
MODEL_CASES = {
    "prompt_2k": (2048, 2048),
    "prompt_4k": (4096, 4096),
    "prompt_8k": (8192, 8192),
    "two_prompts": ((3072, 1024), (3072, 1024)),
    "chunk_256_ctx_8k": (256, 8192),
    "chunk_1k_ctx_8k": (1024, 8192),
    "chunk_4k_ctx_8k": (4096, 8192),
    "ragged_4": ((256, 128, 384, 256), (8192, 4096, 8192, 2048)),
}

# Dequantization scales of the model cases, away from 1 so a missing or
# misplaced scale shows.
MODEL_K_SCALE = 0.75
MODEL_V_SCALE = 1.25


def model_case(
    shape_name: str, case_name: str, page_size: int = 256, **kwargs: Any
) -> PrefillCase:
  """The fp8 `PrefillCase` of one model shape and one `MODEL_CASES` batch.

  Args:
    shape_name: Key of `MODEL_SHAPES`.
    case_name: Key of `MODEL_CASES`.
    page_size: Tokens per cache page.
    **kwargs: `PrefillCase` fields. They take precedence over the defaults set
      here: a `float8_e4m3fn` cache, the model's sliding window,
        `MODEL_K_SCALE`, `MODEL_V_SCALE`, `page_size`, and just enough pages for
        the batch plus 8.

  Returns:
    The case.
  """
  shape = MODEL_SHAPES[shape_name]
  q_lens, kv_lens = MODEL_CASES[case_name]
  kv_tuple = (kv_lens,) if isinstance(kv_lens, int) else kv_lens
  fields = dict(
      kv_dtype=jnp.float8_e4m3fn,
      sliding_window=shape.sliding_window,
      k_scale=MODEL_K_SCALE,
      v_scale=MODEL_V_SCALE,
      page_size=page_size,
      num_pages=sum(math.ceil(kv / page_size) for kv in kv_tuple) + 8,
  )
  fields.update(kwargs)
  return PrefillCase(
      shape.num_q_heads,
      shape.num_kv_heads,
      shape.head_dim,
      q_lens,
      kv_lens,
      **fields,
  )


@dataclasses.dataclass(frozen=True)
class ProductionBatch:
  """A prefill batch of a production run, per tensor parallel shard.

  Attributes:
    shape_name: Key of `MODEL_SHAPES`.
    q_lens: New tokens per sequence.
    kv_lens: Total KV length per sequence.
    padded_tokens: Token bucket the batch is padded to.
    max_num_seqs: Sequence slots.
    table_width: Page table width per sequence.
    num_pages: Optional total KV cache pages; defaults to live pages plus 8.
    k_scale: Key dequantization scale, or None.
    v_scale: Value dequantization scale, or None.
  """

  shape_name: str
  q_lens: tuple[int, ...]
  kv_lens: tuple[int, ...]
  padded_tokens: int
  max_num_seqs: int
  table_width: int
  num_pages: int | None = None
  k_scale: float | None = MODEL_K_SCALE
  v_scale: float | None = MODEL_V_SCALE


# Qwen3-VL-8B 5D packed baseline, XID 309777840: fresh prompts of 819 to 1018
# tokens padded to the 1024 token bucket (and, in warmup, three of about 994
# tokens in the 4096 bucket), with 16 sequence slots and a 128 page table
# (max_model_len 32768).
# Qwen3.5-397B-A17B-FP8 TP=8 E2E prefill (XID 311926329 / 314166789): 8k
# random prompts (range_ratio 0.8) scheduled into the 16384 batched token
# bucket with 10315 pages (gpu_memory_utilization 0.90), page_size 256,
# table_width 36 (max_model_len 9216), and unset kv scales.
# Qwen3.5 397B A17B FP8 TP=8 c=8 E2E prefill: 8192 batched token bucket, max_num_seqs=8,
# 640 pages (160 MiB fp8 cache), page_size=256, table_width=36
# (max_model_len=9216), and unset kv scales.
PRODUCTION_CASES = {
    "qwen3_vl_8b_prod_1k": ProductionBatch(
        "qwen3_vl_8b", (1000,), (1000,), 1024, 16, 128
    ),
    "qwen3_vl_8b_prod_4k_warmup": ProductionBatch(
        "qwen3_vl_8b", (994, 994, 994), (994, 994, 994), 4096, 16, 128
    ),
    "qwen35_397b_c8_e2e": ProductionBatch(
        "qwen35_397b_tp8",
        (8192,),
        (8192,),
        8192,
        8,
        36,
        num_pages=640,
        k_scale=None,
        v_scale=None,
    ),
    "qwen35_397b_c8_chunked_e2e": ProductionBatch(
        "qwen35_397b_tp8",
        (7424, 768),
        (7424, 768),
        8192,
        8,
        36,
        num_pages=640,
        k_scale=None,
        v_scale=None,
    ),
    "qwen35_397b_c64_e2e": ProductionBatch(
        "qwen35_397b_tp8",
        (7424, 7360, 1580),
        (7424, 7360, 1580),
        16384,
        64,
        36,
        num_pages=10315,
        k_scale=None,
        v_scale=None,
    ),
    "qwen35_397b_c32_e2e": ProductionBatch(
        "qwen35_397b_tp8",
        (7424, 7360, 1580),
        (7424, 7360, 1580),
        16384,
        32,
        36,
        num_pages=10315,
        k_scale=None,
        v_scale=None,
    ),
}


def production_case(name: str, **kwargs: Any) -> PrefillCase:
  """The fp8 `PrefillCase` of one `PRODUCTION_CASES` batch.

  The cache is fp8 with page size 256 and the batch's `k_scale`, `v_scale` and
  `num_pages`.

  Args:
    name: Key of `PRODUCTION_CASES`.
    **kwargs: `PrefillCase` fields; they take precedence over these defaults.

  Returns:
    The case.
  """
  batch = PRODUCTION_CASES[name]
  shape = MODEL_SHAPES[batch.shape_name]
  default_pages = sum(math.ceil(kv / 256) for kv in batch.kv_lens) + 8
  fields = dict(
      kv_dtype=jnp.float8_e4m3fn,
      sliding_window=shape.sliding_window,
      k_scale=batch.k_scale,
      v_scale=batch.v_scale,
      page_size=256,
      num_pages=default_pages if batch.num_pages is None else batch.num_pages,
      padded_tokens=batch.padded_tokens,
      max_num_seqs=batch.max_num_seqs,
      table_width=batch.table_width,
  )
  fields.update(kwargs)
  return PrefillCase(
      shape.num_q_heads,
      shape.num_kv_heads,
      shape.head_dim,
      batch.q_lens,
      batch.kv_lens,
      **fields,
  )
