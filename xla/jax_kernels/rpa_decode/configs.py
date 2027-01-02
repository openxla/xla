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

"""Canonical decode shape configurations and input builders for plain JAX RPA v3 decode kernels."""

import dataclasses
import math
import random
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

# Qwen3 30B A3B decode dimensions.
DEFAULT_NUM_Q_HEADS = 32
DEFAULT_NUM_KV_HEADS = 4
DEFAULT_HEAD_DIM = 128
DEFAULT_PAGE_SIZE = 256
DEFAULT_MIN_NUM_PAGES = 500
DEFAULT_NUM_QUERIES_PER_BLOCK = 4
DEFAULT_DTYPE = jnp.bfloat16
DEFAULT_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.dtype("float32")).max)
KV_SCATTER_GROUP_SIZE = 2
# Value of the cache slots that no sequence reads in ragged test inputs.
_UNUSED_SLOT_VALUE = 1e36


def cdiv(a: int, b: int) -> int:
  return (a + b - 1) // b


def align_to(a: int, alignment: int) -> int:
  return cdiv(a, alignment) * alignment


def get_dtype_packing(dtype: Any) -> int:
  return 32 // (jnp.dtype(dtype).itemsize * 8)


# Upper bound on the VMEM bytes that one pipeline step holds for its KV block
# by default. Large blocks amortize the per step cost; the bound leaves most of
# the 64 MiB of VMEM for prefetching the next block and for scoped buffers.
MAX_KV_BLOCK_BYTES = 16 * 1024 * 1024


def kv_bytes_per_token(num_kv_heads: int, head_dim: int, kv_dtype: Any) -> int:
  """Cache bytes of one token: its K and V rows of every head, packed."""
  packing = get_dtype_packing(kv_dtype)
  return (
      align_to(2 * num_kv_heads, packing)
      * head_dim
      * jnp.dtype(kv_dtype).itemsize
  )


def kv_block_vmem_bytes_per_token(
    num_kv_heads: int, head_dim: int, kv_dtype: Any, page_major: bool
) -> int:
  """VMEM bytes one token of a KV block occupies during a pipeline step.

  The gathered cache rows, plus for 5D page major caches the K and V rows
  unpacked to bf16 next to them (see `champion._attention_stage`).

  Args:
    num_kv_heads: KV heads.
    head_dim: Head dim.
    kv_dtype: Cache dtype.
    page_major: Whether the cache is 5D page major.

  Returns:
    Bytes per token.
  """
  unpacked = (
      2 * num_kv_heads * head_dim * jnp.dtype(jnp.bfloat16).itemsize
      if page_major
      else 0
  )
  return kv_bytes_per_token(num_kv_heads, head_dim, kv_dtype) + unpacked


def default_pages_per_kv_block(
    pages_per_seq: int,
    kv_dtype: Any = DEFAULT_DTYPE,
    num_kv_heads: int = DEFAULT_NUM_KV_HEADS,
    head_dim: int = DEFAULT_HEAD_DIM,
    page_size: int = DEFAULT_PAGE_SIZE,
    page_major: bool = False,
    max_block_bytes: int = MAX_KV_BLOCK_BYTES,
) -> int:
  """Selects a valid `pages_per_kv_block` (>= 2) for `pages_per_seq`.

  Picks the largest block whose VMEM footprint
  (`kv_block_vmem_bytes_per_token`) fits `MAX_KV_BLOCK_BYTES`, preferring
  divisors of `pages_per_seq` (no partial last block). Valid blocks have at
  least 2 pages and a multiple of 8 tokens.

  Args:
    pages_per_seq: Pages of the longest sequence.
    kv_dtype: Cache dtype.
    num_kv_heads: KV heads.
    head_dim: Head dim.
    page_size: Tokens per page.
    page_major: Whether the cache is 5D page major.
    max_block_bytes: VMEM budget of one KV block step.

  Returns:
    Pages per KV block.
  """
  min_step = 8 // math.gcd(page_size, 8)
  min_ppb = align_to(2, min_step)
  if pages_per_seq <= min_ppb:
    return min_ppb
  page_bytes = max(
      1,
      page_size
      * kv_block_vmem_bytes_per_token(
          num_kv_heads, head_dim, kv_dtype, page_major
      ),
  )
  max_ppb = max(min_ppb, max_block_bytes // page_bytes)
  valid_divisors = [
      d
      for d in range(min_ppb, min(pages_per_seq, max_ppb) + 1)
      if pages_per_seq % d == 0 and (d * page_size) % 8 == 0
  ]
  if valid_divisors:
    return valid_divisors[-1]
  target = min(pages_per_seq, max_ppb)
  aligned_down = (target // min_step) * min_step
  return max(min_ppb, aligned_down)


@dataclasses.dataclass(frozen=True)
class RpaDims:
  """Static problem dimensions of one RPA decode call."""

  num_seqs: int
  num_kv_heads: int
  num_q_heads_per_kv_head: int
  head_dim: int
  page_size: int
  pages_per_seq: int
  pages_per_kv_block: int
  num_kv_blocks: int
  use_scatter_kv_cache_update: bool = True
  sm_scale: float = 1.0
  kv_packing: int = 1
  num_kv_heads_x2_packed: int = 0
  is_page_major_5d: bool = False
  update_kv_cache: bool = True
  q_scale: float | None = None
  k_scale: float | None = None
  v_scale: float | None = None
  mask_value: float = DEFAULT_MASK_VALUE

  @property
  def num_q_heads(self) -> int:
    return self.num_kv_heads * self.num_q_heads_per_kv_head

  @property
  def num_tokens_in_block(self) -> int:
    return self.pages_per_kv_block * self.page_size


def compiler_options(
    max_kv_len: int, page_major: bool = False
) -> dict[str, str]:
  """Per compile XLA options the plain JAX RPA decode kernels need.

  Scoped VMEM (0.2 of 64 MiB up to max_kv_len 4096, else 0.3), the while loop
  unroll count of the kernel's attention stage, and, for the head major kernel
  only, explicit MSA block prefetching (required by its unrolled async gather
  custom calls and scalar VMEM coloring hints). The page major kernel compiles
  without explicit prefetching, as in the full model.

  Args:
    max_kv_len: Static upper bound on the sequence lengths.
    page_major: Whether the options are for the 5D page major kernel.

  Returns:
    Options for `jax.stages.Lowered.compile(compiler_options=...)`.
  """
  factor = 0.2 if max_kv_len <= 4096 else 0.3
  options = {
      "xla_tpu_scoped_vmem_limit_kib": str(math.ceil(64 * 1024 * factor)),
      # The head major kernel's attention pipelines are short loops that are
      # fully unrolled (-1). The page major kernel's attention stage is one
      # rolled, software pipelined while loop; full unrolling would unroll
      # short ones again (and crashes copy insertion on the pipelined loop at
      # 16 sequences).
      "xla_while_loop_unroll_count": "0" if page_major else "-1",
  }
  if not page_major:
    options["xla_msa_explicit_prefetch_memory_limit_kib"] = "36000"
  return options


def make_rpa_dims(
    q: jax.Array,
    k: jax.Array,
    kv_cache: jax.Array,
    page_indices: jax.Array,
    num_seqs: int,
    max_kv_len: int,
    pages_per_kv_block: int,
    use_scatter_kv_cache_update: bool = True,
    sm_scale: float = 1.0,
    *,
    update_kv_cache: bool = True,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    mask_value: float | None = None,
) -> RpaDims:
  """Derives and validates the static dimensions of an RPA decode call."""
  _, num_q_heads, head_dim = q.shape
  num_kv_heads = k.shape[1]
  if num_kv_heads < 1:
    raise ValueError(f"num_kv_heads ({num_kv_heads}) must be at least 1.")
  if kv_cache.ndim == 4:
    num_kv_heads_x2, _, page_size, cache_head_dim = kv_cache.shape
    is_page_major_5d = False
    kv_packing = 1
    num_kv_heads_x2_packed = 0
    if num_kv_heads_x2 < 2 * num_kv_heads:
      raise ValueError(
          f"kv_cache has {num_kv_heads_x2} heads, need at least"
          f" 2 * {num_kv_heads}."
      )
    # The head major kernel's PV dot lowering crashes on a single KV head.
    if num_kv_heads < 2:
      raise ValueError(
          f"num_kv_heads ({num_kv_heads}) must be at least 2 for 4D head major"
          " caches."
      )
  elif kv_cache.ndim == 5:
    _, page_size, cache_hp, kv_packing, cache_head_dim = kv_cache.shape
    is_page_major_5d = True
    expected_packing = get_dtype_packing(kv_cache.dtype)
    if kv_packing != expected_packing:
      raise ValueError(
          f"kv_cache packing ({kv_packing}) must match dtype"
          f" {kv_cache.dtype} ({expected_packing})."
      )
    num_kv_heads_x2_packed = (
        align_to(2 * num_kv_heads, kv_packing) // kv_packing
    )
    if cache_hp < num_kv_heads_x2_packed:
      raise ValueError(
          f"kv_cache has {cache_hp} packed head groups, need at least"
          f" {num_kv_heads_x2_packed}."
      )
    if not use_scatter_kv_cache_update:
      raise ValueError(
          "Group write back is only supported for 4D head major caches."
      )
  else:
    raise ValueError(f"kv_cache must be 4D or 5D, got shape {kv_cache.shape}.")
  if cache_head_dim != head_dim or head_dim % 128 != 0:
    raise ValueError(
        f"head_dim must match the cache ({head_dim} vs {cache_head_dim}) and"
        " be a multiple of 128."
    )
  if k.shape[2] != head_dim:
    raise ValueError(f"k head_dim ({k.shape[2]}) must match q ({head_dim}).")
  if k.dtype != kv_cache.dtype:
    raise ValueError(
        f"k dtype ({k.dtype}) must match kv_cache dtype ({kv_cache.dtype})."
    )
  if max_kv_len <= 0:
    raise ValueError(f"max_kv_len ({max_kv_len}) must be positive.")
  if num_q_heads % num_kv_heads != 0:
    raise ValueError(
        f"num_q_heads ({num_q_heads}) must be a multiple of num_kv_heads"
        f" ({num_kv_heads})."
    )
  if q.shape[0] < num_seqs or k.shape[0] < num_seqs:
    raise ValueError(
        f"q and k need at least num_seqs ({num_seqs}) tokens, got"
        f" {q.shape[0]} and {k.shape[0]}."
    )
  # Shapes that fail to compile on TPU today: a single sequence (its [1]
  # length table is colored to both SMEM and VMEM) and single page blocks
  # (async dynamic slices need at least one sliced dimension).
  if num_seqs < 2:
    raise ValueError(
        f"num_seqs ({num_seqs}) must be at least 2; pad the batch with an"
        " inactive (kv_len 0) sequence."
    )
  if pages_per_kv_block < 2:
    raise ValueError(
        f"pages_per_kv_block ({pages_per_kv_block}) must be at least 2."
    )
  if not use_scatter_kv_cache_update and page_size % KV_SCATTER_GROUP_SIZE != 0:
    raise ValueError(
        f"KV_SCATTER_GROUP_SIZE ({KV_SCATTER_GROUP_SIZE}) must divide"
        f" page_size ({page_size})."
    )
  if (pages_per_kv_block * page_size) % 8 != 0:
    # The PV fusion's kernel window covers the block in chunks of 8 tokens.
    raise ValueError(
        f"pages_per_kv_block * page_size ({pages_per_kv_block * page_size})"
        " must be a multiple of 8."
    )
  pages_per_kv_len = cdiv(max_kv_len, page_size)
  if not is_page_major_5d and pages_per_kv_len % pages_per_kv_block != 0:
    # The head major kernel reads whole KV blocks of the page table.
    raise ValueError(
        f"pages_per_kv_block ({pages_per_kv_block}) must divide"
        f" cdiv(max_kv_len, page_size) ({pages_per_kv_len}) for 4D head major"
        " caches."
    )
  if (
      page_indices.shape[0] % num_seqs != 0
      or page_indices.shape[0] // num_seqs < pages_per_kv_len
  ):
    raise ValueError(
        f"page_indices ({page_indices.shape[0]} entries) must hold the same"
        f" number of entries for each of the {num_seqs} sequences, at least"
        f" cdiv(max_kv_len, page_size) ({pages_per_kv_len})."
    )
  effective_mask_value = (
      DEFAULT_MASK_VALUE if mask_value is None else float(mask_value)
  )
  return RpaDims(
      num_seqs=num_seqs,
      num_kv_heads=num_kv_heads,
      num_q_heads_per_kv_head=num_q_heads // num_kv_heads,
      head_dim=head_dim,
      page_size=page_size,
      pages_per_seq=page_indices.shape[0] // num_seqs,
      pages_per_kv_block=pages_per_kv_block,
      num_kv_blocks=cdiv(pages_per_kv_len, pages_per_kv_block),
      use_scatter_kv_cache_update=use_scatter_kv_cache_update,
      sm_scale=sm_scale,
      kv_packing=kv_packing,
      num_kv_heads_x2_packed=num_kv_heads_x2_packed,
      is_page_major_5d=is_page_major_5d,
      update_kv_cache=update_kv_cache,
      q_scale=q_scale,
      k_scale=k_scale,
      v_scale=v_scale,
      mask_value=effective_mask_value,
  )


@dataclasses.dataclass(frozen=True)
class PageMajorTuningConfig:
  """Tunable parameters for the 5D page major plain JAX RPA decode kernel."""

  pages_per_kv_block: int | None = None
  seq_batch: int | None = None
  # Old values: 18 * 1024 (conservative default), 36 * 1024 (72 pages/step;
  # exceeds 63.94 MiB VMEM alongside 32 MiB outer ops under SAFE scavenging).
  max_kv_vmem_kib: int = 24 * 1024
  helper_scoped_vmem_kib: int = 4096  # Old value: 2048
  pv_max_k_tiles: int = 4608  # Old value: 2304
  interleave_way: int | None = None
  buffering_level: int = 2
  ragged_fuse_limit: int = 24
  q_vmem_max_kib: int = 1024  # Old value: 256
  writeback_vmem_max_entries: int = 16384
  general_vmem_max_seqs: int = 32

  def __post_init__(self) -> None:
    if self.pages_per_kv_block is not None and self.pages_per_kv_block < 2:
      raise ValueError(
          f"pages_per_kv_block ({self.pages_per_kv_block}) must be at least 2."
      )
    if self.seq_batch is not None and self.seq_batch < 1:
      raise ValueError(
          f"seq_batch ({self.seq_batch}) must be positive when set."
      )
    if self.interleave_way not in (None, 1, 2, 3):
      raise ValueError(
          f"interleave_way ({self.interleave_way}) must be None, 1, 2, or 3."
      )
    for field_name in (
        "max_kv_vmem_kib",
        "helper_scoped_vmem_kib",
        "pv_max_k_tiles",
        "buffering_level",
        "ragged_fuse_limit",
        "q_vmem_max_kib",
        "writeback_vmem_max_entries",
    ):
      val = getattr(self, field_name)
      if val <= 0:
        raise ValueError(f"{field_name} ({val}) must be positive.")
    if self.general_vmem_max_seqs < 0:
      raise ValueError(
          f"general_vmem_max_seqs ({self.general_vmem_max_seqs}) must be non"
          " negative."
      )


DEFAULT_PAGE_MAJOR_TUNING = PageMajorTuningConfig()


@dataclasses.dataclass(frozen=True)
class RpaDecodeBenchmarkConfig:
  """One RPA v3 decode problem with `num_seqs` sequences of up to `kv_len`.

  By default every sequence is exactly `kv_len` long (the benchmark setting).
  The trailing optional fields build the correctness test variants:
  `kv_block_pages` overrides the pages per KV block (None uses
  `default_pages_per_kv_block`); `ragged` draws sequence lengths in [1, kv_len]
  (the page table entries past each sequence's last page are distinct unused
  pages); `signed_inputs` draws Q, K, V, and the cache in [-1, 1) instead of
  [0, 1); `num_padded_seqs` appends inactive slots with kv_len 0; `sm_scale`
  scales the QK logits; `fixed_kv_lens` sets the lengths of the active
  sequences explicitly (unread cache slots are filled as for `ragged`).
  `page_major` runs plain JAX on the 5D page major cache (through
  `champion_page_major.ragged_paged_attention_decode_jax_k`) instead of the 4D head major
  one; `ref_d_block_sizes` pins the reference decode block sizes instead of
  deriving them from `pages_per_kv_block`.
  """

  num_seqs: int
  kv_len: int
  num_q_heads: int = DEFAULT_NUM_Q_HEADS
  num_kv_heads: int = DEFAULT_NUM_KV_HEADS
  head_dim: int = DEFAULT_HEAD_DIM
  page_size: int = DEFAULT_PAGE_SIZE
  min_num_pages: int = DEFAULT_MIN_NUM_PAGES
  num_queries_per_block: int = DEFAULT_NUM_QUERIES_PER_BLOCK
  dtype: Any = DEFAULT_DTYPE
  kv_dtype: Any = None
  kv_block_pages: int | None = None
  ragged: bool = False
  signed_inputs: bool = False
  num_padded_seqs: int = 0
  sm_scale: float = 1.0
  q_scale: float | None = None
  k_scale: float | None = None
  v_scale: float | None = None
  fixed_kv_lens: tuple[int, ...] | None = None
  page_major: bool = False
  ref_d_block_sizes: tuple[int, int, int, int] | None = None
  use_default_ref_d_block_sizes: bool = False
  scoped_vmem_limit_kib: int | None = None
  vmem_scavenging_mode: str | None = None
  jax_k_tuning: PageMajorTuningConfig | None = None

  @property
  def effective_kv_dtype(self) -> Any:
    return self.dtype if self.kv_dtype is None else self.kv_dtype

  @property
  def name(self) -> str:
    """Test name: s{num_seqs}_kv{kv_len} plus a suffix per non default field."""
    name = f"s{self.num_seqs}_kv{self.kv_len}"
    if self.num_q_heads != DEFAULT_NUM_Q_HEADS:
      name += f"_qh{self.num_q_heads}"
    if self.num_kv_heads != DEFAULT_NUM_KV_HEADS:
      name += f"_kvh{self.num_kv_heads}"
    if self.head_dim != DEFAULT_HEAD_DIM:
      name += f"_hd{self.head_dim}"
    if self.page_size != DEFAULT_PAGE_SIZE:
      name += f"_ps{self.page_size}"
    if jnp.dtype(self.effective_kv_dtype) != jnp.dtype(DEFAULT_DTYPE):
      name += f"_{jnp.dtype(self.effective_kv_dtype).name}"
    if self.kv_block_pages is not None:
      name += f"_ppb{self.kv_block_pages}"
    if self.ragged:
      name += "_ragged"
    if self.signed_inputs:
      name += "_signed"
    if self.num_padded_seqs:
      name += f"_pad{self.num_padded_seqs}"
    if self.sm_scale != 1.0:
      name += "_scaled"
    if (
        self.q_scale is not None
        or self.k_scale is not None
        or self.v_scale is not None
    ):
      name += "_qkvscale"
    if self.fixed_kv_lens is not None:
      if len(set(self.fixed_kv_lens)) == 1:
        name += f"_ukv{self.fixed_kv_lens[0]}"
      else:
        name += "_fixedlens"
    if self.page_major:
      name += "_5d"
    if self.ref_d_block_sizes is not None:
      name += f"_pbkv{self.ref_d_block_sizes[1]}"
    if self.scoped_vmem_limit_kib is not None:
      name += f"_svmem{self.scoped_vmem_limit_kib}k"
    if self.vmem_scavenging_mode is not None:
      name += f"_scav{self.vmem_scavenging_mode.lower()}"
    return name

  @property
  def has_unread_slots(self) -> bool:
    """Whether some sequences are shorter than kv_len."""
    return self.ragged or self.fixed_kv_lens is not None

  @property
  def num_active_seqs(self) -> int:
    return self.num_seqs - self.num_padded_seqs

  @property
  def pages_per_seq(self) -> int:
    return cdiv(self.kv_len, self.page_size)

  @property
  def num_pages(self) -> int:
    return max(self.min_num_pages, self.num_seqs * self.pages_per_seq + 100)

  @property
  def pages_per_kv_block(self) -> int:
    if self.kv_block_pages is not None:
      return self.kv_block_pages
    return default_pages_per_kv_block(
        self.pages_per_seq,
        kv_dtype=self.effective_kv_dtype,
        num_kv_heads=self.num_kv_heads,
        head_dim=self.head_dim,
        page_size=self.page_size,
        page_major=self.page_major,
    )

  @property
  def bkv_sz(self) -> int:
    return self.pages_per_kv_block * self.page_size

  @property
  def d_block_sizes(self) -> tuple[int, int, int, int]:
    """reference decode block sizes `(bq_sz, bkv_sz, bq_csz, bkv_csz)`."""
    if self.ref_d_block_sizes is not None:
      return self.ref_d_block_sizes
    return (1, self.bkv_sz, 1, self.bkv_sz)

  @property
  def compiler_options(self) -> dict[str, str]:
    """Per compile XLA options for the plain JAX RPA decode kernel."""
    options = compiler_options(self.kv_len, page_major=self.page_major)
    if self.scoped_vmem_limit_kib is not None:
      options["xla_tpu_scoped_vmem_limit_kib"] = str(self.scoped_vmem_limit_kib)
    if self.vmem_scavenging_mode is not None:
      options["xla_tpu_vmem_scavenging_mode"] = self.vmem_scavenging_mode
    return options

  def describe(self) -> str:
    # 5D benchmark configs call the production entry point with the pinned
    # reference block sizes (if any), else without block sizes, so the kernel
    # picks its own default tiling.
    if self.page_major and self.kv_block_pages is None:
      if (
          self.jax_k_tuning is not None
          and self.jax_k_tuning.pages_per_kv_block is not None
      ):
        ppb = self.jax_k_tuning.pages_per_kv_block
      elif self.ref_d_block_sizes is not None:
        ppb = cdiv(self.ref_d_block_sizes[1], self.page_size)
      else:
        ppb = self.pages_per_kv_block
    else:
      ppb = self.pages_per_kv_block
    return (
        f"num_seqs={self.num_seqs}/max_kv={self.kv_len}/ps={self.page_size}"
        f"/np={self.num_pages}/qh={self.num_q_heads}/kvh={self.num_kv_heads}"
        f"/hd={self.head_dim}/kv_dtype={jnp.dtype(self.effective_kv_dtype).name}"
        f"/pages_per_kv_block={ppb}"
        + ("/ragged" if self.ragged else "")
        + ("/page_major_5d" if self.page_major else "")
        + (
            f"/ref_d_block_sizes={self.ref_d_block_sizes}"
            if self.ref_d_block_sizes is not None
            else ""
        )
        + (
            f"/scoped_vmem_kib={self.scoped_vmem_limit_kib}"
            if self.scoped_vmem_limit_kib is not None
            else ""
        )
        + (
            f"/scavenging={self.vmem_scavenging_mode}"
            if self.vmem_scavenging_mode is not None
            else ""
        )
        + (
            f"/uniform_kv_len={self.fixed_kv_lens[0]}"
            if self.fixed_kv_lens and len(set(self.fixed_kv_lens)) == 1
            else ""
        )
    )


RpaDecodeShapeConfig = RpaDecodeBenchmarkConfig


def _make_benchmark_configs() -> tuple[RpaDecodeBenchmarkConfig, ...]:
  configs_list = []
  for kv_len in (4096, 8192):
    for num_seqs in (4, 16, 64, 128):
      configs_list.append(
          RpaDecodeBenchmarkConfig(num_seqs=num_seqs, kv_len=kv_len)
      )
  return tuple(configs_list)


RPA_DECODE_BENCHMARK_CONFIGS: tuple[RpaDecodeBenchmarkConfig, ...] = (
    _make_benchmark_configs()
)

NAMED_RPA_DECODE_CONFIGS: tuple[tuple[str, RpaDecodeBenchmarkConfig], ...] = (
    tuple((c.name, c) for c in RPA_DECODE_BENCHMARK_CONFIGS)
)

# The same shapes with sequence lengths drawn in [1, kv_len]. plain JAX gathers
# every KV block regardless of kv_len while reference skips the DMA past it, so
# these rows show the realistic (worse) ratio.
RPA_DECODE_RAGGED_BENCHMARK_CONFIGS: tuple[RpaDecodeBenchmarkConfig, ...] = (
    tuple(
        dataclasses.replace(c, ragged=True)
        for c in RPA_DECODE_BENCHMARK_CONFIGS
    )
)

NAMED_RPA_DECODE_RAGGED_CONFIGS: tuple[
    tuple[str, RpaDecodeBenchmarkConfig], ...
] = tuple((c.name, c) for c in RPA_DECODE_RAGGED_BENCHMARK_CONFIGS)

# Production reference decode block sizes for Qwen3.5 397B A17B on TPUv7x
# (`RPAd-p_256-bq_1_1-bkv_9216_9216`): one 9216 token KV block per sequence.
_QWEN35_PALLAS_D_BLOCK_SIZES = (1, 9216, 1, 9216)


def _make_qwen35_benchmark_configs() -> tuple[RpaDecodeBenchmarkConfig, ...]:
  """Qwen3.5 397B A17B per shard decode shapes (TP 8) on the 5D cache."""
  configs_list = []
  for kv_dtype in (jnp.float8_e4m3fn, jnp.bfloat16):
    is_fp8 = jnp.dtype(kv_dtype) == jnp.dtype(jnp.float8_e4m3fn)
    for num_seqs in (4, 8, 16, 32, 64):
      configs_list.append(
          RpaDecodeBenchmarkConfig(
              num_seqs=num_seqs,
              kv_len=9216,
              num_q_heads=4,
              num_kv_heads=1,
              head_dim=256,
              kv_dtype=kv_dtype,
              sm_scale=1.0 / math.sqrt(256),
              k_scale=0.5 if is_fp8 else None,
              v_scale=0.5 if is_fp8 else None,
              page_major=True,
              ref_d_block_sizes=_QWEN35_PALLAS_D_BLOCK_SIZES,
          )
      )
  return tuple(configs_list)


RPA_DECODE_QWEN35_BENCHMARK_CONFIGS: tuple[RpaDecodeBenchmarkConfig, ...] = (
    _make_qwen35_benchmark_configs()
)

NAMED_RPA_DECODE_QWEN35_CONFIGS: tuple[
    tuple[str, RpaDecodeBenchmarkConfig], ...
] = tuple((c.name, c) for c in RPA_DECODE_QWEN35_BENCHMARK_CONFIGS)


def _make_qwen35_c64_e2e_kv_lens(
    num_seqs: int = 64,
    input_len: int = 8192,
    range_ratio: float = 0.8,
    decode_step: int = 390,
    max_kv_len: int = 9216,
    seed: int = 2026,
) -> tuple[int, ...]:
  """Steady state decode KV lengths matching vLLM `concurrency_64.yaml` at t=26s.

  `vllm.benchmarks.serve` draws prompt lengths uniformly in
  `[ceil(range_ratio * input_len), input_len]` (`[6554, 8192]`); at the
  pure decode capture window (~390 decode steps in), all 64
  active sequences hold `[6944, 8582]` cached tokens within
  `max_model_len=9216`.

  Args:
    num_seqs: Active concurrent decode sequences.
    input_len: Target random input prompt length (`--random-input-len=8192`).
    range_ratio: Uniform lower bound ratio (`--random-range-ratio=0.8`).
    decode_step: Decode tokens generated at profile capture time.
    max_kv_len: Static `max_model_len` upper bound.
    seed: RNG seed for deterministic sequence lengths.

  Returns:
    Tuple of `num_seqs` active KV lengths.
  """
  rng = random.Random(seed)
  min_prompt = math.ceil(range_ratio * input_len)
  return tuple(
      min(max_kv_len, rng.randint(min_prompt, input_len) + decode_step)
      for _ in range(num_seqs)
  )


# Exact per shard Qwen3.5 397B A17B FP8 TP=8 `concurrency=64` serving decode
# scenario from `jit_step_fun_impl`:
# - `kv_cache`: `f8e4m3fn[10315, 256, 1, 4, 256]` (`gpu_memory_utilization` 0.9)
# - `q`: `bf16[64, 4, 256]`, `k`/`v`: `f8e4m3fn[64, 1, 256]` (signed inputs)
# - `page_indices`: `s32[2304]` (`64 * 36`), `cu_q_lens`: `s32[65]`,
#   `distribution`: `s32[3]` (`[64, 64, 64]`), `kv_lens`: `[6944..8582]`
# - `sm_scale = 0.0625`, `q_scale = k_scale = v_scale = None`,
#   `d_block_sizes = None` on both reference and plain JAX
# - `scoped_vmem_limit_kib = 32768` (`33,554,432` B) with `SAFE` scavenging.
QWEN35_397B_C64_E2E_TUNING = PageMajorTuningConfig(
    # 8 sequences of 7 pages per step (40 steps for the E2E lengths, 2 buffers
    # of 14 MiB = 28 MiB so the pinned buffers and tables stay within 32 MiB).
    pages_per_kv_block=56,  # Old value: 72
    seq_batch=8,  # Old value: 4
    max_kv_vmem_kib=28 * 1024,  # Old value: 36 * 1024
    helper_scoped_vmem_kib=4096,
    pv_max_k_tiles=4608,
    interleave_way=2,
    buffering_level=2,
    ragged_fuse_limit=24,
    q_vmem_max_kib=1024,
    writeback_vmem_max_entries=16384,
    general_vmem_max_seqs=32,
)

QWEN35_397B_C64_E2E_BENCHMARK_CONFIG = RpaDecodeBenchmarkConfig(
    num_seqs=64,
    kv_len=9216,
    num_q_heads=4,
    num_kv_heads=1,
    head_dim=256,
    page_size=256,
    min_num_pages=10315,
    dtype=jnp.bfloat16,
    kv_dtype=jnp.float8_e4m3fn,
    signed_inputs=True,
    sm_scale=1.0 / math.sqrt(256),
    q_scale=None,
    k_scale=None,
    v_scale=None,
    fixed_kv_lens=_make_qwen35_c64_e2e_kv_lens(),
    page_major=True,
    ref_d_block_sizes=None,
    use_default_ref_d_block_sizes=True,
    scoped_vmem_limit_kib=32768,
    vmem_scavenging_mode="SAFE",
    jax_k_tuning=QWEN35_397B_C64_E2E_TUNING,
)

NAMED_RPA_DECODE_E2E_CONFIGS: tuple[
    tuple[str, RpaDecodeBenchmarkConfig], ...
] = (("qwen35_397b_c64_e2e", QWEN35_397B_C64_E2E_BENCHMARK_CONFIG),)

# The c=64 E2E shape and tuning with every sequence at the same KV length, from
# one page up to `max_model_len`. The static shapes are identical, so a kernel
# that skips the pages past `kv_len` gets faster as the length drops; the gap to
# reference on the short rows shows the work plain JAX still does past `kv_len`.
QWEN35_397B_C64_KV_LEN_SWEEP: tuple[int, ...] = (256, 1024, 4096, 9216)


def qwen35_397b_c64_uniform_kv_len_config(
    kv_len: int,
) -> RpaDecodeBenchmarkConfig:
  """Returns the c=64 E2E benchmark config with all 64 KV lengths at `kv_len`."""
  return dataclasses.replace(
      QWEN35_397B_C64_E2E_BENCHMARK_CONFIG,
      fixed_kv_lens=(kv_len,) * QWEN35_397B_C64_E2E_BENCHMARK_CONFIG.num_seqs,
  )


NAMED_RPA_DECODE_E2E_KV_LEN_CONFIGS: tuple[
    tuple[str, RpaDecodeBenchmarkConfig], ...
] = tuple(
    (f"qwen35_397b_c64_e2e_kv{n}", qwen35_397b_c64_uniform_kv_len_config(n))
    for n in QWEN35_397B_C64_KV_LEN_SWEEP
)

# Dense multi KV head serving decode configs (TP=2, c=16, FP8 5D page major):
# - Qwen3-4B: H=4, HQ=16, D=128 (HP=2, KVP=4)
# - Qwen3-0.6B: H=4, HQ=8, D=128 (HP=2, KVP=4)
# - Qwen3.5-4B: H=2, HQ=8, D=256 (HP=1, KVP=4)
NAMED_RPA_DECODE_DENSE_MULTI_KV_CONFIGS: tuple[
    tuple[str, RpaDecodeBenchmarkConfig], ...
] = (
    (
        "qwen3_4b_c16_kv1024",
        RpaDecodeBenchmarkConfig(
            num_seqs=16,
            kv_len=9216,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim=128,
            page_size=256,
            min_num_pages=640,
            dtype=jnp.bfloat16,
            kv_dtype=jnp.float8_e4m3fn,
            signed_inputs=True,
            sm_scale=1.0 / math.sqrt(128),
            fixed_kv_lens=(1024,) * 16,
            page_major=True,
            use_default_ref_d_block_sizes=True,
        ),
    ),
    (
        "qwen3_4b_c16_kv9216",
        RpaDecodeBenchmarkConfig(
            num_seqs=16,
            kv_len=9216,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim=128,
            page_size=256,
            min_num_pages=640,
            dtype=jnp.bfloat16,
            kv_dtype=jnp.float8_e4m3fn,
            signed_inputs=True,
            sm_scale=1.0 / math.sqrt(128),
            fixed_kv_lens=(9216,) * 16,
            page_major=True,
            use_default_ref_d_block_sizes=True,
        ),
    ),
    (
        "qwen3_0_6b_c16_kv1024",
        RpaDecodeBenchmarkConfig(
            num_seqs=16,
            kv_len=9216,
            num_q_heads=8,
            num_kv_heads=4,
            head_dim=128,
            page_size=256,
            min_num_pages=640,
            dtype=jnp.bfloat16,
            kv_dtype=jnp.float8_e4m3fn,
            signed_inputs=True,
            sm_scale=1.0 / math.sqrt(128),
            fixed_kv_lens=(1024,) * 16,
            page_major=True,
            use_default_ref_d_block_sizes=True,
        ),
    ),
    (
        "qwen35_4b_c16_kv1024",
        RpaDecodeBenchmarkConfig(
            num_seqs=16,
            kv_len=9216,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=256,
            page_size=256,
            min_num_pages=640,
            dtype=jnp.bfloat16,
            kv_dtype=jnp.float8_e4m3fn,
            signed_inputs=True,
            sm_scale=1.0 / math.sqrt(256),
            fixed_kv_lens=(1024,) * 16,
            page_major=True,
            use_default_ref_d_block_sizes=True,
        ),
    ),
    (
        "qwen35_4b_c16_kv9216",
        RpaDecodeBenchmarkConfig(
            num_seqs=16,
            kv_len=9216,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=256,
            page_size=256,
            min_num_pages=640,
            dtype=jnp.bfloat16,
            kv_dtype=jnp.float8_e4m3fn,
            signed_inputs=True,
            sm_scale=1.0 / math.sqrt(256),
            fixed_kv_lens=(9216,) * 16,
            page_major=True,
            use_default_ref_d_block_sizes=True,
        ),
    ),
)


@dataclasses.dataclass(frozen=True)
class RpaDecodeInputs:
  """Device inputs for one RPA v3 decode call."""

  config: RpaDecodeBenchmarkConfig
  q: jax.Array
  k: jax.Array
  v: jax.Array
  kv_lens: jax.Array
  page_indices: jax.Array
  cu_q_lens: jax.Array
  distribution: jax.Array
  # reference 5D layout: [pages, page_size, align_to(2 * H, packing) //
  # packing, packing, dim].
  kv_cache_5d: jax.Array
  # Head major layout for plain JAX: [heads_x2, pages, page_size, dim].
  kv_cache_head_major: jax.Array

  @property
  def total_q_len(self) -> int:
    return self.q.shape[0]


def _gen_random(
    key: jax.Array,
    shape: tuple[int, ...],
    dtype: Any,
    signed: bool = False,
) -> jax.Array:
  """Uniform [0, 1) (or [-1, 1) if `signed`) values generated on device.

  Generating on device avoids multi GiB host allocations for the largest
  caches.

  Args:
    key: PRNG key.
    shape: Output shape.
    dtype: Output dtype.
    signed: Whether to draw from [-1, 1) instead of [0, 1).

  Returns:
    Random array of `shape` and `dtype`.
  """
  minval = -1.0 if signed else 0.0
  return jax.random.uniform(
      key, shape, dtype=jnp.float32, minval=minval, maxval=1.0
  ).astype(dtype)


def make_kv_lens(
    config: RpaDecodeBenchmarkConfig, seed: int = 1234
) -> list[int]:
  """KV length of every sequence (including the new token).

  Args:
    config: Problem configuration.
    seed: Seed for ragged lengths.

  Returns:
    `num_seqs` lengths: `config.fixed_kv_lens` if set, else `kv_len` each or
    drawn in [1, kv_len] if `config.ragged`, followed by `num_padded_seqs`
    zeros.
  """
  if config.fixed_kv_lens is not None:
    if len(config.fixed_kv_lens) != config.num_active_seqs or not all(
        1 <= n <= config.kv_len for n in config.fixed_kv_lens
    ):
      raise ValueError(
          f"fixed_kv_lens {config.fixed_kv_lens} must hold"
          f" {config.num_active_seqs} lengths in [1, {config.kv_len}]."
      )
    return list(config.fixed_kv_lens) + [0] * config.num_padded_seqs
  rng = random.Random(seed + 1)
  kv_lens = []
  for _ in range(config.num_active_seqs):
    kv_lens.append(
        rng.randint(1, config.kv_len) if config.ragged else config.kv_len
    )
  return kv_lens + [0] * config.num_padded_seqs


def make_page_indices(
    config: RpaDecodeBenchmarkConfig,
    seed: int = 1234,
    kv_lens: list[int] | None = None,
) -> list[int]:
  """Random distinct page ids per sequence, `pages_per_seq` per sequence.

  Entries past a sequence's last page are distinct unused pages: the kernel
  gathers them, and padding them all with one page makes those gathers slower.

  Args:
    config: Problem configuration.
    seed: Seed for the page assignment.
    kv_lens: KV length of every sequence. Defaults to `make_kv_lens(config)`.

  Returns:
    Flat page table with `pages_per_seq` entries per sequence.
  """
  if kv_lens is None:
    kv_lens = make_kv_lens(config, seed)
  rng = random.Random(seed)
  available = list(range(config.num_pages))
  rng.shuffle(available)
  page_indices = []
  n = config.pages_per_seq
  for kv_len in kv_lens:
    num_used = cdiv(kv_len, config.page_size)
    page_indices.extend(sorted(available[:num_used]) + available[num_used:n])
    available = available[n:]
  return page_indices


def _unused_token_mask(
    config: RpaDecodeBenchmarkConfig,
    kv_lens: list[int],
    page_indices: list[int],
) -> np.ndarray:
  """[num_pages, page_size] mask of cache slots no sequence reads or writes."""
  unused = np.ones((config.num_pages, config.page_size), dtype=bool)
  n = config.pages_per_seq
  for seq, kv_len in enumerate(kv_lens):
    for token in range(kv_len):
      page = page_indices[seq * n + token // config.page_size]
      unused[page, token % config.page_size] = False
  return unused


def _page_major_from_5d(
    kv_cache_5d: jax.Array, num_kv_heads: int | None = None
) -> jax.Array:
  """Unpacks 5D `[P, PS, HP, KVP, D]` into `[P, PS, 2 * H, D]` (K heads then V heads)."""
  p, ps, h_packed, packing, d = kv_cache_5d.shape
  total_lanes = h_packed * packing
  h2 = 2 * num_kv_heads if num_kv_heads is not None else total_lanes
  if h2 % 2 != 0 or h2 > total_lanes:
    raise ValueError(
        f"Invalid head count {h2} for 5D cache with {total_lanes} lanes."
    )
  h = h2 // 2
  flat = kv_cache_5d.reshape(p, ps, total_lanes, d)[:, :, :h2, :]
  return (
      flat.reshape(p, ps, h, 2, d)
      .transpose(0, 1, 3, 2, 4)
      .reshape(p, ps, h2, d)
  )


def kv_cache_5d_to_head_major(
    kv_cache_5d: jax.Array, num_kv_heads: int | None = None
) -> jax.Array:
  """Converts reference 5D cache `[P, PS, HP, KVP, D]` to `[2 * H, P, PS, D]`."""
  return _page_major_from_5d(kv_cache_5d, num_kv_heads=num_kv_heads).transpose(
      2, 0, 1, 3
  )


def to_page_major(
    cache: jax.Array, num_kv_heads: int | None = None
) -> jax.Array:
  """Converts head major `[2 * H, P, PS, D]` or reference 5D cache to `[P, PS, 2 * H, D]`."""
  if cache.ndim == 5:
    return _page_major_from_5d(cache, num_kv_heads=num_kv_heads)
  if num_kv_heads is not None:
    cache = cache[: 2 * num_kv_heads]
  return cache.transpose(1, 2, 0, 3)


def make_rpa_decode_inputs(
    config: RpaDecodeBenchmarkConfig, seed: int = 1234
) -> RpaDecodeInputs:
  """Builds decode inputs for both reference and plain JAX RPA v3.

  For ragged configs, every cache slot that no sequence reads (unused pages
  and the tail of each sequence's last page) holds a large finite value, so a
  kernel that lets masked positions reach the output fails the comparison.
  (The kernel requires finite values there; see `rpa_v3_head_major_jax_k`.)

  Args:
    config: Problem configuration.
    seed: Seed for all random inputs.

  Returns:
    Device inputs for one decode call.
  """
  num_seqs = config.num_seqs
  total_q_len = num_seqs  # Decode: one query token per sequence.
  kv_dtype = config.effective_kv_dtype
  num_kv_heads_x2 = 2 * config.num_kv_heads
  packing = get_dtype_packing(kv_dtype)
  num_kv_heads_x2_aligned = align_to(num_kv_heads_x2, packing)
  key_cache, key_q, key_k, key_v = jax.random.split(jax.random.key(seed), 4)
  signed = config.signed_inputs
  kv_lens = make_kv_lens(config, seed)
  page_indices = make_page_indices(config, seed, kv_lens)

  kv_cache_5d = _gen_random(
      key_cache,
      (
          config.num_pages,
          config.page_size,
          num_kv_heads_x2_aligned // packing,
          packing,
          config.head_dim,
      ),
      kv_dtype,
      signed,
  )
  if config.has_unread_slots:
    unused = jnp.asarray(_unused_token_mask(config, kv_lens, page_indices))
    unused_val = min(
        _UNUSED_SLOT_VALUE, 0.5 * float(jnp.finfo(jnp.dtype(kv_dtype)).max)
    )
    kv_cache_5d = jnp.where(
        unused[:, :, None, None, None], unused_val, kv_cache_5d
    ).astype(kv_dtype)
  if num_kv_heads_x2_aligned > num_kv_heads_x2:
    lane_mask = (jnp.arange(num_kv_heads_x2_aligned) < num_kv_heads_x2).reshape(
        1, 1, num_kv_heads_x2_aligned // packing, packing, 1
    )
    kv_cache_5d = jnp.where(
        lane_mask, kv_cache_5d, jnp.zeros((), dtype=kv_dtype)
    )
  kv_cache_head_major = kv_cache_5d_to_head_major(
      kv_cache_5d, num_kv_heads=config.num_kv_heads
  )
  num_active = config.num_active_seqs
  return RpaDecodeInputs(
      config=config,
      q=_gen_random(
          key_q,
          (total_q_len, config.num_q_heads, config.head_dim),
          config.dtype,
          signed,
      ),
      k=_gen_random(
          key_k,
          (total_q_len, config.num_kv_heads, config.head_dim),
          kv_dtype,
          signed,
      ),
      v=(
          _gen_random(
              key_v,
              (total_q_len, config.num_kv_heads, config.head_dim),
              kv_dtype,
              signed,
          )
          * 2
      ).astype(kv_dtype),
      kv_lens=jnp.array(kv_lens, dtype=jnp.int32),
      page_indices=jnp.array(page_indices, dtype=jnp.int32),
      cu_q_lens=jnp.arange(num_seqs + 1, dtype=jnp.int32),
      distribution=jnp.array([num_active, num_active, num_active], jnp.int32),
      kv_cache_5d=kv_cache_5d,
      kv_cache_head_major=kv_cache_head_major,
  )
