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

"""Fused VMEM MoE router selection, counting sort, and permutation kernels.

Replaces bitonic argsort pairs and unfused integer router prep ops with
VMEM resident fusions and O(N + E) counting sort or SparseCore scatter kernels.
"""

import functools
from typing import Any

import jax
from jax.experimental import compute_on as jax_compute_on
import jax.numpy as jnp

try:
  from jax.experimental import xla_metadata
except ImportError:
  from jax._src import xla_metadata  # type: ignore[no-redef]

try:
  from xla.jax_kernels.fused_moe_router import configs
except ImportError:
  from . import configs  # type: ignore[no-redef]

def _resolve_xla_metadata_call() -> Any:
  """Resolves `xla_metadata_call` across JAX releases."""
  fn = getattr(xla_metadata, "xla_metadata_call", None)
  if fn is not None:
    return fn
  try:
    from jax._src import xla_metadata as _src_xla_metadata  # pylint: disable=g-import-not-at-top

    fn = getattr(_src_xla_metadata, "xla_metadata_call", None)
    if fn is not None:
      return fn
  except ImportError:
    pass

  def _fallback(inner_fn: Any, **meta: Any) -> Any:
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
      with xla_metadata.set_xla_metadata(**meta):
        return inner_fn(*args, **kwargs)

    return _wrapped

  return _fallback


_xla_metadata_call: Any = _resolve_xla_metadata_call()

DEFAULT_ROUTER_VMEM_KIB = configs.DEFAULT_ROUTER_VMEM_KIB
# Maximum (N * E) matrix elements for single shot dense VMEM counting sort.
_DENSE_COUNTING_SORT_MAX_ELEMS = 262144
# Maximum (chunk_n * E) elements per tile in chunked VMEM counting sort.
_TILED_COUNTING_SORT_CHUNK_ELEMS = 131072
# Expert count above which float32 jax.lax.top_k beats bf16 unpack/repack on TPU.
_F32_TOPK_MIN_EXPERTS = 257
# Crossover (N = num_tokens * topk) above which SparseCore scatter add beats
# TensorCore VMEM scatter for inverse permutation and expert histogram.
_SC_SCATTER_MIN_ROWS = 2048

_FUSION_CLEAR_KEYS: dict[str, None] = {
    "MUST_FUSE": None,
    "MAXIMAL_FUSE": None,
    "FUSE_LIMIT": None,
    "scoped_vmem_limit_kib": None,
    "buffering_level": None,
    "output_window_bounds": None,
    "kernel_window_bounds": None,
    "input_window_bounds": None,
    "integer": None,
    "_xla_tpu_native_bf16": None,
    "xla_disable_while_loop_copies": None,
    "xla_while_loop_async_pipelining_levels": None,
    "xla_pipeline_loop_carried_dus": None,
    "xla_while_loop_async_immediate_revisiting": None,
    "xla_post_fusion_pipelined_loop": None,
    "_xla_disable_loop_instr_hoisting": None,
    "xla_disjoint_read_write_regions": None,
    "slice_sizes": None,
    "ColorToVMEM": None,
    "ColorInputToHBM": None,
    "explicit_layout": None,
}

_JAX_K_FUSION_UID = 0


def _next_fusion_uid() -> str:
  global _JAX_K_FUSION_UID
  _JAX_K_FUSION_UID += 1
  return str(_JAX_K_FUSION_UID)


def _maximal_fuse(vmem_kib: int) -> Any:
  """Decorator wrapping a function in a splittable scoped VMEM fusion call."""
  call_meta = {"scoped_vmem_limit_kib": str(vmem_kib)}

  def _decorator(fn: Any) -> Any:
    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
      inner_meta: dict[str, Any] = dict(_FUSION_CLEAR_KEYS)
      inner_meta["MAXIMAL_FUSE"] = _next_fusion_uid()

      @functools.wraps(fn)
      def _inner(*iargs: Any, **ikwargs: Any) -> Any:
        with xla_metadata.set_xla_metadata(**inner_meta):
          return fn(*iargs, **ikwargs)

      return _xla_metadata_call(_inner, **call_meta)(*args, **kwargs)

    return _wrapped

  return _decorator


def _sparsecore_compute(fn: Any) -> Any:
  """Decorates a function to execute on TPU SparseCore with device output."""
  kwargs: dict[str, Any] = {"compute_type": "tpu_sparsecore"}
  if hasattr(jax, "memory") and hasattr(jax.memory, "Space"):
    kwargs["out_memory_spaces"] = jax.memory.Space.Device
  return jax_compute_on.compute_on(**kwargs)(fn)


def _apply_scoring(scoring_fn: str, x: jax.Array) -> jax.Array:
  """Applies MoE router scoring function in float32."""
  if scoring_fn == "softmax":
    return jax.nn.softmax(x, axis=-1)
  if scoring_fn == "sigmoid":
    return jax.nn.sigmoid(x)
  if scoring_fn == "sqrtsoftplus":
    return jnp.sqrt(jax.nn.softplus(x))
  raise NotImplementedError(
      f"Unsupported MoE router scoring function: {scoring_fn}"
  )


def jax_k_select_experts(
    gating_output: jax.Array,
    topk: int,
    renormalize: bool = True,
    scoring_fn: str = "softmax",
    *,
    hash_based_topk_indices: jax.Array | None = None,
    expert_score_correction_bias: jax.Array | None = None,
    num_valid_tokens: jax.Array | None = None,
    vmem_kib: int = DEFAULT_ROUTER_VMEM_KIB,
) -> tuple[jax.Array, jax.Array]:
  """Eliminates full [T, E] router softmax while preserving XLA TopkRewriter.

  Exploits strict monotonicity of softmax when renormalize=True (and no bias)
  to run top k directly on raw logits before computing softmax on only the
  selected [T, k] entries, eliminating the full [T, E] softmax HBM traffic.
  Leaves jax.lax.top_k outside xla_metadata_call so XLA's TopkRewriter still
  lowers top_k to its optimal sort / sort_prefixfusion schedule.
  """
  del vmem_kib
  _, num_experts = gating_output.shape
  if (
      hash_based_topk_indices is None
      and expert_score_correction_bias is None
      and scoring_fn == "softmax"
      and renormalize
  ):
    # Softmax is strictly monotonic and its partition function cancels under
    # renormalization: renormalize(top_k(softmax(x))) == softmax(top_k(x)).
    # For small expert counts (E <= 256), native bf16 top_k lowers to packed
    # single chunk sort. For wide expert tables (E > 256, e.g. 512), float32
    # top_k avoids multi chunk bf16 unpack/repack while fusing directly with
    # the f32 router matmul epilogue.
    topk_in = (
        gating_output.astype(jnp.float32)
        if num_experts >= _F32_TOPK_MIN_EXPERTS
        else gating_output
    )
    topk_logits, topk_indices = jax.lax.top_k(topk_in, k=topk)
    topk_weights = jax.nn.softmax(topk_logits.astype(jnp.float32), axis=-1)
  else:
    logits_f32 = gating_output.astype(jnp.float32)
    probs = _apply_scoring(scoring_fn, logits_f32).astype(gating_output.dtype)
    if hash_based_topk_indices is not None:
      topk_indices = hash_based_topk_indices.astype(jnp.int32)
      topk_weights = jnp.take_along_axis(probs, topk_indices, axis=-1)
    elif expert_score_correction_bias is not None:
      _, topk_indices = jax.lax.top_k(
          (
              probs.astype(jnp.float32) + expert_score_correction_bias[None, :]
          ).astype(gating_output.dtype),
          k=topk,
      )
      topk_weights = jnp.take_along_axis(probs, topk_indices, axis=-1)
    else:
      topk_weights, topk_indices = jax.lax.top_k(probs, k=topk)

    if renormalize:
      topk_f32 = topk_weights.astype(jnp.float32)
      denom = jnp.sum(topk_f32, axis=-1, keepdims=True)
      topk_weights = topk_f32 / denom

  topk_weights, topk_indices = balance_padding_experts(
      topk_indices,
      topk_weights,
      num_valid_tokens=num_valid_tokens,
      num_experts=int(gating_output.shape[1]),
  )
  return topk_weights.astype(gating_output.dtype), topk_indices.astype(
      jnp.int32
  )


def balance_padding_experts(
    topk_indices: jax.Array,
    topk_weights: jax.Array,
    num_valid_tokens: jax.Array | None,
    num_experts: int,
) -> tuple[jax.Array, jax.Array]:
  """Distributes zero weight padding rows round robin across experts for large buckets."""
  if num_valid_tokens is None:
    return topk_weights, topk_indices
  num_tokens = int(topk_indices.shape[0])
  topk = int(topk_indices.shape[1])
  tok_ids = jax.lax.iota(jnp.int32, num_tokens)[:, None]
  valid_mask = jnp.broadcast_to(
      tok_ids < num_valid_tokens, topk_indices.shape
  )
  if num_tokens > 512:
    k_ids = jax.lax.iota(jnp.int32, topk)[None, :]
    pad_indices = ((tok_ids * topk + k_ids) % num_experts).astype(
        topk_indices.dtype
    )
  else:
    pad_indices = jnp.zeros_like(topk_indices)
  topk_indices = jax.lax.select(valid_mask, topk_indices, pad_indices)
  topk_weights = jax.lax.select(
      valid_mask, topk_weights, jnp.zeros_like(topk_weights)
  )
  return topk_weights, topk_indices


def _group_sizes_chunked(
    topk_flat: jax.Array, num_experts: int
) -> jax.Array:
  """Computes exact expert histogram without materializing [N, E] in HBM."""
  n = topk_flat.shape[0]
  if n * num_experts <= _DENSE_COUNTING_SORT_MAX_ELEMS:
    experts = jax.lax.iota(jnp.int32, num_experts)[None, :]
    return jnp.sum(
        (topk_flat[:, None] == experts).astype(jnp.int32), axis=0
    )
  # Use scatter add histogram in VMEM for large N to avoid O(N*E) work.
  zeros = jnp.zeros((num_experts,), dtype=jnp.int32)
  ones = jnp.ones((n,), dtype=jnp.int32)
  return zeros.at[topk_flat].add(ones)


def jax_k_counting_sort_permute(
    topk_indices: jax.Array,
    num_experts: int,
    *,
    vmem_kib: int = DEFAULT_ROUTER_VMEM_KIB,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Zero sort O(N + E) VMEM counting sort producing MoE routing permutations.

  For small decode batches (N * E <= 262144), computes histogram, exclusive
  expert offsets, intra expert stable rank, revert indices, sorted indices,
  and sorted token ids in one VMEM fusion with zero bitonic sort instructions.
  For large prefill batches, tiles the counting sort into VMEM sized chunks.

  Args:
    topk_indices: `[num_tokens, topk]` int32 expert assignments in `[0, E)`.
    num_experts: Total number of global experts `E`.
    vmem_kib: Scoped VMEM budget in KiB.

  Returns:
    Tuple `(sorted_indices, revert_indices, token_indices_sorted, group_sizes)`
    matching stable argsort semantics.
  """
  num_tokens, topk = topk_indices.shape
  n = num_tokens * topk
  topk_flat = jnp.reshape(topk_indices.astype(jnp.int32), (n,))

  if n * num_experts <= _DENSE_COUNTING_SORT_MAX_ELEMS:

    @_maximal_fuse(vmem_kib)
    def _small_counting_sort(
        flat_ids: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
      experts = jax.lax.iota(jnp.int32, num_experts)[None, :]
      one_hot_i32 = (flat_ids[:, None] == experts).astype(jnp.int32)
      # Inclusive prefix sum along rows gives 1 based intra expert rank.
      prefix = jnp.cumsum(one_hot_i32, axis=0)
      group_sizes = prefix[-1]
      expert_offsets = jnp.cumsum(group_sizes) - group_sizes
      # Select each row's own expert rank and add expert base offset.
      row_idx = jax.lax.iota(jnp.int32, n)
      intra_rank = prefix[row_idx, flat_ids] - jnp.int32(1)
      revert_indices = expert_offsets[flat_ids] + intra_rank
      sorted_indices = (
          jnp.zeros((n,), dtype=jnp.int32)
          .at[revert_indices]
          .set(row_idx, unique_indices=True)
      )
      token_indices_sorted = sorted_indices // jnp.int32(topk)
      return sorted_indices, revert_indices, token_indices_sorted, group_sizes

    return _small_counting_sort(topk_flat)

  # Tiled VMEM counting sort for large N (prefill): process chunks of rows
  # where each chunk's [chunk_n, E] fits comfortably in VMEM (~512 KiB).
  raw_chunk = max(64, _TILED_COUNTING_SORT_CHUNK_ELEMS // max(1, num_experts))
  chunk_n = 64
  while chunk_n * 2 <= raw_chunk and chunk_n * 2 <= n:
    chunk_n *= 2
  while chunk_n > 64 and (n % chunk_n) != 0:
    chunk_n //= 2
  if (n % chunk_n) != 0:
    # Fall back cleanly to VMEM packed single sort for indivisible N.
    return jax_k_vmem_single_sort_permute(
        topk_indices, num_experts, vmem_kib=vmem_kib
    )

  num_chunks = n // chunk_n
  flat_2d = jnp.reshape(topk_flat, (num_chunks, chunk_n))
  experts = jax.lax.iota(jnp.int32, num_experts)

  def _chunk_hist_fn(chunk_ids: jax.Array) -> jax.Array:
    return jnp.sum(
        (chunk_ids[:, None] == experts[None, :]).astype(jnp.int32), axis=0
    )

  # Pass 1: per chunk histograms [C, E] via lax.map to keep VMEM footprint tiny.
  chunk_hist = jax.lax.map(_chunk_hist_fn, flat_2d)
  group_sizes = jnp.sum(chunk_hist, axis=0)
  expert_base = jnp.cumsum(group_sizes) - group_sizes
  chunk_offsets = (
      expert_base[None, :] + jnp.cumsum(chunk_hist, axis=0) - chunk_hist
  )

  # Pass 2: intra chunk stable rank + chunk offset gives revert_indices.
  def _chunk_revert_fn(
      args: tuple[jax.Array, jax.Array],
  ) -> jax.Array:
    chunk_ids, base = args
    oh = (chunk_ids[:, None] == experts[None, :]).astype(jnp.int32)
    pref = jnp.cumsum(oh, axis=0)
    r_idx = jax.lax.iota(jnp.int32, chunk_n)
    intra = pref[r_idx, chunk_ids] - jnp.int32(1)
    return base[chunk_ids] + intra

  revert_2d = jax.lax.map(_chunk_revert_fn, (flat_2d, chunk_offsets))
  revert_indices = jnp.reshape(revert_2d, (n,))
  pos = jax.lax.iota(jnp.int32, n)
  sorted_indices = (
      jnp.zeros((n,), dtype=jnp.int32)
      .at[revert_indices]
      .set(pos, unique_indices=True)
  )
  token_indices_sorted = sorted_indices // jnp.int32(topk)
  return sorted_indices, revert_indices, token_indices_sorted, group_sizes


def jax_k_vmem_single_sort_permute(
    topk_indices: jax.Array,
    num_experts: int,
    *,
    vmem_kib: int = DEFAULT_ROUTER_VMEM_KIB,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """VMEM resident packed single sort plus VMEM scatter for any N up to 2^20."""
  num_tokens, topk = topk_indices.shape
  n = num_tokens * topk
  topk_flat = jnp.reshape(topk_indices.astype(jnp.int32), (n,))
  flat_bits = max(1, (n - 1).bit_length())
  if (num_experts + 1).bit_length() + flat_bits >= 31:
    # Fallback to 2 sorts if key + position exceeds signed int32 range.
    sorted_indices = jnp.argsort(topk_flat).astype(jnp.int32)
    revert_indices = jnp.argsort(sorted_indices).astype(jnp.int32)
    token_indices_sorted = sorted_indices // jnp.int32(topk)
    group_sizes = _group_sizes_chunked(topk_flat, num_experts)
    return sorted_indices, revert_indices, token_indices_sorted, group_sizes

  @_maximal_fuse(vmem_kib)
  def _fused_single_sort(
      idx_2d: jax.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    flat_ids = jnp.reshape(idx_2d.astype(jnp.int32), (n,))
    pos = jax.lax.iota(jnp.int32, n)
    packed = jax.lax.sort(
        jnp.bitwise_or(
            jnp.left_shift(flat_ids, jnp.int32(flat_bits)), pos
        ),
        is_stable=False,
    )
    mask = jnp.int32((1 << flat_bits) - 1)
    sorted_indices = jnp.bitwise_and(packed, mask)
    revert_indices = (
        jnp.zeros((n,), dtype=jnp.int32)
        .at[sorted_indices]
        .set(pos, unique_indices=True)
    )
    token_indices_sorted = sorted_indices // jnp.int32(topk)
    group_sizes = _group_sizes_chunked(flat_ids, num_experts)
    return sorted_indices, revert_indices, token_indices_sorted, group_sizes

  return _fused_single_sort(topk_indices)


def jax_k_sc_scatter_permute(
    topk_indices: jax.Array,
    num_experts: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Packed single sort on TC with SparseCore inverse scatter and histogram."""
  num_tokens, topk = topk_indices.shape
  n = num_tokens * topk
  topk_flat = jnp.reshape(topk_indices.astype(jnp.int32), (n,))
  flat_bits = max(1, (n - 1).bit_length())
  if (num_experts + 1).bit_length() + flat_bits >= 31:
    return jax_k_vmem_single_sort_permute(topk_indices, num_experts)

  pos = jax.lax.iota(jnp.int32, n)
  packed = jax.lax.sort(
      jnp.bitwise_or(jnp.left_shift(topk_flat, jnp.int32(flat_bits)), pos),
      is_stable=False,
  )
  mask = jnp.int32((1 << flat_bits) - 1)
  sorted_indices = jnp.bitwise_and(packed, mask)
  token_indices_sorted = sorted_indices // jnp.int32(topk)

  # SparseCore supports scatter add (not scatter update) and requires all
  # outputs in a region to share shape and bit width. Since sorted_indices is a
  # bijection on [0, n), scatter add into zeros computes the exact inverse.
  @_sparsecore_compute
  def _sc_invert(s_idx: jax.Array) -> jax.Array:
    p = jax.lax.iota(jnp.int32, n)
    return jnp.zeros((n,), dtype=jnp.int32).at[s_idx].add(p)

  @_sparsecore_compute
  def _sc_count(flat_ids: jax.Array) -> jax.Array:
    return (
        jnp.zeros((num_experts,), dtype=jnp.int32)
        .at[flat_ids]
        .add(jnp.ones((n,), dtype=jnp.int32))
    )

  revert_indices = _sc_invert(sorted_indices)
  group_sizes = _sc_count(topk_flat)
  return sorted_indices, revert_indices, token_indices_sorted, group_sizes


def jax_k_single_sort_permutation(
    sort_keys: jax.Array,
    topk: int,
    flat_bits: int,
    *,
    vmem_kib: int = DEFAULT_ROUTER_VMEM_KIB,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Drop in replacement for MoE single sort permutation.

  For small decode batches (`N <= 2048`), keeps packed sort and inverse scatter
  in TensorCore VMEM. For prefill batches (`N > 2048`), offloads the bijection
  inverse scatter to SparseCore via `scatter add` into zeros, eliminating the
  second bitonic argsort on TPU7x.
  """
  n = sort_keys.shape[0]
  pos = jax.lax.iota(jnp.int32, n)
  packed = jax.lax.sort(
      jnp.bitwise_or(
          jnp.left_shift(sort_keys.astype(jnp.int32), jnp.int32(flat_bits)),
          pos,
      ),
      is_stable=False,
  )
  sorted_indices = jnp.bitwise_and(packed, jnp.int32((1 << flat_bits) - 1))
  token_indices_sorted = sorted_indices // jnp.int32(topk)

  if n <= _SC_SCATTER_MIN_ROWS:
    del vmem_kib
    revert = (
        jnp.zeros((n,), dtype=jnp.int32)
        .at[sorted_indices]
        .set(pos, unique_indices=True)
    )
    return sorted_indices, revert, token_indices_sorted

  @_sparsecore_compute
  def _sc_invert(s_idx: jax.Array) -> jax.Array:
    p = jax.lax.iota(jnp.int32, n)
    return jnp.zeros((n,), dtype=jnp.int32).at[s_idx].add(p)

  revert_indices = _sc_invert(sorted_indices)
  return sorted_indices, revert_indices, token_indices_sorted


def jax_k_expert_histogram(
    topk_indices_flat: jax.Array,
    num_experts: int,
) -> jax.Array:
  """Computes exact per expert token counts using SparseCore for large N."""
  n = topk_indices_flat.shape[0]
  flat_i32 = topk_indices_flat.astype(jnp.int32)
  if n <= _SC_SCATTER_MIN_ROWS:
    experts = jax.lax.iota(jnp.int32, num_experts)[None, :]
    return jnp.sum((flat_i32[:, None] == experts).astype(jnp.int32), axis=0)

  @_sparsecore_compute
  def _sc_count(flat_ids: jax.Array) -> jax.Array:
    return (
        jnp.zeros((num_experts,), dtype=jnp.int32)
        .at[flat_ids]
        .add(jnp.ones((n,), dtype=jnp.int32))
    )

  return _sc_count(flat_i32)


def jax_k_moe_permute_and_group_sizes(
    topk_indices: jax.Array,
    num_experts: int,
    *,
    vmem_kib: int = DEFAULT_ROUTER_VMEM_KIB,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Dispatches to the fastest verified plain JAX MoE permutation kernel."""
  n = topk_indices.size
  if n <= _SC_SCATTER_MIN_ROWS:
    return jax_k_vmem_single_sort_permute(
        topk_indices, num_experts, vmem_kib=vmem_kib
    )
  return jax_k_sc_scatter_permute(topk_indices, num_experts)


select_experts = jax_k_select_experts
counting_sort_permute = jax_k_counting_sort_permute
vmem_single_sort_permute = jax_k_vmem_single_sort_permute
sc_scatter_permute = jax_k_sc_scatter_permute
single_sort_permutation = jax_k_single_sort_permutation
expert_histogram = jax_k_expert_histogram
moe_permute_and_group_sizes = jax_k_moe_permute_and_group_sizes
