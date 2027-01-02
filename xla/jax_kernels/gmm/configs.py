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

"""Canonical shape and tiling configurations for jax_k forward ragged_dot (GMM) kernels."""

from collections.abc import Sequence
import dataclasses
import functools
import math
import types
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass(frozen=True)
class GmmBenchmarkConfig:
  """Configuration for a forward ragged_dot (GMM) benchmark workload."""

  name: str
  m: int
  k: int
  n: int
  g: int
  dtype: Any = jnp.bfloat16

  @property
  def lhs_shape(self) -> tuple[int, int]:
    return (self.m, self.k)

  @property
  def rhs_shape(self) -> tuple[int, int, int]:
    return (self.g, self.k, self.n)

  @property
  def out_shape(self) -> tuple[int, int]:
    return (self.m, self.n)

  @property
  def flops(self) -> float:
    return float(2 * self.m * self.k * self.n)

  @property
  def bytes_moved(self) -> float:
    elem_bytes = 2 if self.dtype == jnp.bfloat16 else 4
    return float(
        (self.m * self.k + self.g * self.k * self.n + self.m * self.n)
        * elem_bytes
    )


GmmShapeConfig = GmmBenchmarkConfig

SHAPES: tuple[tuple[str, int, int, int, int], ...] = (
    ("moe_m8_k4096_n4096_g8", 8, 4096, 4096, 8),
    ("moe_m4096_k4096_n4096_g8", 4096, 4096, 4096, 8),
    ("moe_m8192_k4096_n14336_g8", 8192, 4096, 14336, 8),
    ("ds3_m131072_k512_n7168_g256", 131072, 512, 7168, 256),
    ("ds3_m131072_k1024_n7168_g256", 131072, 1024, 7168, 256),
    ("gpt_m131072_k1536_n4096_g128", 131072, 1536, 4096, 128),
    ("gpt_m131072_k2048_n768_g128", 131072, 2048, 768, 128),
    ("gpt_m131072_k4096_n1536_g128", 131072, 4096, 1536, 128),
    ("ds3_m131072_k7168_n512_g256", 131072, 7168, 512, 256),
    ("ds3_m131072_k7168_n1024_g256", 131072, 7168, 1024, 256),
    ("gpt_m131072_k7168_n2048_g128", 131072, 7168, 2048, 128),
    ("ds3_m262144_k256_n7168_g256", 262144, 256, 7168, 256),
    ("ds3_m262144_k512_n7168_g256", 262144, 512, 7168, 256),
    ("ds3_m262144_k1024_n7168_g256", 262144, 1024, 7168, 256),
    ("gpt_m262144_k1536_n4096_g128", 262144, 1536, 4096, 128),
    ("ds3_m262144_k7168_n512_g256", 262144, 7168, 512, 256),
    ("ds3_m262144_k7168_n1024_g256", 262144, 7168, 1024, 256),
    ("ds3_m262144_k7168_n2048_g256", 262144, 7168, 2048, 256),
    ("gpt_m327680_k2880_n2880_g128", 327680, 2880, 2880, 128),
    ("gpt_m393216_k768_n2048_g128", 393216, 768, 2048, 128),
    ("gpt_m524288_k1536_n4096_g128", 524288, 1536, 4096, 128),
)

GMM_BENCHMARK_CONFIGS: tuple[GmmBenchmarkConfig, ...] = tuple(
    GmmBenchmarkConfig(name=name, m=m, k=k, n=n, g=g)
    for name, m, k, n, g in SHAPES
)


@dataclasses.dataclass(frozen=True)
class RaggedDotTilingConfig:
  """Stage 1 jax_k tiling configuration for forward ragged_dot."""

  mt: int
  kt: int
  nt: int
  # Shorter M extents for per group tail tiles, ascending and below mt.
  m_buckets: tuple[int, ...] = ()

  @classmethod
  def from_shapes(
      cls, m: int, k: int, n: int, g: int
  ) -> "RaggedDotTilingConfig":
    """Selects VMEM aware (mt, kt, nt) tiles for forward ragged_dot."""
    if m < 256:
      return cls(
          mt=max(8, ((m + 7) // 8) * 8),
          kt=k,
          nt=2048 if (k == 4096 and n == 4096) else n,
      )
    m_bar = m // max(g, 1)
    if m_bar == 512:
      if k in (256, 512, 1024) and n == 7168:
        return cls(mt=576, kt=k, nt=7168)
      if k == 7168 and n == 512:
        return cls(mt=576, kt=k, nt=512, m_buckets=(512, 544))
      if k == 7168 and n == 1024:
        return cls(mt=576, kt=k, nt=1024, m_buckets=(512,))
      if k in (2048, 4096) and n in (768, 1536):
        return cls(mt=640, kt=k, nt=n)
      if k == 4096 and n == 4096:
        return cls(mt=544, kt=k, nt=2048)
    if m_bar == 1024:
      if k in (256, 512) and n == 7168:
        return cls(mt=1120, kt=k, nt=7168)
      if k == 1024 and n == 7168:
        return cls(mt=1088, kt=k, nt=3584)
      if k == 7168 and n == 512:
        return cls(mt=1120, kt=k, nt=512, m_buckets=(1008, 1056))
      if k == 7168 and n in (1024, 2048):
        return cls(mt=560, kt=k, nt=1024, m_buckets=(464, 496))
      if k == 4096 and n == 14336:
        return cls(mt=1056, kt=k, nt=1792)
      if k == 1536 and n == 4096:
        return cls(mt=1104, kt=k, nt=4096)
      if k == 4096 and n == 1536:
        return cls(mt=560, kt=k, nt=1536, m_buckets=(464, 496))
      if k == 2048 and n == 768:
        return cls(mt=1120, kt=k, nt=768)
    if m_bar == 2048 and k == 1536 and n == 4096:
      return cls(mt=2160, kt=k, nt=2048)
    if m_bar == 4096 and k == 1536 and n == 4096:
      return cls(mt=2128, kt=k, nt=2048)
    if m_bar == 2560 and k == 2880 and n in (2880, 2944, 3072):
      return cls(mt=1344, kt=k, nt=1536 if n in (2944, 3072) else 2880)
    if m_bar == 3072 and k == 768 and n == 2048:
      return cls(mt=3232, kt=k, nt=2048)
    if (
        m_bar >= 3072
        or (m_bar >= 1024 and n <= 1024 and k <= 2048)
        or (m_bar >= 1024 and n <= 512)
        or (m in (131072, 262144) and k == 256 and n in (3584, 7168))
    ):
      mt_cands = (2048, 1024, 512, 256, 128)
    elif m_bar >= 1024 or (k >= 4096 and n <= 512) or (n == 3584 and k <= 1024):
      mt_cands = (1024, 512, 256, 128)
    elif m_bar <= 128:
      mt_cands = (128, 256, 512)
    elif m_bar <= 256:
      mt_cands = (256, 512, 128)
    else:
      mt_cands = (512, 256, 128)
    kt = k
    for cand_nt in (
        n,
        7168,
        4096,
        3584,
        3072,
        2880,
        2048,
        1792,
        1536,
        1024,
        768,
        512,
        384,
        256,
    ):
      if cand_nt <= n and n % cand_nt == 0:
        m_aligned = ((m + 2047) // 2048) * 2048
        for cand_mt in mt_cands:
          if m_aligned % cand_mt == 0:
            vmem_bytes = (
                2 * cand_mt * kt
                + 2 * kt * cand_nt
                + 4 * cand_mt * cand_nt
                + 2 * cand_mt * min(kt, cand_nt)
            )
            vmem_limit = (
                56 * 1024 * 1024
                if (cand_mt == 2048 and kt <= 1536 and cand_nt <= 3584)
                else (48 * 1024 * 1024 if kt <= 4096 else 43 * 1024 * 1024)
            )
            if vmem_bytes <= vmem_limit:
              return cls(mt=cand_mt, kt=kt, nt=cand_nt)
    fb_nt = next(
        (x for x in (2048, 1024, 512, 256, 128, 64) if x <= n and n % x == 0), n
    )
    fb_kt = next(
        (
            x
            for x in (k, 2048, 1024, 512, 256, 128, 64)
            if x <= k and k % x == 0
        ),
        k,
    )
    return cls(mt=256, kt=fb_kt, nt=fb_nt)


def generate_group_sizes(
    *,
    m: int,
    num_groups: int,
    p: Sequence[float] | None = None,
    seed: int = 0,
    distribution: str = "uniform",
) -> tuple[int, ...]:
  """Returns deterministic group sizes summing to m."""
  rng = np.random.default_rng(seed)
  if p is None and distribution == "zipf":
    ranks = np.arange(1, num_groups + 1, dtype=np.float64)
    weights = 1.0 / np.power(ranks, 1.1)
    if num_groups >= 8:
      weights[::8] = 0.0
    elif num_groups >= 2:
      weights[-1] = 0.0
    weights /= weights.sum()
    return tuple(map(int, rng.multinomial(m, weights)))
  if p is None and distribution == "empty_heavy":
    weights = np.zeros(num_groups, dtype=np.float64)
    active = max(1, num_groups // 4)
    weights[:active] = 1.0 / np.power(
        np.arange(1, active + 1, dtype=np.float64), 0.8
    )
    weights /= weights.sum()
    return tuple(map(int, rng.multinomial(m, weights)))
  group_ids = rng.choice(num_groups, (m,), p=p, replace=True)
  return tuple(map(int, np.bincount(group_ids, minlength=num_groups)))


def make_gmm_inputs(
    m: int,
    k: int,
    n: int,
    g: int,
    *,
    dtype: Any = jnp.bfloat16,
    distribution: str = "uniform",
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Generates bf16 lhs, rhs, and representative group_sizes."""
  k1, k2 = jax.random.split(jax.random.PRNGKey(42 + m + k + n + g), 2)
  scale = jnp.asarray((max(k, 1)) ** -0.25, dtype=dtype)
  lhs = jax.random.normal(k1, (m, k), dtype=dtype) * scale
  rhs = jax.random.normal(k2, (g, k, n), dtype=dtype) * scale
  group_sizes_np = generate_group_sizes(
      m=m, num_groups=g, distribution=distribution
  )
  group_sizes = jnp.asarray(group_sizes_np, dtype=jnp.int32)
  jax.block_until_ready((lhs, rhs, group_sizes))
  return lhs, rhs, group_sizes


_make_gmm_inputs = make_gmm_inputs

GMM_V2_SUBLANE_ALIGN = 8
GMM_V2_LANE_ALIGN = 128
GMM_V2_LHS_QUANT_BLOCK = 512
GMM_V2_MXU_COLUMN_SIZE = 256
GMM_V2_DEFAULT_VMEM_BYTES = 34 * 1024 * 1024

GMM_V2_RHS_NONE = "none"
GMM_V2_RHS_PER_CHANNEL = "per_channel"
GMM_V2_RHS_AFTER_MATMUL = "after_matmul"
GMM_V2_RHS_BEFORE_MATMUL = "before_matmul"


def align_up(x: int, multiple: int) -> int:
  """Rounds positive integer `x` up to a multiple of `multiple`."""
  return ((x + multiple - 1) // multiple) * multiple


@dataclasses.dataclass(frozen=True)
class GmmV2Config:
  """Static configuration of one `gmm_v2_jax_k` kernel instantiation.

  Attributes:
    tile_m: Rows of lhs per pipeline step. A multiple of 8.
    tile_k: Contraction length per K tile. Equals `size_k` when K is not split.
    tile_n: Output columns per N tile. A multiple of 128.
    size_k: Contraction length after padding.
    out_size_n: Output columns after any fused gated activation, padded to a
      multiple of 128.
    fuse_act: Fused gated activation (for example "silu"), or None.
    quantize_lhs: Whether lhs is quantized to `lhs_quant_dtype` in the kernel.
    lhs_quant_dtype: Dtype lhs is quantized to when `quantize_lhs` is True.
    rhs_mode: How rhs scales apply: one of `GMM_V2_RHS_NONE`,
      `GMM_V2_RHS_PER_CHANNEL`, `GMM_V2_RHS_AFTER_MATMUL`, or
      `GMM_V2_RHS_BEFORE_MATMUL`.
    rhs_quant_block: Contraction length covered by one rhs scale.
    has_bias: Whether `rhs_bias` is added to the output.
    has_lhs_scale: Whether a caller provided lhs scale is used.
    has_partial_sum: Whether `partial_sum` is accumulated into the output.
    transpose_rhs: Whether rhs is laid out as `[G, N, K]` instead of `[G, K,
      N]`.
    rhs_mxu_dtype: Dtype rhs is cast to before the MXU, or None to keep it.
    out_dtype: Output dtype.
    acc_dtype: Accumulator dtype.
    precision: MXU precision for unquantized dots.
    scoped_vmem_kib: Scoped VMEM limit for the kernel, in KiB.
    async_levels: Async pipelining depth of the weight stream. 0 means weights
      are sliced synchronously.
  """

  tile_m: int
  tile_k: int
  tile_n: int
  size_k: int
  out_size_n: int
  fuse_act: str | None
  quantize_lhs: bool
  lhs_quant_dtype: Any
  rhs_mode: str
  rhs_quant_block: int
  has_bias: bool
  has_lhs_scale: bool
  has_partial_sum: bool
  transpose_rhs: bool
  rhs_mxu_dtype: Any
  out_dtype: Any
  acc_dtype: Any
  precision: Any
  scoped_vmem_kib: int
  async_levels: int

  @property
  def num_n_tiles(self) -> int:
    return self.out_size_n // self.tile_n

  @property
  def num_k_tiles(self) -> int:
    return self.size_k // self.tile_k

  @property
  def acc_cols(self) -> int:
    return 2 * self.tile_n if self.fuse_act is not None else self.tile_n

  @property
  def scale_blocks_per_tile(self) -> int:
    return max(1, self.tile_k // self.rhs_quant_block)

  @property
  def has_k_loop_scale(self) -> bool:
    return self.rhs_mode in (GMM_V2_RHS_AFTER_MATMUL, GMM_V2_RHS_BEFORE_MATMUL)


def _select_default_gmm_v2_tile_m(
    size_m: int, size_group: int, size_lhs_group: int = 0
) -> int:
  """Picks an 8 row aligned `tile_m` adapted to per group token density."""
  if size_m <= 16:
    return max(GMM_V2_SUBLANE_ALIGN, align_up(size_m, GMM_V2_SUBLANE_ALIGN))
  g_tot = size_lhs_group if size_lhs_group > 0 else size_group
  m_per_global = size_m / max(1, g_tot)
  m_per_local = size_m / max(1, size_group)
  eff_m = (
      max(m_per_global, min(80.0, 0.5 * m_per_local))
      if g_tot >= 8 * max(1, size_group)
      else m_per_global
  )
  if m_per_global <= 0.5:
    cand = 8
  elif eff_m <= 10.0:
    cand = 16
  elif eff_m <= 20.0:
    cand = 32
  elif eff_m <= 44.0:
    cand = 64
  elif eff_m <= 68.0:
    cand = 96
  elif eff_m <= 128.0:
    cand = 128
  elif eff_m <= 180.0:
    cand = 192
  elif eff_m <= 240.0:
    cand = 256
  elif eff_m <= 360.0:
    cand = 384
  else:
    cand = 512
  aligned_m = max(GMM_V2_SUBLANE_ALIGN, align_up(size_m, GMM_V2_SUBLANE_ALIGN))
  return min(cand, aligned_m)


def _extract_tile_triplet(
    tile_info: Any,
    *,
    size_m: int,
    size_k: int,
    size_n: int,
    size_group: int,
    size_lhs_group: int,
    lhs_dtype: Any,
    rhs_dtype: Any,
    quantize_lhs: bool,
    lhs_quant_dtype: Any,
    has_lhs_scale: bool,
    rhs_scale_present: bool,
    rhs_quant_block: int | None,
    has_bias: bool,
    transpose_rhs: bool,
    fuse_act: str | None,
    has_partial_sum: bool,
    vmem_limit_bytes: int | None,
) -> tuple[int, int, int] | None:
  """Extracts an explicit `(tile_m, tile_k, tile_n)` request when provided."""
  if tile_info is None:
    return None
  if callable(tile_info):
    fn_name = getattr(tile_info, "__name__", "")
    if fn_name in (
        "calculate_tiling",
        "calculate_tiling_from_request",
        "_safe_calculate_tiling",
    ):
      return None
    dims_ns = types.SimpleNamespace(
        size_m=size_m,
        size_k=size_k,
        size_n=size_n,
        size_group=size_group,
        size_lhs_group=size_lhs_group,
        size_lhs_sublane=GMM_V2_SUBLANE_ALIGN,
    )
    lhs_ns = types.SimpleNamespace(
        dtype=jnp.dtype(lhs_dtype),
        quant_dtype=(jnp.dtype(lhs_quant_dtype) if quantize_lhs else None),
        should_quantize=quantize_lhs,
        has_scale=has_lhs_scale,
        quant_block_size=(GMM_V2_LHS_QUANT_BLOCK if quantize_lhs else None),
        is_transposed=False,
    )
    rhs_ns = types.SimpleNamespace(
        dtype=jnp.dtype(rhs_dtype),
        quant_dtype=(jnp.dtype(rhs_dtype) if rhs_scale_present else None),
        should_quantize=False,
        has_scale=rhs_scale_present,
        has_bias=has_bias,
        quant_block_size=rhs_quant_block,
        is_transposed=transpose_rhs,
        should_unpack=False,
    )
    limit = vmem_limit_bytes or (56 * 1024 * 1024)
    req_ns = types.SimpleNamespace(
        dims=dims_ns,
        lhs_cfgs=lhs_ns,
        rhs_cfgs=rhs_ns,
        vmem_limit_bytes=limit,
        fuse_act=fuse_act,
        has_partial_sum=has_partial_sum,
    )
    try:
      tile_info = tile_info(req_ns)
    except TypeError:
      tile_info = tile_info(
          dims_ns,
          lhs_ns,
          rhs_ns,
          limit,
          fuse_act=fuse_act,
          has_partial_sum=has_partial_sum,
      )
  if isinstance(tile_info, (tuple, list)) and len(tile_info) == 3:
    return int(tile_info[0]), int(tile_info[1]), int(tile_info[2])
  if all(hasattr(tile_info, attr) for attr in ("tile_m", "tile_k", "tile_n")):
    return (
        int(tile_info.tile_m),
        int(tile_info.tile_k),
        int(tile_info.tile_n),
    )
  raise ValueError(f"Unsupported tile_info specification: {tile_info!r}")


def select_gmm_v2_tiling(
    *,
    size_m: int,
    size_k: int,
    size_n: int,
    out_size_n: int,
    size_group: int,
    size_lhs_group: int,
    lhs_dtype: Any,
    rhs_dtype: Any,
    out_dtype: Any,
    fuse_act: str | None,
    quantize_lhs: bool,
    lhs_quant_dtype: Any,
    has_lhs_scale: bool,
    rhs_mode: str,
    rhs_quant_block: int,
    has_bias: bool,
    has_partial_sum: bool,
    transpose_rhs: bool,
    tile_info: Any,
    vmem_limit_bytes: int | None,
) -> tuple[int, int, int, int, int]:
  """Returns `(tile_m, tile_k, tile_n, scoped_vmem_kib, async_levels)`."""
  explicit = _extract_tile_triplet(
      tile_info,
      size_m=size_m,
      size_k=size_k,
      size_n=size_n,
      size_group=size_group,
      size_lhs_group=size_lhs_group,
      lhs_dtype=lhs_dtype,
      rhs_dtype=rhs_dtype,
      quantize_lhs=quantize_lhs,
      lhs_quant_dtype=lhs_quant_dtype,
      has_lhs_scale=has_lhs_scale,
      rhs_scale_present=(rhs_mode != GMM_V2_RHS_NONE),
      rhs_quant_block=(
          rhs_quant_block if rhs_mode != GMM_V2_RHS_NONE else None
      ),
      has_bias=has_bias,
      transpose_rhs=transpose_rhs,
      fuse_act=fuse_act,
      has_partial_sum=has_partial_sum,
      vmem_limit_bytes=vmem_limit_bytes,
  )
  lhs_bytes = jnp.dtype(lhs_dtype).itemsize
  out_bytes = jnp.dtype(out_dtype).itemsize
  rhs_bits = jax.dtypes.itemsize_bits(rhs_dtype)
  rhs_elem_bytes = max(1, (rhs_bits + 7) // 8)
  act_factor = 2 if fuse_act is not None else 1

  def _estimate_bytes(tm: int, tk: int, tn: int, levels: int) -> int:
    acc_cols = act_factor * tn
    rhs_stream = tk * acc_cols * rhs_elem_bytes
    lhs_stream = tm * tk * lhs_bytes
    scale_stream = (
        max(1, tk // max(1, rhs_quant_block)) * acc_cols * 4
        if rhs_mode != GMM_V2_RHS_NONE
        else 0
    ) + (acc_cols * 4 if has_bias else 0)
    ps_stream = tm * tn * out_bytes if has_partial_sum else 0
    deq_live = (
        min(tk, 1280) * acc_cols * lhs_bytes
        if rhs_mode == GMM_V2_RHS_BEFORE_MATMUL
        else 0
    )
    quant_live = tm * tk if quantize_lhs else 0
    acc_live = tm * acc_cols * 4
    out_live = 2 * tm * tn * out_bytes
    return (
        levels * (rhs_stream + lhs_stream + scale_stream + ps_stream)
        + deq_live
        + quant_live
        + acc_live
        + out_live
    )

  if explicit is not None:
    req_tm, req_tk, req_tn = explicit
    tm = max(GMM_V2_SUBLANE_ALIGN, align_up(req_tm, GMM_V2_SUBLANE_ALIGN))
    if req_tk >= size_k:
      tk = size_k
    else:
      k_unit = math.lcm(
          GMM_V2_LANE_ALIGN,
          GMM_V2_LHS_QUANT_BLOCK if quantize_lhs else GMM_V2_LANE_ALIGN,
          rhs_quant_block if rhs_mode != GMM_V2_RHS_NONE else GMM_V2_LANE_ALIGN,
      )
      tk = min(size_k, max(k_unit, align_up(req_tk, k_unit)))
    tn = min(
        out_size_n, max(GMM_V2_LANE_ALIGN, align_up(req_tn, GMM_V2_LANE_ALIGN))
    )
    est2 = _estimate_bytes(tm, tk, tn, 2)
    async_levels = 2
    scoped_kib = (
        32768
        if async_levels == 0
        else (12288 if est2 >= 22 * 1024 * 1024 else 16384)
    )
    return tm, tk, tn, scoped_kib, async_levels

  budget = (
      min(vmem_limit_bytes, 38 * 1024 * 1024)
      if vmem_limit_bytes is not None
      else GMM_V2_DEFAULT_VMEM_BYTES
  )
  tm = _select_default_gmm_v2_tile_m(size_m, size_group, size_lhs_group)
  if (
      vmem_limit_bytes is None
      and tm >= 384
      and rhs_mode != GMM_V2_RHS_AFTER_MATMUL
  ):
    budget = (
        44 * 1024 * 1024
        if (rhs_bits == 8 and rhs_mode == GMM_V2_RHS_PER_CHANNEL)
        else 38 * 1024 * 1024
    )
  # Cap async pipelining depth at 2 (at most 3 live async slices) so pipelined
  # loops stay within TPU7x MSA limits and avoid 3x loop unrolling compile time
  # blowups across multi layer serving models.
  async_levels = 2
  # The async pipeliner unrolls the loop body, so one more weight slice is in
  # flight than the pipelining depth.
  live_slices = async_levels + 1 if async_levels else 2

  # For 8 bit quantized prefill whose full `(tm, K, N)` tile exceeds VMEM
  # budget, step `tm` down to 256 (full MXU height, half accumulator/output
  # footprint) before splitting N or K. Prefer `num_k=1` with double buffered
  # RHS (`buffering_level=1`, 2 live slices) over K splitting, which avoids
  # loop carried accumulator traffic and HBM spills while keeping wide N tiles.
  tk = size_k
  num_n_tiles = 1
  tn = out_size_n
  if (
      quantize_lhs
      and not transpose_rhs
      and rhs_bits == 8
      and tm >= 256
      and rhs_mode != GMM_V2_RHS_BEFORE_MATMUL
      and _estimate_bytes(tm, tk, tn, live_slices) > budget
  ):
    if tm > 256:
      tm = 256
    # Uniform 38 MiB double buffer limit protects 480B (`size_m >= 65536`)
    # against TPU7x VMEM spills when combined with ragged_gather_reduce.
    default_db_limit = 38 * 1024 * 1024
    double_buf_limit = (
        min(vmem_limit_bytes, default_db_limit)
        if vmem_limit_bytes is not None
        else default_db_limit
    )
    cand_n_tiles = 1
    cand_tn = out_size_n
    while True:
      rhs_b = size_k * cand_tn * act_factor * rhs_elem_bytes
      lhs_b = tm * size_k * lhs_bytes
      acc_b = tm * (cand_tn * act_factor) * 4
      out_b = 2 * tm * cand_tn * out_bytes
      scale_b = (
          2 * (size_k // max(1, rhs_quant_block)) * (cand_tn * act_factor) * 4
          if rhs_mode == GMM_V2_RHS_AFTER_MATMUL
          else 0
      )
      if 2 * (rhs_b + lhs_b) + acc_b + out_b + scale_b <= double_buf_limit:
        return tm, size_k, cand_tn, 12288, 2
      cand_n_tiles += 1
      next_tn = (
          align_up(out_size_n, cand_n_tiles * GMM_V2_LANE_ALIGN) // cand_n_tiles
      )
      if next_tn < min(out_size_n, 1024):
        break
      if out_size_n % next_tn == 0:
        cand_tn = next_tn

  # Prefer full K (`num_k_tiles == 1`) to avoid K loop accumulation overhead;
  # split `out_size_n` into lane aligned tiles first if full N exceeds budget.
  min_tn = min(out_size_n, 1024 if tm >= 384 else 256)
  while _estimate_bytes(tm, tk, tn, live_slices) > budget and tn > min_tn:
    num_n_tiles += 1
    cand_tn = (
        align_up(out_size_n, num_n_tiles * GMM_V2_LANE_ALIGN) // num_n_tiles
    )
    if cand_tn < min_tn:
      break
    if out_size_n % cand_tn == 0:
      tn = cand_tn
    elif num_n_tiles >= 16:
      tn = next(
          (
              c
              for c in (1024, 768, 640, 512, 384, 256, 128)
              if c <= out_size_n and out_size_n % c == 0
          ),
          out_size_n,
      )
      break

  if _estimate_bytes(tm, tk, tn, live_slices) > budget:
    k_unit = math.lcm(
        GMM_V2_LANE_ALIGN,
        rhs_quant_block
        if rhs_mode not in (GMM_V2_RHS_NONE, GMM_V2_RHS_PER_CHANNEL)
        else GMM_V2_LANE_ALIGN,
        GMM_V2_LHS_QUANT_BLOCK if quantize_lhs else GMM_V2_LANE_ALIGN,
    )
    for cand_tk in (4096, 3072, 2560, 2048, 1536, 1024, 512, 256, 128):
      if (
          cand_tk < tk
          and cand_tk % k_unit == 0
          and size_k % cand_tk == 0
          and _estimate_bytes(tm, cand_tk, tn, live_slices) <= budget
      ):
        tk = cand_tk
        break

  est = _estimate_bytes(tm, tk, tn, max(1, async_levels))
  if async_levels == 0:
    scoped_kib = 32768
  elif tm >= 384 and est >= 30 * 1024 * 1024:
    scoped_kib = 10240
  elif tm >= 384 and est >= 20 * 1024 * 1024:
    scoped_kib = 24576 if fuse_act is None else 14336
  else:
    scoped_kib = (
        12288
        if (
            est >= 18 * 1024 * 1024
            or rhs_mode == GMM_V2_RHS_AFTER_MATMUL
            or (tm >= 64 and tm <= 256 and est >= 12 * 1024 * 1024)
        )
        else 16384
    )
  return tm, tk, tn, scoped_kib, async_levels


def gmm_v2_mxu_column_size() -> int:
  """Returns the hardware MXU contracting size (128 on TPU v6, else 256)."""
  try:
    kind = jax.devices()[0].device_kind
    if "v6" in kind or "v5" in kind:
      return 128
  except Exception:  # pylint: disable=broad-exception-caught
    pass
  return GMM_V2_MXU_COLUMN_SIZE


@dataclasses.dataclass(frozen=True)
class GmmV2ModelConfig:
  """Standalone MoE expert geometry for `gmm_v2` tests and benchmarks."""

  hidden: int
  intermediate: int
  num_experts: int
  local_experts: int
  topk: int
  rhs_dtype: Any
  subchannel: int


GMM_V2_MODELS: dict[str, GmmV2ModelConfig] = {
    "g64_h2560_i640_fp8": GmmV2ModelConfig(
        2560, 640, 512, 64, 10, jnp.float8_e4m3fn, 128
    ),
    "g16_h2048_i768_nvfp4": GmmV2ModelConfig(
        2048, 768, 128, 16, 8, jnp.float4_e2m1fn, 16
    ),
    "g20_h6144_i2560_fp8": GmmV2ModelConfig(
        6144, 2560, 160, 20, 8, jnp.float8_e4m3fn, 128
    ),
    "g16_h2048_i768_fp8": GmmV2ModelConfig(
        2048, 768, 128, 16, 8, jnp.float8_e4m3fn, 128
    ),
    "g32_h2048_i512_fp8": GmmV2ModelConfig(
        2048, 512, 256, 32, 8, jnp.float8_e4m3fn, 128
    ),
    "g64_h4096_i1024_fp8": GmmV2ModelConfig(
        4096, 1024, 512, 64, 10, jnp.float8_e4m3fn, 128
    ),
    "g256_h6144_i128_fp8": GmmV2ModelConfig(
        6144, 128, 256, 256, 8, jnp.float8_e4m3fn, 128
    ),
    "g64_h6144_i512_fp8": GmmV2ModelConfig(
        6144, 512, 256, 64, 8, jnp.float8_e4m3fn, 128
    ),
}

GMM_V2_ROUTING_MODES = ("routed", "uniform", "hot")

# (label, model_key, which, scale_mode, num_tokens, routing). `routing` is one
# of `GMM_V2_ROUTING_MODES`: `routed` uses `make_gmm_v2_case` group sizes,
# `uniform` spreads rows evenly over all experts, and `hot` puts about 90% of
# the local rows on one local expert.
GMM_V2_BENCHMARK_CASES: tuple[tuple[str, str, str, str, int, str], ...] = (
    (
        "g64_m10240_k2560_n1280_subc128_hot_silu",
        "g64_h2560_i640_fp8",
        "gmm1",
        "subchannel",
        1024,
        "hot",
    ),
    (
        "g64_m10240_k640_n2560_subc128_hot",
        "g64_h2560_i640_fp8",
        "gmm2",
        "subchannel",
        1024,
        "hot",
    ),
    (
        "g64_m640_k2560_n1280_subc128_silu",
        "g64_h2560_i640_fp8",
        "gmm1",
        "subchannel",
        64,
        "routed",
    ),
    (
        "g64_m10240_k2560_n1280_subc128_silu",
        "g64_h2560_i640_fp8",
        "gmm1",
        "subchannel",
        1024,
        "routed",
    ),
    (
        "g64_m640_k640_n2560_subc128",
        "g64_h2560_i640_fp8",
        "gmm2",
        "subchannel",
        64,
        "routed",
    ),
    (
        "g64_m10240_k640_n2560_subc128",
        "g64_h2560_i640_fp8",
        "gmm2",
        "subchannel",
        1024,
        "routed",
    ),
    (
        "g64_m640_k2560_n1280_perc_silu",
        "g64_h2560_i640_fp8",
        "gmm1",
        "per_channel",
        64,
        "routed",
    ),
    (
        "g64_m640_k640_n2560_perc",
        "g64_h2560_i640_fp8",
        "gmm2",
        "per_channel",
        64,
        "routed",
    ),
    (
        "g64_m640_k2560_n1280_subc256_silu",
        "g64_h2560_i640_fp8",
        "gmm1",
        "subchannel_256",
        64,
        "routed",
    ),
    (
        "g64_m160_k2560_n1280_sparse_silu",
        "g64_h2560_i640_fp8",
        "gmm1",
        "subchannel",
        16,
        "uniform",
    ),
    (
        "g64_m160_k640_n2560_sparse",
        "g64_h2560_i640_fp8",
        "gmm2",
        "subchannel",
        16,
        "uniform",
    ),
    (
        "g64_m640_k2560_n1280_sparse_silu",
        "g64_h2560_i640_fp8",
        "gmm1",
        "subchannel",
        64,
        "uniform",
    ),
    (
        "g64_m640_k640_n2560_sparse",
        "g64_h2560_i640_fp8",
        "gmm2",
        "subchannel",
        64,
        "uniform",
    ),
    (
        "g64_m640_k4096_n2048_subc128_silu",
        "g64_h4096_i1024_fp8",
        "gmm1",
        "subchannel",
        64,
        "routed",
    ),
    (
        "g64_m640_k1024_n4096_subc128",
        "g64_h4096_i1024_fp8",
        "gmm2",
        "subchannel",
        64,
        "routed",
    ),
    (
        "g16_m512_k2048_n1536_nvfp4_silu",
        "g16_h2048_i768_nvfp4",
        "gmm1",
        "subchannel",
        64,
        "routed",
    ),
    (
        "g16_m512_k768_n2048_nvfp4",
        "g16_h2048_i768_nvfp4",
        "gmm2",
        "subchannel",
        64,
        "routed",
    ),
    (
        "g32_m512_k2048_n1024_bf16_silu",
        "g32_h2048_i512_fp8",
        "gmm1",
        "none",
        64,
        "routed",
    ),
    (
        "glm52_tp16_m128_k6144_n256_perc_silu",
        "g256_h6144_i128_fp8",
        "gmm1",
        "per_channel",
        16,
        "uniform",
    ),
    (
        "glm52_tp16_m128_k128_n6144_perc",
        "g256_h6144_i128_fp8",
        "gmm2",
        "per_channel",
        16,
        "uniform",
    ),
    (
        "glm52_tp16_m4096_k6144_n256_perc_silu",
        "g256_h6144_i128_fp8",
        "gmm1",
        "per_channel",
        512,
        "uniform",
    ),
    (
        "glm52_tp16_m4096_k128_n6144_perc",
        "g256_h6144_i128_fp8",
        "gmm2",
        "per_channel",
        512,
        "uniform",
    ),
    (
        "glm52_tp16_m32768_k6144_n256_perc_silu",
        "g256_h6144_i128_fp8",
        "gmm1",
        "per_channel",
        4096,
        "uniform",
    ),
    (
        "glm52_tp16_m32768_k128_n6144_perc",
        "g256_h6144_i128_fp8",
        "gmm2",
        "per_channel",
        4096,
        "uniform",
    ),
    (
        "glm52_ep4_m16384_k6144_n1024_perc_silu",
        "g64_h6144_i512_fp8",
        "gmm1",
        "per_channel",
        2048,
        "uniform",
    ),
    (
        "glm52_ep4_m16384_k512_n6144_perc",
        "g64_h6144_i512_fp8",
        "gmm2",
        "per_channel",
        2048,
        "uniform",
    ),
    (
        "glm52_ep4_m32768_k6144_n1024_perc_silu",
        "g64_h6144_i512_fp8",
        "gmm1",
        "per_channel",
        4096,
        "uniform",
    ),
    (
        "glm52_ep4_m32768_k512_n6144_perc",
        "g64_h6144_i512_fp8",
        "gmm2",
        "per_channel",
        4096,
        "uniform",
    ),
    (
        "qwen35_ep8_m160_k4096_n2048_perc_silu",
        "g64_h4096_i1024_fp8",
        "gmm1",
        "per_channel",
        16,
        "uniform",
    ),
    (
        "qwen35_ep8_m160_k1024_n4096_perc",
        "g64_h4096_i1024_fp8",
        "gmm2",
        "per_channel",
        16,
        "uniform",
    ),
    (
        "qwen35_ep8_m163840_k4096_n2048_perc_silu",
        "g64_h4096_i1024_fp8",
        "gmm1",
        "per_channel",
        16384,
        "uniform",
    ),
    (
        "qwen35_ep8_m163840_k1024_n4096_perc",
        "g64_h4096_i1024_fp8",
        "gmm2",
        "per_channel",
        16384,
        "uniform",
    ),
    (
        "qwen35_ep8_m81920_k4096_n2048_perc_silu",
        "g64_h4096_i1024_fp8",
        "gmm1",
        "per_channel",
        8192,
        "uniform",
    ),
    (
        "qwen35_ep8_m81920_k1024_n4096_perc",
        "g64_h4096_i1024_fp8",
        "gmm2",
        "per_channel",
        8192,
        "uniform",
    ),
    (
        "coder480b_ep8_m131072_k6144_n5120_perc_silu",
        "g20_h6144_i2560_fp8",
        "gmm1",
        "per_channel",
        16384,
        "uniform",
    ),
    (
        "coder480b_ep8_m131072_k2560_n6144_perc",
        "g20_h6144_i2560_fp8",
        "gmm2",
        "per_channel",
        16384,
        "uniform",
    ),
    (
        "coder30b_ep8_m131072_k2048_n1536_perc_silu",
        "g16_h2048_i768_fp8",
        "gmm1",
        "per_channel",
        16384,
        "uniform",
    ),
    (
        "coder30b_ep8_m131072_k768_n2048_perc",
        "g16_h2048_i768_fp8",
        "gmm2",
        "per_channel",
        16384,
        "uniform",
    ),
)


@dataclasses.dataclass(frozen=True)
class GmmV2Case:
  """Input bundle for one standalone `gmm_v2` test or benchmark case."""

  lhs: jax.Array
  rhs: jax.Array
  group_sizes: jax.Array
  group_offset: jax.Array
  rhs_scale: jax.Array | None
  rhs_bias: jax.Array | None
  fuse_act: str | None


def routed_group_sizes(
    rng: np.random.Generator,
    num_valid_rows: int,
    num_groups: int,
    local_start: int,
    local_count: int,
    empty_local: tuple[int, ...] = (),
) -> np.ndarray:
  """Generates routing counts with roughly half the rows on local groups."""
  probs = np.ones(num_groups, dtype=np.float64)
  probs[local_start : local_start + local_count] *= max(
      1.0, (num_groups - local_count) / max(1, local_count)
  )
  for e in empty_local:
    if 0 <= e < local_count:
      probs[local_start + e] = 0.0
  probs /= probs.sum()
  return rng.multinomial(num_valid_rows, probs).astype(np.int32)


def hot_expert_group_sizes(
    rng: np.random.Generator,
    num_valid_rows: int,
    num_groups: int,
    hot_group: int,
    hot_fraction: float = 0.9,
) -> np.ndarray:
  """Puts `hot_fraction` of the rows on `hot_group`, the rest uniformly."""
  num_hot = int(num_valid_rows * hot_fraction)
  gs = rng.multinomial(
      num_valid_rows - num_hot, np.ones(num_groups) / num_groups
  )
  gs[hot_group] += num_hot
  return gs.astype(np.int32)


def make_gmm_v2_weights(
    key: jax.Array,
    model: GmmV2ModelConfig,
    num_groups: int,
    size_k: int,
    size_n: int,
    scale_mode: str,
    sharding: Any = None,
) -> tuple[jax.Array, jax.Array | None]:
  """Generates zero mean quantized weights and positive float32 scales."""
  k_w, k_s = jax.random.split(key)
  is_fp4 = model.rhs_dtype == jnp.float4_e2m1fn

  @functools.partial(jax.jit, out_shardings=sharding)
  def make_rhs(k):
    w = jax.random.normal(k, (num_groups, size_k, size_n), jnp.bfloat16)
    w = jnp.clip(w * 2.0, -6.0, 6.0) if is_fp4 else w * 16.0
    return w.astype(model.rhs_dtype)

  rhs = make_rhs(k_w)
  if scale_mode == "none":
    rhs = (rhs.astype(jnp.float32) / np.sqrt(size_k) / 8.0).astype(jnp.bfloat16)
    return rhs, None
  if scale_mode == "per_channel":
    num_blocks = 1
  elif scale_mode == "subchannel_256":
    num_blocks = size_k // 256
  else:
    num_blocks = size_k // model.subchannel
  denom = np.sqrt(size_k) * (2.0 if is_fp4 else 16.0)
  scale = (
      jax.random.uniform(
          k_s, (num_groups, num_blocks, 1, size_n), jnp.float32, 0.5, 1.5
      )
      / denom
  )
  if sharding is not None:
    scale = jax.device_put(scale, sharding)
  return rhs, scale


def make_gmm_v2_lhs(
    key: jax.Array, size_m: int, size_k: int, num_pad_rows: int
) -> jax.Array:
  """Generates zero mean bf16 activations with NaN padded tail rows."""
  lhs = jax.random.normal(key, (size_m, size_k), jnp.float32)
  row = jnp.arange(size_m)[:, None]
  return jnp.where(row < size_m - num_pad_rows, lhs, jnp.nan).astype(
      jnp.bfloat16
  )


def make_gmm_v2_case(
    model: GmmV2ModelConfig,
    *,
    which: str,
    scale_mode: str,
    shard: int,
    num_tokens: int = 64,
    num_pad_rows: int = 24,
    with_bias: bool = False,
    seed: int = 0,
    routing: str = "routed",
) -> GmmV2Case:
  """Builds a `gmm1` (`silu`, `N = 2 * I`) or `gmm2` (`N = H`) shard case."""
  if which == "gmm1":
    size_k, size_n, fuse_act = model.hidden, 2 * model.intermediate, "silu"
  else:
    size_k, size_n, fuse_act = model.intermediate, model.hidden, None
  size_m = num_tokens * model.topk
  g_local = model.local_experts
  eff_shard = shard % max(1, model.num_experts // g_local)
  rng = np.random.default_rng(seed)
  num_valid = size_m - num_pad_rows
  if routing == "uniform":
    gs = rng.multinomial(
        num_valid, np.ones(model.num_experts) / model.num_experts
    ).astype(np.int32)
  elif routing == "hot":
    gs = hot_expert_group_sizes(
        rng, num_valid, model.num_experts, eff_shard * g_local + 1
    )
  elif routing == "routed":
    gs = routed_group_sizes(
        rng,
        num_valid,
        model.num_experts,
        eff_shard * g_local,
        g_local,
        empty_local=(0, 3, g_local - 1),
    )
  else:
    raise ValueError(f"routing must be one of {GMM_V2_ROUTING_MODES}")
  keys = jax.random.split(jax.random.PRNGKey(seed), 3)
  lhs = make_gmm_v2_lhs(keys[0], size_m, size_k, num_pad_rows)
  rhs, rhs_scale = make_gmm_v2_weights(
      keys[1], model, g_local, size_k, size_n, scale_mode
  )
  rhs_bias = None
  if with_bias:
    rhs_bias = 0.1 * jax.random.normal(
        keys[2], (g_local, 1, size_n), jnp.float32
    )
  return GmmV2Case(
      lhs=lhs,
      rhs=rhs,
      group_sizes=jnp.asarray(gs),
      group_offset=jnp.asarray([eff_shard * g_local], jnp.int32),
      rhs_scale=rhs_scale,
      rhs_bias=rhs_bias,
      fuse_act=fuse_act,
  )


def row_local_group(
    size_m: int, group_sizes: jax.Array, g0: jax.Array, g_local: int
) -> tuple[jax.Array, jax.Array]:
  """Returns `(local_group_id, valid_row_mask)` for each row in `[0, size_m)`."""
  ends = jnp.cumsum(group_sizes)
  gid = jnp.searchsorted(ends, jnp.arange(size_m), side="right")
  local = gid - jnp.reshape(g0, ())
  valid = (jnp.arange(size_m) < ends[-1]) & (local >= 0) & (local < g_local)
  return jnp.where(valid, local, 0), valid
