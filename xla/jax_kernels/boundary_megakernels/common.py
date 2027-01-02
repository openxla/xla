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

"""Shared plain JAX VMEM tiling, layout, coloring, norm, quant, and dot utils."""

from collections.abc import Callable
import functools
from typing import Any

import jax
from jax.experimental import layout as jax_layout
from jax.interpreters import ad as jax_ad
from jax.interpreters import batching as jax_batching
from jax.interpreters import mlir as jax_mlir
import jax.numpy as jnp

try:
  from jax.experimental import xla_metadata  # pylint: disable=g-import-not-at-top
except ImportError:
  from jax._src import xla_metadata  # pylint: disable=g-import-not-at-top  # pytype: disable=import-error


# Default TPU7x scoped VMEM budget matching a 24 MiB prefill and decode cap
# (leaving 40 MiB MSA alternate memory for FP8 GMM and reduce kernels).
DEFAULT_VMEM_KIB = 24576
# Fraction of scoped VMEM reserved for live DMA buffered activation tiles,
# transient VMEM scratch, and pinned weights.
_USABLE_VMEM_FRACTION = 0.65
# Minimum token activation footprint before switching from a flat VMEM fusion
# to an explicit M tiled pipelined loop.
MIN_PIPELINE_ACTIVATION_BYTES = 4 * 1024 * 1024
# Maximum weight footprint eligible for VMEM pinning inside an M tiled pipeline.
# Larger weights (> 6 MiB) are better served by flat single pass fusion so MSA
# cross program prefetches them once in native T(32,128)(4,1) layout.
MAX_PINNED_WEIGHT_BYTES = 6 * 1024 * 1024

_CLEAR_ALL_META: dict[str, None] = {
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

_CLEAR_LOOP_META: dict[str, None] = {
    "buffering_level": None,
    "xla_disable_while_loop_copies": None,
    "xla_while_loop_async_pipelining_levels": None,
    "xla_pipeline_loop_carried_dus": None,
    "xla_while_loop_async_immediate_revisiting": None,
    "xla_post_fusion_pipelined_loop": None,
    "_xla_disable_loop_instr_hoisting": None,
}

# Layout free StableHLO memory coloring primitive using only public JAX APIs.
_PRIMITIVE_CLS = type(jax.lax.add_p)
_memory_space_coloring_p = _PRIMITIVE_CLS("xla_memory_space_coloring")
_memory_space_coloring_p.def_impl(lambda x, *, memory_space, is_output: x)
_memory_space_coloring_p.def_abstract_eval(
    lambda x, *, memory_space, is_output: x
)


def _memory_space_coloring_lowering(
    ctx: Any, x: Any, *, memory_space: str, is_output: bool
) -> list[Any]:
  direction = "prev_output" if is_output else "next_input"
  target = f"xla_color_{direction}_{memory_space}"
  ir = jax_mlir.ir
  op = ir.Operation.create(
      "stablehlo.custom_call",
      results=jax_mlir.aval_to_ir_types(ctx.module_context, ctx.avals_out[0]),
      operands=[x],
      attributes={
          "call_target_name": ir.StringAttr.get(target),
          "has_side_effect": ir.BoolAttr.get(False),
          "backend_config": ir.StringAttr.get(""),
          "api_version": jax_mlir.i32_attr(2),
          "called_computations": ir.ArrayAttr.get([]),
          "mhlo.frontend_attributes": ir.DictAttr.get(
              {"xla_coloring_hint": ir.StringAttr.get("true")}
          ),
      },
  )
  return list(op.results)


jax_mlir.register_lowering(
    _memory_space_coloring_p, _memory_space_coloring_lowering
)
jax_mlir.register_lowering(
    _memory_space_coloring_p,
    lambda ctx, x, *, memory_space, is_output: [x],
    platform="cpu",
)
jax_ad.deflinear(
    _memory_space_coloring_p,
    lambda ct, *, memory_space, is_output: (
        [ct]
        if isinstance(ct, jax_ad.Zero)
        else [
            _memory_space_coloring_p.bind(
                ct, memory_space=memory_space, is_output=is_output
            )
        ]
    ),
)
jax_batching.primitive_batchers[_memory_space_coloring_p] = (
    lambda args, dims, *, memory_space, is_output: (
        _memory_space_coloring_p.bind(
            args[0], memory_space=memory_space, is_output=is_output
        ),
        dims[0],
    )
)

# Shared across all boundary megakernels so layout constraints applied in
# `common.pin_2d_layout` synchronize cleanly with `pipelined_loop` carries.
_LAYOUT_TAG_MAP: dict[int, tuple[Any, Any]] = {}
_FUSION_UID = 0
_LOOP_DEPTH = 0
_LOOP_CAN_PIPE = False


def _next_fusion_uid() -> str:
  global _FUSION_UID
  _FUSION_UID += 1
  return str(_FUSION_UID)


def _set_layout_tag(val: Any, layout_obj: Any) -> Any:
  if val is not None and layout_obj is not None:
    _LAYOUT_TAG_MAP[id(val)] = (val, layout_obj)
  return val


def _get_layout_tag(val: Any) -> Any:
  if val is None:
    return None
  entry = _LAYOUT_TAG_MAP.get(id(val))
  return entry[1] if entry is not None and entry[0] is val else None


def _copy_layout_tag(src: Any, dst: Any) -> Any:
  tag = _get_layout_tag(src)
  if tag is not None:
    _set_layout_tag(dst, tag)
  return dst


def color_memory(
    x: Any, memory_space: str = "vmem", *, is_output: bool = False
) -> Any:
  """Emits a layout free StableHLO memory coloring custom call."""
  with xla_metadata.set_xla_metadata(**_CLEAR_ALL_META):
    return jax.tree.map(
        lambda leaf: (
            _copy_layout_tag(
                leaf,
                _memory_space_coloring_p.bind(
                    leaf, memory_space=memory_space, is_output=is_output
                ),
            )
            if leaf is not None
            else None
        ),
        x,
    )


def apply_layout(x: jax.Array, layout_obj: Any) -> jax.Array:
  """Constrains `x` to `layout_obj` without inheriting ambient metadata."""
  with xla_metadata.set_xla_metadata(**_CLEAR_ALL_META):
    constrained = jax_layout.with_layout_constraint(x, layout_obj)
  return _set_layout_tag(constrained, layout_obj)


def with_layout(
    x: jax.Array,
    major_to_minor: tuple[int, ...],
    *,
    tiling: tuple[tuple[int, ...], ...] | None = None,
) -> jax.Array:
  """Constrains `x` to `major_to_minor` and optional TPU hardware tiling."""
  kw: dict[str, Any] = {"major_to_minor": major_to_minor}
  if tiling is not None and jax.default_backend() == "tpu":
    kw["tiling"] = tiling
  return apply_layout(x, jax_layout.Layout(**kw))


def scoped_fusion(
    *,
    scoped_vmem_limit_kib: int = DEFAULT_VMEM_KIB,
    buffering_level: int | None = 2,
    allow_split: bool = True,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
  """Wraps a callable in a scoped VMEM XLA fusion region."""
  call_meta: dict[str, str] = {
      "scoped_vmem_limit_kib": str(scoped_vmem_limit_kib)
  }
  if buffering_level is not None:
    call_meta["buffering_level"] = str(buffering_level)

  def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
      inner_meta: dict[str, Any] = dict(_CLEAR_ALL_META)
      uid = _next_fusion_uid()
      if allow_split:
        inner_meta["MAXIMAL_FUSE"] = uid
      else:
        inner_meta["MUST_FUSE"] = uid

      @functools.wraps(fn)
      def _inner(*iargs: Any, **ikwargs: Any) -> Any:
        with xla_metadata.set_xla_metadata(**inner_meta):
          return fn(*iargs, **ikwargs)

      return xla_metadata.xla_metadata_call(_inner, **call_meta)(
          *args, **kwargs
      )

    return _wrapped

  return _decorator


def block_slice(
    src: jax.Array,
    index: tuple[Any, ...],
    block_shape: tuple[int, ...],
    *,
    immediate_revisiting: bool = True,
) -> jax.Array:
  """Dynamic slice for async HBM to VMEM tile loads."""
  idx = tuple(jnp.asarray(i, dtype=jnp.int32) for i in index)
  if any(d < s for d, s in zip(src.shape, block_shape)):
    pad_cfg = tuple(
        (0, max(0, s - d), 0) for d, s in zip(src.shape, block_shape)
    )
    src = jax.lax.pad(src, jnp.zeros((), dtype=src.dtype), pad_cfg)
  if immediate_revisiting:
    return jax.lax.dynamic_slice(src, idx, block_shape)
  with xla_metadata.set_xla_metadata(
      xla_while_loop_async_immediate_revisiting="false"
  ):
    return jax.lax.dynamic_slice(src, idx, block_shape)


def block_update(
    dst: jax.Array,
    tile: jax.Array,
    index: tuple[Any, ...],
    *,
    disjoint_read_write_regions: bool = True,
) -> jax.Array:
  """Dynamic update slice for async VMEM to HBM tile stores.

  Uses dynamic `_LOOP_CAN_PIPE` so pipelined multi buffered loops keep the
  carry in HBM without stamping `ColorInputToHBM="false"`, while calls outside
  pipelined loops (or single buffered loops) set `ColorInputToHBM="false"`.
  """
  idx = tuple(jnp.asarray(i, dtype=jnp.int32) for i in index)
  orig_shape: tuple[int, ...] | None = None
  if any(d < s for d, s in zip(dst.shape, tile.shape)):
    orig_shape = dst.shape
    pad_cfg = tuple(
        (0, max(0, s - d), 0) for d, s in zip(orig_shape, tile.shape)
    )
    dst = jax.lax.pad(dst, jnp.zeros((), dtype=dst.dtype), pad_cfg)
  meta: dict[str, str] = {}
  if not _LOOP_CAN_PIPE:
    meta["ColorInputToHBM"] = "false"
  if disjoint_read_write_regions:
    meta["xla_disjoint_read_write_regions"] = "true"
  with xla_metadata.set_xla_metadata(**meta):
    res = jax.lax.dynamic_update_slice(dst, tile, idx)
  if orig_shape is not None:
    return res[tuple(slice(0, d) for d in orig_shape)]
  return res


def _min_pipelined_trips(buffering_level: int, *, has_dus: bool) -> int:
  levels = 2 if (buffering_level == 1 and has_dus) else buffering_level
  return max(1, 2 * levels)


def pipelined_loop(
    *,
    grid: int | None = None,
    lower: int | jax.Array = 0,
    upper: int | jax.Array | None = None,
    init: Any,
    body: Callable[[jax.Array, Any], Any],
    buffering_level: int = 2,
    scoped_vmem_limit_kib: int = DEFAULT_VMEM_KIB,
    post_fusion_pipelined: bool = False,
    pipeline_loop_carried_dus: bool = False,
    immediate_revisiting: bool | None = None,
    has_dus: bool = True,
) -> Any:
  """Executes a 1D `while_loop` with async DMA pipelining metadata."""
  if grid is not None:
    lo_val: int | jax.Array = 0
    hi_val: int | jax.Array = grid
  else:
    assert upper is not None
    lo_val = lower
    hi_val = upper

  static_trips: int | None = None
  if (
      isinstance(lo_val, int)
      and not isinstance(lo_val, bool)
      and isinstance(hi_val, int)
      and not isinstance(hi_val, bool)
  ):
    static_trips = max(0, hi_val - lo_val)
    if static_trips == 0:
      return init

  lo_d = jnp.asarray(lo_val, dtype=jnp.int32)
  hi_d = jnp.asarray(hi_val, dtype=jnp.int32)
  carry_layouts = [_get_layout_tag(leaf) for leaf in jax.tree.leaves(init)]

  can_pipe = static_trips is None or static_trips >= _min_pipelined_trips(
      buffering_level, has_dus=has_dus
  )
  multi_buf = can_pipe and buffering_level >= 2 and _LOOP_DEPTH < 2
  single_buf = (
      can_pipe
      and buffering_level == 1
      and _LOOP_DEPTH == 0
      and (not has_dus or pipeline_loop_carried_dus or post_fusion_pipelined)
  )
  disable_copies = multi_buf or single_buf

  while_meta: dict[str, str] = {}
  if disable_copies:
    while_meta["xla_disable_while_loop_copies"] = "true"
    if pipeline_loop_carried_dus:
      while_meta["xla_pipeline_loop_carried_dus"] = "true"
    if post_fusion_pipelined:
      while_meta["xla_post_fusion_pipelined_loop"] = "true"
    if immediate_revisiting is not None:
      while_meta["xla_while_loop_async_immediate_revisiting"] = (
          "true" if immediate_revisiting else "false"
      )
    if multi_buf or not has_dus:
      while_meta["xla_while_loop_async_pipelining_levels"] = str(
          buffering_level
      )

  body_meta: dict[str, Any] = dict(_CLEAR_LOOP_META)
  body_meta["scoped_vmem_limit_kib"] = str(scoped_vmem_limit_kib)

  def _cond_fn(state: tuple[jax.Array, Any]) -> jax.Array:
    with xla_metadata.set_xla_metadata(**_CLEAR_LOOP_META):
      return state[0] < hi_d

  def _body_fn(state: tuple[jax.Array, Any]) -> tuple[jax.Array, Any]:
    global _LOOP_DEPTH, _LOOP_CAN_PIPE
    with xla_metadata.set_xla_metadata(**body_meta):
      step, carry = state
      prev_pipe = _LOOP_CAN_PIPE
      _LOOP_CAN_PIPE = bool(multi_buf)
      _LOOP_DEPTH += 1
      try:
        next_carry = body(step, carry)
      finally:
        _LOOP_DEPTH -= 1
        _LOOP_CAN_PIPE = prev_pipe
      if any(lt is not None for lt in carry_layouts):
        leaves, treedef = jax.tree.flatten(next_carry)
        constrained = [
            apply_layout(lv, lt)
            if lt is not None
            and _get_layout_tag(lv) is None
            and hasattr(lv, "shape")
            else lv
            for lv, lt in zip(leaves, carry_layouts)
        ]
        next_carry = jax.tree.unflatten(treedef, constrained)
      return (step + jnp.int32(1), next_carry)

  with xla_metadata.set_xla_metadata(**while_meta):
    _, final_carry = jax.lax.while_loop(_cond_fn, _body_fn, (lo_d, init))

  if any(lt is not None for lt in carry_layouts):
    for leaf, lt in zip(jax.tree.leaves(final_carry), carry_layouts):
      if lt is not None:
        _set_layout_tag(leaf, lt)
  return final_carry


def dtype_bounds(target_dtype: Any) -> tuple[float, float, bool]:
  """Returns `(max_val, min_val, is_floating)` for a quantization dtype."""
  dt = jnp.dtype(target_dtype)
  if jnp.issubdtype(dt, jnp.floating):
    info = jnp.finfo(dt)
    return float(info.max), float(info.min), True
  info = jnp.iinfo(dt)
  return float(info.max), float(info.min), False


def tiling_for_2d_dtype(dtype: Any) -> tuple[tuple[int, int], tuple[int, int]]:
  """Returns canonical TPU7x 2D row major hardware tiling for `dtype`."""
  itemsize = jnp.dtype(dtype).itemsize
  if itemsize == 1:
    return ((32, 128), (4, 1))
  if itemsize == 2:
    return ((8, 128), (2, 1))
  return ((8, 128), (1, 1))


def pin_2d_layout(x: jax.Array) -> jax.Array:
  """Pins a 2D array to canonical row major TPU7x hardware tiling."""
  if x.ndim != 2 or x.shape[0] < 8 or x.shape[1] < 128:
    return x
  return with_layout(
      x,
      major_to_minor=(0, 1),
      tiling=tiling_for_2d_dtype(x.dtype),
  )


def pin_3d_head_layout(x: jax.Array) -> jax.Array:
  """Pins a 3D `(T, H, D)` array to canonical row major hardware tiling."""
  if x.ndim != 3:
    return x
  itemsize = jnp.dtype(x.dtype).itemsize
  tiling = ((8, 128), (2, 1)) if itemsize == 2 else ((8, 128),)
  if x.shape[1] < 8:
    return with_layout(x, major_to_minor=(0, 1, 2))
  return with_layout(x, major_to_minor=(0, 1, 2), tiling=tiling)


def derive_m_tile_size(
    num_tokens: int,
    dma_bytes_per_token: int,
    pinned_bytes: int = 0,
    *,
    scratch_bytes_per_token: int = 0,
    vmem_kib: int = DEFAULT_VMEM_KIB,
    buffering_level: int = 2,
    min_tile: int = 128,
    max_tile: int = 512,
) -> int:
  """Analytically computes a power of two M tile fitting inside VMEM."""
  if num_tokens <= min_tile:
    return num_tokens
  budget_bytes = int(vmem_kib * 1024 * _USABLE_VMEM_FRACTION) - pinned_bytes
  if budget_bytes <= 0:
    return min_tile if (num_tokens % min_tile) == 0 else num_tokens
  denom = max(
      1,
      dma_bytes_per_token * max(1, buffering_level) + scratch_bytes_per_token,
  )
  raw_tile = min(max_tile, max(min_tile, budget_bytes // denom))
  tile = min_tile
  while tile * 2 <= raw_tile and tile * 2 <= num_tokens:
    tile *= 2
  while tile > min_tile and (num_tokens % tile) != 0:
    tile //= 2
  if (num_tokens % tile) != 0:
    return num_tokens
  return min(tile, num_tokens)


def choose_pipeline_schedule(
    num_tokens: int,
    dma_bytes_per_token: int,
    scratch_bytes_per_token: int,
    pinned_bytes: int = 0,
    *,
    vmem_kib: int = DEFAULT_VMEM_KIB,
    min_tile_for_double_buffer: int = 256,
    max_tile: int = 512,
) -> tuple[int, int]:
  """Selects `(tile_m, buffering_level)` balancing MXU reuse and DMA overlap."""
  tile_b2 = derive_m_tile_size(
      num_tokens,
      dma_bytes_per_token,
      pinned_bytes=pinned_bytes,
      scratch_bytes_per_token=scratch_bytes_per_token,
      vmem_kib=vmem_kib,
      buffering_level=2,
      max_tile=max_tile,
  )
  if tile_b2 >= min_tile_for_double_buffer or tile_b2 >= num_tokens:
    return tile_b2, 2
  tile_b1 = derive_m_tile_size(
      num_tokens,
      dma_bytes_per_token,
      pinned_bytes=pinned_bytes,
      scratch_bytes_per_token=scratch_bytes_per_token,
      vmem_kib=vmem_kib,
      buffering_level=1,
      max_tile=max_tile,
  )
  if tile_b1 > tile_b2:
    return tile_b1, 1
  return tile_b2, 2


def per_token_fp8_quant_vmem(
    x: jax.Array,
    target_dtype: Any = jnp.float8_e4m3fn,
    *,
    axis: int = -1,
) -> tuple[jax.Array, jax.Array]:
  """Dynamic per token FP8 or INT8 quantization staying entirely in VMEM."""
  dtype_max, dtype_min, is_floating = dtype_bounds(target_dtype)
  x_f32 = x.astype(jnp.float32)
  abs_max = jnp.max(jnp.abs(x_f32), axis=axis, keepdims=True)
  inv_max = jnp.asarray(1.0 / dtype_max, dtype=jnp.float32)
  scale = abs_max * inv_max
  scale_zero = scale == jnp.asarray(0.0, dtype=jnp.float32)
  scale_safe = jax.lax.select(scale_zero, jnp.ones_like(scale), scale)
  inv_scale = jnp.asarray(1.0, dtype=jnp.float32) / scale_safe
  scaled = x_f32 * inv_scale
  if is_floating:
    x_q = jax.lax.clamp(
        jnp.asarray(dtype_min, dtype=jnp.float32),
        scaled,
        jnp.asarray(dtype_max, dtype=jnp.float32),
    ).astype(target_dtype)
  else:
    x_q = jnp.round(scaled).astype(target_dtype)
  return x_q, scale_safe.astype(jnp.float32)


def per_token_fp8_quant_with_gate_vmem(
    x: jax.Array,
    w_gate_1d: jax.Array,
    target_dtype: Any = jnp.float8_e4m3fn,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Fuses `absmax(x)` and `sum(x * w_gate)` in one VPU pass plus FP8 quant.

  Replacing an `N=1` MXU `dot_general(x, [K, 1])` (which wastes 127/128 MXU
  lanes) with `jnp.sum(x_f32 * w_gate_1d, axis=-1)` allows XLA to multi output
  fuse the gate projection directly into the VPU `absmax` reduction pass over
  `x` in VMEM.
  """
  dtype_max, dtype_min, is_floating = dtype_bounds(target_dtype)
  x_f32 = x.astype(jnp.float32)
  w_f32 = jnp.reshape(w_gate_1d.astype(jnp.float32), (1, -1))
  abs_max = jnp.max(jnp.abs(x_f32), axis=-1, keepdims=True)
  gate_logit = jnp.sum(x_f32 * w_f32, axis=-1, keepdims=True)

  inv_max = jnp.asarray(1.0 / dtype_max, dtype=jnp.float32)
  scale = abs_max * inv_max
  scale_zero = scale == jnp.asarray(0.0, dtype=jnp.float32)
  scale_safe = jax.lax.select(scale_zero, jnp.ones_like(scale), scale)
  inv_scale = jnp.asarray(1.0, dtype=jnp.float32) / scale_safe
  scaled = x_f32 * inv_scale
  if is_floating:
    x_q = jax.lax.clamp(
        jnp.asarray(dtype_min, dtype=jnp.float32),
        scaled,
        jnp.asarray(dtype_max, dtype=jnp.float32),
    ).astype(target_dtype)
  else:
    x_q = jnp.round(scaled).astype(target_dtype)
  return x_q, scale_safe.astype(jnp.float32), gate_logit


def rms_norm_vmem(
    x: jax.Array,
    weight: jax.Array | None,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
) -> jax.Array:
  """RMSNorm (or offset RMSNorm when `weight_offset=1.0`) in VMEM."""
  orig_dtype = x.dtype
  x_f32 = x.astype(jnp.float32)
  var = jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True)
  normed = x_f32 * jax.lax.rsqrt(var + jnp.asarray(eps, dtype=jnp.float32))
  if weight is not None:
    if weight_offset != 0.0:
      w = weight.astype(jnp.float32) + jnp.asarray(
          weight_offset, dtype=jnp.float32
      )
      return (normed * w).astype(orig_dtype)
    return (normed.astype(weight.dtype) * weight).astype(orig_dtype)
  return normed.astype(orig_dtype)


def add_rms_norm_vmem(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array | None,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
  """Fused residual add plus RMSNorm in VMEM."""
  orig_dtype = x.dtype
  sum_f32 = x.astype(jnp.float32) + residual.astype(jnp.float32)
  new_residual = sum_f32.astype(orig_dtype)
  var = jnp.mean(sum_f32 * sum_f32, axis=-1, keepdims=True)
  normed = sum_f32 * jax.lax.rsqrt(var + jnp.asarray(eps, dtype=jnp.float32))
  if weight is not None:
    if weight_offset != 0.0:
      w = weight.astype(jnp.float32) + jnp.asarray(
          weight_offset, dtype=jnp.float32
      )
      h_norm = (normed * w).astype(orig_dtype)
    else:
      h_norm = (normed.astype(weight.dtype) * weight).astype(orig_dtype)
  else:
    h_norm = normed.astype(orig_dtype)
  return h_norm, new_residual


def rmsnorm_fp8_quant_vmem(
    x: jax.Array,
    residual: jax.Array | None,
    norm_weight: jax.Array | None,
    target_dtype: Any = jnp.float8_e4m3fn,
    *,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array]:
  """Single reduction pass `(Add+)RMSNorm + DynamicFP8Quant` via `inv_rms`.

  Because `sum(s^2)` and `max(|s * w_eff|)` have zero data dependency, XLA
  fuses both reductions and `new_residual = s.astype(bf16)` into one VPU pass
  over `(x, residual)`, eliminating an entire second reduction pass over HBM.
  """
  orig_dtype = x.dtype
  dtype_max, dtype_min, is_floating = dtype_bounds(target_dtype)
  if residual is not None:
    s_f32 = x.astype(jnp.float32) + residual.astype(jnp.float32)
    new_residual = s_f32.astype(orig_dtype)
  else:
    s_f32 = x.astype(jnp.float32)
    new_residual = None

  if norm_weight is not None:
    if weight_offset != 0.0:
      w_f32 = norm_weight.astype(jnp.float32) + jnp.asarray(
          weight_offset, dtype=jnp.float32
      )
    else:
      w_f32 = norm_weight.astype(jnp.float32)
    sw_f32 = s_f32 * w_f32
  else:
    w_f32 = None
    sw_f32 = s_f32

  var = jnp.mean(s_f32 * s_f32, axis=-1, keepdims=True)
  max_sw = jnp.max(jnp.abs(sw_f32), axis=-1, keepdims=True)
  inv_rms = jax.lax.rsqrt(var + jnp.asarray(eps, dtype=jnp.float32))

  inv_max = jnp.asarray(1.0 / dtype_max, dtype=jnp.float32)
  scale_sw = max_sw * inv_max
  scale_zero = scale_sw == jnp.asarray(0.0, dtype=jnp.float32)
  safe_scale_sw = jax.lax.select(
      scale_zero, jnp.ones_like(scale_sw), scale_sw
  )
  inv_scale_sw = jnp.asarray(1.0, dtype=jnp.float32) / safe_scale_sw

  s_for_q = (
      new_residual.astype(jnp.float32) if new_residual is not None else s_f32
  )
  sw_for_q = s_for_q * w_f32 if w_f32 is not None else s_for_q
  scaled = sw_for_q * inv_scale_sw
  if is_floating:
    x_q = jax.lax.clamp(
        jnp.asarray(dtype_min, dtype=jnp.float32),
        scaled,
        jnp.asarray(dtype_max, dtype=jnp.float32),
    ).astype(target_dtype)
  else:
    x_q = jnp.round(scaled).astype(target_dtype)
  x_scale = jax.lax.select(
      scale_zero, jnp.ones_like(scale_sw), inv_rms * safe_scale_sw
  )
  return x_q, x_scale.astype(jnp.float32), new_residual, inv_rms


def rmsnorm_fp8_quant_with_vpu_gate_vmem(
    x: jax.Array,
    residual: jax.Array | None,
    norm_weight: jax.Array | None,
    w_gate_1d: jax.Array | None,
    target_dtype: Any = jnp.float8_e4m3fn,
    *,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    return_h_norm: bool = True,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array,
]:
  """Single VPU pass `(Add+)RMSNorm + DynamicFP8Quant + VPU Gate (+ h_norm)`.

  Computes `var = mean(s^2)`, `max(|s * w_eff|)`, and `sum((s * w_eff) * w_gate)`
  simultaneously in one reduction pass over `s = x + residual` (zero extra HBM
  reads and zero `N=1` MXU dot general), using exact `inv_rms` cancellation.
  """
  orig_dtype = x.dtype
  dtype_max, dtype_min, is_floating = dtype_bounds(target_dtype)
  if residual is not None:
    s_f32 = x.astype(jnp.float32) + residual.astype(jnp.float32)
    new_residual = s_f32.astype(orig_dtype)
  else:
    s_f32 = x.astype(jnp.float32)
    new_residual = None

  if norm_weight is not None:
    if weight_offset != 0.0:
      w_f32 = norm_weight.astype(jnp.float32) + jnp.asarray(
          weight_offset, dtype=jnp.float32
      )
    else:
      w_f32 = norm_weight.astype(jnp.float32)
    sw_f32 = s_f32 * w_f32
  else:
    w_f32 = None
    sw_f32 = s_f32

  var = jnp.mean(s_f32 * s_f32, axis=-1, keepdims=True)
  max_sw = jnp.max(jnp.abs(sw_f32), axis=-1, keepdims=True)
  if w_gate_1d is not None:
    wg_f32 = jnp.reshape(w_gate_1d.astype(jnp.float32), (1, -1))
    gate_raw = jnp.sum(sw_f32 * wg_f32, axis=-1, keepdims=True)
  else:
    gate_raw = None

  inv_rms = jax.lax.rsqrt(var + jnp.asarray(eps, dtype=jnp.float32))
  inv_max = jnp.asarray(1.0 / dtype_max, dtype=jnp.float32)
  scale_sw = max_sw * inv_max
  scale_zero = scale_sw == jnp.asarray(0.0, dtype=jnp.float32)
  safe_scale_sw = jax.lax.select(
      scale_zero, jnp.ones_like(scale_sw), scale_sw
  )
  inv_scale_sw = jnp.asarray(1.0, dtype=jnp.float32) / safe_scale_sw

  s_for_q = (
      new_residual.astype(jnp.float32) if new_residual is not None else s_f32
  )
  sw_for_q = s_for_q * w_f32 if w_f32 is not None else s_for_q
  scaled = sw_for_q * inv_scale_sw
  if is_floating:
    x_q = jax.lax.clamp(
        jnp.asarray(dtype_min, dtype=jnp.float32),
        scaled,
        jnp.asarray(dtype_max, dtype=jnp.float32),
    ).astype(target_dtype)
  else:
    x_q = jnp.round(scaled).astype(target_dtype)
  x_scale = jax.lax.select(
      scale_zero, jnp.ones_like(scale_sw), inv_rms * safe_scale_sw
  )
  gate_logit = (gate_raw * inv_rms) if gate_raw is not None else None
  h_norm = (sw_f32 * inv_rms).astype(orig_dtype) if return_h_norm else None
  return (
      x_q,
      x_scale.astype(jnp.float32),
      new_residual,
      h_norm,
      gate_logit,
      inv_rms,
  )


def aux_linear_via_inv_rms_vmem(
    s_src: jax.Array,
    norm_weight: jax.Array | None,
    inv_rms: jax.Array,
    aux_w: jax.Array,
    aux_w_s: jax.Array | None,
    *,
    weight_offset: float = 0.0,
    quantize_activation: bool = False,
) -> jax.Array:
  """Computes `Linear(RMSNorm(s_src))` without materializing `h_norm`.

  For unquantized narrow auxiliary projections (such as GDN `in_proj_ba`
  `bf16[H, 16]`), folds `w_eff` into the tiny weight matrix and scales the
  narrow `[T, N_aux]` output by `inv_rms`, saving `bf16[T, H]` HBM traffic.
  """
  out_dtype = s_src.dtype
  if not quantize_activation and aux_w_s is None:
    if norm_weight is not None:
      w_eff = (
          norm_weight.astype(jnp.float32)
          + jnp.asarray(weight_offset, dtype=jnp.float32)
          if weight_offset != 0.0
          else norm_weight.astype(jnp.float32)
      )
      w_scaled = (aux_w.astype(jnp.float32) * w_eff[:, None]).astype(out_dtype)
    else:
      w_scaled = aux_w.astype(out_dtype)
    acc = jax.lax.dot_general(
        s_src,
        w_scaled,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    return (acc * inv_rms.astype(jnp.float32)).astype(out_dtype)

  if norm_weight is not None:
    w_eff = (
        norm_weight.astype(jnp.float32)
        + jnp.asarray(weight_offset, dtype=jnp.float32)
        if weight_offset != 0.0
        else norm_weight.astype(jnp.float32)
    )
    h_norm = (s_src.astype(jnp.float32) * inv_rms * w_eff).astype(out_dtype)
  else:
    h_norm = (s_src.astype(jnp.float32) * inv_rms).astype(out_dtype)
  return linear_quant_or_bf16_vmem(
      h_norm, aux_w, aux_w_s, quantize_activation=quantize_activation
  )


def mrope_cos_sin_vmem(
    positions: jax.Array,
    cos_sin_cache: jax.Array,
    rotary_dim: int,
    target_dtype: Any,
    *,
    mrope_section: tuple[int, ...] | None = None,
    mrope_interleaved: bool = False,
) -> tuple[jax.Array, jax.Array]:
  """Gathers `(cos, sin)` of shape `(T, rotary_dim // 2)` for RoPE or MRoPE."""
  half_r = rotary_dim // 2
  if positions.ndim == 1:
    cos_sin = cos_sin_cache[positions].astype(target_dtype)
    return cos_sin[:, :half_r], cos_sin[:, half_r:rotary_dim]
  if not mrope_section:
    cos_sin = cos_sin_cache[positions[0]].astype(target_dtype)
    return cos_sin[:, :half_r], cos_sin[:, half_r:rotary_dim]

  # 2D MRoPE positions of shape (3, T) -> cos_sin of shape (3, T, rotary_dim).
  cos_sin_3d = cos_sin_cache[positions].astype(target_dtype)
  cos_3d = cos_sin_3d[:, :, :half_r]
  sin_3d = cos_sin_3d[:, :, half_r:rotary_dim]
  if mrope_interleaved:
    channels = jnp.arange(half_r, dtype=jnp.int32)
    is_h = (channels % 3 == 1) & (channels < mrope_section[1] * 3)
    is_w = (channels % 3 == 2) & (channels < mrope_section[2] * 3)
    cos = jnp.where(is_w, cos_3d[2], jnp.where(is_h, cos_3d[1], cos_3d[0]))
    sin = jnp.where(is_w, sin_3d[2], jnp.where(is_h, sin_3d[1], sin_3d[0]))
    return cos, sin

  # Contiguous MRoPE sections [s0, s1, s2].
  s0, s1 = mrope_section[0], mrope_section[1]
  cos = jnp.concatenate(
      [cos_3d[0, :, :s0], cos_3d[1, :, s0 : s0 + s1], cos_3d[2, :, s0 + s1 :]],
      axis=-1,
  )
  sin = jnp.concatenate(
      [sin_3d[0, :, :s0], sin_3d[1, :, s0 : s0 + s1], sin_3d[2, :, s0 + s1 :]],
      axis=-1,
  )
  return cos, sin


def rmsnorm_fp8_quant_pass1_vmem(
    x: jax.Array,
    residual: jax.Array,
    norm_weight: jax.Array | None,
    w_gate_1d: jax.Array | None = None,
    *,
    weight_offset: float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
  """Pass 1 of prefill split: reads `(x, residual)` once, emits scalars."""
  orig_dtype = x.dtype
  s_f32 = x.astype(jnp.float32) + residual.astype(jnp.float32)
  new_residual = s_f32.astype(orig_dtype)
  if norm_weight is not None:
    if weight_offset != 0.0:
      w_f32 = norm_weight.astype(jnp.float32) + jnp.asarray(
          weight_offset, dtype=jnp.float32
      )
    else:
      w_f32 = norm_weight.astype(jnp.float32)
    sw_f32 = s_f32 * w_f32
  else:
    sw_f32 = s_f32
  var = jnp.mean(s_f32 * s_f32, axis=-1, keepdims=True)
  max_sw = jnp.max(jnp.abs(sw_f32), axis=-1, keepdims=True)
  if w_gate_1d is not None:
    wg_f32 = jnp.reshape(w_gate_1d.astype(jnp.float32), (1, -1))
    gate_raw = jnp.sum(sw_f32 * wg_f32, axis=-1, keepdims=True)
  else:
    gate_raw = None
  return new_residual, var, max_sw, gate_raw


def rmsnorm_fp8_quant_pass2_vmem(
    new_residual: jax.Array,
    norm_weight: jax.Array | None,
    var: jax.Array,
    max_sw: jax.Array,
    gate_raw: jax.Array | None,
    target_dtype: Any = jnp.float8_e4m3fn,
    *,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    return_h_norm: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array,
]:
  """Pass 2 of prefill split: reads only `new_residual` (128 MiB vs 256 MiB)."""
  orig_dtype = new_residual.dtype
  dtype_max, dtype_min, is_floating = dtype_bounds(target_dtype)
  s_f32 = new_residual.astype(jnp.float32)
  if norm_weight is not None:
    if weight_offset != 0.0:
      w_f32 = norm_weight.astype(jnp.float32) + jnp.asarray(
          weight_offset, dtype=jnp.float32
      )
    else:
      w_f32 = norm_weight.astype(jnp.float32)
    sw_f32 = s_f32 * w_f32
  else:
    sw_f32 = s_f32

  inv_rms = jax.lax.rsqrt(var + jnp.asarray(eps, dtype=jnp.float32))
  inv_max = jnp.asarray(1.0 / dtype_max, dtype=jnp.float32)
  scale_sw = max_sw * inv_max
  scale_zero = scale_sw == jnp.asarray(0.0, dtype=jnp.float32)
  safe_scale_sw = jax.lax.select(
      scale_zero, jnp.ones_like(scale_sw), scale_sw
  )
  inv_scale_sw = jnp.asarray(1.0, dtype=jnp.float32) / safe_scale_sw
  scaled = sw_f32 * inv_scale_sw
  if is_floating:
    x_q = jax.lax.clamp(
        jnp.asarray(dtype_min, dtype=jnp.float32),
        scaled,
        jnp.asarray(dtype_max, dtype=jnp.float32),
    ).astype(target_dtype)
  else:
    x_q = jnp.round(scaled).astype(target_dtype)
  x_scale = jax.lax.select(
      scale_zero, jnp.ones_like(scale_sw), inv_rms * safe_scale_sw
  )
  gate_logit = (gate_raw * inv_rms) if gate_raw is not None else None
  h_norm = (sw_f32 * inv_rms).astype(orig_dtype) if return_h_norm else None
  return x_q, x_scale.astype(jnp.float32), h_norm, gate_logit, inv_rms


def rms_norm_gated_vmem(
    x: jax.Array,
    z: jax.Array,
    weight: jax.Array,
    eps: float = 1e-6,
    *,
    norm_before_gate: bool = True,
    activation: str = "silu",
) -> jax.Array:
  """Per head RMSNormGated in VMEM."""
  orig_dtype = x.dtype
  x_f32 = x.astype(jnp.float32)
  z_f32 = z.astype(jnp.float32)
  w_f32 = weight.astype(jnp.float32)
  gate_val = (
      jax.nn.sigmoid(z_f32)
      if activation == "sigmoid"
      else z_f32 * jax.lax.logistic(z_f32)
  )
  if not norm_before_gate:
    x_f32 = x_f32 * gate_val
  var = jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True)
  out = (
      x_f32 * jax.lax.rsqrt(var + jnp.asarray(eps, dtype=jnp.float32)) * w_f32
  )
  if norm_before_gate:
    out = out * gate_val
  return out.astype(orig_dtype)


def fp8_scaled_dot_vmem(
    x_q: jax.Array,
    x_scale: jax.Array | None,
    w_q: jax.Array,
    w_scale: jax.Array | None,
    out_dtype: Any,
    *,
    bias: jax.Array | None = None,
) -> jax.Array:
  """Contracts quantized `x_q` with `w_q` and applies scales in float32."""
  acc_dtype = (
      jnp.int32 if jnp.issubdtype(w_q.dtype, jnp.integer) else jnp.float32
  )
  acc = jax.lax.dot_general(
      x_q,
      w_q,
      dimension_numbers=(((1,), (0,)), ((), ())),
      preferred_element_type=acc_dtype,
  ).astype(jnp.float32)
  if x_scale is not None:
    acc = acc * x_scale.astype(jnp.float32)
  if w_scale is not None:
    if w_scale.ndim == 0:
      acc = acc * w_scale.astype(jnp.float32)
    else:
      acc = acc * jnp.reshape(w_scale.astype(jnp.float32), (1, -1))
  if bias is not None:
    acc = acc + jnp.reshape(bias.astype(jnp.float32), (1, -1))
  return acc.astype(out_dtype)


def dequant_2d_block_weight(
    w_q: jax.Array,
    w_scale: jax.Array,
    target_dtype: Any,
) -> jax.Array:
  """Dequantizes a 2D blockwise quantized weight into `target_dtype`."""
  in_features, out_features = w_q.shape
  in_blocks, out_blocks = w_scale.shape
  block_in = in_features // in_blocks
  block_out = out_features // out_blocks
  w_reshaped = w_q.reshape(in_blocks, block_in, out_blocks, block_out)
  return (
      (w_reshaped.astype(jnp.float32) * w_scale[:, None, :, None])
      .reshape(in_features, out_features)
      .astype(target_dtype)
  )


def linear_quant_or_bf16_vmem(
    x_tile: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array | None,
    *,
    quantize_activation: bool = True,
    bias: jax.Array | None = None,
) -> jax.Array:
  """Runs FP8 dynamic quant dot or BF16 blockwise dot inside VMEM."""
  out_dtype = x_tile.dtype
  if w_scale is not None and w_scale.ndim == 2:
    w_deq = dequant_2d_block_weight(w_q, w_scale, out_dtype)
    acc = jax.lax.dot_general(
        x_tile,
        w_deq,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    if bias is not None:
      acc = acc + jnp.reshape(bias.astype(jnp.float32), (1, -1))
    return acc.astype(out_dtype)

  if quantize_activation:
    x_q, x_scale = per_token_fp8_quant_vmem(x_tile, w_q.dtype, axis=-1)
    return fp8_scaled_dot_vmem(
        x_q, x_scale, w_q, w_scale, out_dtype, bias=bias
    )

  return fp8_scaled_dot_vmem(
      x_tile, None, w_q, w_scale, out_dtype, bias=bias
  )
