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

"""Fused RMSNorm and dynamic per token FP8 quantization in plain JAX.

Provides flat 32 MiB scoped VMEM (`MAXIMAL_FUSE`) dynamic per token FP8
quantization, RMSNorm, FusedAddRMSNorm, RMSNormGated, and token tiled async
pipelined variants that collapse residual addition, RMSNorm variance reduction,
weight scaling, absmax reduction, and FP8 conversion into a single streaming
HBM pass without layout copies or VMEM spills.
"""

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


DEFAULT_SCOPED_VMEM_KIB = 32768
# Reserve headroom inside 32 MiB scoped VMEM for float32 reduction scratch
# and compiler temporaries alongside double buffered pipeline I/O tiles.
_PIPELINE_IO_BUDGET_BYTES = 24 * 1024 * 1024
# Minimum total HBM activation bytes before tiling into a pipeline loop
# beats a single flat fusion (small decode batches fit wholly in VMEM).
_MIN_PIPELINE_ACTIVATION_BYTES = 4 * 1024 * 1024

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


def _color_vmem(x: Any, *, is_output: bool = False) -> Any:
  """Emits a layout free StableHLO VMEM coloring custom call."""
  with xla_metadata.set_xla_metadata(**_CLEAR_ALL_META):
    return jax.tree.map(
        lambda leaf: (
            _copy_layout_tag(
                leaf,
                _memory_space_coloring_p.bind(
                    leaf, memory_space="vmem", is_output=is_output
                ),
            )
            if leaf is not None
            else None
        ),
        x,
    )


def _tiling_for_2d_dtype(dtype: Any) -> tuple[tuple[int, int], tuple[int, int]]:
  """Returns TPU7x 2D tiling matching XLA default entry and exit layouts."""
  itemsize = jnp.dtype(dtype).itemsize
  if itemsize == 1:
    return ((32, 128), (4, 1))
  if itemsize == 2:
    return ((8, 128), (2, 1))
  return ((8, 128), (1, 1))


def _apply_layout(x: jax.Array, layout_obj: Any) -> jax.Array:
  """Constrains `x` to `layout_obj` without inheriting ambient XLA metadata."""
  with xla_metadata.set_xla_metadata(**_CLEAR_ALL_META):
    constrained = jax_layout.with_layout_constraint(x, layout_obj)
  return _set_layout_tag(constrained, layout_obj)


def _pin_2d_layout(x: jax.Array) -> jax.Array:
  """Constrains a 2D tensor to standard row major hardware tiling."""
  kw: dict[str, Any] = {"major_to_minor": (0, 1)}
  if jax.default_backend() == "tpu":
    kw["tiling"] = _tiling_for_2d_dtype(x.dtype)
  return _apply_layout(x, jax_layout.Layout(**kw))


def _scoped_fusion(
    *,
    scoped_vmem_limit_kib: int = DEFAULT_SCOPED_VMEM_KIB,
    fusion_group: str | None = None,
    allow_split: bool = True,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
  """Wraps a callable in a scoped VMEM XLA fusion region."""
  call_meta = {"scoped_vmem_limit_kib": str(scoped_vmem_limit_kib)}

  def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
      inner_meta: dict[str, Any] = dict(_CLEAR_ALL_META)
      group_id = (
          str(fusion_group) if fusion_group is not None else _next_fusion_uid()
      )
      if allow_split:
        inner_meta["MAXIMAL_FUSE"] = group_id
      else:
        inner_meta["MUST_FUSE"] = group_id

      @functools.wraps(fn)
      def _inner(*iargs: Any, **ikwargs: Any) -> Any:
        with xla_metadata.set_xla_metadata(**inner_meta):
          return fn(*iargs, **ikwargs)

      return xla_metadata.xla_metadata_call(_inner, **call_meta)(
          *args, **kwargs
      )

    return _wrapped

  return _decorator


def _block_slice(
    src: jax.Array,
    index: tuple[Any, ...],
    block_shape: tuple[int, ...],
    *,
    immediate_revisiting: bool = True,
) -> jax.Array:
  """Dynamic slice for async HBM to VMEM tile loads."""
  idx = tuple(jnp.asarray(i, dtype=jnp.int32) for i in index)
  if immediate_revisiting:
    return jax.lax.dynamic_slice(src, idx, block_shape)
  with xla_metadata.set_xla_metadata(
      xla_while_loop_async_immediate_revisiting="false"
  ):
    return jax.lax.dynamic_slice(src, idx, block_shape)


def _block_update(
    dst: jax.Array,
    tile: jax.Array,
    index: tuple[Any, ...],
    *,
    disjoint_read_write_regions: bool = True,
) -> jax.Array:
  """Dynamic update slice for async VMEM to HBM tile stores."""
  idx = tuple(jnp.asarray(i, dtype=jnp.int32) for i in index)
  meta: dict[str, str] = {}
  if not _LOOP_CAN_PIPE:
    meta["ColorInputToHBM"] = "false"
  if disjoint_read_write_regions:
    meta["xla_disjoint_read_write_regions"] = "true"
  with xla_metadata.set_xla_metadata(**meta):
    return jax.lax.dynamic_update_slice(dst, tile, idx)


def _min_pipelined_trips(buffering_level: int, *, has_dus: bool) -> int:
  levels = 2 if (buffering_level == 1 and has_dus) else buffering_level
  return max(1, 2 * levels)


def _pipelined_loop(
    num_tiles: int,
    init: Any,
    body: Callable[[jax.Array, Any], Any],
    *,
    buffering_level: int = 2,
    scoped_vmem_limit_kib: int = DEFAULT_SCOPED_VMEM_KIB,
    post_fusion_pipelined: bool = True,
    pipeline_loop_carried_dus: bool = True,
    immediate_revisiting: bool = False,
    has_dus: bool = True,
) -> Any:
  """Executes a 1D pipelined `while_loop` with XLA async DMA metadata."""
  if num_tiles <= 0:
    return init
  total = jnp.int32(num_tiles)
  carry_layouts = [
      _get_layout_tag(leaf) for leaf in jax.tree.leaves(init)
  ]
  can_pipe = num_tiles >= _min_pipelined_trips(buffering_level, has_dus=has_dus)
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
      return state[0] < total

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
            _apply_layout(lv, lt)
            if lt is not None
            and _get_layout_tag(lv) is None
            and hasattr(lv, "shape")
            else lv
            for lv, lt in zip(leaves, carry_layouts)
        ]
        next_carry = jax.tree.unflatten(treedef, constrained)
      return (step + jnp.int32(1), next_carry)

  with xla_metadata.set_xla_metadata(**while_meta):
    _, final_carry = jax.lax.while_loop(_cond_fn, _body_fn, (jnp.int32(0), init))

  if any(lt is not None for lt in carry_layouts):
    for leaf, lt in zip(jax.tree.leaves(final_carry), carry_layouts):
      if lt is not None:
        _set_layout_tag(leaf, lt)
  return final_carry


def _dtype_bounds(target_dtype: Any) -> tuple[float, float, bool]:
  """Returns (max_val, min_val, is_floating) for a JAX quantization dtype."""
  dt = jnp.dtype(target_dtype)
  if jnp.issubdtype(dt, jnp.floating):
    info = jnp.finfo(dt)
    return float(info.max), float(info.min), True
  info = jnp.iinfo(dt)
  return float(info.max), float(info.min), False


def _derive_token_tile_size(
    num_tokens: int,
    hidden_size: int,
    io_bytes_per_elem: int,
    buffering_level: int = 2,
    budget_bytes: int = _PIPELINE_IO_BUDGET_BYTES,
) -> int:
  """Analytically chooses a power of two token tile fitting inside VMEM."""
  bytes_per_token = max(1, hidden_size * io_bytes_per_elem * buffering_level)
  raw_tile = max(32, budget_bytes // bytes_per_token)
  min_tile = 64
  if num_tokens <= min_tile:
    return num_tokens
  tile = min_tile
  while tile * 2 <= raw_tile and tile * 2 <= num_tokens:
    tile *= 2
  while tile > min_tile and (num_tokens % tile) != 0:
    tile //= 2
  return min(tile, num_tokens)


def _quantize_last_axis_body(
    x: jax.Array,
    target_dtype: Any,
    axis: int,
) -> tuple[jax.Array, jax.Array]:
  """Core per token quantization math using XLA fusion safe primitives."""
  dtype_max, dtype_min, is_floating = _dtype_bounds(target_dtype)
  x_f32 = x.astype(jnp.float32)
  # Reduce without keepdims so the reduction result does not materialize a
  # trailing unit dimension (which TPU T(8,128) pads by 128x in HBM and VMEM).
  abs_max = jnp.max(jnp.abs(x_f32), axis=axis, keepdims=False)
  inv_dtype_max = jnp.asarray(1.0 / dtype_max, dtype=jnp.float32)
  scale = abs_max * inv_dtype_max
  scale_zero = scale == jnp.asarray(0.0, dtype=jnp.float32)
  scale_safe = jax.lax.select(scale_zero, jnp.ones_like(scale), scale)
  inv_scale = jnp.asarray(1.0, dtype=jnp.float32) / scale_safe
  scaled = x_f32 * jnp.expand_dims(inv_scale, axis=axis)
  if is_floating:
    clamped = jax.lax.clamp(
        jnp.asarray(dtype_min, dtype=jnp.float32),
        scaled,
        jnp.asarray(dtype_max, dtype=jnp.float32),
    )
    x_q = clamped.astype(target_dtype)
  else:
    x_q = jnp.round(scaled).astype(target_dtype)
  return x_q, jnp.expand_dims(scale_safe.astype(jnp.float32), axis=axis)


def _rms_norm_body(
    x: jax.Array,
    weight: jax.Array | None,
    eps: float,
    variance_size: int | None = None,
    weight_offset: float = 0.0,
) -> jax.Array:
  """Core RMSNorm math in float32 variance precision."""
  orig_dtype = x.dtype
  x_f32 = x.astype(jnp.float32)
  if variance_size is not None and variance_size != x.shape[-1]:
    x_var = jax.lax.slice_in_dim(x_f32, 0, variance_size, axis=-1)
  else:
    x_var = x_f32
  variance = jnp.mean(x_var * x_var, axis=-1, keepdims=False)
  inv_rms = jax.lax.rsqrt(variance + jnp.asarray(eps, dtype=jnp.float32))
  normed_f32 = x_f32 * inv_rms[..., None]
  if weight is not None:
    if weight_offset != 0.0:
      w = weight.astype(jnp.float32) + jnp.asarray(
          weight_offset, dtype=jnp.float32
      )
      out = (normed_f32 * w).astype(orig_dtype)
    else:
      out = (normed_f32.astype(weight.dtype) * weight).astype(orig_dtype)
  else:
    out = normed_f32.astype(orig_dtype)
  return out


def _fused_add_rms_norm_body(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array | None,
    eps: float,
    variance_size: int | None = None,
    weight_offset: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
  """Core fused residual add plus RMSNorm math."""
  orig_dtype = x.dtype
  sum_f32 = x.astype(jnp.float32) + residual.astype(jnp.float32)
  new_residual = sum_f32.astype(orig_dtype)
  if variance_size is not None and variance_size != x.shape[-1]:
    x_var = jax.lax.slice_in_dim(sum_f32, 0, variance_size, axis=-1)
  else:
    x_var = sum_f32
  variance = jnp.mean(x_var * x_var, axis=-1, keepdims=False)
  inv_rms = jax.lax.rsqrt(variance + jnp.asarray(eps, dtype=jnp.float32))
  normed_f32 = sum_f32 * inv_rms[..., None]
  if weight is not None:
    if weight_offset != 0.0:
      w = weight.astype(jnp.float32) + jnp.asarray(
          weight_offset, dtype=jnp.float32
      )
      h_norm = (normed_f32 * w).astype(orig_dtype)
    else:
      h_norm = (normed_f32.astype(weight.dtype) * weight).astype(orig_dtype)
  else:
    h_norm = normed_f32.astype(orig_dtype)
  return h_norm, new_residual


def _rms_norm_gated_body(
    x: jax.Array,
    z: jax.Array | None,
    weight: jax.Array,
    eps: float,
    group_size: int | None,
    norm_before_gate: bool,
    activation: str,
) -> jax.Array:
  """Core RMSNormGated math with 2D flattened reduction avoiding unit bloat."""
  orig_dtype = x.dtype
  orig_shape = x.shape
  x_f32 = x.astype(jnp.float32)
  w_f32 = weight.astype(jnp.float32)
  z_f32 = z.astype(jnp.float32) if z is not None else None
  act_fn = jax.nn.sigmoid if activation == "sigmoid" else jax.nn.silu
  if z_f32 is not None and not norm_before_gate:
    x_f32 = x_f32 * act_fn(z_f32)
  reduce_dim = orig_shape[-1] if group_size is None else group_size
  x_2d = x_f32.reshape(-1, reduce_dim)
  var_1d = jnp.mean(x_2d * x_2d, axis=-1, keepdims=False)
  inv_rms_1d = jax.lax.rsqrt(var_1d + jnp.asarray(eps, dtype=jnp.float32))
  out = (x_2d * inv_rms_1d[:, None]).reshape(orig_shape) * w_f32
  if z_f32 is not None and norm_before_gate:
    out = out * act_fn(z_f32)
  return out.astype(orig_dtype)


def rms_norm_gated(
    x: jax.Array,
    z: jax.Array | None,
    weight: jax.Array,
    eps: float = 1e-6,
    *,
    group_size: int | None = None,
    norm_before_gate: bool = True,
    activation: str = "swish",
    vmem_kib: int = DEFAULT_SCOPED_VMEM_KIB,
) -> jax.Array:
  """Scoped VMEM fused RMSNormGated avoiding trailing unit dimension bloat."""
  if z is None:

    @_scoped_fusion(scoped_vmem_limit_kib=vmem_kib, allow_split=True)
    def _gated_no_z(inp: jax.Array, w: jax.Array) -> jax.Array:
      return _rms_norm_gated_body(
          inp, None, w, eps, group_size, norm_before_gate, activation
      )

    return _gated_no_z(x, weight)

  @_scoped_fusion(scoped_vmem_limit_kib=vmem_kib, allow_split=True)
  def _gated_with_z(
      inp: jax.Array, gate: jax.Array, w: jax.Array
  ) -> jax.Array:
    return _rms_norm_gated_body(
        inp, gate, w, eps, group_size, norm_before_gate, activation
    )

  return _gated_with_z(x, z, weight)


def per_token_fp8_quant(
    x: jax.Array,
    target_dtype: Any = jnp.float8_e4m3fn,
    *,
    axis: int = -1,
    vmem_kib: int = DEFAULT_SCOPED_VMEM_KIB,
    fusion_group: str | None = None,
    pipelined: bool = False,
    async_pipelining_levels: int = 2,
) -> tuple[jax.Array, jax.Array]:
  """Dynamic per token FP8 quantization in scoped VMEM.

  When `pipelined=True` and the 2D activation exceeds VMEM, streams token tiles
  through an async pipelined loop so `x` is read from HBM only once instead of
  twice (once for absmax and once for scaling).
  """
  if (
      pipelined
      and x.ndim == 2
      and axis in (-1, 1)
      and x.size * jnp.dtype(x.dtype).itemsize >= _MIN_PIPELINE_ACTIVATION_BYTES
  ):
    num_tokens, hidden_size = x.shape
    io_bytes = jnp.dtype(x.dtype).itemsize + jnp.dtype(target_dtype).itemsize
    tile_t = _derive_token_tile_size(
        num_tokens, hidden_size, io_bytes, buffering_level=2
    )
    if tile_t < num_tokens and (num_tokens % tile_t) == 0:
      num_tiles = num_tokens // tile_t
      x_in = _pin_2d_layout(x)
      out_q_init = _pin_2d_layout(
          jnp.empty((num_tokens, hidden_size), dtype=target_dtype)
      )
      out_s_init = jnp.empty((num_tokens, 1), dtype=jnp.float32)

      def _body(
          step: jax.Array, carry: tuple[jax.Array, jax.Array]
      ) -> tuple[jax.Array, jax.Array]:
        out_q, out_s = carry
        t0 = step * tile_t
        x_tile = _block_slice(
            x_in,
            index=(t0, 0),
            block_shape=(tile_t, hidden_size),
            immediate_revisiting=True,
        )
        q_tile, s_tile = _quantize_last_axis_body(x_tile, target_dtype, -1)
        q_tile = _pin_2d_layout(_color_vmem(q_tile, is_output=True))
        s_tile = _color_vmem(s_tile, is_output=True)
        out_q = _block_update(
            out_q, q_tile, index=(t0, 0), disjoint_read_write_regions=True
        )
        out_s = _block_update(
            out_s, s_tile, index=(t0, 0), disjoint_read_write_regions=True
        )
        return out_q, out_s

      return _pipelined_loop(
          num_tiles,
          (out_q_init, out_s_init),
          _body,
          buffering_level=async_pipelining_levels,
          scoped_vmem_limit_kib=vmem_kib,
          post_fusion_pipelined=True,
          pipeline_loop_carried_dus=True,
          immediate_revisiting=False,
          has_dus=True,
      )

  @_scoped_fusion(
      scoped_vmem_limit_kib=vmem_kib,
      fusion_group=fusion_group,
      allow_split=True,
  )
  def _quant_fusion(inp: jax.Array) -> tuple[jax.Array, jax.Array]:
    return _quantize_last_axis_body(inp, target_dtype, axis)

  return _quant_fusion(x)


def rms_norm(
    x: jax.Array,
    weight: jax.Array | None,
    eps: float = 1e-6,
    *,
    variance_size: int | None = None,
    weight_offset: float = 0.0,
    vmem_kib: int = DEFAULT_SCOPED_VMEM_KIB,
    fusion_group: str | None = None,
    use_fusion: bool = True,
    pipelined: bool = False,
    async_pipelining_levels: int = 2,
) -> jax.Array:
  """RMSNorm inside a scoped VMEM fusion or token tiled pipeline."""
  if (
      pipelined
      and x.ndim == 2
      and x.size * jnp.dtype(x.dtype).itemsize >= _MIN_PIPELINE_ACTIVATION_BYTES
  ):
    num_tokens, hidden_size = x.shape
    io_bytes = 2 * jnp.dtype(x.dtype).itemsize
    tile_t = _derive_token_tile_size(
        num_tokens, hidden_size, io_bytes, buffering_level=2
    )
    if tile_t < num_tokens and (num_tokens % tile_t) == 0:
      num_tiles = num_tokens // tile_t
      x_in = _pin_2d_layout(x)
      out_init = _pin_2d_layout(jnp.empty_like(x_in))
      w_vmem = _color_vmem(weight) if weight is not None else None

      def _body(step: jax.Array, out_acc: jax.Array) -> jax.Array:
        t0 = step * tile_t
        x_tile = _block_slice(
            x_in,
            index=(t0, 0),
            block_shape=(tile_t, hidden_size),
        )
        out_t = _rms_norm_body(
            x_tile, w_vmem, eps, variance_size, weight_offset
        )
        out_t = _pin_2d_layout(_color_vmem(out_t, is_output=True))
        return _block_update(
            out_acc, out_t, index=(t0, 0), disjoint_read_write_regions=True
        )

      return _pipelined_loop(
          num_tiles,
          out_init,
          _body,
          buffering_level=async_pipelining_levels,
          scoped_vmem_limit_kib=vmem_kib,
          post_fusion_pipelined=True,
          pipeline_loop_carried_dus=True,
          immediate_revisiting=False,
          has_dus=True,
      )

  if not use_fusion:
    return _rms_norm_body(x, weight, eps, variance_size, weight_offset)

  if weight is None:

    @_scoped_fusion(
        scoped_vmem_limit_kib=vmem_kib,
        fusion_group=fusion_group,
        allow_split=True,
    )
    def _norm_no_w(inp: jax.Array) -> jax.Array:
      return _rms_norm_body(inp, None, eps, variance_size, weight_offset)

    return _norm_no_w(x)

  @_scoped_fusion(
      scoped_vmem_limit_kib=vmem_kib,
      fusion_group=fusion_group,
      allow_split=True,
  )
  def _norm_with_w(inp: jax.Array, w: jax.Array) -> jax.Array:
    return _rms_norm_body(inp, w, eps, variance_size, weight_offset)

  return _norm_with_w(x, weight)


def fused_add_rms_norm(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array | None,
    eps: float = 1e-6,
    *,
    variance_size: int | None = None,
    weight_offset: float = 0.0,
    vmem_kib: int = DEFAULT_SCOPED_VMEM_KIB,
    fusion_group: str | None = None,
    use_fusion: bool = True,
    pipelined: bool = False,
    async_pipelining_levels: int = 2,
) -> tuple[jax.Array, jax.Array]:
  """Fused residual add plus RMSNorm in scoped VMEM or token tiled pipeline."""
  if (
      pipelined
      and x.ndim == 2
      and x.size * jnp.dtype(x.dtype).itemsize >= _MIN_PIPELINE_ACTIVATION_BYTES
  ):
    num_tokens, hidden_size = x.shape
    io_bytes = 4 * jnp.dtype(x.dtype).itemsize
    tile_t = _derive_token_tile_size(
        num_tokens, hidden_size, io_bytes, buffering_level=2
    )
    if tile_t < num_tokens and (num_tokens % tile_t) == 0:
      num_tiles = num_tokens // tile_t
      x_in = _pin_2d_layout(x)
      res_in = _pin_2d_layout(residual)
      out_h_init = _pin_2d_layout(jnp.empty_like(x_in))
      out_r_init = _pin_2d_layout(jnp.empty_like(res_in))
      w_vmem = _color_vmem(weight) if weight is not None else None

      def _body(
          step: jax.Array, carry: tuple[jax.Array, jax.Array]
      ) -> tuple[jax.Array, jax.Array]:
        out_h, out_r = carry
        t0 = step * tile_t
        x_tile = _block_slice(
            x_in,
            index=(t0, 0),
            block_shape=(tile_t, hidden_size),
            immediate_revisiting=True,
        )
        r_tile = _block_slice(
            res_in,
            index=(t0, 0),
            block_shape=(tile_t, hidden_size),
            immediate_revisiting=True,
        )
        h_t, new_r_t = _fused_add_rms_norm_body(
            x_tile, r_tile, w_vmem, eps, variance_size, weight_offset
        )
        h_t = _pin_2d_layout(_color_vmem(h_t, is_output=True))
        new_r_t = _pin_2d_layout(_color_vmem(new_r_t, is_output=True))
        out_h = _block_update(
            out_h, h_t, index=(t0, 0), disjoint_read_write_regions=True
        )
        out_r = _block_update(
            out_r, new_r_t, index=(t0, 0), disjoint_read_write_regions=True
        )
        return out_h, out_r

      return _pipelined_loop(
          num_tiles,
          (out_h_init, out_r_init),
          _body,
          buffering_level=async_pipelining_levels,
          scoped_vmem_limit_kib=vmem_kib,
          post_fusion_pipelined=True,
          pipeline_loop_carried_dus=True,
          immediate_revisiting=False,
          has_dus=True,
      )

  if not use_fusion:
    return _fused_add_rms_norm_body(
        x, residual, weight, eps, variance_size, weight_offset
    )

  if weight is None:

    @_scoped_fusion(
        scoped_vmem_limit_kib=vmem_kib,
        fusion_group=fusion_group,
        allow_split=True,
    )
    def _add_norm_no_w(
        inp: jax.Array, res: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
      return _fused_add_rms_norm_body(
          inp, res, None, eps, variance_size, weight_offset
      )

    return _add_norm_no_w(x, residual)

  @_scoped_fusion(
      scoped_vmem_limit_kib=vmem_kib,
      fusion_group=fusion_group,
      allow_split=True,
  )
  def _add_norm_with_w(
      inp: jax.Array, res: jax.Array, w: jax.Array
  ) -> tuple[jax.Array, jax.Array]:
    return _fused_add_rms_norm_body(
        inp, res, w, eps, variance_size, weight_offset
    )

  return _add_norm_with_w(x, residual, weight)


def rms_norm_fp8_quant(
    x: jax.Array,
    weight: jax.Array | None,
    eps: float = 1e-6,
    *,
    target_dtype: Any = jnp.float8_e4m3fn,
    variance_size: int | None = None,
    weight_offset: float = 0.0,
    vmem_kib: int = DEFAULT_SCOPED_VMEM_KIB,
) -> tuple[jax.Array, jax.Array]:
  """Single fusion RMSNorm followed by dynamic per token FP8 quantization."""
  if weight is None:

    @_scoped_fusion(scoped_vmem_limit_kib=vmem_kib, allow_split=True)
    def _fn_no_w(inp: jax.Array) -> tuple[jax.Array, jax.Array]:
      h = _rms_norm_body(inp, None, eps, variance_size, weight_offset)
      return _quantize_last_axis_body(h, target_dtype, -1)

    return _fn_no_w(x)

  @_scoped_fusion(scoped_vmem_limit_kib=vmem_kib, allow_split=True)
  def _fn_with_w(inp: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
    h = _rms_norm_body(inp, w, eps, variance_size, weight_offset)
    return _quantize_last_axis_body(h, target_dtype, -1)

  return _fn_with_w(x, weight)


def fused_add_rms_norm_fp8_quant(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array | None,
    eps: float = 1e-6,
    *,
    target_dtype: Any = jnp.float8_e4m3fn,
    variance_size: int | None = None,
    weight_offset: float = 0.0,
    vmem_kib: int = DEFAULT_SCOPED_VMEM_KIB,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Single fusion residual add plus RMSNorm plus dynamic per token FP8."""
  if weight is None:

    @_scoped_fusion(scoped_vmem_limit_kib=vmem_kib, allow_split=True)
    def _fn_no_w(
        inp: jax.Array, res: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
      h, new_res = _fused_add_rms_norm_body(
          inp, res, None, eps, variance_size, weight_offset
      )
      x_q, scale = _quantize_last_axis_body(h, target_dtype, -1)
      return x_q, scale, new_res

    return _fn_no_w(x, residual)

  @_scoped_fusion(scoped_vmem_limit_kib=vmem_kib, allow_split=True)
  def _fn_with_w(
      inp: jax.Array, res: jax.Array, w: jax.Array
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    h, new_res = _fused_add_rms_norm_body(
        inp, res, w, eps, variance_size, weight_offset
    )
    x_q, scale = _quantize_last_axis_body(h, target_dtype, -1)
    return x_q, scale, new_res

  return _fn_with_w(x, residual, weight)


def fused_add_rms_norm_fp8_quant_pipelined(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array,
    eps: float = 1e-6,
    *,
    target_dtype: Any = jnp.float8_e4m3fn,
    variance_size: int | None = None,
    weight_offset: float = 0.0,
    vmem_kib: int = DEFAULT_SCOPED_VMEM_KIB,
    async_pipelining_levels: int = 2,
    tile_t_override: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Token tiled pipelined residual add plus RMSNorm plus FP8 quantization.

  Streams `(tile_t, H)` chunks through VMEM using explicit async HBM DMA reads
  and writes with hardware tiled layouts (`T(8,128)(2,1)` bf16 and
  `T(32,128)(4,1)` fp8), collapsing 3 HBM read passes into 1 single HBM pass
  with zero layout copies.
  """
  if (
      x.ndim != 2
      or x.size * jnp.dtype(x.dtype).itemsize < _MIN_PIPELINE_ACTIVATION_BYTES
  ):
    return fused_add_rms_norm_fp8_quant(
        x,
        residual,
        weight,
        eps,
        target_dtype=target_dtype,
        variance_size=variance_size,
        weight_offset=weight_offset,
        vmem_kib=vmem_kib,
    )

  num_tokens, hidden_size = x.shape
  io_bytes = 3 * jnp.dtype(x.dtype).itemsize + jnp.dtype(target_dtype).itemsize
  tile_t = (
      tile_t_override
      if tile_t_override is not None
      else _derive_token_tile_size(
          num_tokens, hidden_size, io_bytes, buffering_level=2
      )
  )
  if tile_t >= num_tokens or (num_tokens % tile_t) != 0:
    return fused_add_rms_norm_fp8_quant(
        x,
        residual,
        weight,
        eps,
        target_dtype=target_dtype,
        variance_size=variance_size,
        weight_offset=weight_offset,
        vmem_kib=vmem_kib,
    )

  num_tiles = num_tokens // tile_t
  x_in = _pin_2d_layout(x)
  res_in = _pin_2d_layout(residual)
  out_q_init = _pin_2d_layout(
      jnp.empty((num_tokens, hidden_size), dtype=target_dtype)
  )
  out_res_init = _pin_2d_layout(
      jnp.empty((num_tokens, hidden_size), dtype=x.dtype)
  )
  out_s_init = jnp.empty((num_tokens, 1), dtype=jnp.float32)
  w_vmem = _color_vmem(weight)

  def _body(
      step: jax.Array,
      carry: tuple[jax.Array, jax.Array, jax.Array],
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    out_q, out_s, out_res = carry
    t0 = step * tile_t
    x_tile = _block_slice(
        x_in,
        index=(t0, 0),
        block_shape=(tile_t, hidden_size),
        immediate_revisiting=True,
    )
    res_tile = _block_slice(
        res_in,
        index=(t0, 0),
        block_shape=(tile_t, hidden_size),
        immediate_revisiting=True,
    )
    h, new_res_tile = _fused_add_rms_norm_body(
        x_tile, res_tile, w_vmem, eps, variance_size, weight_offset
    )
    q_tile, s_tile = _quantize_last_axis_body(h, target_dtype, -1)
    q_tile = _pin_2d_layout(_color_vmem(q_tile, is_output=True))
    s_tile = _color_vmem(s_tile, is_output=True)
    new_res_tile = _pin_2d_layout(_color_vmem(new_res_tile, is_output=True))
    out_q = _block_update(
        out_q, q_tile, index=(t0, 0), disjoint_read_write_regions=True
    )
    out_s = _block_update(
        out_s, s_tile, index=(t0, 0), disjoint_read_write_regions=True
    )
    out_res = _block_update(
        out_res, new_res_tile, index=(t0, 0), disjoint_read_write_regions=True
    )
    return out_q, out_s, out_res

  return _pipelined_loop(
      num_tiles,
      (out_q_init, out_s_init, out_res_init),
      _body,
      buffering_level=async_pipelining_levels,
      scoped_vmem_limit_kib=vmem_kib,
      post_fusion_pipelined=True,
      pipeline_loop_carried_dus=True,
      immediate_revisiting=False,
      has_dus=True,
  )


def xla_quantized_matmul(
    x: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array | None,
    quantize_activation: bool = True,
    *,
    vmem_kib: int = DEFAULT_SCOPED_VMEM_KIB,
    pipelined_quant: bool = False,
) -> jax.Array:
  """Quantized matmul using scoped VMEM per token activation quantization."""
  skip_scale = False
  if w_scale is not None and w_scale.ndim == 2:
    skip_scale = True
    in_features, out_features = w_q.shape
    in_blocks, out_blocks = w_scale.shape
    block_size_in = in_features // in_blocks
    block_size_out = out_features // out_blocks
    w_q_reshaped = w_q.reshape(
        in_blocks, block_size_in, out_blocks, block_size_out
    )
    w_q = (
        w_q_reshaped.astype(jnp.float32)
        * w_scale[:, jnp.newaxis, :, jnp.newaxis]
    ).reshape(in_features, out_features).astype(x.dtype)
    quantize_activation = False

  if quantize_activation:
    acc_dtype = (
        jnp.int32 if jnp.issubdtype(w_q.dtype, jnp.integer) else jnp.float32
    )
    x_q, x_scale = per_token_fp8_quant(
        x, w_q.dtype, axis=-1, vmem_kib=vmem_kib, pipelined=pipelined_quant
    )
    out = jax.lax.dot_general(
        x_q,
        w_q,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=acc_dtype,
    ).astype(jnp.float32)
    out = out * x_scale
  else:
    out = jax.lax.dot_general(
        x,
        w_q,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
  if not skip_scale and w_scale is not None:
    out = out * jnp.expand_dims(w_scale, 0)
  return out.astype(x.dtype)


def quantize_tensor_util(
    x: jax.Array,
    dtype: Any,
    dim: int = -1,
    block_size: int | None = None,
    *,
    vmem_kib: int = DEFAULT_SCOPED_VMEM_KIB,
) -> tuple[jax.Array, jax.Array]:
  """Scoped VMEM tensor quantization supporting optional last dim blocks."""
  if block_size is not None:
    orig_shape = x.shape
    k_dim = orig_shape[-1]
    x_flat = x.reshape(-1, k_dim)
    n_dim = x_flat.shape[0]
    x_reshaped = x_flat.reshape(n_dim, -1, block_size)
    x_q, scale = per_token_fp8_quant(
        x_reshaped, dtype, axis=-1, vmem_kib=vmem_kib, pipelined=False
    )
    x_q = x_q.reshape(orig_shape)
    return x_q, scale.transpose(1, 2, 0).astype(jnp.float32)
  return per_token_fp8_quant(
      x, dtype, axis=dim, vmem_kib=vmem_kib, pipelined=False
  )


def quantize_tensor_common(
    dtype: Any,
    tensor: jax.Array,
    axis: int | tuple[int, ...] | None = -1,
    block_size: int | None = None,
    *,
    vmem_kib: int = DEFAULT_SCOPED_VMEM_KIB,
) -> tuple[jax.Array, jax.Array] | None:
  """Fast path for single last axis per token quantization.

  Returns `(tensor_q, scale)` using a 32 MiB scoped VMEM fusion for per token
  last axis quantization (`block_size is None`, single `axis`), or `None` so
  callers can delegate multi axis or blockwise cases to another implementation.
  """
  if block_size is not None:
    return None
  if isinstance(axis, int):
    norm_axis = axis % tensor.ndim
  elif isinstance(axis, (tuple, list)) and len(axis) == 1:
    norm_axis = axis[0] % tensor.ndim
  else:
    return None
  if norm_axis != tensor.ndim - 1:
    return None
  tensor_q, scale = per_token_fp8_quant(
      tensor, dtype, axis=-1, vmem_kib=vmem_kib, pipelined=False
  )
  return tensor_q, jnp.squeeze(scale, axis=-1).astype(jnp.float32)


def fused_add_rms_norm_quant_matmul(
    x: jax.Array,
    residual: jax.Array,
    norm_weight: jax.Array,
    w_q: jax.Array,
    w_scale: jax.Array,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    vmem_kib: int = DEFAULT_SCOPED_VMEM_KIB,
    buffering_level: int = 2,
) -> tuple[jax.Array, jax.Array]:
  """Fuses Add + RMSNorm + FP8 Quant + FP8 Matmul keeping `x_q` in VMEM.

  Streams `(tile_t, H)` token tiles through VMEM while keeping `w_q` in VMEM
  when small or streaming it, eliminating all HBM traffic for both `h_norm`
  (bf16) and `x_q` (fp8) between RMSNorm, quantization, and the matmul.
  """
  num_tokens, hidden_size = x.shape
  out_features = w_q.shape[1]
  w_bytes = w_q.size * jnp.dtype(w_q.dtype).itemsize
  avail_io_bytes = max(8 * 1024 * 1024, 24 * 1024 * 1024 - w_bytes)
  # Per token bytes: x (2) + res (2) + new_res (2) + out (2 * N/H).
  io_bytes_per_tok = hidden_size * 6 + out_features * 2
  raw_tile = max(
      64, avail_io_bytes // max(1, io_bytes_per_tok * buffering_level)
  )
  tile_t = 64
  while tile_t * 2 <= raw_tile and tile_t * 2 <= num_tokens:
    tile_t *= 2
  while tile_t > 64 and (num_tokens % tile_t) != 0:
    tile_t //= 2

  if (
      x.ndim != 2
      or tile_t >= num_tokens
      or (num_tokens % tile_t) != 0
      or x.size * jnp.dtype(x.dtype).itemsize < _MIN_PIPELINE_ACTIVATION_BYTES
  ):
    x_q, x_s, new_res = fused_add_rms_norm_fp8_quant(
        x,
        residual,
        norm_weight,
        eps,
        target_dtype=w_q.dtype,
        weight_offset=weight_offset,
        vmem_kib=vmem_kib,
    )
    out = jax.lax.dot_general(
        x_q,
        w_q,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    out = (out * x_s * jnp.expand_dims(w_scale, 0)).astype(x.dtype)
    return out, new_res

  num_tiles = num_tokens // tile_t
  x_in = _pin_2d_layout(x)
  res_in = _pin_2d_layout(residual)
  out_init = _pin_2d_layout(jnp.empty((num_tokens, out_features), dtype=x.dtype))
  out_res_init = _pin_2d_layout(jnp.empty_like(res_in))
  nw_vmem = _color_vmem(norm_weight)
  ws_vmem = _color_vmem(jnp.expand_dims(w_scale.astype(jnp.float32), 0))
  wq_in = _color_vmem(w_q) if w_bytes <= 14 * 1024 * 1024 else w_q

  def _body(
      step: jax.Array, carry: tuple[jax.Array, jax.Array]
  ) -> tuple[jax.Array, jax.Array]:
    out_acc, out_res = carry
    t0 = step * tile_t
    x_tile = _block_slice(
        x_in,
        index=(t0, 0),
        block_shape=(tile_t, hidden_size),
    )
    res_tile = _block_slice(
        res_in,
        index=(t0, 0),
        block_shape=(tile_t, hidden_size),
    )
    h, new_res_tile = _fused_add_rms_norm_body(
        x_tile, res_tile, nw_vmem, eps, None, weight_offset
    )
    q_tile, s_tile = _quantize_last_axis_body(h, w_q.dtype, -1)
    y_f32 = jax.lax.dot_general(
        q_tile,
        wq_in,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    y_tile = (y_f32 * s_tile * ws_vmem).astype(x.dtype)
    y_tile = _pin_2d_layout(_color_vmem(y_tile, is_output=True))
    new_res_tile = _pin_2d_layout(_color_vmem(new_res_tile, is_output=True))
    out_acc = _block_update(
        out_acc, y_tile, index=(t0, 0), disjoint_read_write_regions=True
    )
    out_res = _block_update(
        out_res, new_res_tile, index=(t0, 0), disjoint_read_write_regions=True
    )
    return out_acc, out_res

  return _pipelined_loop(
      num_tiles,
      (out_init, out_res_init),
      _body,
      buffering_level=1,
      scoped_vmem_limit_kib=vmem_kib,
      post_fusion_pipelined=True,
      pipeline_loop_carried_dus=True,
      immediate_revisiting=False,
      has_dus=True,
  )


jax_k_rms_norm_gated = rms_norm_gated
jax_k_per_token_fp8_quant = per_token_fp8_quant
jax_k_rms_norm = rms_norm
jax_k_fused_add_rms_norm = fused_add_rms_norm
jax_k_rms_norm_fp8_quant = rms_norm_fp8_quant
jax_k_fused_add_rms_norm_fp8_quant = fused_add_rms_norm_fp8_quant
jax_k_fused_add_rms_norm_fp8_quant_pipelined = (
    fused_add_rms_norm_fp8_quant_pipelined
)
jax_k_xla_quantized_matmul = xla_quantized_matmul
jax_k_quantize_tensor_util = quantize_tensor_util
jax_k_quantize_tensor_common = quantize_tensor_common
jax_k_fused_add_rms_norm_quant_matmul = fused_add_rms_norm_quant_matmul
