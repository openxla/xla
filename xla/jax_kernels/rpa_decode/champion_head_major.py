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

"""Head major ragged paged attention (RPA v3) decode kernel written in jax_k.

The kernel executes in two stages:

  Stage 1 (attention): the sequences are split into chunks of at most
    _MAX_STEPS_PER_PIPELINE (sequence, KV block) steps, each an `pipeline`
    that XLA fully unrolls. Each step gathers the K and V pages of one KV block
    with one `async_gather` custom call each, splices the new token into the
    gathered block, and updates the online softmax state. The normalized
    output row is written every step, so the last KV block of a sequence
    leaves the final value. When `use_scatter_kv_cache_update` is False, each
    step also keeps the aligned group of tokens around the new token, sliced
    from the spliced blocks, for stage 2.
  Stage 2 (write back): one normal synchronous scatter fusion
    (`.at[...].set(..., mode="drop")`) writes the new tokens (by default,
    `use_scatter_kv_cache_update=True`) or, when False, the groups.

Optimization barriers between the chunks keep the scheduler from hoisting
scalar table reads and K/V block buffers of later chunks to the start of the
program (see _attention_stage).

Scalars read from the SMEM tables are colored explicitly (`_to_vmem`,
`_to_smem`); left in HBM, every consumer stalls on an HBM read. Index math on
them uses shifts and masks (`_div`, `_mod`) and a 3D view of the page table to
keep the scalar code small.

Decode only: every sequence contributes exactly one query token, so the query
and new K/V token of sequence `s` are token `s` and the new token sits at
position `kv_lens[s] - 1` of its sequence.
"""


from __future__ import annotations
import functools
import inspect
import sys
from typing import Any
import jax
try:
  from jax.experimental import xla_metadata  # pylint: disable=g-import-not-at-top
except ImportError:
  from jax._src import xla_metadata  # type: ignore[no-redef]  # pylint: disable=g-import-not-at-top
from jax.interpreters import ad as _jax_ad
from jax.interpreters import batching as _jax_batching
from jax.interpreters import mlir as _jax_mlir
from jax.experimental import layout as jax_layout
import jax.numpy as jnp


_JAX_K_LOOP_COLOR_CTX = None
_memory_space_coloring_p = type(jax.lax.add_p)("xla_memory_space_coloring")
_memory_space_coloring_p.def_impl(lambda x, *, memory_space, is_output: x); _memory_space_coloring_p.def_abstract_eval(lambda x, *, memory_space, is_output: x)
def _memory_space_coloring_lowering(ctx, x, *, memory_space: str, is_output: bool):
  t = f"xla_color_{'prev_output' if is_output else 'next_input'}_{memory_space}"
  _ir = _jax_mlir.ir
  op = _ir.Operation.create(
      "stablehlo.custom_call",
      results=_jax_mlir.aval_to_ir_types(ctx.module_context, ctx.avals_out[0]),
      operands=[x],
      attributes={
          "call_target_name": _ir.StringAttr.get(t),
          "has_side_effect": _ir.BoolAttr.get(False),
          "backend_config": _ir.StringAttr.get(""),
          "api_version": _jax_mlir.i32_attr(2),
          "called_computations": _ir.ArrayAttr.get([]),
          "mhlo.frontend_attributes": _ir.DictAttr.get({
              "xla_coloring_hint": _ir.StringAttr.get("true"),
          }),
      },
  )
  return op.results
_jax_mlir.register_lowering(_memory_space_coloring_p, _memory_space_coloring_lowering)
_jax_mlir.register_lowering(_memory_space_coloring_p, lambda ctx, x, *, memory_space, is_output: [x], platform="cpu")
_jax_ad.deflinear(_memory_space_coloring_p, lambda ct, *, memory_space, is_output: [ct] if isinstance(ct, _jax_ad.Zero) else [_memory_space_coloring_p.bind(ct, memory_space=memory_space, is_output=is_output)])
_jax_batching.primitive_batchers[_memory_space_coloring_p] = lambda args, dims, *, memory_space, is_output: (_memory_space_coloring_p.bind(args[0], memory_space=memory_space, is_output=is_output), dims[0])
_JAX_K_HBM_SPILLS: dict[int, tuple[Any, set[int]]] = {}
_JAX_K_BU_MAP: dict[int, Any] = {}
def _jax_k_cp_ltag(src: Any, dst: Any) -> Any:
  lm = globals().get("_JAX_K_LMAP")
  if isinstance(lm, dict):
    en = lm.get(id(src))
    if en is not None and en[0] is src: lm[id(dst)] = (dst, en[1])
  return dst
def _jax_k_val_desc(v: Any) -> str:
  sh = getattr(v, "shape", None)
  return (
      f"{getattr(v, 'dtype', None)}{list(sh)}"
      if sh is not None
      else type(v).__name__
  )
def _jax_k_unwrap(v: Any) -> Any:
  while isinstance(v, jax.core.Tracer):
    eq = getattr(v, "parent", None)
    pr = getattr(getattr(eq, "primitive", None), "name", "")
    ins = getattr(eq, "in_tracers", ())
    if (
        pr
        in (
            "copy",
            "color",
            "xla_memory_space_coloring",
            "sharding_constraint",
        )
        and ins
    ):
      v = ins[0]
      continue
    break
  return v
def _jax_k_in_nested_loop() -> bool:
  fr = sys._getframe(1)
  while fr is not None:
    fn = fr.f_code.co_filename
    nm = fr.f_code.co_name
    if nm == "_body_fn":
      return False
    if fn.endswith("/lax/control_flow/loops.py") and nm in (
        "while_loop",
        "fori_loop",
        "scan",
    ):
      return True
    fr = fr.f_back
  return False
def _jax_k_is_barg(v: Any, ctx: Any) -> bool:
  if not isinstance(v, jax.core.Tracer) or id(v) in ctx[1]:
    return True
  bt = ctx[0]
  if bt is None:
    return False
  vt = getattr(v, "_trace", None)
  if vt is bt:
    return getattr(v, "parent", None) is None
  cur = getattr(bt, "parent_trace", None)
  while cur is not None:
    if vt is cur:
      return True
    cur = getattr(cur, "parent_trace", None)
  return False
def _jax_k_check_color(v: Any, sp: str) -> None:
  sh = getattr(v, "shape", None)
  ne = (
      functools.reduce(int.__mul__, (int(d) for d in sh), 1)
      if sh is not None
      else 0
  )
  d = _jax_k_val_desc(v)
  if sp == "smem" and sh is not None and len(sh) != 1 and ne > 1:
    raise TypeError(
        f"color({d}, SMEM) requires a scalar or 1D array,"
        f" not shape {tuple(sh)}; reshape to 1D before coloring or use"
        " VMEM."
    )
  ctx = _JAX_K_LOOP_COLOR_CTX
  if not ctx or _jax_k_in_nested_loop():
    return
  sn = sp.upper()
  if sp in ("hbm", "pinned_hbm"):
    raise TypeError(
        f"color({d}, {sn}) is not allowed in a pipelined"
        " pipeline body; write tiles to an HBM carry with"
        " block_update or return the value and color it after the loop."
    )
  if sp == "vmem" and (sh is None or ne <= 1):
    raise TypeError(
        f"color({d}, VMEM) is not allowed on a scalar in a"
        " pipelined pipeline body; use SMEM instead."
    )
  rv = _jax_k_unwrap(v)
  if _jax_k_is_barg(rv, ctx):
    raise TypeError(
        f"color({d}, {sn}) is not allowed on a loop carry,"
        " index, or closed over value in a pipelined pipeline body;"
        " color the value before the loop or color a newly computed"
        " body value."
    )
  eq = getattr(rv, "parent", None)
  pr = getattr(getattr(eq, "primitive", None), "name", "")
  bm = globals().get("_JAX_K_BU_MAP")
  if pr in ("dynamic_update_slice", "block_update") or (
      isinstance(bm, dict)
      and (bm.get(id(v)) is v or bm.get(id(rv)) is rv)
  ):
    raise TypeError(
        f"color({d}, {sn}) is not allowed on an"
        " block_update or dynamic_update_slice result in a pipelined"
        " pipeline body; color the tile before updating or color the"
        " carry after the loop."
    )
def _jax_k_color(
    x: Any,
    memory_space: str,
    *,
    is_output: bool = False,
    **clear_extra: Any,
) -> Any:
  if not globals().get("_JAX_K_PAD_DISC", False):
    jax.tree.map(
        lambda l: _jax_k_check_color(l, memory_space)
        if l is not None
        else None,
        x,
    )
  if memory_space in ("hbm", "pinned_hbm") and is_output:
    if not globals().get("_JAX_K_PAD_DISC", False):
      jax.tree.map(
          lambda l: _JAX_K_HBM_SPILLS.__setitem__(id(l), (l, set()))
          if l is not None
          else None,
          x,
      )
    return x
  if globals().get("_JAX_K_PAD_DISC", False):
    return x
  with xla_metadata.set_xla_metadata(MUST_FUSE=None, MAXIMAL_FUSE=None, FUSE_LIMIT=None, scoped_vmem_limit_kib=None, buffering_level=None, output_window_bounds=None, kernel_window_bounds=None, input_window_bounds=None, integer=None, _xla_tpu_native_bf16=None, xla_disable_while_loop_copies=None, xla_while_loop_async_pipelining_levels=None, xla_pipeline_loop_carried_dus=None, xla_while_loop_async_immediate_revisiting=None, xla_post_fusion_pipelined_loop=None, _xla_disable_loop_instr_hoisting=None, xla_disjoint_read_write_regions=None, slice_sizes=None, ColorToVMEM=None, ColorInputToHBM=None, explicit_layout=None, **clear_extra):
    return jax.tree.map(
        lambda l: _jax_k_cp_ltag(
            l,
            _memory_space_coloring_p.bind(
                l, memory_space=memory_space, is_output=is_output
            ),
        ),
        x,
    )
def _jax_k_bind_spill(x: Any, **clear_extra: Any) -> Any:
  if globals().get("_JAX_K_PAD_DISC", False):
    return x
  def _b(l: Any) -> Any:
    en = None if l is None else _JAX_K_HBM_SPILLS.get(id(l))
    if en is None or en[0] is not l:
      return l
    ct = getattr(sys.modules.get(type(jax.lax.add_p).__module__), "find_top_trace", lambda _: None)(())
    dt = getattr(l, "_trace", None)
    if dt is None or ct is dt:
      _JAX_K_HBM_SPILLS.pop(id(l), None)
    elif id(ct) in en[1]:
      return l
    else:
      en[1].add(id(ct))
    _jax_k_check_color(l, "hbm")
    with xla_metadata.set_xla_metadata(MUST_FUSE=None, MAXIMAL_FUSE=None, FUSE_LIMIT=None, scoped_vmem_limit_kib=None, buffering_level=None, output_window_bounds=None, kernel_window_bounds=None, input_window_bounds=None, integer=None, _xla_tpu_native_bf16=None, xla_disable_while_loop_copies=None, xla_while_loop_async_pipelining_levels=None, xla_pipeline_loop_carried_dus=None, xla_while_loop_async_immediate_revisiting=None, xla_post_fusion_pipelined_loop=None, _xla_disable_loop_instr_hoisting=None, xla_disjoint_read_write_regions=None, slice_sizes=None, ColorToVMEM=None, ColorInputToHBM=None, explicit_layout=None, **clear_extra):
      return _jax_k_cp_ltag(
          l,
          _memory_space_coloring_p.bind(
              l, memory_space="hbm", is_output=True
          ),
      )
  return jax.tree.map(_b, x)
def _jax_k_fusion_spills(fn: Any) -> Any:
  return functools.wraps(fn)(lambda *a, **kw: fn(*jax.tree.map(_jax_k_bind_spill, a), **jax.tree.map(_jax_k_bind_spill, kw)))
from jax import lax
from xla.jax_kernels.rpa_decode import configs


class _jax_k_layout(str):
  major_to_minor: tuple[int, ...] | None
  tiling: tuple[tuple[int, ...], ...] | None
  sub_byte_element_size_in_bits: int
  padless: bool
  rank_adaptive_swap_last_two: bool
  def __new__(cls, spec: Any = None, *, major_to_minor: Any = None, minor_to_major: Any = None, tiling: Any = None, tile_shape: Any = None, sublane_packing: Any = None, sub_byte_element_size_in_bits: int = 0, padless: bool = False, rank_adaptive_swap_last_two: bool = False):
    m2m, tl = None, None
    if isinstance(spec, _jax_k_layout):
      m2m, tl = spec.major_to_minor, spec.tiling
      padless = spec.padless or padless
      rank_adaptive_swap_last_two = spec.rank_adaptive_swap_last_two or rank_adaptive_swap_last_two
      sub_byte_element_size_in_bits = sub_byte_element_size_in_bits or spec.sub_byte_element_size_in_bits
    elif isinstance(spec, str):
      o, _, a = spec.strip().strip("{}").partition(":")
      m2m = tuple(reversed([int(d) for d in o.split(",") if d.strip()])) if o.strip() else None
      tl = tuple(tuple(int(d) for d in p.rstrip(")").split(",") if d.strip()) for p in a.split("T(")[1].split("(") if p.strip()) if "T(" in a else None
    elif isinstance(spec, (tuple, list)) and all(isinstance(x, int) for x in spec):
      m2m = tuple(int(x) for x in spec)
    elif spec is not None and hasattr(spec, "major_to_minor"):
      rm, rt = getattr(spec, "major_to_minor", None), getattr(spec, "tiling", None)
      m2m = tuple(int(x) for x in rm) if rm is not None else None
      tl = tuple(tuple(int(d) for d in t) for t in rt) if rt is not None else None
    if major_to_minor is not None: m2m = tuple(int(x) for x in major_to_minor)
    elif minor_to_major is not None: m2m = tuple(reversed(tuple(int(x) for x in minor_to_major)))
    if tiling is not None: tl = tuple(tuple(int(d) for d in t) for t in tiling)
    elif tile_shape is not None:
      tl = (tuple(int(d) for d in tile_shape),) + ((tuple(int(d) for d in sublane_packing),) if sublane_packing is not None else ())
    o_str = ",".join(str(d) for d in reversed(m2m)) if m2m is not None else ""
    s_val = o_str if padless or not tl else f"{o_str}:T" + "".join(f"({','.join(str(x) for x in t)})" for t in tl)
    obj = super().__new__(cls, s_val)
    obj.major_to_minor, obj.tiling = m2m, tl
    obj.sub_byte_element_size_in_bits = int(sub_byte_element_size_in_bits)
    obj.padless, obj.rank_adaptive_swap_last_two = bool(padless), bool(rank_adaptive_swap_last_two)
    return obj
  @property
  def minor_to_major(self) -> tuple[int, ...] | None:
    return None if self.major_to_minor is None else tuple(reversed(self.major_to_minor))
  def resolve_major_to_minor(self, ndim: int | None = None) -> tuple[int, ...] | None:
    if self.major_to_minor is not None:
      if ndim is None or len(self.major_to_minor) == ndim: return self.major_to_minor
      if self.rank_adaptive_swap_last_two and ndim >= 2: return tuple(range(ndim - 2)) + (ndim - 1, ndim - 2)
      if ndim > len(self.major_to_minor): return tuple(range(ndim - len(self.major_to_minor))) + tuple(d + ndim - len(self.major_to_minor) for d in self.major_to_minor)
      return self.major_to_minor
    if self.rank_adaptive_swap_last_two and ndim is not None and ndim >= 2: return tuple(range(ndim - 2)) + (ndim - 1, ndim - 2)
    return tuple(range(ndim)) if ndim is not None else None
  def to_jax_layout(self, ndim: int | None = None) -> Any:
    kw: dict[str, Any] = {}
    m2m = self.resolve_major_to_minor(ndim=ndim)
    if m2m is not None: kw["major_to_minor"] = m2m
    if not self.padless and self.tiling is not None and jax.default_backend() == "tpu": kw["tiling"] = self.tiling
    if self.sub_byte_element_size_in_bits and jax.default_backend() == "tpu": kw["sub_byte_element_size_in_bits"] = self.sub_byte_element_size_in_bits
    return jax_layout.Layout(**kw)
  def to_format(self, sharding_or_device: Any = None, ndim: int | None = None) -> Any:
    sh = jax.sharding.SingleDeviceSharding(jax.devices()[0]) if sharding_or_device is None else (sharding_or_device if isinstance(sharding_or_device, jax.sharding.Sharding) else jax.sharding.SingleDeviceSharding(sharding_or_device))
    return jax_layout.Format(self.to_jax_layout(ndim=ndim), sh)
_jax_k_layout.BATCH_IN_LANES_BF16 = _jax_k_layout(major_to_minor=(0, 1, 2, 4, 3), tiling=((16, 128), (2, 1)), rank_adaptive_swap_last_two=True)
_jax_k_layout.BATCH_IN_LANES_AUG_BF16 = _jax_k_layout(major_to_minor=(0, 1, 2, 4, 3), tiling=((8, 128), (2, 1)), rank_adaptive_swap_last_two=True)
_jax_k_layout.SEQ_MINOR_4D_BF16 = _jax_k_layout(major_to_minor=(0, 1, 3, 2), tiling=((16, 128), (2, 1)), rank_adaptive_swap_last_two=True)
_jax_k_layout.SEQ_MINOR_4D_AUG_BF16 = _jax_k_layout(major_to_minor=(0, 1, 3, 2), tiling=((8, 128), (2, 1)), rank_adaptive_swap_last_two=True)
_jax_k_layout.MXU_TILED = _jax_k_layout(tiling=((8, 128),))
_JAX_K_LMAP: dict[int, tuple[Any, Any]] = {}
def _jax_k_set_ltag(v: Any, lt: Any) -> Any:
  if v is not None and lt is not None: _JAX_K_LMAP[id(v)] = (v, lt)
  return v
def _jax_k_get_ltag(v: Any) -> Any:
  if v is None: return None
  en = _JAX_K_LMAP.get(id(v))
  return en[1] if en is not None and en[0] is v else None
def _jax_k_with_layout(x: Any, major_to_minor: Any = None, tiling: Any = None, *, minor_to_major: Any = None, padless: bool = False, **clear_extra: Any) -> Any:
  nl = major_to_minor if isinstance(major_to_minor, _jax_k_layout) and tiling is None and minor_to_major is None and not padless else (None if hasattr(major_to_minor, "major_to_minor") and not isinstance(major_to_minor, _jax_k_layout) else _jax_k_layout(major_to_minor, minor_to_major=minor_to_major, tiling=tiling, padless=padless))
  lt = nl if nl is not None else major_to_minor
  def _cl(l: Any) -> Any:
    if l is None or not hasattr(l, "shape"): return l
    if globals().get("_JAX_K_PAD_DISC", False): return _jax_k_set_ltag(l, lt)
    return _jax_k_set_ltag(jax_layout.with_layout_constraint(l, major_to_minor if nl is None else nl.to_jax_layout(ndim=l.ndim)), lt)
  with xla_metadata.set_xla_metadata(MUST_FUSE=None, MAXIMAL_FUSE=None, FUSE_LIMIT=None, scoped_vmem_limit_kib=None, buffering_level=None, output_window_bounds=None, kernel_window_bounds=None, input_window_bounds=None, integer=None, _xla_tpu_native_bf16=None, xla_disable_while_loop_copies=None, xla_while_loop_async_pipelining_levels=None, xla_pipeline_loop_carried_dus=None, xla_while_loop_async_immediate_revisiting=None, xla_post_fusion_pipelined_loop=None, _xla_disable_loop_instr_hoisting=None, xla_disjoint_read_write_regions=None, slice_sizes=None, ColorToVMEM=None, ColorInputToHBM=None, explicit_layout=None, **clear_extra):
    return jax.tree.map(_cl, x)


_JAX_K_FUSION_UID = 0
def _jax_k_next_fuid(off: int = 0) -> str:
  global _JAX_K_FUSION_UID
  _JAX_K_FUSION_UID += 1
  return str(off + _JAX_K_FUSION_UID)


def _jax_k_red(x: jax.Array, axis: Any, kd: bool, op: Any, init: Any, *, clear_kwb: bool = False, **clear_extra: Any) -> jax.Array:
  arr = jnp.asarray(x)
  if arr.ndim == 0:
    return arr
  axes = tuple(a % arr.ndim for a in (range(arr.ndim) if axis is None else ((axis,) if isinstance(axis, int) else axis)))
  meta = dict(MUST_FUSE=None, MAXIMAL_FUSE=None, FUSE_LIMIT=None, output_window_bounds=None, kernel_window_bounds=None, input_window_bounds=None, xla_disable_while_loop_copies=None, xla_while_loop_async_pipelining_levels=None, xla_pipeline_loop_carried_dus=None, xla_while_loop_async_immediate_revisiting=None, xla_post_fusion_pipelined_loop=None, _xla_disable_loop_instr_hoisting=None, xla_disjoint_read_write_regions=None, slice_sizes=None, ColorToVMEM=None, ColorInputToHBM=None, explicit_layout=None, **clear_extra) if clear_kwb else {"ColorToVMEM": "false"}
  with xla_metadata.set_xla_metadata(**meta):
    res = jax.lax.reduce(arr, jnp.asarray(init, dtype=arr.dtype), op, axes)
    out_shape = tuple(1 if d in set(axes) else arr.shape[d] for d in range(arr.ndim))
    return jax.lax.broadcast_in_dim(res, out_shape, tuple(d for d in range(arr.ndim) if d not in set(axes))) if kd else res
_jax_k_sum = lambda x, axis=None, keepdims=False, **kw: _jax_k_red(x, axis, keepdims, jax.lax.add, 0, **kw)
_jax_k_max = lambda x, axis=None, keepdims=False, **kw: _jax_k_red(x, axis, keepdims, jax.lax.max, -jnp.inf if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating) else jnp.iinfo(jnp.asarray(x).dtype).min, **kw)


def _jax_k_block_slice(src: jax.Array, idx: tuple[Any, ...], block_shape: Any, *, immediate_revisiting: bool = True) -> jax.Array:
  b_sz = tuple(int(s) for s in block_shape)
  if globals().get("_JAX_K_PAD_DISC", False):
    globals()["_jax_k_rec_pad"](src, b_sz, idx, False)
    return jnp.zeros(b_sz, dtype=src.dtype)
  if any(d < s for d, s in zip(src.shape, b_sz)):
    src = jax.lax.pad(src, jnp.zeros((), dtype=src.dtype), tuple((0, max(0, s - d), 0) for d, s in zip(src.shape, b_sz)))
  if immediate_revisiting: return jax.lax.dynamic_slice(src, idx, b_sz)
  with xla_metadata.set_xla_metadata(xla_while_loop_async_immediate_revisiting="false"): return jax.lax.dynamic_slice(src, idx, b_sz)


def _jax_k_block_update(dst: jax.Array, tile: jax.Array, start_indices: tuple[Any, ...], *, bound: Any = None, in_pipelined_loop: bool | None = None, disjoint_read_write_regions: bool = True) -> jax.Array:
  if globals().get("_JAX_K_PAD_DISC", False):
    globals()["_jax_k_rec_pad"](dst, tile.shape, start_indices, True)
    return dst
  idx = tuple(jnp.asarray(i, dtype=jnp.int32) for i in start_indices)
  orig_s: tuple[int, ...] | None = None
  if any(d < s for d, s in zip(dst.shape, tile.shape)):
    orig_s = dst.shape
    dst = jax.lax.pad(dst, jnp.zeros((), dtype=dst.dtype), tuple((0, max(0, s - d), 0) for d, s in zip(orig_s, tile.shape)))
  if bound is not None:
    b0, b1 = (bound[0], bound[1]) if isinstance(bound, (tuple, list)) and len(bound) == 2 else (0, bound)
    rows = idx[0] + jnp.arange(tile.shape[0], dtype=jnp.int32).reshape((tile.shape[0],) + (1,) * (tile.ndim - 1))
    tile = jnp.where((rows >= jnp.asarray(b0, dtype=jnp.int32)) & (rows < jnp.asarray(b1, dtype=jnp.int32)), tile, jax.lax.dynamic_slice(dst, idx, tile.shape))
  in_pipe = bool(globals().get("_JAX_K_LOOP_CAN_PIPE", False)) if in_pipelined_loop is None else (in_pipelined_loop and bool(globals().get("_JAX_K_LOOP_CAN_PIPE", True)))
  meta = {} if in_pipe else {"ColorInputToHBM": "false"}
  if disjoint_read_write_regions: meta["xla_disjoint_read_write_regions"] = "true"
  with xla_metadata.set_xla_metadata(**meta): res = jax.lax.dynamic_update_slice(dst, tile, idx)
  out = res[tuple(slice(0, d) for d in orig_s)] if orig_s is not None else res
  bm = globals().get("_JAX_K_BU_MAP")
  if isinstance(bm, dict):
    bm[id(out)] = out
  return out


_JAX_K_LOOP_DEPTH = 0
_JAX_K_LOOP_COLOR_CTX = None
_JAX_K_LOOP_CAN_PIPE = False
_JAX_K_IN_NESTED_PIPE = False
_JAX_K_PAD_DISC = False
def _jax_k_min_trip(buffering_level: int=2, async_pipelining_levels: int | None=None, *, has_dus: bool=False) -> int:
    if async_pipelining_levels is not None:
        levels = async_pipelining_levels
    elif buffering_level == 1 and has_dus:
        levels = 2
    else:
        levels = buffering_level
    return max(1, 2 * levels)
_JAX_K_CARRY_REQS: dict[int, Any] = {}
_JAX_K_CLOS_REQS: dict[int, Any] = {}
_JAX_K_CARRY_IDS: dict[int, Any] = {}
_JAX_K_SRC_MAP: dict[int, tuple[Any, Any]] = {}
def _jax_k_set_cidx(v: Any, idx: int) -> Any:
  if v is not None:
    _JAX_K_CARRY_IDS[id(v)] = (v, idx)
    try: object.__setattr__(v, "_jax_k_cidx", idx)
    except Exception: pass
  return v
def _jax_k_get_cidx(v: Any) -> int | None:
  if v is None: return None
  q, seen = [(v, 0)], set()
  while q:
    c, d = q.pop(0)
    if id(c) in seen or d > 6: continue
    seen.add(id(c))
    cd = getattr(c, "_jax_k_cidx", None)
    if isinstance(cd, int): return cd
    ce = _JAX_K_CARRY_IDS.get(id(c))
    if ce is not None and ce[0] is c: return ce[1]
    eq = getattr(c, "parent", None)
    if eq is not None:
      for t in getattr(eq, "in_tracers", ()):
        if getattr(t, "ndim", None) == getattr(v, "ndim", None): q.append((t, d + 1))
  return None
def _jax_k_get_src(v: Any) -> Any:
  se = _JAX_K_SRC_MAP.get(id(v))
  if se is not None and se[0] is v: return se[1]
  q, seen = [(v, 0)], set()
  while q:
    c, d = q.pop(0)
    if id(c) in seen or d > 6: continue
    seen.add(id(c))
    ce = _JAX_K_SRC_MAP.get(id(c))
    if ce is not None and ce[0] is c: return ce[1]
    eq = getattr(c, "parent", None)
    if eq is not None:
      for t in getattr(eq, "in_tracers", ()):
        if getattr(t, "ndim", None) == getattr(v, "ndim", None): q.append((t, d + 1))
  return v
def _jax_k_is_ragged(iv: Any) -> bool:
  q, seen = [(iv, 0)], set()
  while q:
    c, d = q.pop(0)
    if id(c) in seen or d > 4: continue
    seen.add(id(c))
    eq = getattr(c, "parent", None)
    if eq is None: continue
    if getattr(eq.primitive, "name", "") in ("add", "sub", "min", "max", "select_n", "clamp", "gather", "dynamic_slice"): return True
    q.extend((t, d + 1) for t in getattr(eq, "in_tracers", ()))
  return False
def _jax_k_rec_pad(t: Any, b_sz: tuple[int, ...], idx: Any, is_upd: bool) -> None:
  if not _JAX_K_PAD_DISC or t is None or not hasattr(t, "shape"): return
  ci = _jax_k_get_cidx(t)
  if ci is not None and ci in _JAX_K_CARRY_REQS: orig_s, reqs = _JAX_K_CARRY_REQS[ci]
  else:
    rt = _jax_k_get_src(t)
    if not hasattr(rt, "shape"): return
    orig_s, reqs = _JAX_K_CLOS_REQS.setdefault(id(rt), (rt, tuple(int(d) for d in rt.shape), [int(d) for d in rt.shape]))[1:]
  if len(b_sz) != len(orig_s) or len(idx) != len(orig_s): return
  for d, (do, bd, iv) in enumerate(zip(orig_s, b_sz, idx)):
    if isinstance(iv, int) and not isinstance(iv, bool) and iv == 0: rq = max(do, bd)
    elif bd == 1 and not is_upd: rq = max(1, do)
    else:
      al = ((max(1, do) + bd - 1) // bd) * bd
      rq = al + bd if _jax_k_is_ragged(iv) else al
    if isinstance(iv, int) and not isinstance(iv, bool) and iv + bd > rq: rq = iv + bd
    if rq > reqs[d]: reqs[d] = rq
def _jax_k_collect_cells(fn: Any) -> list[Any]:
  cells, seen = [], set()
  def _w(o: Any) -> None:
    if id(o) in seen: return
    seen.add(id(o))
    u = inspect.unwrap(o) if callable(o) else o
    if isinstance(u, functools.partial):
      _w(u.func)
      for a in u.args: _w(a)
      for v in (u.keywords or {}).values(): _w(v)
    for c in getattr(u, "__closure__", None) or ():
      cells.append(c)
      try: _w(c.cell_contents)
      except ValueError: pass
  _w(fn)
  return cells
def _jax_k_rep_tree(o: Any, pmap: dict[int, Any], drest: list[Any], seen: set[int]) -> tuple[Any, bool]:
  if id(o) in pmap: return pmap[id(o)], True
  if id(o) in seen: return o, False
  if isinstance(o, tuple):
    it, ch = zip(*(_jax_k_rep_tree(x, pmap, drest, seen) for x in o)) if o else ((), ())
    return (tuple(it), True) if any(ch) else (o, False)
  if isinstance(o, list):
    seen.add(id(o))
    ch = False
    for i, x in enumerate(o):
      nx, xc = _jax_k_rep_tree(x, pmap, drest, seen)
      if xc: drest.append((o, i, x)); o[i] = nx; ch = True
    return o, ch
  if isinstance(o, dict):
    seen.add(id(o))
    ch = False
    for k, v in list(o.items()):
      nv, vc = _jax_k_rep_tree(v, pmap, drest, seen)
      if vc: drest.append((o, k, v)); o[k] = nv; ch = True
    return o, ch
  return o, False
def _jax_k_pipeline(a0: Any = None, a1: Any = None, a2: Any = None, a3: Any = None, buffering_level: int = 2, *, grid: Any = None, lower: Any = None, upper: Any = None, bounds: Any = None, init: Any = None, body: Any = None, disable_while_loop_copies: bool = True, has_dus: bool = False, has_nested: bool = False, is_nested: bool = False, tuple_1d: bool = False, scoped_vmem_limit_kib: Any = None, pipeline_loop_carried_dus: bool = False, immediate_revisiting: Any = None, async_pipelining_levels: Any = None, post_fusion_pipelined: bool = False, disable_loop_instr_hoisting: bool = False, allow_nested: bool = False, pipeliner: Any = None, boundary_mode: Any = None, **kwargs: Any) -> Any:
  global _JAX_K_PAD_DISC, _JAX_K_LOOP_DEPTH
  has_nested = has_nested or is_nested
  del kwargs
  if pipeliner is not None: pipeline_loop_carried_dus, immediate_revisiting, async_pipelining_levels, post_fusion_pipelined, disable_loop_instr_hoisting, allow_nested = (pipeliner[k] if isinstance(pipeliner, dict) else getattr(pipeliner, k) for k in ('pipeline_loop_carried_dus', 'immediate_revisiting', 'async_pipelining_levels', 'post_fusion_pipelined', 'disable_loop_instr_hoisting', 'allow_nested'))
  if not (isinstance(allow_nested, bool) or type(allow_nested).__name__ == "bool_"): raise TypeError(f"pipeline: allow_nested must be a Python bool, got {type(allow_nested).__name__}.")
  b_m = dict({'buffering_level': None, 'xla_disable_while_loop_copies': None, 'xla_while_loop_async_pipelining_levels': None, 'xla_pipeline_loop_carried_dus': None, 'xla_while_loop_async_immediate_revisiting': None, 'xla_post_fusion_pipelined_loop': None, '_xla_disable_loop_instr_hoisting': None}, **({} if scoped_vmem_limit_kib is None else {"scoped_vmem_limit_kib": str(scoped_vmem_limit_kib)}))
  if a3 is not None: lower, upper, init, body = a0, a1, a2, a3
  elif a2 is not None: grid, init, body = a0, a1, a2
  elif a1 is not None and body is None and callable(a1): grid, body = a0, a1
  elif a1 is not None and init is not None: lower, upper = a0, a1
  elif a1 is not None: grid, init = a0, a1
  elif a0 is not None and grid is None and bounds is None and upper is None: grid = a0
  elif a0 is not None and lower is None: lower = a0
  b = grid if grid is not None else bounds
  if b is not None:
    if isinstance(b, (tuple, list)) and not b: return init
    is_seq = isinstance(b, (tuple, list))
    lo_t = tuple(x[0] for x in b) if is_seq and isinstance(b[0], (tuple, list)) else ((0,) * len(b) if is_seq else (0,))
    hi_t = tuple(x[1] for x in b) if is_seq and isinstance(b[0], (tuple, list)) else (tuple(b) if is_seq else (b,))
    is_t = is_seq and (len(b) > 1 or isinstance(b[0], (tuple, list)) or tuple_1d)
  else:
    is_seq = isinstance(lower, (tuple, list)) or isinstance(upper, (tuple, list))
    lo_t = tuple(lower) if isinstance(lower, (tuple, list)) else ((0,) * len(upper) if isinstance(upper, (tuple, list)) else (0 if lower is None else lower,))
    hi_t = tuple(upper) if isinstance(upper, (tuple, list)) else (upper,)
    is_t = is_seq and (len(hi_t) > 1 or tuple_1d)
  st = functools.reduce(int.__mul__, (max(0, int(h) - int(l)) for l, h in zip(lo_t, hi_t)), 1) if all(isinstance(x, int) and not isinstance(x, bool) for x in (*lo_t, *hi_t)) else None
  if st == 0: return init
  lo_d = tuple(jnp.int32(l) if isinstance(l, int) and not isinstance(l, bool) else jnp.asarray(l, dtype=jnp.int32) for l in lo_t)
  hi_d = tuple(jnp.int32(h) if isinstance(h, int) and not isinstance(h, bool) else (h if isinstance(h, jax.Array) and h.dtype == jnp.int32 else jnp.asarray(h, dtype=jnp.int32)) for h in hi_t)
  zero_lo = all(isinstance(l, int) and not isinstance(l, bool) and l == 0 for l in lo_t)
  s_arg = tuple(jax.ShapeDtypeStruct((), jnp.int32) for _ in lo_t) if is_t else jax.ShapeDtypeStruct((), jnp.int32)
  if _JAX_K_PAD_DISC:
    if init is not None:
      def _idw(iv: Any, cv: Any) -> Any:
        s_lvs, (c_lvs, c_def) = jax.tree.leaves(init), jax.tree.flatten(cv)
        for s, cl in zip(s_lvs, c_lvs):
          ci = _jax_k_get_cidx(s)
          if ci is not None: _jax_k_set_cidx(cl, ci)
        return body(iv, jax.tree.unflatten(c_def, c_lvs))
      try: jax.eval_shape(_idw, s_arg, init)
      except Exception: pass
    return init
  crest, drest, orig_sh = [], [], []
  run_disc = (boundary_mode in (None, "pad_hbm")) and _JAX_K_LOOP_DEPTH == 0 and init is not None
  glt, slt = globals().get("_jax_k_get_ltag", lambda _: None), globals().get("_jax_k_set_ltag", lambda v, _: v)
  if run_disc:
    i_lvs, i_def = jax.tree.flatten(init)
    _JAX_K_CARRY_REQS.clear(); _JAX_K_CLOS_REQS.clear(); _JAX_K_CARRY_IDS.clear(); _JAX_K_SRC_MAP.clear()
    for ci, lv in enumerate(i_lvs):
      _jax_k_set_cidx(lv, ci)
      if hasattr(lv, "shape"): _JAX_K_CARRY_REQS[ci] = (tuple(int(d) for d in lv.shape), [int(d) for d in lv.shape])
    for cl in _jax_k_collect_cells(body):
      try:
        for lv in jax.tree.leaves(cl.cell_contents):
          if hasattr(lv, "shape"): _JAX_K_SRC_MAP[id(lv)] = (lv, lv)
      except ValueError: pass
    _JAX_K_PAD_DISC = True
    try:
      def _dw(iv: Any, cv: Any) -> Any:
        clvs, cdef = jax.tree.flatten(cv)
        for ci, cl in enumerate(clvs): _jax_k_set_cidx(cl, ci)
        return body(iv, jax.tree.unflatten(cdef, clvs))
      jax.eval_shape(_dw, s_arg, init)
    except Exception: pass
    finally: _JAX_K_PAD_DISC = False
    pmap, p_lvs = {}, []
    for ci, lv in enumerate(i_lvs):
      os_t = getattr(lv, "shape", ())
      en = _JAX_K_CARRY_REQS.get(ci)
      if en is not None and tuple(en[1]) != os_t:
        l_t = glt(lv)
        pl = jax.lax.pad(lv, jnp.zeros((), dtype=lv.dtype), tuple((0, max(0, r - d), 0) for d, r in zip(os_t, en[1])))
        wl = globals().get("_jax_k_with_layout")
        if l_t is not None and wl is not None: pl = wl(pl, l_t)
        p_lvs.append(pl); orig_sh.append((True, os_t)); pmap[id(lv)] = pl
      else: p_lvs.append(lv); orig_sh.append((False, os_t))
    for tid, (rt, os_t, rq) in _JAX_K_CLOS_REQS.items():
      if tuple(rq) != os_t and tid not in pmap and tid in _JAX_K_SRC_MAP:
        pmap[tid] = jax.lax.pad(rt, jnp.zeros((), dtype=rt.dtype), tuple((0, max(0, r - d), 0) for d, r in zip(os_t, rq)))
    if pmap:
      for cl in _jax_k_collect_cells(body):
        try: cc = cl.cell_contents
        except ValueError: continue
        nc, ch = _jax_k_rep_tree(cc, pmap, drest, set())
        if ch: crest.append((cl, cc)); cl.cell_contents = nc
      init = jax.tree.unflatten(i_def, p_lvs)
    _JAX_K_CARRY_REQS.clear(); _JAX_K_CLOS_REQS.clear(); _JAX_K_CARRY_IDS.clear(); _JAX_K_SRC_MAP.clear()
  if is_seq:
    g_tup = tuple(jnp.maximum(jnp.int32(0), h - l) for l, h in zip(lo_d, hi_d))
    if st is not None:
      total = jnp.int32(st)
    else:
      total = jnp.int32(1)
      for ext in g_tup: total = total * ext
    se0 = jnp.maximum(jnp.int32(1), g_tup[0]) if not is_t else None
    s0: Any = jnp.int32(0)
  else:
    g_tup, se0, total = (), None, jnp.int32(0)
    s0 = lo_d[0]
  c_lts = [glt(lv) for lv in jax.tree.leaves(init)] if init is not None else []
  def _cond_fn(state: Any) -> jax.Array:
    with xla_metadata.set_xla_metadata(**{'buffering_level': None, 'xla_disable_while_loop_copies': None, 'xla_while_loop_async_pipelining_levels': None, 'xla_pipeline_loop_carried_dus': None, 'xla_while_loop_async_immediate_revisiting': None, 'xla_post_fusion_pipelined_loop': None, '_xla_disable_loop_instr_hoisting': None}):
      if is_seq: return state[0] < total
      return state[0] < hi_d[0]
  if allow_nested and has_nested and async_pipelining_levels is not None and async_pipelining_levels > 1: raise TypeError(f"pipeline: a loop pipelined with allow_nested=True around inner loops runs at one level, got async_pipelining_levels={async_pipelining_levels}.")
  eff_apl = 1 if (async_pipelining_levels is None and has_nested and allow_nested) else async_pipelining_levels
  depth_lim = 4 if (allow_nested or _JAX_K_IN_NESTED_PIPE) else 2
  can_p = (st is None or st >= _jax_k_min_trip(buffering_level, eff_apl, has_dus=has_dus)) and (allow_nested or not has_nested)
  mb = can_p and buffering_level >= 2 and _JAX_K_LOOP_DEPTH < depth_lim
  sb = can_p and buffering_level == 1 and _JAX_K_LOOP_DEPTH == 0 and (not has_dus or pipeline_loop_carried_dus or async_pipelining_levels == 0 or post_fusion_pipelined)
  dc = disable_while_loop_copies and (mb or sb)
  w_m = {'xla_disable_while_loop_copies': 'true'} if dc else {}
  if disable_loop_instr_hoisting: w_m["_xla_disable_loop_instr_hoisting"] = "true"
  if dc:
    if eff_apl is not None: async_pipelining_levels = eff_apl
    elif mb or not has_dus: async_pipelining_levels = buffering_level
    if pipeline_loop_carried_dus: w_m["xla_pipeline_loop_carried_dus"] = "true"
    if post_fusion_pipelined: w_m["xla_post_fusion_pipelined_loop"] = "true"
    if immediate_revisiting is not None: w_m["xla_while_loop_async_immediate_revisiting"] = "true" if immediate_revisiting else "false"
    if async_pipelining_levels is not None: w_m["xla_while_loop_async_pipelining_levels"] = str(async_pipelining_levels)
  def _body_fn(state: Any) -> Any:
    global _JAX_K_LOOP_DEPTH, _JAX_K_LOOP_COLOR_CTX, _JAX_K_LOOP_CAN_PIPE, _JAX_K_IN_NESTED_PIPE
    with xla_metadata.set_xla_metadata(**b_m):
      i, carry, coords, rem = state[0], state[1], (), state[0]
      if is_seq and not is_t:
        idx, nxt = lo_d[0] + (i % se0), i + jnp.int32(1)
      elif is_t:
        for l_e, ext in reversed(list(zip(lo_d, g_tup))):
          se = jnp.maximum(jnp.int32(1), ext)
          coords, rem = (l_e + (rem % se), *coords), rem // se
        idx, nxt = coords, i + jnp.int32(1)
      else:
        idx, nxt = i, i + jnp.int32(1)
      prev_lc = _JAX_K_LOOP_COLOR_CTX
      _prev_cp = _JAX_K_LOOP_CAN_PIPE
      _prev_np = _JAX_K_IN_NESTED_PIPE
      _JAX_K_LOOP_CAN_PIPE = bool(mb)
      _JAX_K_IN_NESTED_PIPE = _JAX_K_IN_NESTED_PIPE or bool(dc and allow_nested)
      _JAX_K_LOOP_DEPTH += 1
      b_lvs = (
          (i, *jax.tree.leaves(idx), *jax.tree.leaves(carry))
          if init is not None
          else (i, *jax.tree.leaves(idx))
      )
      _JAX_K_LOOP_COLOR_CTX = (
          (getattr(i, "_trace", None), frozenset(id(v) for v in b_lvs))
          if (dc or (disable_while_loop_copies and buffering_level >= 2))
          else None
      )
      try:
        nc = (body(idx) or jnp.int32(0)) if init is None else body(idx, carry)
      finally:
        _JAX_K_LOOP_COLOR_CTX = prev_lc
        _JAX_K_LOOP_DEPTH -= 1
        _JAX_K_LOOP_CAN_PIPE = _prev_cp
        _JAX_K_IN_NESTED_PIPE = _prev_np
        if _JAX_K_LOOP_DEPTH == 0:
          bm = globals().get("_JAX_K_BU_MAP")
          if isinstance(bm, dict):
            bm.clear()
      wl = globals().get("_jax_k_with_layout")
      if init is not None and wl is not None and any(l is not None for l in c_lts):
        nlvs, ndef = jax.tree.flatten(nc)
        nc = jax.tree.unflatten(ndef, [wl(nlv, lt) if lt is not None and glt(nlv) is None and hasattr(nlv, "shape") else nlv for nlv, lt in zip(nlvs, c_lts)])
      return (nxt, nc)
  try:
    with xla_metadata.set_xla_metadata(**w_m):
      fc = jax.lax.while_loop(_cond_fn, _body_fn, (s0, init))[1] if init is not None else (jax.lax.while_loop(_cond_fn, _body_fn, (s0, jnp.int32(0))) and None)
  finally:
    for ct, k, ov in reversed(drest): ct[k] = ov
    for cl, ov in reversed(crest): cl.cell_contents = ov
  if fc is not None and any(l is not None for l in c_lts):
    for flv, lt in zip(jax.tree.leaves(fc), c_lts):
      if lt is not None: slt(flv, lt)
  if any(p for p, _ in orig_sh) and fc is not None:
    flvs, fdef = jax.tree.flatten(fc)
    fc = jax.tree.unflatten(fdef, [lv[tuple(slice(0, d) for d in os_t)] if p else lv for lv, (p, os_t) in zip(flvs, orig_sh)])
  return fc


RpaDims = configs.RpaDims
make_rpa_dims = configs.make_rpa_dims
DEFAULT_MASK_VALUE = configs.DEFAULT_MASK_VALUE
KV_SCATTER_GROUP_SIZE = configs.KV_SCATTER_GROUP_SIZE
_MAX_STEPS_PER_PIPELINE = 16
_CHUNK_TABLE_LAG = 2
_FUSED_OUTPUT_UPDATE_MAX_TOKENS = 4096
_HALF_MASK = 0.5 * DEFAULT_MASK_VALUE
async_gather_p = type(jax.lax.add_p)('async_gather')
async_gather_p.multiple_results = True

def _calculate_gather_output_shape(slice_sizes: Any, concat_dim: int) -> Any:
    """Calculates the output shape of an async gather custom call."""
    if not slice_sizes:
        raise ValueError('slice_sizes must not be empty')
    num_dims = len(slice_sizes[0])
    if concat_dim < 0:
        concat_dim += num_dims
    if not 0 <= concat_dim < num_dims:
        raise ValueError(f'concat_dim {concat_dim} is out of bounds for {num_dims} dimensions')
    output_shape = list(slice_sizes[0])
    for i in range(1, len(slice_sizes)):
        sizes = slice_sizes[i]
        if len(sizes) != num_dims:
            raise ValueError(f'Slice {i} has {len(sizes)} dimensions, expected {num_dims}')
        for d in range(num_dims):
            if d == concat_dim:
                output_shape[d] += sizes[d]
            elif sizes[d] != output_shape[d]:
                raise ValueError(f'Slice {i} has dimension {d} of size {sizes[d]}, expected {output_shape[d]} (same as slice 0)')
    return output_shape

def async_gather_custom_call(src_buffer: Any, *slices: Any, concat_dim: int=0) -> Any:
    """Binds the `async_gather` custom call for multi slice asynchronous DMA gathers."""
    flat_starts = []
    static_sizes = []
    for i, slice_spec in enumerate(slices):
        if not isinstance(slice_spec, tuple) or len(slice_spec) != 2:
            raise ValueError(f'Each slice must be a tuple of (starts, sizes), got: {slice_spec}')
        starts, sizes = slice_spec
        if not isinstance(starts, (tuple, list)) or not isinstance(sizes, (tuple, list)):
            raise TypeError(f'starts and sizes must be tuples or lists, got starts: {type(starts)}, sizes: {type(sizes)}')
        if len(starts) != len(sizes):
            raise ValueError(f'starts and sizes must have the same length, got starts: {len(starts)}, sizes: {len(sizes)}')
        for size in sizes:
            if isinstance(size, jax.core.Tracer):
                raise TypeError(f'Slice size must be static, got tracer: {size} in slice {i}.')
        flat_starts.extend(starts)
        static_sizes.append(tuple((int(s) for s in sizes)))
    return async_gather_p.bind(src_buffer, *flat_starts, slice_sizes=tuple(static_sizes), concat_dim=concat_dim)

@async_gather_p.def_abstract_eval
def _async_gather_abstract_eval(src_buffer_aval: Any, *flat_starts: Any, slice_sizes: Any, concat_dim: int) -> Any:
    del flat_starts
    output_shape = _calculate_gather_output_shape(slice_sizes, concat_dim)
    return (src_buffer_aval, jax.core.ShapedArray(tuple(output_shape), src_buffer_aval.dtype))

@async_gather_p.def_impl
def _async_gather_impl(src_buffer: Any, *flat_starts: Any, slice_sizes: Any, concat_dim: int) -> Any:
    """Evaluates `async_gather_p` eagerly by concatenating dynamic slices."""
    num_dims = len(slice_sizes[0])
    slices = []
    for i, sizes in enumerate(slice_sizes):
        starts = flat_starts[i * num_dims:(i + 1) * num_dims]
        slices.append(lax.dynamic_slice(src_buffer, starts, sizes))
    return (src_buffer, jnp.concatenate(slices, axis=concat_dim))

def _build_aliased_custom_call(call_target_name: Any, result_types: Any, operands: Any, operand_output_aliases: Any) -> Any:
    """Builds a `stablehlo.custom_call` op with `output_operand_aliases`."""
    _ir = _jax_mlir.ir
    aliases = []
    for input_idx, output_idx in operand_output_aliases.items():
        out_tup = f'[{output_idx}]' if len(result_types) > 1 else '[]'
        aliases.append(_ir.Attribute.parse(f'#stablehlo.output_operand_alias<output_tuple_indices = {out_tup}, operand_index = {input_idx}, operand_tuple_indices = []>'))
    attributes = dict(
        call_target_name=_ir.StringAttr.get(call_target_name),
        has_side_effect=_ir.BoolAttr.get(False),
        backend_config=_ir.StringAttr.get(''),
        api_version=_jax_mlir.i32_attr(1),
        called_computations=_ir.ArrayAttr.get([]),
        output_operand_aliases=_ir.ArrayAttr.get(aliases),
    )
    return _ir.Operation.create('stablehlo.custom_call', results=result_types, operands=operands, attributes=attributes).results

def _async_gather_hlo_lowering(ctx: Any, src_buffer: Any, *flat_starts: Any, slice_sizes: Any, concat_dim: int) -> Any:
    """Lowers `async_gather_p` to the `async_gather` StableHLO custom call."""
    src_buffer_type = _jax_mlir.aval_to_ir_type(ctx.module_context, ctx.avals_in[0])
    dst_shape = _calculate_gather_output_shape(slice_sizes, concat_dim)
    dst_aval = jax.core.ShapedArray(tuple(dst_shape), ctx.avals_in[0].dtype)
    dst_buffer_type = _jax_mlir.aval_to_ir_type(ctx.module_context, dst_aval)
    size_aval = jax.core.ShapedArray((), jnp.int32)
    concat_dim_const = _jax_mlir.ir_constant(concat_dim, aval=size_aval)
    operands = [src_buffer, concat_dim_const]
    num_dims = len(slice_sizes[0])
    for i, sizes in enumerate(slice_sizes):
        starts = flat_starts[i * num_dims:(i + 1) * num_dims]
        operands.extend(starts)
        for size in sizes:
            operands.append(_jax_mlir.ir_constant(size, aval=size_aval))
    return _build_aliased_custom_call('async_gather', result_types=[src_buffer_type, dst_buffer_type], operands=operands, operand_output_aliases={0: 0})
_jax_mlir.register_lowering(async_gather_p, _async_gather_hlo_lowering, platform='tpu')
_jax_mlir.register_lowering(async_gather_p, _jax_mlir.lower_fun(_async_gather_impl, multiple_results=True), platform='cpu')

def _to_vmem(x: Any) -> Any:
    """Colors `x` to VMEM, including inside non pipelined loops."""
    return _jax_k_color(x, 'vmem', is_output=True)

def _to_smem(x: Any) -> Any:
    """Colors a scalar that only feeds scalar core math to SMEM."""
    return _jax_k_color(x, 'smem', is_output=True)

def _read_scalar(table: Any, index: Any) -> Any:
    """Returns `table[index]` for a 1D table and an in range traced index.

  `table[index]` would also wrap negative indices, which costs a compare, an
  add and a select per read on the scalar core; with thousands of page id
  reads at 128 sequences that adds up to microseconds before the first step.

  Args:
    table: 1D scalar table in SMEM or VMEM.
    index: Non negative in range index scalar.

  Returns:
    Scalar element `table[index]`.
  """
    return jax.lax.dynamic_slice_p.bind(table, index, slice_sizes=(1,)).reshape(())

def _div(x: Any, d: int) -> Any:
    """Returns x // d for a non negative traced x and a static positive d.

  jnp's floor division (and `%`) on signed ints adds sign fix ups (sign,
  negate, compare, select) per op on the scalar core. For non negative values
  a truncating division is exact, and a power of two d is a single shift.

  Args:
    x: Non negative integer array.
    d: Static positive divisor.

  Returns:
    Truncating quotient `x // d`.
  """
    if d & d - 1 == 0:
        return jax.lax.shift_right_logical(x, jnp.int32(d.bit_length() - 1))
    return jax.lax.div(x, jnp.int32(d))

def _mod(x: Any, d: int) -> Any:
    """Returns x % d for a non negative traced x and a static positive d."""
    if d & d - 1 == 0:
        return jax.lax.bitwise_and(x, jnp.int32(d - 1))
    return jax.lax.rem(x, jnp.int32(d))

def _read_block_pages(page_indices: Any, seq: Any, blk: Any, dims: Any) -> Any:
    """Reads the cache page ids of KV block `blk` of sequence `seq`.

  The ids are DMA descriptor operands of the gathers. Left uncolored they land
  in HBM and the scalar core syncs on an HBM read per page before issuing each
  DMA; in VMEM that read is cheap. SMEM would be cheaper still, but the cross
  buffer slice rewriter then fails with a parameter shape mismatch. The K and V
  gathers of a block share one set of reads (the scheduler hoists all of them to
  the start of the program, so each read adds to the startup time). Unused
  trailing pages must still be valid page ids (for example 0): their pages
  are gathered (the gathers run without a bounds check, so -1 would read out
  of bounds) and their tokens, which lie past kv_len, are masked in both dots.
  Clamping every id on the scalar core instead overflows VMEM with colored
  scalars at 128 sequences.

  The table is read as [num_seqs, blocks, pages_per_kv_block], so the sequence
  and block offsets (and their index clamps) are computed once per block and the
  page offset of each read is a constant. With a flat index, every read did its
  own add and clamp on the scalar core; at 128 sequences that was most of the
  program's code.

  Args:
    page_indices: Flat page index table `[num_seqs * pages_per_seq]`.
    seq: Sequence index scalar.
    blk: KV block index scalar.
    dims: Static RPA decode dimensions.

  Returns:
    List of `pages_per_kv_block` scalar page indices colored to VMEM.
  """
    ppb = dims.pages_per_kv_block
    if dims.pages_per_seq % ppb == 0:
        table = page_indices.reshape(dims.num_seqs, dims.pages_per_seq // ppb, ppb)
        return [_to_vmem(jax.lax.dynamic_slice_p.bind(table, seq, blk, jnp.int32(p), slice_sizes=(1, 1, 1)).reshape(())) for p in range(ppb)]
    first_page = seq * dims.pages_per_seq + blk * ppb
    return [_to_vmem(_read_scalar(page_indices, first_page + p)) for p in range(ppb)]

def _gather_kv_block(kv_cache: Any, pages: Any, head_start: int, dims: Any) -> Any:
    """Gathers heads [head_start, +H) of the KV block made of `pages`.

  Uses one `async_gather` custom call: the pages are DMAed asynchronously from
  HBM straight into one VMEM buffer, concatenated along the page dimension, so
  no copy fusion is needed.

  Args:
    kv_cache: Head major KV cache `[2 * H, P, PS, D]`.
    pages: Page indices of the block in VMEM.
    head_start: Starting head index (`0` for K, `H` for V).
    dims: Static RPA decode dimensions.

  Returns:
    [num_kv_heads, pages_per_kv_block, page_size, head_dim] in VMEM.
  """
    slice_sizes = (dims.num_kv_heads, 1, dims.page_size, dims.head_dim)
    slices = [((head_start, page, 0, 0), slice_sizes) for page in pages]
    _, gathered = async_gather_custom_call(kv_cache, *slices, concat_dim=1)
    return gathered
_BLOCK_MAJOR_TO_MINOR = (0, 1, 2, 3)
_BLOCK_TILING = ((8, 128), (2, 1))

def _insert_new_token(block: Any, new_token: Any, kv_len: Any, blk: Any, dims: Any) -> Any:
    """Writes the new token into a gathered block if it lands in that block.

  Same as the JAX kernel: read the target row, select between it and the new
  token, and write one [H, 1, 1, D] row back in place. Touches one row instead
  of selecting over the whole block.

  Args:
    block: [H, pages_per_kv_block, page_size, D] gathered block in VMEM.
    new_token: [1, H, D] new K or V token.
    kv_len: KV length of the sequence (the new token is at kv_len - 1).
    blk: Index of the block.
    dims: Problem dimensions.

  Returns:
    (block, group, is_in_block): the updated block (same shape and layout),
    the [H, KV_SCATTER_GROUP_SIZE, D] aligned group of tokens holding the new
    token (or None when `dims.use_scatter_kv_cache_update` is True), and
    whether the new token lands in this block. `group` is only meaningful when
    `is_in_block` is true; it is what the group write back stage stores
    to the cache.
  """
    pos = kv_len - 1
    page_in_seq = _div(pos, dims.page_size)
    is_in_block = _div(page_in_seq, dims.pages_per_kv_block) == blk
    page_in_block = _mod(page_in_seq, dims.pages_per_kv_block)
    row = _mod(pos, dims.page_size)
    starts = (0, page_in_block, row, 0)
    update = new_token.reshape(dims.num_kv_heads, 1, 1, dims.head_dim)
    existing = jax.lax.dynamic_slice_p.bind(block, *starts, slice_sizes=update.shape)
    update = jnp.where(is_in_block, update, existing)
    block = jax.lax.dynamic_update_slice_p.bind(block, update, *starts)
    block = _jax_k_with_layout(block, major_to_minor=_BLOCK_MAJOR_TO_MINOR, tiling=_BLOCK_TILING)
    if dims.use_scatter_kv_cache_update:
        return (block, None, is_in_block)
    group_row = row - _mod(row, KV_SCATTER_GROUP_SIZE)
    group = jax.lax.dynamic_slice_p.bind(block, 0, page_in_block, group_row, 0, slice_sizes=(dims.num_kv_heads, 1, KV_SCATTER_GROUP_SIZE, dims.head_dim)).reshape(dims.num_kv_heads, KV_SCATTER_GROUP_SIZE, dims.head_dim)
    return (block, group, is_in_block)

def _attention_stage(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, dims: Any) -> Any:
    """Stage 1: attention over the (not yet updated) cache plus the new token.

  Args:
    q: Query tokens `[T, HQ, D]`.
    k: New key tokens `[T, H, D]`.
    v: New value tokens `[T, H, D]`.
    kv_cache: Head major KV cache `[2 * H, P, PS, D]`.
    kv_lens: Sequence KV lengths `[S]`.
    page_indices: Flat page index table `[S * pages_per_seq]`.
    dims: Static RPA decode dimensions.

  Returns:
    (outputs, groups): the attention output and, for the group write back
    (None when `dims.use_scatter_kv_cache_update` is True), the
    [2H, num_seqs * KV_SCATTER_GROUP_SIZE, D] aligned group of every sequence's
    new K/V token, sliced from the spliced blocks.
  """
    h = dims.num_kv_heads
    x = dims.num_q_heads_per_kv_head
    d = dims.head_dim
    s_blk = dims.num_tokens_in_block
    stats_shape = (h, x)

    def qk_softmax_fusion(q_row, k_block, kv_len_vec, blk, m_prev, l_prev):
        with xla_metadata.set_xla_metadata(MUST_FUSE=None, MAXIMAL_FUSE=_jax_k_next_fuid(), FUSE_LIMIT=None, scoped_vmem_limit_kib=None, buffering_level=None, output_window_bounds=None, kernel_window_bounds=None, input_window_bounds=None, integer=None, _xla_tpu_native_bf16=None, xla_disable_while_loop_copies=None, xla_while_loop_async_pipelining_levels=None, xla_pipeline_loop_carried_dus=None, xla_while_loop_async_immediate_revisiting=None, xla_post_fusion_pipelined_loop=None, _xla_disable_loop_instr_hoisting=None, xla_disjoint_read_write_regions=None, slice_sizes=None, ColorToVMEM=None, ColorInputToHBM=None, explicit_layout=None):
            q_seq = q_row.reshape(h, x, d)
            token_pos = blk * s_blk + jnp.arange(s_blk, dtype=jnp.int32)
            s = jnp.matmul(q_seq, jnp.swapaxes(k_block.reshape(h, s_blk, d), -1, -2), precision=None, preferred_element_type=jnp.float32)
            if dims.sm_scale != 1.0:
                s = s * dims.sm_scale
            is_masked = token_pos[None, None, :] >= kv_len_vec.reshape(1, 1, 1)
            s = jnp.where(is_masked, DEFAULT_MASK_VALUE, s)
            m_j = jnp.maximum(_jax_k_max(s, axis=-1), jnp.full(stats_shape, _HALF_MASK, jnp.float32))
            p = jnp.exp(s - m_j[..., None])
            l_j = _jax_k_sum(p, axis=-1)
            m_new = jnp.maximum(m_prev, m_j)
            alpha = jnp.exp(m_prev - m_new)
            beta = jnp.exp(m_j - m_new)
            l_new = l_prev * alpha + l_j * beta
            return (p, alpha, beta, m_new, l_new)

    @functools.partial(xla_metadata.xla_metadata_call, output_window_bounds=f'{h},1,{d // 128}', kernel_window_bounds=f'{h},{s_blk // 8},{d // 128}')
    def pv_fusion(p, v_block, acc_prev, alpha, beta):
        with xla_metadata.set_xla_metadata(MUST_FUSE=None, MAXIMAL_FUSE=_jax_k_next_fuid(), FUSE_LIMIT=None, scoped_vmem_limit_kib=None, buffering_level=None, output_window_bounds=None, kernel_window_bounds=None, input_window_bounds=None, integer=None, _xla_tpu_native_bf16=None, xla_disable_while_loop_copies=None, xla_while_loop_async_pipelining_levels=None, xla_pipeline_loop_carried_dus=None, xla_while_loop_async_immediate_revisiting=None, xla_post_fusion_pipelined_loop=None, _xla_disable_loop_instr_hoisting=None, xla_disjoint_read_write_regions=None, slice_sizes=None, ColorToVMEM=None, ColorInputToHBM=None, explicit_layout=None):
            pv = jnp.matmul(p, v_block.reshape(h, s_blk, d), precision=None, preferred_element_type=jnp.float32)
            return acc_prev * alpha[..., None] + pv * beta[..., None]
    kv_lens_col = _to_vmem(kv_lens.reshape(dims.num_seqs, 1))

    def step(seq_offset, tables, coords, carry):
        page_indices, kv_lens, kv_lens_col = tables
        local_seq, blk = coords
        seq = local_seq + seq_offset
        chunk_outputs, chunk_groups, m_carry, l_carry, acc_carry = carry
        q_start = seq
        kv_len = _to_smem(_read_scalar(kv_lens, seq))
        is_first_block = blk == 0
        m_prev = jnp.where(is_first_block, jnp.full(stats_shape, DEFAULT_MASK_VALUE, jnp.float32), m_carry)
        l_prev = jnp.where(is_first_block, jnp.zeros(stats_shape, jnp.float32), l_carry)
        acc_prev = jnp.where(is_first_block, jnp.zeros((h, x, d), jnp.float32), acc_carry)
        q_row = _jax_k_block_slice(q, (jnp.asarray(q_start, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)), (1, dims.num_q_heads, d))
        k_new = _jax_k_block_slice(k, (jnp.asarray(q_start, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)), (1, h, d))
        v_new = _jax_k_block_slice(v, (jnp.asarray(q_start, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)), (1, h, d))
        pages = _read_block_pages(page_indices, seq, blk, dims)
        k_block, k_group, is_in_block = _insert_new_token(_gather_kv_block(kv_cache, pages, 0, dims), k_new, kv_len, blk, dims)
        v_block, v_group, _ = _insert_new_token(_gather_kv_block(kv_cache, pages, h, dims), v_new, kv_len, blk, dims)
        if k_group is not None and v_group is not None:
            group_start = (0, local_seq * KV_SCATTER_GROUP_SIZE, 0)
            kv_group = jnp.concatenate([k_group, v_group], axis=0)
            if dims.num_kv_blocks > 1:
                kv_group = jnp.where(is_in_block, kv_group, jax.lax.dynamic_slice_p.bind(chunk_groups, *group_start, slice_sizes=kv_group.shape))
            chunk_groups = jax.lax.dynamic_update_slice_p.bind(chunk_groups, kv_group, *group_start)
        kv_len_vec = _to_vmem(jax.lax.dynamic_slice_p.bind(kv_lens_col, seq, 0, slice_sizes=(1, 1)))
        p, alpha, beta, m_new, l_new = qk_softmax_fusion(q_row, k_block, kv_len_vec, blk, m_prev, l_prev)
        acc_new = pv_fusion(p, v_block, acc_prev, alpha, beta)
        if s_blk > _FUSED_OUTPUT_UPDATE_MAX_TOKENS or dims.use_scatter_kv_cache_update:
            acc_new = _to_vmem(acc_new)
        l_safe = jnp.maximum(l_new, jnp.full(stats_shape, 1e-30, jnp.float32))
        o = (acc_new / l_safe[..., None]).reshape(1, dims.num_q_heads, d)
        chunk_outputs = _jax_k_block_update(chunk_outputs, o.astype(chunk_outputs.dtype), (local_seq, 0, 0))
        return (chunk_outputs, chunk_groups, m_new, l_new, acc_new)
    stats_init = (jnp.full(stats_shape, DEFAULT_MASK_VALUE, jnp.float32), jnp.zeros(stats_shape, jnp.float32), jnp.zeros((h, x, d), jnp.float32))
    seqs_per_pipeline = max(1, _MAX_STEPS_PER_PIPELINE // dims.num_kv_blocks)
    outputs_chunks = []
    groups_chunks = []
    for chunk, seq_offset in enumerate(range(0, dims.num_seqs, seqs_per_pipeline)):
        num_chunk_seqs = min(seqs_per_pipeline, dims.num_seqs - seq_offset)
        if dims.use_scatter_kv_cache_update:
            chunk_groups_init = None
        else:
            chunk_groups_init = jnp.full((2 * h, num_chunk_seqs * KV_SCATTER_GROUP_SIZE, d), chunk, dtype=kv_cache.dtype)
        chunk_init = (jnp.full((num_chunk_seqs, dims.num_q_heads, d), chunk, dtype=q.dtype), chunk_groups_init)
        if outputs_chunks:
            (outputs_chunks[-1], groups_chunks[-1]), chunk_init = jax.lax.optimization_barrier(((outputs_chunks[-1], groups_chunks[-1]), chunk_init))
        len_tables = (kv_lens, kv_lens_col)
        if chunk >= _CHUNK_TABLE_LAG:
            lag = chunk - _CHUNK_TABLE_LAG
            (outputs_chunks[lag], groups_chunks[lag]), len_tables = jax.lax.optimization_barrier(((outputs_chunks[lag], groups_chunks[lag]), len_tables))
        chunk_outputs, chunk_groups, _, _, _ = _jax_k_pipeline(grid=(num_chunk_seqs, dims.num_kv_blocks), init=(*chunk_init, *stats_init), body=functools.partial(step, seq_offset, (page_indices, *len_tables)), buffering_level=1, boundary_mode='peel', has_dus=True)
        outputs_chunks.append(chunk_outputs)
        groups_chunks.append(chunk_groups)
    outputs = jnp.concatenate(outputs_chunks, axis=0)
    num_pad_tokens = q.shape[0] - dims.num_seqs
    if num_pad_tokens:
        outputs = jnp.pad(outputs, ((0, num_pad_tokens), (0, 0), (0, 0)))
    groups = None if dims.use_scatter_kv_cache_update else jnp.concatenate(groups_chunks, axis=1)
    return (outputs, groups)

def _write_back_stage(kv_cache: Any, k: Any, v: Any, kv_lens: Any, page_indices: Any, groups: Any, dims: Any) -> Any:
    """Stage 2: writes every sequence's new K/V token into the cache.

  Both modes use one normal synchronous XLA scatter fusion
  (`.at[...].set(..., mode="drop")`) on the cache viewed as
  [2H * P * PS, D] rows. When `dims.use_scatter_kv_cache_update` is True
  (default), it writes the new K/V tokens. Otherwise it writes the aligned
  groups of KV_SCATTER_GROUP_SIZE tokens around each new token, which stage 1
  slices out of the spliced K/V blocks already in VMEM, so this stage never
  reads the cache. (This mode used to write the groups with one
  `async_scatter` custom call, which no longer compiles with the current XLA.)
  Two tokens in the same group would race, which cannot happen in decode (one
  token per sequence, on different pages).

  Inactive slots (kv_len 0) get out of range row indices, which mode="drop"
  skips; otherwise pos = -1 would land on a live page.

  Args:
    kv_cache: Head major cache [2H, P, PS, D].
    k: New key tokens [T, H, D].
    v: New value tokens [T, H, D].
    kv_lens: KV length of every sequence, including the new token.
    page_indices: Cache page ids of every sequence, pages_per_seq per sequence.
    groups: [2H, num_seqs * KV_SCATTER_GROUP_SIZE, D] spliced groups from stage
      1, sequence `s` at rows [s * group, (s + 1) * group), or None when
      `dims.use_scatter_kv_cache_update` is True.
    dims: Problem dimensions.

  Returns:
    The updated cache.
  """
    h2 = 2 * dims.num_kv_heads
    d = dims.head_dim
    ps = dims.page_size
    num_pages = kv_cache.shape[1]
    head_rows = num_pages * ps
    out_of_range_row = kv_cache.shape[0] * head_rows
    pos = _to_vmem(kv_lens) - 1
    seq_page_starts = jnp.arange(dims.num_seqs, dtype=jnp.int32) * dims.pages_per_seq
    pages = _to_vmem(page_indices)[seq_page_starts + _div(pos, ps)]
    token_flat_idx = pages * ps + _mod(pos, ps)
    head_offsets = jnp.arange(h2, dtype=jnp.int32) * head_rows
    if dims.use_scatter_kv_cache_update:
        token_flat_idx = jnp.where(pos >= 0, token_flat_idx, out_of_range_row)
        flat_indices = (token_flat_idx[:, None] + head_offsets[None, :]).reshape(-1)
        updates = jnp.concatenate([k[:dims.num_seqs], v[:dims.num_seqs]], axis=1).reshape(-1, d)
    else:
        assert groups is not None
        group = KV_SCATTER_GROUP_SIZE
        group_start = token_flat_idx - _mod(pos, group)
        group_start = jnp.where(pos >= 0, group_start, out_of_range_row)
        group_rows = group_start[:, None] + jnp.arange(group, dtype=jnp.int32)
        flat_indices = (group_rows[:, :, None] + head_offsets[None, None, :]).reshape(-1)
        updates = groups.reshape(h2, dims.num_seqs, group, d).transpose(1, 2, 0, 3).reshape(-1, d)
    return kv_cache.reshape(-1, d).at[flat_indices, :].set(updates, mode='drop').reshape(kv_cache.shape)

def rpa_v3_head_major_jax_k(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, max_kv_len: int, pages_per_kv_block: int, use_scatter_kv_cache_update: Any=True, sm_scale: Any=1.0) -> Any:
    """Decode only head major RPA v3.

  Input contract: every page table entry, including the unused ones past a
  sequence's last page, must be a valid page id (the gathers run without a
  bounds check); pointing them all at one page makes the gathers slower, so
  prefer distinct pages. Cache slots past each kv_len must hold finite values
  (V is not masked). kv_len 0 marks an inactive slot (no cache write, zero
  output row).

  Compiling: the kernel needs the per compile XLA options of
  `configs.compiler_options(max_kv_len)` (explicit MSA prefetching, full while
  loop unrolling, scoped VMEM limit) and the process flags in the BUILD file's
  `_RPA_DECODE_XLA_ARGS`; without explicit prefetching, the VMEM coloring
  hints fail to compile. `compile_rpa_v3_head_major_jax_k` applies the
  options.

  Args:
    q: Query tokens.
    k: New key tokens.
    v: New value tokens.
    kv_cache: Head major cache [num_kv_heads_x2, total_num_pages, page_size,
      head_dim]. Heads [0, H) hold K and heads [H, 2H) hold V.
    kv_lens: KV length of every sequence, including the new token.
    page_indices: Cache page ids of every sequence, pages_per_seq per sequence.
    cu_q_lens: Cumulative query lengths. Unused: in decode, sequence s owns
      token s.
    max_kv_len: Static upper bound on kv_lens.
    pages_per_kv_block: Static number of pages processed per pipeline step.
    use_scatter_kv_cache_update: When True (default), the write back scatters
      the new K/V tokens. When False, it scatters the aligned token groups
      spliced in stage 1. Both use a normal synchronous scatter fusion; the
      group mode used to use an `async_scatter` custom call, which no longer
      compiles with the current XLA. The token mode is faster on every benchmark
      shape.
    sm_scale: Static softmax scale applied to the QK logits.

  Returns:
    (outputs [T, HQ, D], updated kv_cache).
  """
    del cu_q_lens
    if v.shape != k.shape:
        raise ValueError(f'v shape {v.shape} must match k shape {k.shape}.')
    dims = make_rpa_dims(q, k, kv_cache, page_indices, num_seqs=kv_lens.shape[0], max_kv_len=max_kv_len, pages_per_kv_block=pages_per_kv_block, use_scatter_kv_cache_update=use_scatter_kv_cache_update, sm_scale=sm_scale)
    outputs, groups = _attention_stage(q, k, v, kv_cache, kv_lens, page_indices, dims)
    kv_cache = _write_back_stage(kv_cache, k, v, kv_lens, page_indices, groups, dims)
    return (outputs, kv_cache)
rpa_decode_jax_k = rpa_v3_head_major_jax_k
_STATIC_ARGNAMES = ('max_kv_len', 'pages_per_kv_block', 'use_scatter_kv_cache_update', 'sm_scale')
_jax_k_jit = jax.jit(rpa_v3_head_major_jax_k, static_argnames=_STATIC_ARGNAMES, donate_argnames=('kv_cache',))
_exe_cache: dict[Any, Any] = {}

def compile_rpa_v3_head_major_jax_k(inputs: Any, kv_cache: Any, *, use_scatter_kv_cache_update: Any=True) -> Any:
    """Compiles `rpa_v3_head_major_jax_k` once per config with its XLA options."""
    config = inputs.config
    args = (inputs.q, inputs.k, inputs.v, kv_cache, inputs.kv_lens, inputs.page_indices, inputs.cu_q_lens)
    arg_signature = tuple(((a.shape, a.dtype) for a in args))
    cache_key = (config, use_scatter_kv_cache_update, arg_signature)
    if cache_key not in _exe_cache:
        lowered = _jax_k_jit.lower(*args, max_kv_len=config.kv_len, pages_per_kv_block=config.pages_per_kv_block, use_scatter_kv_cache_update=use_scatter_kv_cache_update, sm_scale=config.sm_scale)
        _exe_cache[cache_key] = lowered.compile(compiler_options=config.compiler_options)
    return _exe_cache[cache_key]

def run_rpa_v3_head_major_jax_k(inputs: Any, kv_cache: Any, *, use_scatter_kv_cache_update: Any=True) -> Any:
    """Runs the jax_k head major RPA v3 decode kernel, donating `kv_cache`."""
    exe = compile_rpa_v3_head_major_jax_k(inputs, kv_cache, use_scatter_kv_cache_update=use_scatter_kv_cache_update)
    return exe(inputs.q, inputs.k, inputs.v, kv_cache, inputs.kv_lens, inputs.page_indices, inputs.cu_q_lens)
run_jax_k = run_rpa_v3_head_major_jax_k
