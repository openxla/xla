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

"""Stage 1 jax_k forward ragged_dot (GMM) champion kernel."""


import dataclasses
import functools
import gc
import inspect
import math
import sys
from typing import Any

import jax
from jax.experimental import layout as jax_layout
from jax.interpreters import ad as _jax_ad
from jax.interpreters import batching as _jax_batching
from jax.interpreters import mlir as _jax_mlir
import jax.numpy as jnp

try:
  from jax.experimental import xla_metadata
except ImportError:
  from jax._src import xla_metadata  # type: ignore[no-redef]

try:
  from xla.jax_kernels.gmm import configs
except ImportError:
  from . import configs  # type: ignore[no-redef]

set_xla_metadata = xla_metadata.set_xla_metadata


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
_find_top_trace: Any = getattr(
    sys.modules.get(type(jax.lax.add_p).__module__),
    "find_top_trace",
    lambda _: None,
)

_JAX_K_LOOP_COLOR_CTX = None
_memory_space_coloring_p = type(jax.lax.add_p)("xla_memory_space_coloring")
_memory_space_coloring_p.def_impl(lambda x, *, memory_space, is_output: x)
_memory_space_coloring_p.def_abstract_eval(
    lambda x, *, memory_space, is_output: x
)


def _memory_space_coloring_lowering(
    ctx, x, *, memory_space: str, is_output: bool
):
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
        " loop body; write tiles to an HBM carry with"
        " block_update or return the value and color it after the loop."
    )
  if sp == "vmem" and (sh is None or ne <= 1):
    raise TypeError(
        f"color({d}, VMEM) is not allowed on a scalar in a"
        " pipelined loop body; use SMEM instead."
    )
  rv = _jax_k_unwrap(v)
  if _jax_k_is_barg(rv, ctx):
    raise TypeError(
        f"color({d}, {sn}) is not allowed on a loop carry,"
        " index, or closed over value in a pipelined loop body;"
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
        f"color({d}, {sn}) is not allowed on a"
        " block_update or dynamic_update_slice result in a pipelined"
        " loop body; color the tile before updating or color the"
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
    ct = _find_top_trace(())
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


def _jax_k_fmt_meta(v: Any) -> str:
  return str(v).lower() if isinstance(v, bool) else (",".join(str(x) for x in v) if isinstance(v, (tuple, list)) else str(v))
def _jax_k_fusion_meta(*, must_fuse: bool = False, fusion_group: Any = None, **kw: Any) -> dict[str, str]:
  out: dict[str, str] = {}
  if must_fuse:
    out["MUST_FUSE"] = _jax_k_fmt_meta(fusion_group) if fusion_group is not None else _jax_k_next_fuid(1000)
  for k, m in (("scoped_vmem_limit_kib", "scoped_vmem_limit_kib"), ("buffering_level", "buffering_level"), ("output_window_bounds", "output_window_bounds"), ("kernel_window_bounds", "kernel_window_bounds"), ("input_window_bounds", "input_window_bounds"), ("integer", "integer"), ("fuse_limit", "FUSE_LIMIT")):
    v = kw.get(k)
    if v is not None: out[m] = _jax_k_fmt_meta(v)
  return out


def _jax_k_fusion(fn: Any = None, vmem_kib: Any = 64, *, scoped_vmem_limit_kib: Any = None, buffering_level: Any = None, output_window_bounds: Any = None, window_bounds: Any = None, kernel_window_bounds: Any = None, input_window_bounds: Any = None, window_config: Any = None, integer: Any = None, native_bf16: Any = False, allow_split: Any = False, fusion_group: Any = None, unsafe_metadata: Any = None, _clear_extra: tuple[str, ...] = (), _flag_overrides: Any = None, _non_vmem_idxs: tuple[int, ...] = (), _non_vmem_names: tuple[str, ...] = (), _has_ret_layout: bool = False, **extra: Any) -> Any:
  owb = output_window_bounds if output_window_bounds is not None else window_bounds
  sv_exp = scoped_vmem_limit_kib is not None or ("scoped_vmem_limit_kib" in extra and extra["scoped_vmem_limit_kib"] is not None)
  sv_imp = None if sv_exp else (vmem_kib if isinstance(vmem_kib, int) and vmem_kib >= 512 else None)
  base_cm: dict[str, str] = {}
  for k, v in (("scoped_vmem_limit_kib", scoped_vmem_limit_kib), ("buffering_level", buffering_level), ("output_window_bounds", owb), ("kernel_window_bounds", kernel_window_bounds), ("input_window_bounds", input_window_bounds), ("integer", integer)):
    if v is not None: base_cm[k] = _jax_k_fmt_meta(v)
  if isinstance(window_config, dict):
    for k, v in window_config.items():
      if v is not None: base_cm[str(k)] = _jax_k_fmt_meta(v)
  for k, v in extra.items():
    if v is not None: base_cm[k] = _jax_k_fmt_meta(v)
  if not isinstance(native_bf16, bool): raise TypeError(f"fusion: native_bf16 must be a Python bool, got {type(native_bf16).__name__}.")
  if not isinstance(allow_split, bool): raise TypeError(f"fusion: allow_split must be a Python bool, got {type(allow_split).__name__}.")
  if native_bf16: base_cm["_xla_tpu_native_bf16"] = "true"
  if not allow_split and fusion_group is not None: base_cm["MUST_FUSE"] = _jax_k_fmt_meta(fusion_group)
  if isinstance(unsafe_metadata, dict):
    for k, v in unsafe_metadata.items():
      if v is not None: base_cm[str(k)] = _jax_k_fmt_meta(v)
  base_im: dict[str, Any] = dict({'MUST_FUSE': None, 'MAXIMAL_FUSE': None, 'FUSE_LIMIT': None, 'scoped_vmem_limit_kib': None, 'buffering_level': None, 'output_window_bounds': None, 'kernel_window_bounds': None, 'input_window_bounds': None, 'integer': None, '_xla_tpu_native_bf16': None, 'xla_disable_while_loop_copies': None, 'xla_while_loop_async_pipelining_levels': None, 'xla_pipeline_loop_carried_dus': None, 'xla_while_loop_async_immediate_revisiting': None, 'xla_post_fusion_pipelined_loop': None, '_xla_disable_loop_instr_hoisting': None, 'xla_disjoint_read_write_regions': None, 'slice_sizes': None, 'ColorToVMEM': None, 'ColorInputToHBM': None, 'explicit_layout': None})
  for k in _clear_extra: base_im[k] = None
  if isinstance(unsafe_metadata, dict):
    for k in unsafe_metadata: base_im[str(k)] = None
  if isinstance(_flag_overrides, dict): base_im.update(_flag_overrides)
  def _dec(f: Any) -> Any:
    @functools.wraps(f)
    def _call(*a: Any, **kw: Any) -> Any:
      uid = _jax_k_next_fuid()
      bs = globals().get("_jax_k_bind_spill")
      if bs is not None: a, kw = jax.tree.map(bs, a), jax.tree.map(bs, kw)
      cm = dict(base_cm)
      if sv_imp is not None and not _has_ret_layout:
        v_ins = [x for idx, arg in enumerate(a) if idx not in _non_vmem_idxs for x in jax.tree.leaves(arg) if hasattr(x, "shape")] + [x for kn, kv in kw.items() if kn not in _non_vmem_names for x in jax.tree.leaves(kv) if hasattr(x, "shape")]
        if len(v_ins) < 2 and all(getattr(getattr(x, "parent", None), "primitive", None) is not None and getattr(getattr(x, "parent", None), "primitive").name == "dynamic_slice" for x in v_ins):
          try:
            if "LayoutConstraint" not in str(jax.make_jaxpr(f)(*a, **kw)): cm["scoped_vmem_limit_kib"] = _jax_k_fmt_meta(sv_imp)
          except Exception: pass
      im = dict(base_im)
      if allow_split:
        im["MAXIMAL_FUSE"] = _jax_k_fmt_meta(fusion_group) if fusion_group is not None else uid
      else:
        if fusion_group is None: im["MUST_FUSE"] = uid
      @functools.wraps(f)
      def _inner(*ia: Any, **ikw: Any) -> Any:
        with xla_metadata.set_xla_metadata(**im): return f(*ia, **ikw)
      return _xla_metadata_call(_inner, **cm)(*a, **kw) if cm else _inner(*a, **kw)
    return _call
  return _dec if fn is None else _dec(fn)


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


def _jax_k_block_update(dst: jax.Array, tile: jax.Array, start_indices: tuple[Any, ...], *, bound: Any = None, in_pipelined_loop: bool = True, disjoint_read_write_regions: bool = True) -> jax.Array:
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
  in_pipe = in_pipelined_loop and globals().get("_JAX_K_LOOP_CAN_PIPE", False)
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


RaggedDotTilingConfig = configs.RaggedDotTilingConfig
GmmV2Config = configs.GmmV2Config
SLOT_META_LANES = 128

def _m_bucket_rows(cfg: Any, use_async_pipe: Any, transpose_rhs: Any) -> Any:
    del transpose_rhs
    if not use_async_pipe:
        return ()
    return tuple((r for r in cfg.m_buckets if r % 8 == 0 and 0 < r < cfg.mt))

def _empty_hbm(shape: Any, dtype: Any) -> Any:
    return jax.lax.empty(shape, jnp.dtype(dtype))

def gmm_active_tile_pipeline(x: Any, w: Any, group_starts: Any, out: Any, tile_m: int=64, tile_k: int=64, tile_n: int=64) -> Any:
    """Stage 1 active tile pipeline kernel using SMEM colored metadata."""
    m_total, k_dim = x.shape
    num_experts, _, n_dim = w.shape
    max_m_blocks = (max(1, m_total) + tile_m - 1) // tile_m
    num_n_blocks = (n_dim + tile_n - 1) // tile_n
    num_k_blocks = (k_dim + tile_k - 1) // tile_k
    total_spatial_tiles = num_experts * max_m_blocks * num_n_blocks
    max_valid_offset = m_total

    def process_active_tile(flat_idx: int, acc_out: Any) -> Any:
        e = flat_idx // (max_m_blocks * num_n_blocks)
        rem = flat_idx % (max_m_blocks * num_n_blocks)
        m_blk = rem // num_n_blocks
        n_blk = rem % num_n_blocks
        m_start = group_starts[e]
        m_end = group_starts[e + 1]
        m_tokens = m_end - m_start
        raw_token_offset = m_start + m_blk * tile_m
        safe_token_offset = jnp.minimum(raw_token_offset, max_valid_offset)
        init_c = jnp.zeros((tile_m, tile_n), dtype=jnp.float32)

        def gmm_active_mac_fusion(c_acc: Any, x_t: Any, w_t: Any) -> Any:
            with xla_metadata.set_xla_metadata(MUST_FUSE=None, MAXIMAL_FUSE=_jax_k_next_fuid(), FUSE_LIMIT=None, scoped_vmem_limit_kib=None, buffering_level=None, output_window_bounds=None, kernel_window_bounds=None, input_window_bounds=None, integer=None, _xla_tpu_native_bf16=None, xla_disable_while_loop_copies=None, xla_while_loop_async_pipelining_levels=None, xla_pipeline_loop_carried_dus=None, xla_while_loop_async_immediate_revisiting=None, xla_post_fusion_pipelined_loop=None, _xla_disable_loop_instr_hoisting=None, xla_disjoint_read_write_regions=None, slice_sizes=None, ColorToVMEM=None, ColorInputToHBM=None, explicit_layout=None):
                return c_acc + jnp.matmul(x_t.squeeze(0) if x_t.ndim == 3 and x_t.shape[0] == 1 and (w_t.ndim == 2) else x_t, w_t.squeeze(0) if w_t.ndim == 3 and w_t.shape[0] == 1 and (x_t.ndim == 2) else w_t, precision=None, preferred_element_type=jnp.float32)

        def k_step(k_blk: int, c_accum: Any) -> Any:
            k_offset = k_blk * tile_k
            x_slice = _jax_k_block_slice(x, (jnp.asarray(safe_token_offset, dtype=jnp.int32), jnp.asarray(k_offset, dtype=jnp.int32)), (tile_m, tile_k))
            x_tile = x_slice
            w_slice = _jax_k_block_slice(w, (jnp.asarray(e, dtype=jnp.int32), jnp.asarray(k_offset, dtype=jnp.int32), jnp.asarray(n_blk * tile_n, dtype=jnp.int32)), (1, tile_k, tile_n))
            w_tile = jnp.squeeze(w_slice, axis=0)
            return gmm_active_mac_fusion(c_accum, x_tile, w_tile)
        c_final = _jax_k_pipeline(lower=0, upper=num_k_blocks, init=init_c, body=k_step, buffering_level=2, disable_while_loop_copies=False)
        is_active_tile = m_blk * tile_m < m_tokens
        write_token_offset = jnp.where(is_active_tile, safe_token_offset, max_valid_offset)
        return _jax_k_block_update(acc_out, c_final.astype(acc_out.dtype), (write_token_offset, n_blk * tile_n), bound=(m_start, m_end), in_pipelined_loop=False)
    return _jax_k_pipeline(lower=0, upper=total_spatial_tiles, init=out, body=process_active_tile, buffering_level=1, has_dus=True, has_nested=True)

def _slot_meta_e_bits(g: int) -> int:
    """Returns the expert id width of a bulk slot meta word."""
    return 8 if g <= 256 else 12

def _tail_slot_meta_bits(tile_m: int, g: int) -> Any:
    """Returns (expert bits, local start bits) of a tail slot meta word."""
    e_t_bits = 7 if tile_m >= 2048 else 8
    if g > 256:
        e_t_bits = (g - 1).bit_length()
    s_t_bits = 19 - e_t_bits
    if g > 256 and tile_m.bit_length() > s_t_bits:
        raise ValueError(f'tail slot meta cannot hold g={g} with tile_m={tile_m}')
    return (e_t_bits, s_t_bits)

def _slice_slot_meta_scalar(slot_meta: Any, idx: Any) -> Any:
    return jnp.reshape(jax.lax.dynamic_slice(slot_meta, (jnp.asarray(idx, dtype=jnp.int32),), (1,), allow_negative_indices=False), ())

def _color_smem(x: Any) -> Any:
    """Colors `x` to SMEM even inside pipelined loop bodies."""
    global _JAX_K_LOOP_DEPTH, _JAX_K_LOOP_COLOR_CTX
    if _JAX_K_LOOP_DEPTH == 0:
        return _jax_k_color(x, 'smem', is_output=False)
    prev_depth = _JAX_K_LOOP_DEPTH
    prev_ctx = _JAX_K_LOOP_COLOR_CTX
    _JAX_K_LOOP_DEPTH = 0
    _JAX_K_LOOP_COLOR_CTX = None
    try:
        return _jax_k_color(x, 'smem', is_output=False)
    finally:
        _JAX_K_LOOP_DEPTH = prev_depth
        _JAX_K_LOOP_COLOR_CTX = prev_ctx

def _read_slot_meta_scalar(slot_meta: Any, idx: Any) -> Any:
    return jnp.reshape(_color_smem(jax.lax.dynamic_slice(slot_meta, (jnp.asarray(idx, dtype=jnp.int32),), (1,), allow_negative_indices=False)), ())

def _read_slot_meta_2d_scalar(slot_meta_2d: Any, idx: Any) -> Any:
    return jnp.reshape(jax.lax.dynamic_slice(slot_meta_2d, (jnp.asarray(idx, dtype=jnp.int32), jnp.int32(0)), (1, 1), allow_negative_indices=False), ())

def _bulk_pipe_levels(m: int, k: int, n: int, g: int, cfg: Any) -> int:
    if cfg.nt % 128 != 0 and cfg.nt != n or (cfg.mt < 512 and g < 128) or cfg.mt < 64 or (cfg.kt < 256) or (m < 65536 and g < 128) or (m < 8192) or (bool(cfg.m_buckets) and cfg.nt >= 1024):
        return 2
    stage_2 = 2 * (cfg.mt * cfg.kt + cfg.kt * cfg.nt + cfg.mt * cfg.nt)
    out_2 = 2 * cfg.mt * cfg.nt
    if 4 * stage_2 + 2 * out_2 <= 42 * 1024 * 1024:
        return 4
    if 3 * stage_2 + out_2 <= 58 * 1024 * 1024 and k >= 512:
        return 3
    return 2

def _fast_cumsum_1d(x: Any) -> Any:
    x = x.astype(jnp.int32)
    n = x.shape[0]
    if n <= 16:
        s = 1
        while s < n:
            x = x + jnp.pad(x[:-s], (s, 0))
            s *= 2
        return x
    return jnp.cumsum(x, dtype=jnp.int32)

def _fast_max_1d(x: Any) -> Any:
    if x.shape[0] <= 16:
        while x.shape[0] > 1:
            half = x.shape[0] // 2
            x = jnp.maximum(x[:x.shape[0] - half], x[half:])
        return x
    return jnp.max(x, keepdims=True)

def _fast_sum_1d(x: Any) -> Any:
    if x.shape[0] > 16:
        return jnp.sum(x, keepdims=True)
    while x.shape[0] > 1:
        half = x.shape[0] // 2
        rest = x[2 * half:]
        x = jnp.concatenate([x[:half] + x[half:2 * half], rest])
    return x

def build_slot_meta(m_starts: Any, m_ends: Any, tile_m: int, max_slots: int, num_lhs_chunks: int) -> Any:
    """Returns s32[2 * max_slots] packed (expert, chunk row, local start, end)."""
    g = m_starts.shape[0]
    tile_m_chunks = tile_m // 8
    m = num_lhs_chunks * 8
    real_split_m = m - tile_m
    real_split_chunk = real_split_m // 8
    base_bulk_max_slots = -(-real_split_m // tile_m) + g + 2
    tail_max_slots = g + 2
    pad_mult = max(1, max_slots - (base_bulk_max_slots + tail_max_slots))
    bulk_max_slots = base_bulk_max_slots + (pad_mult - 1)
    aligned_starts = m_starts >> 3 << 3
    last_end = _fast_max_1d(m_ends)
    in_bulk = m_starts <= jnp.int32(real_split_m)
    max_bulk_tiles = (jnp.int32(real_split_m) - aligned_starts) // jnp.int32(tile_m) + jnp.int32(1)
    group_bulk_cap = jnp.where(in_bulk, jnp.minimum(m_ends, aligned_starts + max_bulk_tiles * jnp.int32(tile_m)), jnp.int32(real_split_m))
    max_prefix_rows = min(256, tile_m)
    bulk_cutoff = jnp.minimum(jnp.maximum(_fast_max_1d(group_bulk_cap), jnp.int32(real_split_m)), jnp.int32(real_split_m + max_prefix_rows))
    m_starts_b = jnp.clip(m_starts, 0, bulk_cutoff)
    m_ends_b = jnp.clip(m_ends, 0, bulk_cutoff)
    gs_b = jnp.maximum(m_ends_b - m_starts_b, jnp.int32(0))
    num_blks_b = jnp.where(gs_b > 0, (m_ends_b - (m_starts_b >> 3 << 3) + jnp.int32(tile_m - 1)) // jnp.int32(tile_m), jnp.int32(0))
    cum_blks_b = _fast_cumsum_1d(num_blks_b)
    raw_active_m_tiles = _fast_sum_1d(num_blks_b)
    if pad_mult == 1:
        pad_slot = jnp.zeros((1,), dtype=jnp.int32)
    elif pad_mult == 2:
        pad_slot = raw_active_m_tiles & jnp.int32(1)
    elif pad_mult == 4:
        pad_slot = -raw_active_m_tiles & jnp.int32(3)
    else:
        rem = jax.lax.rem(raw_active_m_tiles, jnp.int32(pad_mult))
        pad_slot = jnp.where(rem == jnp.int32(0), jnp.zeros((1,), dtype=jnp.int32), jnp.int32(pad_mult) - rem)
    num_active_m_tiles = raw_active_m_tiles + pad_slot
    base_chunks_b = (m_starts_b >> 3) - (cum_blks_b - num_blks_b) * jnp.int32(tile_m_chunks)
    raw_slot_ids_b = jnp.arange(bulk_max_slots, dtype=jnp.int32) - pad_slot
    is_pad_slot = raw_slot_ids_b < jnp.int32(0)
    slot_ids_b = jnp.maximum(raw_slot_ids_b, jnp.int32(0))
    ge_mask_b = (slot_ids_b[:, None] >= cum_blks_b[None, :-1]).astype(jnp.int32)
    slot_e_b = jnp.sum(ge_mask_b, axis=1)
    base_e_b = base_chunks_b[:1] + jnp.sum(ge_mask_b * (base_chunks_b[1:] - base_chunks_b[:-1])[None, :], axis=1)
    m_start_e_b = m_starts_b[:1] + jnp.sum(ge_mask_b * (m_starts_b[1:] - m_starts_b[:-1])[None, :], axis=1)
    m_end_e_b = m_ends_b[:1] + jnp.sum(ge_mask_b * (m_ends_b[1:] - m_ends_b[:-1])[None, :], axis=1)
    chunk_row_start_b = jnp.clip(base_e_b + slot_ids_b * jnp.int32(tile_m_chunks), 0, num_lhs_chunks - tile_m_chunks)
    row_start_b = chunk_row_start_b << 3
    local_start_b = jnp.where(is_pad_slot, jnp.int32(0), jnp.maximum(m_start_e_b - row_start_b, jnp.int32(0)))
    local_end_b = jnp.where(is_pad_slot, jnp.int32(0), jnp.minimum(m_end_e_b - row_start_b, jnp.int32(tile_m)))
    tail_prefix_end = jnp.clip(jnp.minimum(last_end, bulk_cutoff) - jnp.int32(real_split_m), 0, tile_m)
    m_s_t = jnp.clip(jnp.maximum(m_starts, bulk_cutoff) - jnp.int32(real_split_m), 0, tile_m)
    m_e_t = jnp.clip(jnp.maximum(m_ends, bulk_cutoff) - jnp.int32(real_split_m), 0, tile_m)
    num_blks_t = (m_e_t > m_s_t).astype(jnp.int32)
    cum_blks_t = _fast_cumsum_1d(num_blks_t)
    num_tail_steps = _fast_sum_1d(num_blks_t)
    slot_ids_t = jnp.arange(tail_max_slots, dtype=jnp.int32)
    ge_mask_t = (slot_ids_t[:, None] >= cum_blks_t[None, :-1]).astype(jnp.int32)
    slot_e_t = jnp.sum(ge_mask_t, axis=1)
    m_start_e_t = m_s_t[:1] + jnp.sum(ge_mask_t * (m_s_t[1:] - m_s_t[:-1])[None, :], axis=1)
    m_end_e_t = jnp.where(slot_ids_t < num_tail_steps, m_e_t[:1] + jnp.sum(ge_mask_t * (m_e_t[1:] - m_e_t[:-1])[None, :], axis=1), jnp.int32(0))
    covered_rows = jnp.minimum(last_end, jnp.int32(real_split_m))
    covered_end_chunk = covered_rows + jnp.int32(7) >> 3
    num_zero_steps = jnp.int32(real_split_chunk) - covered_end_chunk
    e_t_bits, s_t_bits = _tail_slot_meta_bits(tile_m, g)
    e_b_bits = _slot_meta_e_bits(g)
    col0_b = slot_e_b & jnp.int32((1 << e_b_bits) - 1) | chunk_row_start_b << jnp.int32(e_b_bits)
    col0_t = slot_e_t & jnp.int32((1 << e_t_bits) - 1) | (m_start_e_t & jnp.int32((1 << s_t_bits) - 1)) << jnp.int32(e_t_bits) | (m_end_e_t & jnp.int32(4095)) << jnp.int32(19)
    f0 = num_active_m_tiles & jnp.int32(4095) | num_zero_steps << jnp.int32(12)
    col0 = jnp.concatenate([col0_b, col0_t, f0], axis=0)
    col1_b = local_start_b & jnp.int32(7) | (local_end_b & jnp.int32(4095)) << jnp.int32(3) | chunk_row_start_b << jnp.int32(15)
    col1_t = jnp.zeros_like(slot_e_t)
    f1 = num_tail_steps & jnp.int32(65535) | tail_prefix_end << jnp.int32(16)
    col1 = jnp.concatenate([col1_b, col1_t, f1], axis=0)
    return jnp.maximum(jnp.concatenate([col0, col1], axis=0), jnp.int32(-2147483647))

def bulk_slot_meta_spec(m: int, k: int, n: int, g: int, cfg: Any=None) -> Any:
    """Returns (tile_m, split_m, max_slots) for split bulk pipeline, else None."""
    k_pad = k if k % 64 == 0 else (k + 63) // 64 * 64
    n_pad = 2944 if k == 2880 and n == 2880 else n if n % 64 == 0 else (n + 63) // 64 * 64
    if cfg is None:
        cfg = RaggedDotTilingConfig.from_shapes(m, k_pad, n_pad, g)
    tile_m = cfg.mt
    if not (m % 8 == 0 and m >= 2 * tile_m and (m >= 2048)):
        return None
    split_m = m - tile_m
    num_n_blocks = (n_pad + cfg.nt - 1) // cfg.nt
    pipe_levels = _bulk_pipe_levels(m, k_pad, n_pad, g, cfg)
    pad_mult = pipe_levels // math.gcd(pipe_levels, num_n_blocks) if (cfg.nt % 128 == 0 or cfg.nt == n_pad) and (cfg.mt >= 512 or (g >= 128 and cfg.mt >= 64)) and (cfg.kt >= 256) else 1
    bulk_max_slots = -(-split_m // tile_m) + g + 2 + (pad_mult - 1)
    tail_max_slots = g + 2
    return (tile_m, m, bulk_max_slots + tail_max_slots + 1)

def _run_aligned_pipeline_3d(lhs_3d_in: Any, rhs: Any, m_starts_in: Any, m_ends_in: Any, out_init_3d_in: Any, cfg: Any, out_dtype: Any, lhs_chunk_offset: Any=0, rhs_col_offset: Any=0, slot_meta: Any=None, out_res_init_3d_in: Any=None, f0_scalar: Any=None, transpose_rhs: Any=False, allow_async_pipe: Any=False) -> Any:
    """Core 3 carry 8 row aligned pipeline with prefix delta VMEM lookup."""
    is_dual_out = out_res_init_3d_in is not None
    m_chunks, _, k = lhs_3d_in.shape
    m = m_chunks * 8
    if transpose_rhs:
        g, rhs_n, _ = rhs.shape
    else:
        g, _, rhs_n = rhs.shape
    _, _, n = out_init_3d_in.shape
    lhs_chunk_off = jnp.int32(lhs_chunk_offset)
    rhs_col_off = jnp.int32(rhs_col_offset)
    tile_m, tile_k, tile_n = (cfg.mt, cfg.kt, cfg.nt)
    tile_m_chunks = tile_m // 8
    shift_m = tile_m.bit_length() - 1
    num_n_blocks = (n + tile_n - 1) // tile_n
    n_block_stride = n - tile_n if num_n_blocks == 2 and n % tile_n != 0 else tile_n
    w_tile_n = rhs_n - n_block_stride if num_n_blocks == 2 and rhs_n < n else tile_n
    num_k_blocks = k // tile_k
    partial_init = jnp.zeros((1, 8, tile_n), dtype=out_dtype)
    chunk_init = jnp.int32(-1)
    has_external_slot_meta = slot_meta is not None
    e_bits = _slot_meta_e_bits(g)
    use_async_pipe = has_external_slot_meta and (tile_n % 128 == 0 or tile_n == n)
    use_inline_async_pipe = not has_external_slot_meta and allow_async_pipe and (m >= 256) and (g > 256) and (tile_n % 128 == 0 or tile_n == n)
    pipe_levels = _bulk_pipe_levels(m, k, n, g, cfg) if use_async_pipe else 2
    use_fused_rel_bounds = g <= 128 and (tile_n % 128 == 0 or tile_n == n)
    if has_external_slot_meta:
        max_slots = slot_meta.shape[0] // 2
        footer_idx = max_slots - 1
        f0 = f0_scalar if f0_scalar is not None else _read_slot_meta_scalar(slot_meta, footer_idx)
        num_active_m_tiles = f0 & jnp.int32(4095)
        safe_active_m_tiles = jnp.maximum(num_active_m_tiles, jnp.int32(1))
        pad_mult = pipe_levels // math.gcd(pipe_levels, num_n_blocks) if (tile_n % 128 == 0 or tile_n == n) and (tile_m >= 512 or (g >= 128 and tile_m >= 64)) and (tile_k >= 256) else 1
        if pad_mult == 1:
            raw_total_steps = jnp.int32(num_n_blocks) * num_active_m_tiles
        elif pad_mult == 2 and num_n_blocks == 1:
            raw_total_steps = num_active_m_tiles >> jnp.int32(1) << jnp.int32(1)
        elif pad_mult == 4 and num_n_blocks == 1:
            raw_total_steps = num_active_m_tiles >> jnp.int32(2) << jnp.int32(2)
        elif pad_mult & pad_mult - 1 == 0:
            shift_p = pad_mult.bit_length() - 1
            raw_total_steps = (num_active_m_tiles >> jnp.int32(shift_p)) * jnp.int32(pad_mult * num_n_blocks)
        else:
            raw_total_steps = jax.lax.div(num_active_m_tiles, jnp.int32(pad_mult)) * jnp.int32(pad_mult * num_n_blocks)
        total_steps = _jax_k_color(raw_total_steps, 'smem', is_output=False)
    else:
        gs = jnp.maximum(m_ends_in - m_starts_in, jnp.int32(0))
        aligned_m_starts = m_starts_in >> 3 << 3
        if tile_m & tile_m - 1 == 0:
            raw_blks = jax.lax.shift_right_logical(m_ends_in - aligned_m_starts + jnp.int32(tile_m - 1), jnp.int32(shift_m))
        else:
            raw_blks = (m_ends_in - aligned_m_starts + jnp.int32(tile_m - 1)) // jnp.int32(tile_m)
        num_blks = jnp.where(gs > 0, raw_blks, jnp.int32(0))
        raw_active_m_tiles = jnp.sum(num_blks)
        if use_inline_async_pipe:
            pad_slot = raw_active_m_tiles & jnp.int32(1)
            num_active_m_tiles = raw_active_m_tiles + pad_slot
            safe_active_m_tiles = jnp.maximum(num_active_m_tiles, jnp.int32(2))
            if num_n_blocks == 1:
                raw_total_steps = num_active_m_tiles >> jnp.int32(1) << jnp.int32(1)
            else:
                raw_total_steps = (num_active_m_tiles >> jnp.int32(1)) * jnp.int32(num_n_blocks) << jnp.int32(1)
        else:
            pad_slot = jnp.int32(0)
            num_active_m_tiles = raw_active_m_tiles
            safe_active_m_tiles = jnp.maximum(num_active_m_tiles, jnp.int32(1))
            raw_total_steps = jnp.int32(num_n_blocks) * num_active_m_tiles
        total_steps = _jax_k_color(raw_total_steps, 'smem', is_output=False)
        cum_blks = jnp.cumsum(num_blks, dtype=jnp.int32)
        slot_starts = cum_blks - num_blks
        base_chunks = (m_starts_in >> 3) - slot_starts * jnp.int32(tile_m_chunks)
        max_inline_slots = -(-m // tile_m) + g + 2
        raw_slot_ids = jnp.arange(max_inline_slots, dtype=jnp.int32) - pad_slot
        is_pad_slot = (raw_slot_ids < jnp.int32(0)) | (raw_slot_ids >= raw_active_m_tiles) if use_inline_async_pipe else raw_slot_ids >= num_active_m_tiles
        slot_ids = jnp.maximum(raw_slot_ids, jnp.int32(0))
        ge_mask_b = (slot_ids[:, None] >= cum_blks[None, :-1]).astype(jnp.int32)
        slot_e_b = jnp.sum(ge_mask_b, axis=1)
        base_e_b = base_chunks[:1] + jnp.sum(ge_mask_b * (base_chunks[1:] - base_chunks[:-1])[None, :], axis=1)
        m_start_e_b = m_starts_in[:1] + jnp.sum(ge_mask_b * (m_starts_in[1:] - m_starts_in[:-1])[None, :], axis=1)
        m_end_e_b = m_ends_in[:1] + jnp.sum(ge_mask_b * (m_ends_in[1:] - m_ends_in[:-1])[None, :], axis=1)
        chunk_row_start_b = jnp.clip(base_e_b + slot_ids * jnp.int32(tile_m_chunks), 0, max(0, m_chunks - tile_m_chunks))
        row_start_b = chunk_row_start_b << 3
        local_start_b = jnp.where(is_pad_slot, jnp.int32(0), jnp.maximum(m_start_e_b - row_start_b, jnp.int32(0)))
        local_end_b = jnp.where(is_pad_slot, jnp.int32(0), jnp.minimum(m_end_e_b - row_start_b, jnp.int32(tile_m)))
        col0_b = slot_e_b & jnp.int32((1 << e_bits) - 1) | chunk_row_start_b << jnp.int32(e_bits)
        col1_b = local_start_b & jnp.int32(7) | (local_end_b & jnp.int32(4095)) << jnp.int32(3) | chunk_row_start_b << jnp.int32(15)
        slot_meta = jnp.concatenate([col0_b, col1_b], axis=0)
        if use_inline_async_pipe:
            slot_meta = _jax_k_color(slot_meta, 'vmem', is_output=True)
    pipe_stage_bytes = 2 * pipe_levels * (tile_m * tile_k + tile_k * tile_n) + 2 * (pipe_levels + 1) * tile_m * tile_n
    msa_pipe_bytes = 2 * pipe_levels * (tile_m * tile_k + tile_k * tile_n + tile_m * tile_n)
    high_stage_thresh = 53 * 1024 * 1024 if k == 1024 and n == 7168 and (tile_m == 1088) else 56 * 1024 * 1024
    async_vmem_kib = 16384 if tile_m <= 256 else 6144 if pipe_stage_bytes >= high_stage_thresh and (not (m <= 8192 and msa_pipe_bytes <= 54 * 1024 * 1024)) else 9216 if pipe_stage_bytes >= 55 * 1024 * 1024 and m <= 8192 and (msa_pipe_bytes <= 54 * 1024 * 1024) else 8192 if msa_pipe_bytes >= 47 * 1024 * 1024 else 10240 if msa_pipe_bytes >= 45 * 1024 * 1024 else 16384
    pipe_vmem_kib = async_vmem_kib if use_async_pipe or use_inline_async_pipe else 61440 if k == 7168 and tile_n in (512, 1024) else 53248 if tile_n == 7168 and k in (256, 512, 1024) and (tile_m <= 640 or k <= 512) else 46080
    m_bucket_rows = _m_bucket_rows(cfg, use_async_pipe, transpose_rhs)
    slot_meta_2d = _jax_k_color(jnp.broadcast_to(slot_meta[:, None], (slot_meta.shape[0], 128)), 'vmem', is_output=True) if m_bucket_rows else None

    def step_body(flat_idx, carry):
        if is_dual_out:
            acc_out_3d, acc_res_3d, partial_out, prev_partial_chunk, res_flat_idx = carry
            acc_res_3d = acc_res_3d
        else:
            acc_out_3d, partial_out, prev_partial_chunk = carry
            acc_res_3d = None
            res_flat_idx = flat_idx
        acc_out_3d = acc_out_3d
        partial_out = partial_out
        if num_n_blocks == 1:
            m_slot = flat_idx
            m_slot_res = res_flat_idx
            n_offset = jnp.int32(0)
            n_offset_res = jnp.int32(0)
            cur_partial_out = partial_out
            cur_partial_chunk = prev_partial_chunk
        else:
            n_blk = jax.lax.div(flat_idx, safe_active_m_tiles)
            m_slot = jax.lax.rem(flat_idx, safe_active_m_tiles)
            n_offset = n_blk * n_block_stride
            if is_dual_out:
                n_blk_res = jax.lax.div(res_flat_idx, safe_active_m_tiles)
                m_slot_res = jax.lax.rem(res_flat_idx, safe_active_m_tiles)
                n_offset_res = n_blk_res * n_block_stride
            else:
                m_slot_res = m_slot
                n_offset_res = n_offset
            is_first_m = m_slot == jnp.int32(0)
            cur_partial_out = partial_out
            cur_partial_chunk = jnp.where(is_first_m, jnp.int32(-1), prev_partial_chunk)
        is_last_m = m_slot_res + jnp.int32(1) == num_active_m_tiles if is_dual_out else m_slot + jnp.int32(1) == num_active_m_tiles
        m_start = m_end = row_start = local_start = local_end = jnp.int32(0)
        chunk_row_start_wb = jnp.int32(0)
        chunk_row_start_wb_res = jnp.int32(0)
        assert slot_meta is not None
        max_slots = slot_meta.shape[0] // 2
        read_meta = (lambda i: _read_slot_meta_2d_scalar(slot_meta_2d, i)) if slot_meta_2d is not None else lambda i: _slice_slot_meta_scalar(slot_meta, i)
        w0 = read_meta(m_slot)
        e = w0 & jnp.int32((1 << e_bits) - 1)
        chunk_row_start = w0 >> jnp.int32(e_bits) & jnp.int32(65535)
        w1 = read_meta(m_slot_res + jnp.int32(max_slots))
        local_start = w1 & jnp.int32(7)
        local_end = w1 >> jnp.int32(3) & jnp.int32(4095)
        chunk_row_start_wb_res = w1 >> jnp.int32(15) & jnp.int32(65535)
        chunk_row_start_wb = chunk_row_start_wb_res + jnp.minimum(flat_idx, jnp.int32(0)) if is_dual_out else chunk_row_start_wb_res
        use_full_n_win = tile_n >= 1024 or (tile_n == 512 and tile_k == 7168)
        n_win = -(-w_tile_n // 128)
        owb_full_n_str = f'{tile_m_chunks},{n_win}' if use_full_n_win else None
        kwb_full_n_str = (f'{w_tile_n // 8},{-(-tile_k // 128)}' if transpose_rhs else f'{tile_k // 8},{n_win}') if use_full_n_win else None
        use_outlined_mac_1k = not use_async_pipe and (not transpose_rhs) and (num_k_blocks == 1) and (tile_k in (1536, 2880))
        if use_outlined_mac_1k:
            x_slice_3d = _jax_k_block_slice(lhs_3d_in, (jnp.asarray(chunk_row_start + lhs_chunk_off, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (tile_m_chunks, 8, tile_k))
            w_slice = _jax_k_block_slice(rhs, (jnp.asarray(e, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(n_offset + rhs_col_off, dtype=jnp.int32)), (1, tile_k, tile_n))
            x_vmem = x_slice_3d
            w_vmem = w_slice
            if not (use_fused_rel_bounds or slot_meta is not None):
                local_end = jnp.minimum(m_end - row_start, jnp.int32(tile_m))
                local_start = jnp.maximum(m_start - row_start, jnp.int32(0))

            @_jax_k_fusion(vmem_kib=pipe_vmem_kib, scoped_vmem_limit_kib=pipe_vmem_kib, buffering_level=2, allow_split=True)
            def _aligned_mac_fusion_1k(x_in, w_in, l_start, l_end):
                w_2d = jnp.squeeze(w_in, axis=0)
                if tile_k <= tile_n:
                    local_row_3d = (jax.lax.broadcasted_iota(jnp.int32, (tile_m_chunks, 8, tile_k), 0) << 3) + jax.lax.broadcasted_iota(jnp.int32, (tile_m_chunks, 8, tile_k), 1)
                    valid_mask_3d = (local_row_3d >= l_start) & (local_row_3d < l_end)
                    zero_x_3d = jnp.zeros((tile_m_chunks, 8, tile_k), dtype=out_dtype)
                    x_masked_3d = jnp.where(valid_mask_3d, x_in, zero_x_3d)
                    x_masked = jnp.reshape(x_masked_3d, (tile_m, tile_k))
                    with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(output_window_bounds=owb_full_n_str, kernel_window_bounds=kwb_full_n_str)):
                        raw_dot = jnp.matmul(x_masked.squeeze(0) if x_masked.ndim == 3 and x_masked.shape[0] == 1 and (w_2d.ndim == 2) else x_masked, w_2d.squeeze(0) if w_2d.ndim == 3 and w_2d.shape[0] == 1 and (x_masked.ndim == 2) else w_2d, precision=None, preferred_element_type=jnp.float32)
                    next_tile = raw_dot.astype(out_dtype)
                    res_tile_3d = jnp.reshape(next_tile, (tile_m_chunks, 8, tile_n))
                else:
                    x_slice = jnp.reshape(x_in, (tile_m, tile_k))
                    with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(output_window_bounds=owb_full_n_str, kernel_window_bounds=kwb_full_n_str)):
                        raw_dot = jnp.matmul(x_slice.squeeze(0) if x_slice.ndim == 3 and x_slice.shape[0] == 1 and (w_2d.ndim == 2) else x_slice, w_2d.squeeze(0) if w_2d.ndim == 3 and w_2d.shape[0] == 1 and (x_slice.ndim == 2) else w_2d, precision=None, preferred_element_type=jnp.float32)
                    c_bf16 = raw_dot.astype(out_dtype)
                    c_bf16_3d = jnp.reshape(c_bf16, (tile_m_chunks, 8, tile_n))
                    local_row_3d = (jax.lax.broadcasted_iota(jnp.int32, (tile_m_chunks, 8, tile_n), 0) << 3) + jax.lax.broadcasted_iota(jnp.int32, (tile_m_chunks, 8, tile_n), 1)
                    valid_mask_3d = (local_row_3d >= l_start) & (local_row_3d < l_end)
                    zero_tile_3d = jnp.zeros((tile_m_chunks, 8, tile_n), dtype=out_dtype)
                    res_tile_3d = jnp.where(valid_mask_3d, c_bf16_3d, zero_tile_3d)
                return res_tile_3d
            next_tile_3d = _aligned_mac_fusion_1k(x_vmem, w_vmem, local_start, local_end)
        else:
            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=pipe_vmem_kib, buffering_level=1 if use_async_pipe and pipe_vmem_kib <= 9216 and (tile_m >= 1056) else 2)):
                if num_k_blocks == 1:
                    x_slice_3d = _jax_k_block_slice(lhs_3d_in, (jnp.asarray(chunk_row_start + lhs_chunk_off, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (tile_m_chunks, 8, tile_k), immediate_revisiting=False)
                    if transpose_rhs:
                        w_slice = _jax_k_block_slice(rhs, (jnp.asarray(e, dtype=jnp.int32), jnp.asarray(n_offset + rhs_col_off, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (1, w_tile_n, tile_k))
                    else:
                        w_slice = _jax_k_block_slice(rhs, (jnp.asarray(e, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(n_offset + rhs_col_off, dtype=jnp.int32)), (1, tile_k, w_tile_n))
                    if w_tile_n < tile_n:
                        w_slice = _jax_k_with_layout(w_slice, minor_to_major=(2, 1, 0))
                    w_2d = jnp.squeeze(w_slice, axis=0)
                    if w_tile_n < tile_n:
                        w_2d = _jax_k_with_layout(w_2d, minor_to_major=(1, 0))
                    if not (use_fused_rel_bounds or slot_meta is not None):
                        local_end = jnp.minimum(m_end - row_start, jnp.int32(tile_m))
                        local_start = jnp.maximum(m_start - row_start, jnp.int32(0))
                    if (not use_async_pipe or tile_k < 512 or (tile_m <= 1152 and tile_k == 512 and (tile_n == 7168)) or (tile_m <= 640 and tile_k == 1024 and (tile_n == 7168))) and tile_k <= w_tile_n and (tile_m <= 2048) and (async_vmem_kib > 6144):
                        local_row_3d = (jax.lax.broadcasted_iota(jnp.int32, (tile_m_chunks, 8, tile_k), 0) << 3) + jax.lax.broadcasted_iota(jnp.int32, (tile_m_chunks, 8, tile_k), 1)
                        valid_mask_3d = (local_row_3d >= local_start) & (local_row_3d < local_end)
                        zero_x_3d = jnp.zeros((tile_m_chunks, 8, tile_k), dtype=out_dtype)
                        x_masked_3d = jnp.where(valid_mask_3d, x_slice_3d, zero_x_3d)
                        x_masked = jnp.reshape(x_masked_3d, (tile_m, tile_k))
                        with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(output_window_bounds=owb_full_n_str, kernel_window_bounds=kwb_full_n_str)):
                            if transpose_rhs:
                                raw_dot = jax.lax.dot_general(x_masked, w_2d, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                            else:
                                raw_dot = jnp.matmul(x_masked.squeeze(0) if x_masked.ndim == 3 and x_masked.shape[0] == 1 and (w_2d.ndim == 2) else x_masked, w_2d.squeeze(0) if w_2d.ndim == 3 and w_2d.shape[0] == 1 and (x_masked.ndim == 2) else w_2d, precision=None, preferred_element_type=jnp.float32)
                        next_tile = raw_dot.astype(out_dtype)
                        if w_tile_n < tile_n:
                            next_tile = _jax_k_with_layout(next_tile, minor_to_major=(1, 0))
                        next_tile_3d = jnp.reshape(next_tile, (tile_m_chunks, 8, w_tile_n))
                    elif m_bucket_rows and w_tile_n == tile_n:

                        def _bucketed_dot(m_len, op_args):
                            x_in, w_in, l_start, l_end = op_args
                            m_len_chunks = m_len // 8
                            x_2d = jnp.reshape(x_in[:m_len_chunks], (m_len, tile_k))
                            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(output_window_bounds=f'{m_len_chunks},{n_win}' if use_full_n_win else None, kernel_window_bounds=kwb_full_n_str)):
                                if transpose_rhs:
                                    raw = jax.lax.dot_general(x_2d, w_in, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                                else:
                                    raw = jnp.matmul(x_2d.squeeze(0) if x_2d.ndim == 3 and x_2d.shape[0] == 1 and (w_in.ndim == 2) else x_2d, w_in.squeeze(0) if w_in.ndim == 3 and w_in.shape[0] == 1 and (x_2d.ndim == 2) else w_in, precision=None, preferred_element_type=jnp.float32)
                            c_3d = jnp.reshape(raw.astype(out_dtype), (m_len_chunks, 8, tile_n))
                            row_3d = (jax.lax.broadcasted_iota(jnp.int32, (m_len_chunks, 8, tile_n), 0) << 3) + jax.lax.broadcasted_iota(jnp.int32, (m_len_chunks, 8, tile_n), 1)
                            res_3d = jnp.where((row_3d >= l_start) & (row_3d < l_end), c_3d, jnp.zeros((m_len_chunks, 8, tile_n), dtype=out_dtype))
                            res_3d = jnp.pad(res_3d, ((0, tile_m_chunks - m_len_chunks), (0, 0), (0, 0)))
                            return res_3d
                        bucket_args = (x_slice_3d, w_2d, local_start, local_end)
                        branches = [lambda a, r=r: _bucketed_dot(r, a) for r in m_bucket_rows] + [lambda a: _bucketed_dot(tile_m, a)]
                        bucket_idx = jnp.int32(0)
                        for r in m_bucket_rows:
                            bucket_idx = bucket_idx + (local_end > jnp.int32(r)).astype(jnp.int32)
                        next_tile_3d = jax.lax.switch(bucket_idx, branches, bucket_args)
                    else:
                        with set_xla_metadata(ColorToVMEM='false' if w_tile_n < tile_n else None):
                            x_slice = jnp.reshape(x_slice_3d, (tile_m, tile_k))
                            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(output_window_bounds=owb_full_n_str, kernel_window_bounds=kwb_full_n_str)):
                                if transpose_rhs:
                                    raw_dot = jax.lax.dot_general(x_slice, w_2d, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                                else:
                                    raw_dot = jnp.matmul(x_slice.squeeze(0) if x_slice.ndim == 3 and x_slice.shape[0] == 1 and (w_2d.ndim == 2) else x_slice, w_2d.squeeze(0) if w_2d.ndim == 3 and w_2d.shape[0] == 1 and (x_slice.ndim == 2) else w_2d, precision=None, preferred_element_type=jnp.float32)
                            c_bf16 = raw_dot.astype(out_dtype)
                            if w_tile_n < tile_n:
                                c_bf16 = _jax_k_with_layout(c_bf16, minor_to_major=(1, 0))
                            c_bf16_3d = jnp.reshape(c_bf16, (tile_m_chunks, 8, w_tile_n))
                            local_row_3d = (jax.lax.broadcasted_iota(jnp.int32, (tile_m_chunks, 8, w_tile_n), 0) << 3) + jax.lax.broadcasted_iota(jnp.int32, (tile_m_chunks, 8, w_tile_n), 1)
                            valid_mask_3d = (local_row_3d >= local_start) & (local_row_3d < local_end)
                            zero_tile_3d = jnp.zeros((tile_m_chunks, 8, w_tile_n), dtype=out_dtype)
                            next_tile_3d = jnp.where(valid_mask_3d, c_bf16_3d, zero_tile_3d)
                            if w_tile_n < tile_n:
                                next_tile_3d = _jax_k_with_layout(next_tile_3d, minor_to_major=(2, 1, 0))
                    if w_tile_n < tile_n:
                        with set_xla_metadata(ColorToVMEM='false'):
                            next_tile_3d = jnp.pad(next_tile_3d, ((0, 0), (0, 0), (0, tile_n - w_tile_n)))
                else:
                    c_accum = jnp.zeros((tile_m, tile_n), dtype=jnp.float32)
                    for k_idx in range(num_k_blocks):
                        k_offset = jnp.int32(k_idx * tile_k)
                        x_slice_3d = _jax_k_block_slice(lhs_3d_in, (jnp.asarray(chunk_row_start + lhs_chunk_off, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(k_offset, dtype=jnp.int32)), (tile_m_chunks, 8, tile_k))
                        x_slice = jnp.reshape(x_slice_3d, (tile_m, tile_k))
                        if transpose_rhs:
                            w_slice = _jax_k_block_slice(rhs, (jnp.asarray(e, dtype=jnp.int32), jnp.asarray(n_offset + rhs_col_off, dtype=jnp.int32), jnp.asarray(k_offset, dtype=jnp.int32)), (1, tile_n, tile_k))
                            w_2d = jnp.squeeze(w_slice, axis=0)
                            step_dot = jax.lax.dot_general(x_slice, w_2d, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                        else:
                            w_slice = _jax_k_block_slice(rhs, (jnp.asarray(e, dtype=jnp.int32), jnp.asarray(k_offset, dtype=jnp.int32), jnp.asarray(n_offset + rhs_col_off, dtype=jnp.int32)), (1, tile_k, tile_n))
                            w_2d = jnp.squeeze(w_slice, axis=0)
                            step_dot = jnp.matmul(x_slice.squeeze(0) if x_slice.ndim == 3 and x_slice.shape[0] == 1 and (w_2d.ndim == 2) else x_slice, w_2d.squeeze(0) if w_2d.ndim == 3 and w_2d.shape[0] == 1 and (x_slice.ndim == 2) else w_2d, precision=None, preferred_element_type=jnp.float32)
                        c_accum = c_accum + step_dot
                    c_bf16 = c_accum.astype(out_dtype)
                    if not (use_fused_rel_bounds or slot_meta is not None):
                        local_end = jnp.minimum(m_end - row_start, jnp.int32(tile_m))
                        local_start = jnp.maximum(m_start - row_start, jnp.int32(0))
                    local_row_2d = jax.lax.broadcasted_iota(jnp.int32, (tile_m, tile_n), 0)
                    valid_mask = (local_row_2d >= local_start) & (local_row_2d < local_end)
                    zero_tile = jnp.zeros((tile_m, tile_n), dtype=out_dtype)
                    next_tile = jnp.where(valid_mask, c_bf16, zero_tile)
                    next_tile_3d = jnp.reshape(next_tile, (tile_m_chunks, 8, tile_n))
        if slot_meta is None:
            chunk_row_start_wb = chunk_row_start
            chunk_row_start_wb_res = chunk_row_start
        with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=pipe_vmem_kib, buffering_level=2)):
            zero_partial = jnp.zeros((1, 8, tile_n), dtype=out_dtype)
            same_chunk = chunk_row_start_wb == cur_partial_chunk
            if tile_n % 128 == 0 or tile_n == n:
                head_chunk = _jax_k_block_slice(next_tile_3d, (jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (1, 8, tile_n))
                merged_head = head_chunk + jnp.where(same_chunk, cur_partial_out, zero_partial)
                updated_tile_3d = _jax_k_block_update(next_tile_3d, merged_head, (jnp.int32(0), jnp.int32(0), jnp.int32(0)), in_pipelined_loop=False)
                end_chunk_in_tile = jnp.minimum(local_end >> 3, jnp.int32(tile_m_chunks - 1))
                tail_chunk = _jax_k_block_slice(updated_tile_3d, (jnp.asarray(end_chunk_in_tile, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (1, 8, tile_n))
            else:
                end_chunk_in_tile = jnp.minimum(local_end >> 3, jnp.int32(tile_m_chunks - 1))
                raw_tail_chunk = _jax_k_block_slice(next_tile_3d, (jnp.asarray(end_chunk_in_tile, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (1, 8, tile_n))
                tail_is_head = same_chunk & (end_chunk_in_tile == jnp.int32(0))
                tail_chunk = raw_tail_chunk + jnp.where(tail_is_head, cur_partial_out, zero_partial)
                head_chunk = _jax_k_block_slice(next_tile_3d, (jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (1, 8, tile_n))
                merged_head = head_chunk + jnp.where(same_chunk, cur_partial_out, zero_partial)
                updated_tile_3d = _jax_k_block_update(next_tile_3d, merged_head, (jnp.int32(0), jnp.int32(0), jnp.int32(0)), in_pipelined_loop=False)
            is_partial_end = local_end & jnp.int32(7) != jnp.int32(0)
            next_partial_out = jnp.where(is_partial_end, tail_chunk, zero_partial)
            next_partial_chunk = jnp.where(is_partial_end, chunk_row_start_wb + end_chunk_in_tile, jnp.int32(-1))
            use_packed_wb_size = use_async_pipe and (k < 7168 or n == 512)
            runtime_m_chunks_wb = jnp.where(is_last_m, local_end + jnp.int32(7), local_end) >> jnp.int32(3) if use_packed_wb_size else local_end + jnp.int32(7) >> jnp.int32(3)
            wb_chunk_mask = None
            if use_packed_wb_size:
                wb_chunk_mask = jax.lax.broadcasted_iota(jnp.int32, (tile_m_chunks, 8, tile_n), 0) < runtime_m_chunks_wb
            next_res_3d = None
            if acc_res_3d is not None:
                if wb_chunk_mask is not None:
                    res_wb_tile = jnp.where(wb_chunk_mask, updated_tile_3d, _jax_k_block_slice(acc_res_3d, (jnp.asarray(chunk_row_start_wb_res, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(n_offset_res, dtype=jnp.int32)), (tile_m_chunks, 8, tile_n)))
                else:
                    res_wb_tile = updated_tile_3d
                next_res_3d = _jax_k_block_update(acc_res_3d, res_wb_tile, (chunk_row_start_wb_res, jnp.int32(0), n_offset_res), in_pipelined_loop=False)
            if wb_chunk_mask is not None:
                out_wb_tile = jnp.where(wb_chunk_mask, updated_tile_3d, _jax_k_block_slice(acc_out_3d, (jnp.asarray(chunk_row_start_wb, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(n_offset, dtype=jnp.int32)), (tile_m_chunks, 8, tile_n)))
            else:
                out_wb_tile = updated_tile_3d
            next_out_3d = _jax_k_block_update(acc_out_3d, out_wb_tile, (chunk_row_start_wb, jnp.int32(0), n_offset), in_pipelined_loop=False, disjoint_read_write_regions=not use_inline_async_pipe)
        if next_res_3d is not None:
            return (next_out_3d, next_res_3d, next_partial_out, next_partial_chunk, jnp.maximum(res_flat_idx + jnp.int32(1), jnp.int32(0)))
        return (next_out_3d, next_partial_out, next_partial_chunk)
    if (has_external_slot_meta or use_inline_async_pipe) and (tile_n % 128 == 0 or tile_n == n):
        async_levels = pipe_levels if use_async_pipe and pipe_levels > 2 else None
    else:
        async_levels = 0
    imm_revisit = bool(m // max(g, 1) > tile_m)
    if is_dual_out:
        final_out_3d, final_res_3d, _, _, _ = _jax_k_pipeline(lower=0, upper=total_steps, init=(out_init_3d_in, out_res_init_3d_in, partial_init, chunk_init, jnp.int32(0)), body=step_body, buffering_level=1, boundary_mode='auto', scoped_vmem_limit_kib=pipe_vmem_kib, post_fusion_pipelined=True, pipeline_loop_carried_dus=bool(use_async_pipe), immediate_revisiting=imm_revisit, async_pipelining_levels=async_levels, has_dus=True)
        return (final_out_3d, final_res_3d)
    final_out_3d, _, _ = _jax_k_pipeline(lower=0, upper=total_steps, init=(out_init_3d_in, partial_init, chunk_init), body=step_body, buffering_level=1, boundary_mode='auto', scoped_vmem_limit_kib=pipe_vmem_kib, post_fusion_pipelined=True, pipeline_loop_carried_dus=bool(use_async_pipe), immediate_revisiting=imm_revisit, async_pipelining_levels=async_levels, has_dus=True)
    return final_out_3d

def _run_ragged_dot_fwd_single(lhs: Any, rhs: Any, group_sizes: Any, return_residuals: Any=False, active_g: Any=None, m_rows: Any=None, lhs_row_offset: Any=0, n_cols: Any=None, rhs_n_offset: Any=0, is_dual_out: Any=False, slot_meta: Any=None, transpose_rhs: Any=False, cfg: Any=None) -> Any:
    """Single mesh shard Stage 1 jax_k forward ragged_dot."""
    full_m, orig_k = lhs.shape
    if transpose_rhs:
        g, full_n, _ = rhs.shape
    else:
        g, _, full_n = rhs.shape
    orig_m = int(m_rows) if m_rows is not None else int(full_m)
    orig_n = int(n_cols) if n_cols is not None else int(full_n)
    lhs_chunk_offset = jnp.int32(lhs_row_offset) >> 3
    rhs_col_offset = jnp.int32(rhs_n_offset)
    k = orig_k if orig_k % 64 == 0 else (orig_k + 63) // 64 * 64
    n = 2944 if orig_k == 2880 and orig_n == 2880 else orig_n if orig_n % 64 == 0 else (orig_n + 63) // 64 * 64
    eff_g = int(active_g) if active_g is not None else int(g)
    if cfg is None:
        cfg = RaggedDotTilingConfig.from_shapes(int(orig_m), int(k), int(n), eff_g)
    tile_m = cfg.mt
    if transpose_rhs and orig_m == 8:
        rhs = jnp.swapaxes(rhs, 1, 2)
        transpose_rhs = False
    pipe_levels = _bulk_pipe_levels(int(orig_m), int(k), int(n), eff_g, cfg)
    pipe_stage_bytes = 2 * pipe_levels * (tile_m * cfg.kt + cfg.kt * cfg.nt) + 2 * (pipe_levels + 1) * tile_m * cfg.nt
    msa_pipe_bytes = 2 * pipe_levels * (tile_m * cfg.kt + cfg.kt * cfg.nt + tile_m * cfg.nt)
    high_stage_thresh = 53 * 1024 * 1024 if k == 1024 and n == 7168 and (tile_m == 1088) else 56 * 1024 * 1024
    async_scoped_vmem_kib = 16384 if tile_m <= 256 else 6144 if pipe_stage_bytes >= high_stage_thresh and (not (orig_m <= 8192 and msa_pipe_bytes <= 54 * 1024 * 1024)) else 9216 if pipe_stage_bytes >= 55 * 1024 * 1024 and orig_m <= 8192 and (msa_pipe_bytes <= 54 * 1024 * 1024) else 8192 if msa_pipe_bytes >= 47 * 1024 * 1024 else 10240 if msa_pipe_bytes >= 45 * 1024 * 1024 else 16384
    use_m_buckets = bool(_m_bucket_rows(cfg, slot_meta is not None and (cfg.nt % 128 == 0 or cfg.nt == n), transpose_rhs))
    try:
        absl_flags = sys.modules.get('absl.flags')
        if absl_flags is not None:
            absl_flags.FLAGS.xla_jf_conditional_code_motion = not use_m_buckets
            absl_flags.FLAGS.xla_tpu_copy_insertion_use_region_analysis = use_m_buckets
            absl_flags.FLAGS.xla_tpu_scoped_vmem_limit_kib = 12288 if orig_m == 8 and g <= 8 and (k == 4096) and (n == 4096) else async_scoped_vmem_kib if slot_meta is not None and (n % 128 == 0 or cfg.nt == n) else 46080
    except Exception:
        pass
    m = orig_m if orig_m % 8 == 0 and orig_m >= 2 * tile_m else (orig_m + tile_m - 1) // tile_m * tile_m
    tile_m_chunks = tile_m // 8
    if orig_m == 8 and g <= 8 and (k == orig_k) and (n == orig_n):
        is_tpu7 = 'lite' not in str(jax.devices()[0].device_kind).lower()
        use_m8_async = k == 4096 and n == 4096 and (cfg.nt == 2048)
        m8_vmem_kib = 12288 if use_m8_async else 46080 if is_tpu7 else 16384
        q0 = jnp.int32(0)
        q1 = jnp.int32(0)
        q2 = jnp.int32(0)
        q3 = jnp.int32(0)
        cur_end = jnp.int32(0)
        num_active = jnp.int32(0)
        for i in range(g):
            raw_cnt_i = jnp.reshape(_jax_k_color(jax.lax.dynamic_slice(group_sizes, (i,), (1,)), 'smem', is_output=False), ())
            cnt_i = jnp.maximum(raw_cnt_i, jnp.int32(0))
            start_i = cur_end
            end_i = jnp.minimum(start_i + cnt_i, jnp.int32(8))
            cur_end = end_i
            is_act = end_i > start_i
            desc = jnp.int32(i) | start_i << jnp.int32(4) | end_i << jnp.int32(8)
            shift = (num_active & jnp.int32(1)) << jnp.int32(4)
            shifted = desc << shift
            q_idx = num_active >> jnp.int32(1)
            q0 = jnp.where(is_act & (q_idx == jnp.int32(0)), q0 | shifted, q0)
            q1 = jnp.where(is_act & (q_idx == jnp.int32(1)), q1 | shifted, q1)
            q2 = jnp.where(is_act & (q_idx == jnp.int32(2)), q2 | shifted, q2)
            q3 = jnp.where(is_act & (q_idx == jnp.int32(3)), q3 | shifted, q3)
            num_active = num_active + jnp.where(is_act, jnp.int32(1), jnp.int32(0))
        num_active = _jax_k_color(num_active, 'smem', is_output=False)
        q0 = _jax_k_color(q0, 'smem', is_output=False)
        q1 = _jax_k_color(q1, 'smem', is_output=False)
        q2 = _jax_k_color(q2, 'smem', is_output=False)
        q3 = _jax_k_color(q3, 'smem', is_output=False)
        if use_m8_async:
            tile_k_m8 = 1024
            total_m8_steps = _jax_k_color(num_active << jnp.int32(2), 'smem', is_output=False)
            acc_tile_init = jnp.zeros((8, n), dtype=jnp.float32)

            def m8_async_step_body(flat_idx, acc_tile):
                acc_tile = acc_tile
                t_idx = flat_idx >> jnp.int32(2)
                k_blk = flat_idx & jnp.int32(3)
                k_offset = k_blk << jnp.int32(10)
                is_first_k = k_blk == jnp.int32(0)
                q_idx = t_idx >> jnp.int32(1)
                q_word = jnp.where(q_idx == jnp.int32(0), q0, jnp.where(q_idx == jnp.int32(1), q1, jnp.where(q_idx == jnp.int32(2), q2, q3)))
                shift = (t_idx & jnp.int32(1)) << jnp.int32(4)
                desc = q_word >> shift & jnp.int32(4095)
                e = desc & jnp.int32(15)
                local_start = desc >> jnp.int32(4) & jnp.int32(15)
                local_end = desc >> jnp.int32(8) & jnp.int32(15)
                with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=m8_vmem_kib, buffering_level=2)):
                    x_slice = _jax_k_block_slice(lhs, (jnp.asarray(jnp.int32(lhs_row_offset), dtype=jnp.int32), jnp.asarray(k_offset, dtype=jnp.int32)), (8, tile_k_m8))
                    w_slice = _jax_k_block_slice(rhs, (jnp.asarray(e, dtype=jnp.int32), jnp.asarray(k_offset, dtype=jnp.int32), jnp.asarray(rhs_col_offset, dtype=jnp.int32)), (1, tile_k_m8, n))
                    x_vmem = x_slice
                    w_2d = jnp.squeeze(w_slice, axis=0)
                    c_f32 = jnp.matmul(x_vmem.squeeze(0) if x_vmem.ndim == 3 and x_vmem.shape[0] == 1 and (w_2d.ndim == 2) else x_vmem, w_2d.squeeze(0) if w_2d.ndim == 3 and w_2d.shape[0] == 1 and (x_vmem.ndim == 2) else w_2d, precision=None, preferred_element_type=jnp.float32)
                    row_idx = jax.lax.broadcasted_iota(jnp.int32, (8, n), 0) + (jax.lax.broadcasted_iota(jnp.int32, (8, n), 1) & desc >> jnp.int32(31))
                    valid_mask = (row_idx >= local_start) & (row_idx < local_end)
                    zero_tile = jnp.zeros((8, n), dtype=jnp.float32)
                    prev_for_expert = jnp.where(is_first_k, zero_tile, acc_tile)
                    sum_for_expert = prev_for_expert + c_f32
                    next_tile = jnp.where(valid_mask, sum_for_expert, acc_tile)
                return next_tile
            final_tile = _jax_k_pipeline(lower=0, upper=total_m8_steps, init=acc_tile_init, body=m8_async_step_body, buffering_level=1, boundary_mode='auto', scoped_vmem_limit_kib=m8_vmem_kib, post_fusion_pipelined=True, pipeline_loop_carried_dus=True, immediate_revisiting=False, async_pipelining_levels=2)
            final_out = final_tile.astype(lhs.dtype)
            if return_residuals:
                final_res = jnp.minimum(final_tile, jnp.float32(jnp.finfo(lhs.dtype).max)).astype(lhs.dtype)
                return (final_out, final_res)
            return final_out
        acc_init = jnp.zeros((8, n), dtype=lhs.dtype)

        def m8_step_body(t_idx, acc_out):
            acc_out = acc_out
            q_idx = t_idx >> jnp.int32(1)
            q_word = jnp.where(q_idx == jnp.int32(0), q0, jnp.where(q_idx == jnp.int32(1), q1, jnp.where(q_idx == jnp.int32(2), q2, q3)))
            shift = (t_idx & jnp.int32(1)) << jnp.int32(4)
            desc = q_word >> shift & jnp.int32(4095)
            e = desc & jnp.int32(15)
            local_start = desc >> jnp.int32(4) & jnp.int32(15)
            local_end = desc >> jnp.int32(8) & jnp.int32(15)
            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=m8_vmem_kib, buffering_level=2 if is_tpu7 else None)):
                x_slice = _jax_k_block_slice(lhs, (jnp.asarray(jnp.int32(lhs_row_offset), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (8, k))
                w_slice = _jax_k_block_slice(rhs, (jnp.asarray(e, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(rhs_col_offset, dtype=jnp.int32)), (1, k, n))
                w_2d = jnp.squeeze(w_slice, axis=0)
                use_2core_m8 = is_tpu7 and n >= 256 and (n // 2 % 128 == 0) and (k % 128 == 0)
                with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(input_window_bounds=f'{k // 8},{n // 2 // 128}' if use_2core_m8 else None, output_window_bounds=f'1,{n // 2 // 128}' if use_2core_m8 else None, kernel_window_bounds=f'1,{k // 128}' if use_2core_m8 else None)):
                    c_bf16 = jnp.matmul(x_slice.squeeze(0) if x_slice.ndim == 3 and x_slice.shape[0] == 1 and (w_2d.ndim == 2) else x_slice, w_2d.squeeze(0) if w_2d.ndim == 3 and w_2d.shape[0] == 1 and (x_slice.ndim == 2) else w_2d, precision=None, preferred_element_type=jnp.float32).astype(lhs.dtype)
                zero_col = jax.lax.broadcasted_iota(jnp.int32, (8, n), 1) & desc >> jnp.int32(31)
                row_idx = jax.lax.broadcasted_iota(jnp.int32, (8, n), 0) + zero_col
                valid_mask = (row_idx >= local_start) & (row_idx < local_end)
                next_acc = jnp.where(valid_mask, c_bf16, acc_out)
            return next_acc
        final_out = _jax_k_pipeline(lower=0, upper=num_active, init=acc_init, body=m8_step_body, buffering_level=1, boundary_mode='auto', scoped_vmem_limit_kib=m8_vmem_kib, post_fusion_pipelined=True, async_pipelining_levels=0 if is_tpu7 else 2)
        return (final_out, final_out) if return_residuals else final_out
    if slot_meta is not None and m == orig_m and (m >= 2048) and (m >= 2 * tile_m):
        use_dual_out = return_residuals and n == orig_n and (k < 7168)
        is_dual_out = is_dual_out or use_dual_out
        split_m = m - tile_m
        split_chunk = split_m // 8
        lhs_work = lhs if k == orig_k else jnp.pad(lhs, ((0, 0), (0, k - orig_k)))
        if k == orig_k and (n == orig_n or (orig_k == 2880 and orig_n == 2880)):
            rhs_work = _jax_k_with_layout(rhs, minor_to_major=(2, 1, 0)) if orig_k == 2880 and orig_n == 2880 and (not transpose_rhs) else rhs
        else:
            rhs_work = jnp.pad(rhs, ((0, 0), (0, max(0, n - orig_n)), (0, k - orig_k))) if transpose_rhs else jnp.pad(rhs, ((0, 0), (0, k - orig_k), (0, max(0, n - orig_n))))
        lhs_3d = jnp.reshape(lhs_work, (full_m // 8, 8, k))
        out_init_3d = _empty_hbm((m // 8, 8, n), lhs.dtype)
        res_init_3d = _empty_hbm((m // 8, 8, n), lhs.dtype) if use_dual_out else None
        if slot_meta is not None:
            expected = bulk_slot_meta_spec(int(orig_m), int(orig_k), int(orig_n), g, cfg=cfg)
            if expected is None or slot_meta.shape != (2 * expected[2],):
                raise ValueError(f'slot_meta shape {slot_meta.shape} does not match bulk_slot_meta_spec {expected}')
            m_starts_1 = group_sizes
            m_ends_1 = group_sizes
            max_slots = slot_meta.shape[0] // 2
            footer_idx = max_slots - 1
            tail_meta_base = max_slots - (g + 3)
            slot_meta = _jax_k_color(slot_meta, 'vmem', is_output=True)
            with xla_metadata.set_xla_metadata(MUST_FUSE=_jax_k_next_fuid(1000), scoped_vmem_limit_kib='16384'):
                f0 = _read_slot_meta_scalar(slot_meta, footer_idx)
                f1 = _read_slot_meta_scalar(slot_meta, max_slots + footer_idx)
            num_zero_steps = f0 >> jnp.int32(12) & jnp.int32(65535)
            covered_end_chunk = jnp.int32(split_chunk) - num_zero_steps
            smem_num_tail_steps = f1 & jnp.int32(65535)
            smem_tail_prefix_end = f1 >> jnp.int32(16) & jnp.int32(65535)
        else:
            gs = jnp.maximum(group_sizes.astype(jnp.int32), 0)
            m_ends = jnp.cumsum(gs, dtype=jnp.int32)
            m_starts = m_ends - gs
            m_starts_1 = jnp.clip(m_starts, 0, split_m)
            m_ends_1 = jnp.clip(m_ends, 0, split_m)
            covered_rows = jnp.minimum(m_ends[-1], jnp.int32(split_m))
            covered_end_chunk = covered_rows + jnp.int32(7) >> 3
            num_zero_steps = jnp.int32(split_chunk) - covered_end_chunk
            tail_meta_base = 0
            f0 = None
            smem_num_tail_steps = jnp.int32(0)
            smem_tail_prefix_end = jnp.int32(0)
        bulk_res = _run_aligned_pipeline_3d(lhs_3d, rhs_work, m_starts_1, m_ends_1, out_init_3d, cfg, lhs.dtype, lhs_chunk_offset=lhs_chunk_offset, rhs_col_offset=rhs_col_offset, slot_meta=slot_meta, out_res_init_3d_in=res_init_3d, f0_scalar=f0, transpose_rhs=transpose_rhs)
        if use_dual_out:
            bulk_out_3d, bulk_res_3d = bulk_res
        else:
            bulk_out_3d, bulk_res_3d = (bulk_res, None)

        def zero_fill_step(z_idx, z_carry):
            if use_dual_out:
                acc_out_3d, acc_res_3d = z_carry
                acc_res_3d = acc_res_3d
            else:
                acc_out_3d = z_carry
                acc_res_3d = None
            acc_out_3d = acc_out_3d
            blk_chunk = jnp.minimum(covered_end_chunk + z_idx, jnp.int32(split_chunk - 1))
            zero_blk = jnp.zeros((1, 8, n), dtype=lhs.dtype)
            next_out_3d = _jax_k_block_update(acc_out_3d, zero_blk, (blk_chunk, jnp.int32(0), jnp.int32(0)), in_pipelined_loop=False)
            if acc_res_3d is not None:
                next_res_3d = _jax_k_block_update(acc_res_3d, zero_blk, (blk_chunk, jnp.int32(0), jnp.int32(0)), in_pipelined_loop=False)
                return (next_out_3d, next_res_3d)
            return next_out_3d
        if use_dual_out:
            bulk_out_3d, bulk_res_3d = _jax_k_pipeline(lower=0, upper=num_zero_steps, init=(bulk_out_3d, bulk_res_3d), body=zero_fill_step, buffering_level=1, boundary_mode='auto', scoped_vmem_limit_kib=async_scoped_vmem_kib, post_fusion_pipelined=True, has_dus=True)
        else:
            bulk_out_3d = _jax_k_pipeline(lower=0, upper=num_zero_steps, init=bulk_out_3d, body=zero_fill_step, buffering_level=1, boundary_mode='auto', scoped_vmem_limit_kib=async_scoped_vmem_kib, post_fusion_pipelined=True, has_dus=True)

        def _run_vmem_fixed_window_tail_3d(cur_out_3d: Any, win_row_start: int, win_mt: int, buf_level: int, n_offset_val: int=0, win_nt_val: int=n, cur_res_3d: Any=None) -> Any:
            win_chunk = win_row_start // 8
            win_chunks = win_mt // 8
            rhs_n_tail = rhs_work.shape[1] if transpose_rhs else rhs_work.shape[2]
            w_win_nt = rhs_n_tail - (n - win_nt_val) if rhs_n_tail < n and win_nt_val < n else win_nt_val
            use_tail_slot_meta = slot_meta is not None and win_row_start == split_m and (win_mt == tile_m)
            if use_tail_slot_meta:
                num_tail_steps = smem_num_tail_steps
                init_m_s = init_m_e = d_m_s = d_m_e = v_cum_blks_w = jnp.int32(0)
                prefix_chunks = min(32, win_chunks)
                with xla_metadata.set_xla_metadata(MUST_FUSE=_jax_k_next_fuid(1000), scoped_vmem_limit_kib='16384'):
                    prev_prefix_3d = jax.lax.dynamic_slice(cur_out_3d, (jnp.asarray(jnp.int32(win_chunk), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(n_offset_val), dtype=jnp.int32)), (prefix_chunks, 8, win_nt_val))
                    prefix_row_3d = (jax.lax.broadcasted_iota(jnp.int32, (prefix_chunks, 8, win_nt_val), 0) << 3) + jax.lax.broadcasted_iota(jnp.int32, (prefix_chunks, 8, win_nt_val), 1)
                    zero_prefix = jnp.zeros((prefix_chunks, 8, win_nt_val), dtype=lhs.dtype)
                    masked_prefix_3d = jax.lax.select(prefix_row_3d < smem_tail_prefix_end, prev_prefix_3d, zero_prefix)
                    raw_acc_tail_init = jax.lax.pad(masked_prefix_3d, jnp.asarray(0, dtype=lhs.dtype), ((0, win_chunks - prefix_chunks, 0), (0, 0, 0), (0, 0, 0))) if prefix_chunks < win_chunks else masked_prefix_3d
                acc_tail_init = raw_acc_tail_init
            else:
                gs_loc = jnp.maximum(group_sizes.astype(jnp.int32), 0)
                m_ends_loc = jnp.cumsum(gs_loc, dtype=jnp.int32)
                m_starts_loc = m_ends_loc - gs_loc
                m_s = jnp.clip(m_starts_loc - jnp.int32(win_row_start), 0, win_mt)
                m_e = jnp.clip(m_ends_loc - jnp.int32(win_row_start), 0, win_mt)
                num_blks_w = (m_e > m_s).astype(jnp.int32)
                cum_blks_w = jnp.cumsum(num_blks_w, dtype=jnp.int32)
                num_tail_steps = jnp.sum(num_blks_w)
                init_m_s = m_s[0]
                init_m_e = m_e[0]
                d_m_s = jnp.pad(m_s[1:] - m_s[:-1], (0, 1))
                d_m_e = jnp.concatenate([m_e[1:] - m_e[:-1], -m_e[-1:]])
                v_cum_blks_w = cum_blks_w
                acc_tail_init = jnp.zeros((win_chunks, 8, win_nt_val), dtype=lhs.dtype)
            tail_vmem_kib = 46080 if slot_meta is not None and m <= 8192 and (k == 4096) and (n in (4096, 14336)) else 16384 if slot_meta is not None and (n % 128 == 0 or win_nt_val == n) else 61440 if k == 7168 and win_nt_val in (512, 1024) else 53248 if win_nt_val == 7168 and win_mt <= 640 else 46080
            use_fast_tail = use_tail_slot_meta and tail_vmem_kib >= 46080
            eff_buf_level = 2 if use_tail_slot_meta else buf_level

            def tail_step_body(t_slot, carry):
                cur_out_carry, acc_tail_3d = carry
                cur_out_carry = cur_out_carry
                acc_tail_3d = acc_tail_3d
                if use_tail_slot_meta:
                    e_t_bits, s_t_bits = _tail_slot_meta_bits(tile_m, g)
                    t_idx = jnp.int32(tail_meta_base) + t_slot
                    t_word = _slice_slot_meta_scalar(slot_meta, t_idx)
                    e = t_word & jnp.int32((1 << e_t_bits) - 1)
                    t_chunk_row_start = jnp.int32(win_chunk) + jnp.minimum(t_slot, jnp.int32(0)) if win_mt <= 640 or use_fast_tail else jnp.int32(win_chunk)
                    local_start = t_word >> jnp.int32(e_t_bits) & jnp.int32((1 << s_t_bits) - 1)
                    local_end = t_word >> jnp.int32(19) & jnp.int32(4095)
                else:
                    t_chunk_row_start = jnp.int32(win_chunk)
                    with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(must_fuse=True, scoped_vmem_limit_kib=tail_vmem_kib)):
                        ge_mask = (t_slot >= v_cum_blks_w).astype(jnp.int32)
                        raw_e = jnp.sum(ge_mask)
                        e = jnp.minimum(raw_e, jnp.int32(g - 1))
                        local_start = init_m_s + jnp.sum(d_m_s * ge_mask)
                        local_end = init_m_e + jnp.sum(d_m_e * ge_mask)
                with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=tail_vmem_kib)):
                    x_slice_3d = _jax_k_block_slice(lhs_3d, (jnp.asarray(t_chunk_row_start + lhs_chunk_offset, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (win_chunks, 8, k))
                    if transpose_rhs:
                        w_slice = _jax_k_block_slice(rhs_work, (jnp.asarray(e, dtype=jnp.int32), jnp.asarray(jnp.int32(n_offset_val) + rhs_col_offset, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (1, w_win_nt, k))
                    else:
                        w_slice = _jax_k_block_slice(rhs_work, (jnp.asarray(e, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(n_offset_val) + rhs_col_offset, dtype=jnp.int32)), (1, k, w_win_nt))
                    if w_win_nt < win_nt_val and (not transpose_rhs):
                        w_slice = _jax_k_with_layout(w_slice, minor_to_major=(2, 1, 0))
                    w_2d = jnp.squeeze(w_slice, axis=0)
                    if w_win_nt < win_nt_val and (not transpose_rhs):
                        w_2d = _jax_k_with_layout(w_2d, minor_to_major=(1, 0))
                with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=tail_vmem_kib, buffering_level=eff_buf_level)):
                    use_tail_full_n_win = not transpose_rhs and use_tail_slot_meta and (not use_fast_tail) and (win_nt_val >= 1024) and (win_nt_val % 128 == 0)
                    if use_tail_slot_meta:
                        use_tail_2core = not transpose_rhs and win_nt_val >= 1024 and (not use_tail_full_n_win) and (win_nt_val // 2 % 128 == 0) and (win_mt % 16 == 0) and (k % 128 == 0)
                    else:
                        if k <= win_nt_val:
                            tail_mt_ok = win_mt % 16 == 0 and win_mt <= 1152 and (not (k == 1024 and n == 7168 and (is_dual_out or win_mt >= 1024)))
                        else:
                            tail_mt_ok = win_mt % 256 == 0
                        use_tail_2core = not transpose_rhs and win_nt_val >= 1024 and tail_mt_ok and (win_nt_val // 2 % 128 == 0) and (n == 7168 and (m in (65536, 131072) or k <= 512) or (n == 4096 and m >= 65536) or (n == 1024 and m == 131072))
                    owb_tail_chunks = win_chunks
                    tail_n_win = cfg.nt // 2 // 128 if use_fast_tail and n == 4096 else win_nt_val // 2 // 128
                    if use_tail_full_n_win:
                        owb_tail_str = f'{owb_tail_chunks},{win_nt_val // 128}'
                    elif use_tail_2core:
                        owb_tail_str = f'{owb_tail_chunks},{tail_n_win}'
                    else:
                        owb_tail_str = None
                    tail_k_win = k // 8
                    kwb_tail_str = f'{tail_k_win},{win_nt_val // 128}' if use_tail_full_n_win else f'{tail_k_win},{tail_n_win}' if use_tail_2core else None
                    if not use_fast_tail and k <= w_win_nt and (not (use_tail_slot_meta and k >= 1024 and (1024 <= win_mt <= 1152))):
                        local_row_3d = (jax.lax.broadcasted_iota(jnp.int32, (win_chunks, 8, k), 0) << 3) + jax.lax.broadcasted_iota(jnp.int32, (win_chunks, 8, k), 1)
                        valid_mask_3d = (local_row_3d >= local_start) & (local_row_3d < local_end)
                        zero_x_3d = jnp.zeros((win_chunks, 8, k), dtype=lhs.dtype)
                        x_masked_3d = jnp.where(valid_mask_3d, x_slice_3d, zero_x_3d)
                        x_masked = jnp.reshape(x_masked_3d, (win_mt, k))
                        with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(output_window_bounds=owb_tail_str, kernel_window_bounds=kwb_tail_str)):
                            if transpose_rhs:
                                raw_dot = jax.lax.dot_general(x_masked, w_2d, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                            else:
                                raw_dot = jnp.matmul(x_masked.squeeze(0) if x_masked.ndim == 3 and x_masked.shape[0] == 1 and (w_2d.ndim == 2) else x_masked, w_2d.squeeze(0) if w_2d.ndim == 3 and w_2d.shape[0] == 1 and (x_masked.ndim == 2) else w_2d, precision=None, preferred_element_type=jnp.float32)
                            next_tile = raw_dot.astype(lhs.dtype)
                        if w_win_nt < win_nt_val:
                            next_tile = _jax_k_with_layout(next_tile, minor_to_major=(1, 0))
                        next_tile_3d = jnp.reshape(next_tile, (win_chunks, 8, w_win_nt))
                    else:
                        x_slice = jnp.reshape(x_slice_3d, (win_mt, k))
                        with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(output_window_bounds=owb_tail_str, kernel_window_bounds=kwb_tail_str)):
                            if transpose_rhs:
                                raw_dot = jax.lax.dot_general(x_slice, w_2d, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                            else:
                                raw_dot = jnp.matmul(x_slice.squeeze(0) if x_slice.ndim == 3 and x_slice.shape[0] == 1 and (w_2d.ndim == 2) else x_slice, w_2d.squeeze(0) if w_2d.ndim == 3 and w_2d.shape[0] == 1 and (x_slice.ndim == 2) else w_2d, precision=None, preferred_element_type=jnp.float32)
                        c_bf16 = raw_dot.astype(lhs.dtype)
                        if w_win_nt < win_nt_val or k > w_win_nt:
                            c_bf16 = _jax_k_with_layout(c_bf16, minor_to_major=(1, 0))
                        c_bf16_3d = jnp.reshape(c_bf16, (win_chunks, 8, w_win_nt))
                        local_row_3d = (jax.lax.broadcasted_iota(jnp.int32, (win_chunks, 8, w_win_nt), 0) << 3) + jax.lax.broadcasted_iota(jnp.int32, (win_chunks, 8, w_win_nt), 1)
                        valid_mask_3d = (local_row_3d >= local_start) & (local_row_3d < local_end)
                        zero_tile_3d = jnp.zeros((win_chunks, 8, w_win_nt), dtype=lhs.dtype)
                        next_tile_3d = jnp.where(valid_mask_3d, c_bf16_3d, zero_tile_3d)
                    if w_win_nt < win_nt_val:
                        next_tile_3d = jnp.pad(next_tile_3d, ((0, 0), (0, 0), (0, win_nt_val - w_win_nt)))
                    next_acc_tail_3d = acc_tail_3d + next_tile_3d
                return (cur_out_carry, next_acc_tail_3d)
            cur_out_3d, valid_tail_3d = _jax_k_pipeline(lower=0, upper=num_tail_steps, init=(cur_out_3d, acc_tail_init), body=tail_step_body, buffering_level=1, boundary_mode='auto', scoped_vmem_limit_kib=tail_vmem_kib, post_fusion_pipelined=True, async_pipelining_levels=2 if m <= 4096 and n <= 512 else 0)
            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=tail_vmem_kib)):
                next_out_3d = _jax_k_block_update(cur_out_3d, valid_tail_3d, (jnp.int32(win_chunk), jnp.int32(0), jnp.int32(n_offset_val)), in_pipelined_loop=False)
                if cur_res_3d is not None:
                    next_res_3d = _jax_k_block_update(cur_res_3d, valid_tail_3d, (jnp.int32(win_chunk), jnp.int32(0), jnp.int32(n_offset_val)), in_pipelined_loop=False)
                    return (next_out_3d, next_res_3d)
                return next_out_3d
        final_res_3d = None
        if m >= 2048 and cfg.kt == k and (k % 256 == 0 or k == 2880) and (n % 128 == 0 or n == 2880) and (cfg.nt == n and 4 * tile_m * k + 2 * k * n + 4 * tile_m * n <= 41 * 1024 * 1024 or (m == 4096 and k == 4096 and (n == 4096) and (tile_m <= 640)) if k <= n else cfg.nt == n and 2 * tile_m * k + 2 * k * n + 6 * tile_m * n <= 45 * 1024 * 1024):
            tail_res = _run_vmem_fixed_window_tail_3d(bulk_out_3d, split_m, tile_m, 2, cur_res_3d=bulk_res_3d)
            if use_dual_out:
                final_out_3d, final_res_3d = tail_res
            else:
                final_out_3d = tail_res
        elif m >= 2048 and async_scoped_vmem_kib > 6144 and (cfg.nt == n) and (cfg.kt == k) and (k % 256 == 0) and (n % 256 == 0) and (4 * tile_m * k + 2 * k * n + 4 * tile_m * n <= 42 * 1024 * 1024):
            tail_res = _run_vmem_fixed_window_tail_3d(bulk_out_3d, split_m, tile_m, 1, cur_res_3d=bulk_res_3d)
            if use_dual_out:
                final_out_3d, final_res_3d = tail_res
            else:
                final_out_3d = tail_res
        elif m >= 2048 and async_scoped_vmem_kib > 6144 and (cfg.nt == n) and (cfg.kt == k) and (k % 256 == 0) and (n % 256 == 0) and (tile_m <= 2048) and (tile_m // 2 % 128 == 0) and (2 * (tile_m // 2) * k + 2 * k * n + 6 * (tile_m // 2) * n <= 45 * 1024 * 1024):
            half_mt = tile_m // 2
            mid_res = _run_vmem_fixed_window_tail_3d(bulk_out_3d, split_m, half_mt, 2, cur_res_3d=bulk_res_3d)
            if use_dual_out:
                mid_out_3d, mid_res_3d = mid_res
            else:
                mid_out_3d, mid_res_3d = (mid_res, None)
            tail_res = _run_vmem_fixed_window_tail_3d(mid_out_3d, split_m + half_mt, half_mt, 2, cur_res_3d=mid_res_3d)
            if use_dual_out:
                final_out_3d, final_res_3d = tail_res
            else:
                final_out_3d = tail_res
        elif m >= 2048 and (cfg.nt < n or async_scoped_vmem_kib <= 6144 or (k == 1536 and n == 4096)) and (cfg.kt == k) and (k % 256 == 0 or k == 2880) and ((cfg.nt if cfg.nt < n else n // 2) % 256 == 0) and (4 * tile_m * k + 2 * k * (cfg.nt if cfg.nt < n else n // 2) + 4 * tile_m * (cfg.nt if cfg.nt < n else n // 2) <= 41 * 1024 * 1024 if k <= (cfg.nt if cfg.nt < n else n // 2) else 2 * tile_m * k + 2 * k * (cfg.nt if cfg.nt < n else n // 2) + 6 * tile_m * (cfg.nt if cfg.nt < n else n // 2) <= 45 * 1024 * 1024):
            win_nt = n // 2 if n // 2 % 256 == 0 and (4 * tile_m * k + 2 * k * (n // 2) + 4 * tile_m * (n // 2) <= 41 * 1024 * 1024 if k <= n // 2 else 2 * tile_m * k + 2 * k * (n // 2) + 6 * tile_m * (n // 2) <= 45 * 1024 * 1024) else n // 4 if m == 8192 and k == 4096 and (n == 14336) and (n // 4 % 256 == 0) else cfg.nt
            num_n_blks = (n + win_nt - 1) // win_nt
            win_n_stride = n - win_nt if num_n_blks == 2 and n % win_nt != 0 else win_nt
            cur_tail_out_3d = bulk_out_3d
            cur_tail_res_3d = bulk_res_3d
            for n_blk_idx in range(num_n_blks):
                step_res = _run_vmem_fixed_window_tail_3d(cur_tail_out_3d, split_m, tile_m, 2, n_offset_val=n_blk_idx * win_n_stride, win_nt_val=win_nt, cur_res_3d=cur_tail_res_3d)
                if use_dual_out:
                    cur_tail_out_3d, cur_tail_res_3d = step_res
                else:
                    cur_tail_out_3d = step_res
            final_out_3d = cur_tail_out_3d
            final_res_3d = cur_tail_res_3d
        elif m >= 65536 and cfg.nt == n and (cfg.kt == k) and (k % 256 == 0) and (n % 256 == 0):
            gs_loc = jnp.maximum(group_sizes.astype(jnp.int32), 0)
            m_ends_loc = jnp.cumsum(gs_loc, dtype=jnp.int32)
            m_starts_loc = m_ends_loc - gs_loc
            win_chunk = split_m // 8
            win_chunks = tile_m // 8
            m_s = jnp.clip(m_starts_loc - jnp.int32(split_m), 0, tile_m)
            m_e = jnp.clip(m_ends_loc - jnp.int32(split_m), 0, tile_m)
            num_blks_w = (m_e > m_s).astype(jnp.int32)
            cum_blks_w = jnp.cumsum(num_blks_w, dtype=jnp.int32)
            num_tail_steps = jnp.sum(num_blks_w)
            init_m_s = m_s[0]
            init_m_e = m_e[0]
            d_m_s = jnp.pad(m_s[1:] - m_s[:-1], (0, 1))
            d_m_e = jnp.concatenate([m_e[1:] - m_e[:-1], -m_e[-1:]])
            v_cum_blks_w = cum_blks_w

            def tail_hbm_step_body(t_slot, th_carry):
                if use_dual_out:
                    acc_out_3d, acc_res_3d = th_carry
                    acc_res_3d = acc_res_3d
                else:
                    acc_out_3d = th_carry
                    acc_res_3d = None
                acc_out_3d = acc_out_3d
                tail_hbm_vmem_kib = async_scoped_vmem_kib if slot_meta is not None and orig_n % 128 == 0 else 46080
                with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(must_fuse=True, scoped_vmem_limit_kib=tail_hbm_vmem_kib)):
                    ge_mask = (t_slot >= v_cum_blks_w).astype(jnp.int32)
                    raw_e = jnp.sum(ge_mask)
                    e = jnp.minimum(raw_e, jnp.int32(g - 1))
                    local_start = init_m_s + jnp.sum(d_m_s * ge_mask)
                    local_end = init_m_e + jnp.sum(d_m_e * ge_mask)
                with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=tail_hbm_vmem_kib, buffering_level=1)):
                    x_slice_3d = _jax_k_block_slice(lhs_3d, (jnp.asarray(jnp.int32(win_chunk) + lhs_chunk_offset, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (win_chunks, 8, k))
                    if transpose_rhs:
                        w_slice = _jax_k_block_slice(rhs_work, (jnp.asarray(e, dtype=jnp.int32), jnp.asarray(rhs_col_offset, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (1, n, k))
                    else:
                        w_slice = _jax_k_block_slice(rhs_work, (jnp.asarray(e, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(rhs_col_offset, dtype=jnp.int32)), (1, k, n))
                    w_2d = jnp.squeeze(w_slice, axis=0)
                    if k <= n:
                        local_row_3d = (jax.lax.broadcasted_iota(jnp.int32, (win_chunks, 8, k), 0) << 3) + jax.lax.broadcasted_iota(jnp.int32, (win_chunks, 8, k), 1)
                        valid_mask_3d = (local_row_3d >= local_start) & (local_row_3d < local_end)
                        zero_x_3d = jnp.zeros((win_chunks, 8, k), dtype=lhs.dtype)
                        x_masked_3d = jnp.where(valid_mask_3d, x_slice_3d, zero_x_3d)
                        x_masked = jnp.reshape(x_masked_3d, (tile_m, k))
                        if transpose_rhs:
                            raw_dot = jax.lax.dot_general(x_masked, w_2d, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                        else:
                            raw_dot = jnp.matmul(x_masked.squeeze(0) if x_masked.ndim == 3 and x_masked.shape[0] == 1 and (w_2d.ndim == 2) else x_masked, w_2d.squeeze(0) if w_2d.ndim == 3 and w_2d.shape[0] == 1 and (x_masked.ndim == 2) else w_2d, precision=None, preferred_element_type=jnp.float32)
                        next_tile = raw_dot.astype(lhs.dtype)
                        next_tile_3d = jnp.reshape(next_tile, (win_chunks, 8, n))
                    else:
                        x_slice = jnp.reshape(x_slice_3d, (tile_m, k))
                        if transpose_rhs:
                            raw_dot = jax.lax.dot_general(x_slice, w_2d, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                        else:
                            raw_dot = jnp.matmul(x_slice.squeeze(0) if x_slice.ndim == 3 and x_slice.shape[0] == 1 and (w_2d.ndim == 2) else x_slice, w_2d.squeeze(0) if w_2d.ndim == 3 and w_2d.shape[0] == 1 and (x_slice.ndim == 2) else w_2d, precision=None, preferred_element_type=jnp.float32)
                        c_bf16 = _jax_k_with_layout(raw_dot.astype(lhs.dtype), minor_to_major=(1, 0))
                        c_bf16_3d = jnp.reshape(c_bf16, (win_chunks, 8, n))
                        local_row_3d = (jax.lax.broadcasted_iota(jnp.int32, (win_chunks, 8, n), 0) << 3) + jax.lax.broadcasted_iota(jnp.int32, (win_chunks, 8, n), 1)
                        valid_mask_3d = (local_row_3d >= local_start) & (local_row_3d < local_end)
                        zero_tile_3d = jnp.zeros((win_chunks, 8, n), dtype=lhs.dtype)
                        next_tile_3d = jnp.where(valid_mask_3d, c_bf16_3d, zero_tile_3d)
                    prev_out_3d = _jax_k_block_slice(acc_out_3d, (jnp.asarray(jnp.int32(win_chunk), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (win_chunks, 8, n))
                    merged_tile_3d = prev_out_3d + next_tile_3d
                    next_out_3d = _jax_k_block_update(acc_out_3d, merged_tile_3d, (jnp.int32(win_chunk), jnp.int32(0), jnp.int32(0)), in_pipelined_loop=False)
                    if acc_res_3d is not None:
                        next_res_3d = _jax_k_block_update(acc_res_3d, merged_tile_3d, (jnp.int32(win_chunk), jnp.int32(0), jnp.int32(0)), in_pipelined_loop=False)
                        return (next_out_3d, next_res_3d)
                return next_out_3d
            if use_dual_out:
                final_out_3d, final_res_3d = _jax_k_pipeline(lower=0, upper=num_tail_steps, init=(bulk_out_3d, bulk_res_3d), body=tail_hbm_step_body, buffering_level=1, boundary_mode='auto', post_fusion_pipelined=True, async_pipelining_levels=0, has_dus=True)
            else:
                final_out_3d = _jax_k_pipeline(lower=0, upper=num_tail_steps, init=bulk_out_3d, body=tail_hbm_step_body, buffering_level=1, boundary_mode='auto', post_fusion_pipelined=True, async_pipelining_levels=0, has_dus=True)
        else:
            gs_loc = jnp.maximum(group_sizes.astype(jnp.int32), 0)
            m_ends_loc = jnp.cumsum(gs_loc, dtype=jnp.int32)
            m_starts_loc = m_ends_loc - gs_loc
            m_starts_2 = jnp.clip(m_starts_loc - jnp.int32(split_m), 0, tile_m)
            m_ends_2 = jnp.clip(m_ends_loc - jnp.int32(split_m), 0, tile_m)
            lhs_tail_unpadded = jax.lax.dynamic_slice(lhs_3d, (jnp.asarray(jnp.int32(split_chunk) + lhs_chunk_offset, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (tile_m_chunks, 8, k))
            tail_mt = min(tile_m, 256) if m < 8192 else tile_m
            tail_m_chunks = tail_mt // 8
            tail_cfg = dataclasses.replace(cfg, mt=tail_mt)
            lhs_tail_3d = jnp.pad(lhs_tail_unpadded, ((0, tail_m_chunks), (0, 0), (0, 0)))
            out_tail_init_3d = jnp.zeros((tile_m_chunks + tail_m_chunks, 8, n), dtype=lhs.dtype)
            tail_out_3d = _run_aligned_pipeline_3d(lhs_tail_3d, rhs_work, m_starts_2, m_ends_2, out_tail_init_3d, tail_cfg, lhs.dtype, lhs_chunk_offset=jnp.int32(0), rhs_col_offset=rhs_col_offset, transpose_rhs=transpose_rhs)
            valid_tail_3d = jax.lax.dynamic_slice(tail_out_3d, (jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (tile_m_chunks, 8, n))
            final_out_3d = _jax_k_block_update(bulk_out_3d, valid_tail_3d, (jnp.int32(split_chunk), jnp.int32(0), jnp.int32(0)), in_pipelined_loop=False)
            if bulk_res_3d is not None:
                final_res_3d = _jax_k_block_update(bulk_res_3d, valid_tail_3d, (jnp.int32(split_chunk), jnp.int32(0), jnp.int32(0)), in_pipelined_loop=False)
        if n == orig_n:
            final_out = jnp.reshape(final_out_3d, (orig_m, orig_n))
        else:
            final_out = jnp.reshape(final_out_3d, (orig_m, n))[:, :orig_n]
        if final_res_3d is not None:
            if n == orig_n:
                final_res = jnp.reshape(final_res_3d, (orig_m, orig_n))
            else:
                final_res = jnp.reshape(final_res_3d, (orig_m, n))[:, :orig_n]
            return (final_out, final_res)
        if not return_residuals:
            return final_out
    else:
        if slot_meta is not None:
            raise ValueError('slot_meta is only supported on the split bulk path.')
        gs = jnp.maximum(group_sizes.astype(jnp.int32), 0)
        m_ends = jnp.cumsum(gs, dtype=jnp.int32)
        m_starts = m_ends - gs
        m_pad = m + tile_m + 16
        m_pad_chunks = m_pad // 8
        lhs_padded = jnp.pad(lhs, ((0, m_pad - orig_m), (0, k - orig_k)))
        lhs_3d = jnp.reshape(lhs_padded, (m_pad_chunks, 8, k))
        if k != orig_k or n != orig_n:
            if transpose_rhs:
                rhs = jnp.pad(rhs, ((0, 0), (0, n - orig_n), (0, k - orig_k)))
            else:
                rhs = jnp.pad(rhs, ((0, 0), (0, k - orig_k), (0, n - orig_n)))
        out_init_3d = jnp.zeros((m_pad_chunks, 8, n), dtype=lhs.dtype)
        final_out_3d = _run_aligned_pipeline_3d(lhs_3d, rhs, m_starts, m_ends, out_init_3d, cfg, lhs.dtype, transpose_rhs=transpose_rhs, allow_async_pipe=True)
        if orig_m % 8 == 0 and orig_n == n:
            final_out = jnp.reshape(final_out_3d[:orig_m // 8, :, :], (orig_m, orig_n))
        else:
            final_out = jnp.reshape(final_out_3d, (m_pad, n))[:orig_m, :orig_n]
    use_single_out_res_alias = return_residuals
    if use_single_out_res_alias:
        if slot_meta is not None and (async_scoped_vmem_kib < 16384 or k == 7168):
            res_vmem_kib = 61440 if k == 7168 else 46080 if m <= 8192 and k == 4096 else 16384
            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=res_vmem_kib, buffering_level=4 if k == 7168 else None)):
                res_out = jnp.minimum(final_out, jnp.asarray(jnp.finfo(final_out.dtype).max, dtype=final_out.dtype))
            return (final_out, res_out)
        return (final_out, final_out)
    return final_out

def ragged_dot_forward_kernel(lhs: Any, rhs: Any, group_sizes: Any, slot_meta: Any=None, return_residuals: Any=False, cfg: Any=None) -> Any:
    """Stage 1 jax_k forward ragged_dot on a single device."""
    gc.collect()
    gc.disable()
    return _run_ragged_dot_fwd_single(lhs, rhs, group_sizes, return_residuals=return_residuals, slot_meta=slot_meta, cfg=cfg)

def ragged_dot_forward_transposed_rhs_kernel(lhs: Any, rhs: Any, group_sizes: Any, slot_meta: Any=None, return_residuals: Any=False, cfg: Any=None) -> Any:
    """Stage 1 jax_k forward ragged_dot with transposed rhs on a single device."""
    gc.collect()
    gc.disable()
    return _run_ragged_dot_fwd_single(lhs, rhs, group_sizes, return_residuals=return_residuals, slot_meta=slot_meta, transpose_rhs=True, cfg=cfg)

def ragged_dot_jax_k(lhs: Any, rhs: Any, group_sizes: Any, rhs_scale: Any=None, rhs_bias: Any=None, group_offset: Any=None, lhs_scale: Any=None, partial_sum: Any=None, *, return_residuals: Any=False, transpose_rhs: Any=False, cfg: Any=None, tile_info: Any=None, vmem_limit_bytes: Any=None, precision: Any=jax.lax.Precision.DEFAULT, preferred_element_type: Any=None, acc_dtype: Any=None, maybe_quantize_lhs: Any=True, lhs_quant_dtype: Any=jnp.float8_e4m3fn, rhs_quant_dtype: Any=None, zero_initialize: Any=True, fuse_act: Any=None) -> Any:
    """End to end forward ragged_dot / gmm_v2 wrapper.

  Plain bf16 `(lhs, rhs, group_sizes)` calls run the stage 1 kernel. A call
  that uses any `gmm_v2` feature runs `gmm_v2_jax_k`, which follows the v2 MoE
  `gmm_v2` contract.

  Args:
    lhs: `[M, K]` activations; rows are grouped by `group_sizes`.
    rhs: `[G, K, N]` weights, or `[G, N, K]` when `transpose_rhs` is True.
    group_sizes: `[G_total]` int32 row count per group.
    rhs_scale: Per channel or per block rhs scales. None means rhs is not
      quantized and no scale is applied.
    rhs_bias: `[G, 1, N]` bias added to each group's output. None adds no bias.
    group_offset: `[1]` int32 index of the first local group, for expert
      parallelism. None means all groups are local, starting at 0.
    lhs_scale: Caller provided lhs quantization scale. None means lhs scales are
      computed dynamically when lhs is quantized.
    partial_sum: `[M, N]` values accumulated into the output. None starts from
      zero.
    return_residuals: If True, also return the output as a residual for the
      backward pass.
    transpose_rhs: Whether rhs is laid out as `[G, N, K]`.
    cfg: Stage 1 tiling override; on the `gmm_v2` path it seeds `tile_info`.
    tile_info: `gmm_v2` tiling: a `(tm, tk, tn)` tuple or a TileSizes / TileFn
      callable. None picks tiles automatically.
    vmem_limit_bytes: VMEM budget for tiling. None uses the default.
    precision: MXU precision for unquantized dots.
    preferred_element_type: Output dtype. None uses the lhs dtype.
    acc_dtype: Accumulator dtype. None uses float32.
    maybe_quantize_lhs: Whether lhs may be quantized when rhs is quantized.
    lhs_quant_dtype: Dtype for lhs quantization.
    rhs_quant_dtype: Dtype rhs values are interpreted as. None uses `rhs.dtype`.
    zero_initialize: If True, output rows that belong to no local group are
      zero. If False, they hold `partial_sum` when given, and are left
      uninitialized otherwise.
    fuse_act: Gated activation fused into the output, for example "silu", or
      None.

  Returns:
    The `[M, N]` output, or `(output, residual)` when `return_residuals` is
    True.
  """
    uses_gmm_v2 = rhs_scale is not None or rhs_bias is not None or group_offset is not None or (lhs_scale is not None) or (partial_sum is not None) or (fuse_act is not None) or (tile_info is not None) or (rhs_quant_dtype is not None) or (not zero_initialize) or (rhs.dtype != lhs.dtype) or (preferred_element_type is not None and jnp.dtype(preferred_element_type) != lhs.dtype)
    if uses_gmm_v2:
        eff_tile_info = (cfg.mt, cfg.kt, cfg.nt) if tile_info is None and cfg is not None else tile_info
        out = gmm_v2_jax_k(lhs, rhs, group_sizes, rhs_scale=rhs_scale, rhs_bias=rhs_bias, group_offset=group_offset, lhs_scale=lhs_scale, partial_sum=partial_sum, tile_info=eff_tile_info, vmem_limit_bytes=vmem_limit_bytes, precision=precision, preferred_element_type=preferred_element_type, acc_dtype=acc_dtype, maybe_quantize_lhs=maybe_quantize_lhs, lhs_quant_dtype=lhs_quant_dtype, rhs_quant_dtype=rhs_quant_dtype, zero_initialize=zero_initialize, fuse_act=fuse_act, transpose_rhs=transpose_rhs)
        return (out, out) if return_residuals else out
    m, k = lhs.shape
    if transpose_rhs:
        g, n, _ = rhs.shape
    else:
        g, _, n = rhs.shape
    spec = bulk_slot_meta_spec(m, k, n, g, cfg=cfg)
    slot_meta = None
    if spec is not None:
        tile_m, split_m, max_slots = spec
        gs_pos = jnp.maximum(group_sizes.astype(jnp.int32), 0)
        ends = _fast_cumsum_1d(gs_pos)
        starts = ends - gs_pos
        slot_meta = build_slot_meta(jnp.clip(starts, 0, split_m), jnp.clip(ends, 0, split_m), tile_m, max_slots, m // 8)
    if transpose_rhs:
        return ragged_dot_forward_transposed_rhs_kernel(lhs, rhs, group_sizes, slot_meta, return_residuals=return_residuals, cfg=cfg)
    return ragged_dot_forward_kernel(lhs, rhs, group_sizes, slot_meta, return_residuals=return_residuals, cfg=cfg)
_GMM_V2_SUPPORTED_ACTS = frozenset({'silu', 'gelu', 'gelu_tanh', 'swigluoai', 'silu_and_mul_with_clamp'})

def _gmm_v2_validate_act(fuse_act: Any) -> Any:
    """Validates `fuse_act` against supported `gmm_v2` gated activations."""
    if fuse_act is None or fuse_act in _GMM_V2_SUPPORTED_ACTS:
        return
    if fuse_act.startswith('situ:'):
        parts = fuse_act.split(':')
        if len(parts) == 3:
            float(parts[1])
            if parts[2] != 'none':
                float(parts[2])
            return
    raise NotImplementedError(f'Unsupported activation function: {fuse_act!r}')

def _gmm_v2_apply_act(gate: Any, up: Any, fuse_act: Any) -> Any:
    """Applies the `gmm_v2` gated activation in float32."""
    if fuse_act == 'silu':
        half_g = 0.5 * gate
        return half_g * (jnp.tanh(half_g) + 1.0) * up
    if fuse_act == 'gelu':
        return jax.nn.gelu(gate, approximate=False) * up
    if fuse_act == 'gelu_tanh':
        return jax.nn.gelu(gate, approximate=True) * up
    if fuse_act == 'swigluoai':
        gate = jnp.minimum(gate, 7.0)
        up = jnp.clip(up, -7.0, 7.0)
        return (up + 1.0) * (0.5 * gate * (jnp.tanh(0.851 * gate) + 1.0))
    if fuse_act == 'silu_and_mul_with_clamp':
        gate = jnp.minimum(gate, 10.0)
        up = jnp.clip(up, -10.0, 10.0)
        half_g = 0.5 * gate
        return half_g * (jnp.tanh(half_g) + 1.0) * up
    if fuse_act.startswith('situ:'):
        _, beta_s, linear_beta_s = fuse_act.split(':')
        beta = float(beta_s)
        act_gate = beta * jnp.tanh(gate / beta) * (0.5 * (jnp.tanh(0.5 * gate) + 1.0))
        if linear_beta_s != 'none':
            linear_beta = float(linear_beta_s)
            up = linear_beta * jnp.tanh(up / linear_beta)
        return act_gate * up
    raise NotImplementedError(f'Unsupported activation function: {fuse_act!r}')
_MUST_FUSE_COUNTER = 50000

def _next_must_fuse_group() -> int:
    global _MUST_FUSE_COUNTER
    _MUST_FUSE_COUNTER += 1
    return _MUST_FUSE_COUNTER

def _gmm_v2_quantize_lhs_block(xb: Any, lhs_scale: Any, q_dtype: Any, *, mul_in_input_dtype: Any=False, must_fuse_group: Any=None) -> Any:
    """Quantizes one 2D lhs K block per row and returns `(xq, scale)`."""
    if jnp.issubdtype(q_dtype, jnp.integer):
        q_max = float(jnp.iinfo(q_dtype).max)
    else:
        q_max = float(jnp.finfo(q_dtype).max)
    if lhs_scale is not None:
        scale = lhs_scale.astype(jnp.float32)
        inv_scale = jnp.where(scale == 0.0, 0.0, 1.0 / scale)
        xq = jnp.clip(xb.astype(jnp.float32) * inv_scale, -q_max, q_max).astype(q_dtype)
        return (xq, scale)
    abs_max = _jax_k_max(jnp.abs(xb), axis=-1, keepdims=True).astype(jnp.float32)
    scale = abs_max / q_max
    inv_scale = jnp.where(scale == 0.0, jnp.zeros_like(scale), 1.0 / scale)
    if mul_in_input_dtype and xb.dtype == jnp.bfloat16:
        inv_scale_cast = inv_scale.astype(jnp.bfloat16)
        if must_fuse_group is not None:
            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(must_fuse=True, fusion_group=must_fuse_group)):
                return ((xb * inv_scale_cast).astype(q_dtype), scale)
        return ((xb * inv_scale_cast).astype(q_dtype), scale)
    if must_fuse_group is not None:
        with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(must_fuse=True, fusion_group=must_fuse_group)):
            return ((xb.astype(jnp.float32) * inv_scale).astype(q_dtype), scale)
    return ((xb.astype(jnp.float32) * inv_scale).astype(q_dtype), scale)

def _gmm_v2_dot_2d(lhs_2d: Any, rhs_2d: Any, *, transpose_rhs: Any, precision: Any) -> Any:
    """2D MXU matmul accumulating in float32."""
    if transpose_rhs:
        res = jax.lax.dot_general(lhs_2d, rhs_2d, dimension_numbers=(((1,), (1,)), ((), ())), precision=precision, preferred_element_type=jnp.float32)
        return res
    return jnp.matmul(lhs_2d.squeeze(0) if lhs_2d.ndim == 3 and lhs_2d.shape[0] == 1 and (rhs_2d.ndim == 2) else lhs_2d, rhs_2d.squeeze(0) if rhs_2d.ndim == 3 and rhs_2d.shape[0] == 1 and (lhs_2d.ndim == 2) else rhs_2d, precision=precision, preferred_element_type=jnp.float32)

def _gmm_v2_quantize_lhs_strip(x_strip: Any, lhs_scale: Any, q_dtype: Any, *, nb_lqb: int, lqb: int, step: int, must_fuse_group: Any=None) -> Any:
    """Quantizes `x_strip` `[tm, nb_lqb * lqb]` into `([nb_sub, tm, step], scale)`."""
    tm = x_strip.shape[0]
    tm_chunks = tm >> 3
    sub_per_lqb = lqb // step
    nb_sub = nb_lqb * sub_per_lqb
    if nb_lqb == 1:
        x_bt = x_strip
    else:
        x_4d = jnp.reshape(x_strip, (tm_chunks, 8, nb_lqb, lqb))
        x_bt = _jax_k_with_layout(jnp.reshape(jnp.transpose(x_4d, (2, 0, 1, 3)), (nb_lqb, tm, lqb)), minor_to_major=(2, 1, 0))
    xq_bt, row_scale_bt = _gmm_v2_quantize_lhs_block(x_bt, lhs_scale, q_dtype, mul_in_input_dtype=sub_per_lqb == 1, must_fuse_group=must_fuse_group if sub_per_lqb == 1 else None)
    if sub_per_lqb == 1:
        if must_fuse_group is not None:
            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(must_fuse=True, fusion_group=must_fuse_group)):
                xq_3d = jnp.reshape(xq_bt, (nb_sub, tm, step))
        else:
            xq_3d = jnp.reshape(xq_bt, (nb_sub, tm, step))
    else:
        xq_5d = jnp.reshape(xq_bt, (nb_lqb, tm_chunks, 8, sub_per_lqb, step))
        xq_3d = jnp.reshape(jnp.transpose(xq_5d, (0, 3, 1, 2, 4)), (nb_sub, tm, step))
    return (xq_3d, row_scale_bt)

def _gmm_v2_batch_dot_strip(cfg: Any, xq_3d: Any, row_scale_bt: Any, w_strip: Any, s_tile: Any, lhs_scale: Any, *, k0: int, strip_len: int, nb_lqb: int, sub_per_lqb: int, step: int, cols: int, must_fuse_group: Any=None) -> Any:
    """Contracts `[nb_sub, tm, step]` with single DMA `w_strip` via `BatchDot`."""
    nb_sub, tm, _ = xq_3d.shape
    qb = cfg.rhs_quant_block
    tr = cfg.transpose_rhs
    after = cfg.rhs_mode == configs.GMM_V2_RHS_AFTER_MATMUL
    if cfg.rhs_mxu_dtype is not None and w_strip.dtype != cfg.rhs_mxu_dtype:
        w_strip = w_strip.astype(cfg.rhs_mxu_dtype)
    if nb_sub == 1:
        use_bf16_scale = cfg.async_levels > 0 and cfg.fuse_act is None and (cfg.out_dtype == jnp.bfloat16) and (cfg.num_k_tiles == 1) and (tm >= 128) and (step <= 256)
        dot_dt = jnp.bfloat16 if use_bf16_scale else jnp.float32
        rs_f32 = jnp.reshape(row_scale_bt.astype(jnp.float32), (-1, 1))
        if must_fuse_group is not None:
            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(must_fuse=True, fusion_group=must_fuse_group)):
                dots_2d = _gmm_v2_dot_2d(jnp.reshape(xq_3d, (tm, step)), w_strip, transpose_rhs=tr, precision=None)
                if dot_dt != jnp.float32:
                    dots_2d = dots_2d.astype(dot_dt)
                if after:
                    assert s_tile is not None
                    b_id = k0 // qb if qb <= cfg.tile_k else 0
                    s_bcast = jnp.broadcast_to(s_tile[b_id:b_id + 1, :].astype(jnp.float32), (tm, cols)).astype(dot_dt)
                    dots_2d = dots_2d * s_bcast
                rs_bcast = jnp.broadcast_to(rs_f32, (tm, cols)).astype(dot_dt)
                return dots_2d * rs_bcast
        dots_2d = _gmm_v2_dot_2d(jnp.reshape(xq_3d, (tm, step)), w_strip, transpose_rhs=tr, precision=None)
        if dot_dt != jnp.float32:
            dots_2d = dots_2d.astype(dot_dt)
        if after:
            assert s_tile is not None
            b_id = k0 // qb if qb <= cfg.tile_k else 0
            s_bcast = jnp.broadcast_to(s_tile[b_id:b_id + 1, :].astype(jnp.float32), (tm, cols)).astype(dot_dt)
            dots_2d = dots_2d * s_bcast
        rs_bcast = jnp.broadcast_to(rs_f32, (tm, cols)).astype(dot_dt)
        return dots_2d * rs_bcast
    if tr:
        w_3d = jnp.swapaxes(jnp.reshape(w_strip, (cols, nb_sub, step)), 0, 1)
        dnums = (((2,), (2,)), ((0,), (0,)))
    else:
        w_3d = jnp.reshape(w_strip, (nb_sub, step, cols))
        dnums = (((2,), (1,)), ((0,), (0,)))
    if must_fuse_group is not None:
        with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(must_fuse=True, fusion_group=must_fuse_group)):
            dots = jax.lax.dot_general(xq_3d, w_3d, dimension_numbers=dnums, precision=None, preferred_element_type=jnp.float32)
    else:
        dots = jax.lax.dot_general(xq_3d, w_3d, dimension_numbers=dnums, precision=None, preferred_element_type=jnp.float32)
    post_s_b = None
    if after:
        assert s_tile is not None
        b_start = k0 // qb if qb <= cfg.tile_k else 0
        b_ids = [(k0 + i * step) // qb if qb <= cfg.tile_k else 0 for i in range(nb_sub)]
        if len(set(b_ids)) == 1:
            post_s_b = s_tile[b_ids[0]:b_ids[0] + 1, :].astype(jnp.float32)
        elif k0 % qb != 0 or strip_len % qb != 0:
            runs = []
            for b in b_ids:
                if runs and runs[-1][0] == b:
                    runs[-1][1] += 1
                else:
                    runs.append([b, 1])
            s_b = jnp.concatenate([jnp.broadcast_to(jnp.reshape(s_tile[b:b + 1, :].astype(jnp.float32), (1, 1, cols)), (cnt, 1, cols)) for b, cnt in runs], axis=0)
            dots = dots * s_b
        else:
            nb_q = strip_len // qb
            s_b = jnp.reshape(s_tile[b_start:b_start + nb_q, :].astype(jnp.float32), (nb_q, 1, 1, cols))
            dots = jnp.reshape(jnp.reshape(dots, (nb_q, qb // step, tm, cols)) * s_b, (nb_sub, tm, cols))
    if lhs_scale is not None:
        summed = jnp.sum(dots, axis=0)
        res = summed * jnp.reshape(row_scale_bt, (1, 1))
        return res * post_s_b if post_s_b is not None else res
    if sub_per_lqb == 1:
        dots = dots * jnp.reshape(row_scale_bt, (nb_sub, tm, 1))
    else:
        dots = jnp.reshape(jnp.reshape(dots, (nb_lqb, sub_per_lqb, tm, cols)) * jnp.reshape(row_scale_bt, (nb_lqb, 1, tm, 1)), (nb_sub, tm, cols))
    summed = jnp.sum(dots, axis=0)
    return summed * post_s_b if post_s_b is not None else summed

def _gmm_v2_accum_prequant(cfg: Any, xq: Any, row_scale: Any, slice_w_fn: Any, s_tile: Any, lqb: int, cols: int) -> Any:
    """K tile contribution from pre quantized `xq` `[tm, tk]` and row scales.

  Args:
    cfg: Kernel config.
    xq: Quantized lhs tile `[tm, tk]`.
    row_scale: Per row, per `lqb` block float32 scales `[tm, tk // lqb]`.
    slice_w_fn: `(k_off, k_len) -> rhs [k_len, cols]` single use slicer.
    s_tile: Per block rhs scales for `GMM_V2_RHS_AFTER_MATMUL`, else None.
    lqb: LHS quantization block length along K.
    cols: Output columns of this rhs slice.
  """
    qb = cfg.rhs_quant_block
    tm = cfg.tile_m
    tk = cfg.tile_k
    after = cfg.rhs_mode == configs.GMM_V2_RHS_AFTER_MATMUL
    step = math.gcd(lqb, qb) if after else lqb
    sub_per_lqb = lqb // step
    tm_chunks = tm >> 3
    max_lqb = max(1, 10 * 1024 * 1024 // max(1, sub_per_lqb * tm * cols * 4))
    strip_len = max_lqb * lqb
    num_strips = (tk + strip_len - 1) // strip_len
    w_whole = _maybe_load_whole_k_rhs(cfg, slice_w_fn, tk, num_strips)
    acc = None
    for k0 in range(0, tk, strip_len):
        k1 = min(tk, k0 + strip_len)
        nb_lqb = (k1 - k0) // lqb
        b0 = k0 // lqb
        x_strip = xq[:, k0:k1]
        if nb_lqb == 1 and sub_per_lqb == 1:
            xq_3d = jnp.reshape(x_strip, (1, tm, step))
        else:
            x_4d = jnp.reshape(x_strip, (tm_chunks, 8, nb_lqb * sub_per_lqb, step))
            xq_3d = jnp.reshape(jnp.transpose(x_4d, (2, 0, 1, 3)), (nb_lqb * sub_per_lqb, tm, step))
        rs = row_scale[:, b0:b0 + nb_lqb]
        row_scale_bt = jnp.reshape(jnp.transpose(rs, (1, 0)), (nb_lqb * tm, 1))
        part = _gmm_v2_batch_dot_strip(cfg, xq_3d, row_scale_bt, _slice_rhs_k(w_whole, slice_w_fn, k0, k1 - k0, cfg.transpose_rhs), s_tile, None, k0=k0, strip_len=k1 - k0, nb_lqb=nb_lqb, sub_per_lqb=sub_per_lqb, step=step, cols=cols)
        acc = part if acc is None else acc + part
    assert acc is not None
    return acc

def gmm_v2_prequant_block(work_k: int) -> int:
    """LHS quantization block length used by the pre quantization path."""
    return min(configs.GMM_V2_LHS_QUANT_BLOCK, work_k)

def gmm_v2_prequantize_lhs(lhs_2d: Any, q_dtype: Any, lqb: int) -> Any:
    """Dynamically quantizes `lhs_2d` `[M, K]` per row and `lqb` block.

  Matches the in kernel quantizer bit for bit: `scale = absmax / q_max` and
  `xq = (x * (1 / scale)).astype(q_dtype)` with zero scales mapped to zero.

  Args:
    lhs_2d: Unquantized lhs, `K % lqb == 0`.
    q_dtype: Quantized dtype.
    lqb: Block length along K.

  Returns:
    `(xq [M, K], scale [M, K // lqb] float32)`.
  """
    m, k = lhs_2d.shape
    if jnp.issubdtype(q_dtype, jnp.integer):
        q_max = float(jnp.iinfo(q_dtype).max)
    else:
        q_max = float(jnp.finfo(q_dtype).max)
    xq_parts = []
    s_parts = []
    for b in range(k // lqb):
        xb = lhs_2d[:, b * lqb:(b + 1) * lqb]
        sc = jnp.max(jnp.abs(xb), axis=1, keepdims=True).astype(jnp.float32) / q_max
        inv = jnp.where(sc == 0.0, jnp.zeros_like(sc), 1.0 / sc)
        xq_parts.append((xb.astype(jnp.float32) * inv).astype(q_dtype))
        s_parts.append(sc)
    return (jnp.concatenate(xq_parts, axis=1), jnp.concatenate(s_parts, axis=1))

def _gmm_v2_quantize_lhs_2d_bf16(x_2d: Any, lhs_scale: Any, q_dtype: Any, lqb: int) -> Any:
    """Quantizes `x_2d` `[tm, tk]` per `lqb` block and rescales to `bfloat16`."""
    tm, tk = x_2d.shape
    tm_chunks = tm >> 3
    tk_bulk = tk // lqb * lqb
    parts = []
    if tk_bulk > 0:
        nb_lqb = tk_bulk // lqb
        if nb_lqb == 1:
            xq_b, rs_b = _gmm_v2_quantize_lhs_block(x_2d[:, :tk_bulk], lhs_scale, q_dtype)
            parts.append((xq_b.astype(jnp.float32) * rs_b).astype(jnp.bfloat16))
        else:
            x_4d = jnp.reshape(x_2d[:, :tk_bulk], (tm_chunks, 8, nb_lqb, lqb))
            x_bt = _jax_k_with_layout(jnp.reshape(jnp.transpose(x_4d, (2, 0, 1, 3)), (nb_lqb * tm, lqb)), minor_to_major=(1, 0))
            xq_bt, rs_bt = _gmm_v2_quantize_lhs_block(x_bt, lhs_scale, q_dtype)
            deq_bt = (xq_bt.astype(jnp.float32) * rs_bt).astype(jnp.bfloat16)
            deq_4d = jnp.reshape(deq_bt, (nb_lqb, tm_chunks, 8, lqb))
            parts.append(jnp.reshape(jnp.transpose(deq_4d, (1, 2, 0, 3)), (tm, tk_bulk)))
    if tk_bulk < tk:
        xq_r, rs_r = _gmm_v2_quantize_lhs_block(x_2d[:, tk_bulk:], lhs_scale, q_dtype)
        parts.append((xq_r.astype(jnp.float32) * rs_r).astype(jnp.bfloat16))
    if len(parts) == 1:
        return parts[0]
    return jnp.concatenate(parts, axis=1)

def _gmm_v2_whole_k_rhs(slice_w_fn: Any, tk: int) -> Any:
    """Fetches one whole K rhs slice for static K strips to read from VMEM.

  A K strip of an expert cuts the 2nd minor dimension of the weights, which
  large tiled HBM weights cannot serve without a full relayout copy. The
  barrier stops XLA from folding the strips back into per strip HBM slices.
  """
    return jax.lax.optimization_barrier(slice_w_fn(0, tk))

def _maybe_load_whole_k_rhs(cfg: Any, slice_w_fn: Any, tk: int, num_slices: int, *, force: Any=False, rhs_is_4d: Any=False) -> Any:
    """Loads one whole K RHS tile when async pipelining would fragment 3D K."""
    if rhs_is_4d or (not force and (num_slices <= 1 or cfg.async_levels == 0)):
        return None
    w_whole = _gmm_v2_whole_k_rhs(slice_w_fn, tk)
    if cfg.rhs_mxu_dtype is not None and w_whole.dtype != cfg.rhs_mxu_dtype:
        w_whole = w_whole.astype(cfg.rhs_mxu_dtype)
    return w_whole

def _slice_rhs_k(w_whole: Any, slice_w_fn: Any, k0: int, k_len: int, transpose_rhs: Any) -> Any:
    """Slices `k_len` columns or rows from preloaded `w_whole` or via HBM DMA."""
    if w_whole is None:
        return slice_w_fn(k0, k_len)
    return w_whole[:, k0:k0 + k_len] if transpose_rhs else w_whole[k0:k0 + k_len, :]

def _gmm_v2_accum_one_rhs(cfg: Any, x_masked: Any, slice_w_fn: Any, s_tile: Any, lhs_scale: Any, cols: int, *, rhs_is_4d: Any=False) -> Any:
    """Computes float32 K tile contribution `[tm, cols]` via single use slices."""
    tm = cfg.tile_m
    tk = cfg.tile_k
    qb = cfg.rhs_quant_block
    tr = cfg.transpose_rhs
    if cfg.rhs_mode == configs.GMM_V2_RHS_BEFORE_MATMUL:
        assert s_tile is not None
        deq_dtype = x_masked.dtype
        elem_b = jnp.dtype(deq_dtype).itemsize
        max_deq_bytes = 20 * 1024 * 1024
        max_strip = tk if tk * cols * elem_b <= max_deq_bytes else max(qb, 1024 // qb * qb)
        acc_part = None
        strips: list[tuple[int, int]] = []
        for k0 in range(0, tk, max_strip):
            strips.append((k0, min(tk, k0 + max_strip)))
        w_full = _gmm_v2_whole_k_rhs(slice_w_fn, tk) if len(strips) > 1 else None
        for k0, k1 in strips:
            sub_len = k1 - k0
            nb = sub_len // qb
            b0 = k0 // qb
            if w_full is None:
                w_raw = slice_w_fn(k0, sub_len)
            elif tr:
                w_raw = w_full[:, k0:k1]
            else:
                w_raw = w_full[k0:k1, :]
            if tr:
                w_raw = jnp.swapaxes(w_raw, 0, 1)
            s_strip = s_tile if nb == s_tile.shape[0] else s_tile[b0:b0 + nb]
            if cfg.async_levels == 0:
                w_sub = jnp.reshape(w_raw.astype(jnp.float32), (nb, qb, cols))
                s_sub = jnp.reshape(s_strip.astype(jnp.float32), (nb, 1, cols))
                w_deq = jnp.reshape((w_sub * s_sub).astype(deq_dtype), (sub_len, cols))
                sub_dot = jnp.matmul(x_masked[:, k0:k1], w_deq, precision=cfg.precision, preferred_element_type=jnp.float32)
            elif qb % 8 == 0:
                x_strip = x_masked[:, k0:k1]
                with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(must_fuse=True, fusion_group=_next_must_fuse_group())):
                    if s_strip.ndim == 3 and s_strip.dtype != deq_dtype:
                        s_bcast = jnp.broadcast_to(jnp.reshape(s_strip, (nb, 1, 1, cols)), (nb, qb // 8, 8, cols)).astype(deq_dtype)
                    else:
                        s_cast = jnp.reshape(s_strip, (nb, cols)).astype(deq_dtype)
                        s_bcast = jnp.broadcast_to(jnp.reshape(s_cast, (nb, 1, 1, cols)), (nb, qb // 8, 8, cols))
                    w_deq = w_raw.astype(deq_dtype) * jnp.reshape(s_bcast, (sub_len, cols))
                    sub_dot = jnp.matmul(x_strip.squeeze(0) if x_strip.ndim == 3 and x_strip.shape[0] == 1 and (w_deq.ndim == 2) else x_strip, w_deq.squeeze(0) if w_deq.ndim == 3 and w_deq.shape[0] == 1 and (x_strip.ndim == 2) else w_deq, precision=cfg.precision, preferred_element_type=jnp.float32)
            else:
                w_sub = jnp.reshape(w_raw.astype(deq_dtype), (nb, qb, cols))
                s_sub = jnp.reshape(s_strip.astype(deq_dtype), (nb, 1, cols))
                w_deq = jnp.reshape(w_sub * s_sub, (sub_len, cols))
                sub_dot = jnp.matmul(x_masked[:, k0:k1], w_deq, precision=cfg.precision, preferred_element_type=jnp.float32)
            acc_part = sub_dot if acc_part is None else acc_part + sub_dot
        assert acc_part is not None
        return acc_part
    if not cfg.quantize_lhs:
        if cfg.rhs_mode == configs.GMM_V2_RHS_AFTER_MATMUL and qb < tk:
            assert s_tile is not None
            acc_part = None
            for b in range(tk // qb):
                k0, k1 = (b * qb, (b + 1) * qb)
                w_sub = slice_w_fn(k0, qb)
                if w_sub.dtype != x_masked.dtype:
                    w_sub = w_sub.astype(x_masked.dtype)
                sub = _gmm_v2_dot_2d(x_masked[:, k0:k1], w_sub, transpose_rhs=tr, precision=cfg.precision) * s_tile[b:b + 1, :].astype(jnp.float32)
                acc_part = sub if acc_part is None else acc_part + sub
            assert acc_part is not None
            return acc_part
        w = slice_w_fn(0, tk)
        if w.dtype != x_masked.dtype:
            w = w.astype(x_masked.dtype)
        part = _gmm_v2_dot_2d(x_masked, w, transpose_rhs=tr, precision=cfg.precision)
        if cfg.rhs_mode == configs.GMM_V2_RHS_AFTER_MATMUL:
            assert s_tile is not None
            part = part * s_tile[0:1, :].astype(jnp.float32)
        return part
    lqb = configs.GMM_V2_LHS_QUANT_BLOCK
    after = cfg.rhs_mode == configs.GMM_V2_RHS_AFTER_MATMUL
    tk_bulk = tk // lqb * lqb
    step = math.gcd(lqb, qb) if after else lqb
    sub_per_lqb = lqb // step
    max_lqb = max(1, (16 if tm >= 384 else 10) * 1024 * 1024 // max(1, sub_per_lqb * tm * cols * 4))
    strip_k = max_lqb * lqb
    if not after and tm >= 128 and (tk >= lqb) and (sub_per_lqb == 1) and (lhs_scale is None):
        k_ranges = [(k0, min(k0 + lqb, tk)) for k0 in range(0, tk, lqb)]
        q_dt = cfg.lhs_quant_dtype
        q_max = float(jnp.iinfo(q_dt).max if jnp.issubdtype(q_dt, jnp.integer) else jnp.finfo(q_dt).max)
        w_whole = _maybe_load_whole_k_rhs(cfg, slice_w_fn, tk, len(k_ranges), force=tk_bulk < tk, rhs_is_4d=rhs_is_4d)
        max_per_group = 4 if tm <= 384 else 2
        block_groups = [k_ranges[i:i + max_per_group] for i in range(0, len(k_ranges), max_per_group)]
        inv_q_max = jnp.float32(1.0 / q_max)
        q_max_f32 = jnp.float32(q_max)
        eps_f32 = jnp.float32(1e-12)
        acc_2d = None
        for grp in block_groups:
            fg_h = _next_must_fuse_group()
            h_meta = []
            for k0, k1 in grp:
                xb = x_masked[:, k0:k1]
                abs_max = _jax_k_max(jnp.abs(xb), axis=-1, keepdims=True).astype(jnp.float32)
                if w_whole is not None:
                    w_k = w_whole[:, k0:k1] if tr else w_whole[k0:k1, :]
                else:
                    w_k = slice_w_fn(k0, k1 - k0)
                    if cfg.rhs_mxu_dtype is not None and w_k.dtype != cfg.rhs_mxu_dtype:
                        w_k = w_k.astype(cfg.rhs_mxu_dtype)
                h_meta.append((k0, k1, abs_max, w_k))
            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(must_fuse=True, fusion_group=fg_h)):
                for k0, k1, abs_max, w_k in h_meta:
                    xb_in = x_masked[:, k0:k1]
                    safe_max = jnp.maximum(abs_max, eps_f32)
                    row_scale_2d = safe_max * inv_q_max
                    inv_scale = q_max_f32 / safe_max
                    inv_scale_cast = inv_scale.astype(jnp.bfloat16) if xb_in.dtype == jnp.bfloat16 else inv_scale
                    xq_2d = (xb_in * inv_scale_cast).astype(q_dt)
                    dot_2d = _gmm_v2_dot_2d(xq_2d, w_k, transpose_rhs=tr, precision=None)
                    part = dot_2d * jnp.broadcast_to(row_scale_2d, (tm, cols))
                    acc_2d = part if acc_2d is None else acc_2d + part
        assert acc_2d is not None
        return acc_2d
    if not after and tk > lqb and (tk_bulk < tk or (strip_k < tk_bulk and tm < 384)) and jnp.issubdtype(cfg.lhs_quant_dtype, jnp.floating):
        x_q_bf16 = _gmm_v2_quantize_lhs_2d_bf16(x_masked, lhs_scale, cfg.lhs_quant_dtype, lqb)
        w_full = slice_w_fn(0, tk)
        if cfg.rhs_mxu_dtype is not None and w_full.dtype != cfg.rhs_mxu_dtype:
            w_full = w_full.astype(cfg.rhs_mxu_dtype)
        return _gmm_v2_dot_2d(x_q_bf16, w_full, transpose_rhs=tr, precision=None)
    if not after and tm >= 384 and (tk_bulk == tk) and (tk > lqb) and (sub_per_lqb == 1):
        lqb_blocks = list(range(0, tk, lqb))
        q_blocks = []
        w_blocks = []
        for k0 in lqb_blocks:
            xq_2d, row_scale_2d = _gmm_v2_quantize_lhs_block(x_masked[:, k0:k0 + lqb], lhs_scale, cfg.lhs_quant_dtype, mul_in_input_dtype=True)
            w_k = slice_w_fn(k0, lqb)
            if cfg.rhs_mxu_dtype is not None and w_k.dtype != cfg.rhs_mxu_dtype:
                w_k = w_k.astype(cfg.rhs_mxu_dtype)
            q_blocks.append((xq_2d, row_scale_2d))
            w_blocks.append(w_k)
        fg = _next_must_fuse_group() if lhs_scale is None else None
        acc_2d = None
        if fg is not None:
            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(must_fuse=True, fusion_group=fg)):
                for (xq_2d, row_scale_2d), w_k in zip(q_blocks, w_blocks):
                    dot_2d = _gmm_v2_dot_2d(xq_2d, w_k, transpose_rhs=tr, precision=None)
                    part = dot_2d * jnp.broadcast_to(row_scale_2d, (tm, cols))
                    acc_2d = part if acc_2d is None else acc_2d + part
        else:
            for (xq_2d, row_scale_2d), w_k in zip(q_blocks, w_blocks):
                dot_2d = _gmm_v2_dot_2d(xq_2d, w_k, transpose_rhs=tr, precision=None)
                part = dot_2d * jnp.broadcast_to(row_scale_2d, (tm, cols))
                acc_2d = part if acc_2d is None else acc_2d + part
        assert acc_2d is not None
        return acc_2d
    num_k_slices = len(range(0, tk_bulk, strip_k)) + (1 if tk_bulk < tk else 0)
    w_whole = _maybe_load_whole_k_rhs(cfg, slice_w_fn, tk, num_k_slices, rhs_is_4d=rhs_is_4d)
    acc_total = None
    if tk_bulk > 0:
        for k0 in range(0, tk_bulk, strip_k):
            k1 = min(tk_bulk, k0 + strip_k)
            cur_len = k1 - k0
            nb_lqb = cur_len // lqb
            w_strip = _slice_rhs_k(w_whole, slice_w_fn, k0, cur_len, tr)
            fg = _next_must_fuse_group() if lhs_scale is None and sub_per_lqb == 1 and (tm >= 128) else None
            xq_3d, row_scale_bt = _gmm_v2_quantize_lhs_strip(x_masked[:, k0:k1], lhs_scale, cfg.lhs_quant_dtype, nb_lqb=nb_lqb, lqb=lqb, step=step, must_fuse_group=fg)
            strip_part = _gmm_v2_batch_dot_strip(cfg, xq_3d, row_scale_bt, w_strip, s_tile, lhs_scale, k0=k0, strip_len=cur_len, nb_lqb=nb_lqb, sub_per_lqb=sub_per_lqb, step=step, cols=cols, must_fuse_group=fg)
            acc_total = strip_part if acc_total is None else acc_total + strip_part
    if tk_bulk < tk:
        rem_len = tk - tk_bulk
        rem_step = math.gcd(rem_len, qb) if after else rem_len
        w_rem = _slice_rhs_k(w_whole, slice_w_fn, tk_bulk, rem_len, tr)
        fg_rem = _next_must_fuse_group() if lhs_scale is None and rem_len == rem_step and (tm >= 128) else None
        xq_rem, rs_rem = _gmm_v2_quantize_lhs_strip(x_masked[:, tk_bulk:tk], lhs_scale, cfg.lhs_quant_dtype, nb_lqb=1, lqb=rem_len, step=rem_step, must_fuse_group=fg_rem)
        rem_part = _gmm_v2_batch_dot_strip(cfg, xq_rem, rs_rem, w_rem, s_tile, lhs_scale, k0=tk_bulk, strip_len=rem_len, nb_lqb=1, sub_per_lqb=rem_len // rem_step, step=rem_step, cols=cols, must_fuse_group=fg_rem)
        acc_total = rem_part if acc_total is None else acc_total + rem_part
    assert acc_total is not None
    return acc_total

def _gmm_v2_accum_split_gate_up(cfg: Any, x_masked: Any, slice_wg_fn: Any, slice_wu_fn: Any, s_g: Any, s_u: Any, lhs_scale: Any) -> Any:
    """Computes `(gate_part, up_part)` when `num_n_tiles > 1` without concat."""
    tn = cfg.tile_n
    if not cfg.quantize_lhs or cfg.rhs_mode == configs.GMM_V2_RHS_BEFORE_MATMUL:
        return (_gmm_v2_accum_one_rhs(cfg, x_masked, slice_wg_fn, s_g, lhs_scale, tn), _gmm_v2_accum_one_rhs(cfg, x_masked, slice_wu_fn, s_u, lhs_scale, tn))
    tm = cfg.tile_m
    tk = cfg.tile_k
    qb = cfg.rhs_quant_block
    lqb = configs.GMM_V2_LHS_QUANT_BLOCK
    after = cfg.rhs_mode == configs.GMM_V2_RHS_AFTER_MATMUL
    tk_bulk = tk // lqb * lqb
    step = math.gcd(lqb, qb) if after else lqb
    sub_per_lqb = lqb // step
    max_lqb = max(1, (16 if tm >= 512 else 8) * 1024 * 1024 // max(1, sub_per_lqb * tm * tn * 4))
    strip_k = max_lqb * lqb
    if not after and tm >= 128 and (tk >= lqb) and (sub_per_lqb == 1) and (lhs_scale is None):
        tr = cfg.transpose_rhs
        k_ranges = [(k0, min(k0 + lqb, tk)) for k0 in range(0, tk, lqb)]
        q_dt = cfg.lhs_quant_dtype
        q_max = float(jnp.iinfo(q_dt).max if jnp.issubdtype(q_dt, jnp.integer) else jnp.finfo(q_dt).max)
        wg_whole = _gmm_v2_whole_k_rhs(slice_wg_fn, tk)
        wu_whole = _gmm_v2_whole_k_rhs(slice_wu_fn, tk)
        if cfg.rhs_mxu_dtype is not None and wg_whole.dtype != cfg.rhs_mxu_dtype:
            wg_whole = wg_whole.astype(cfg.rhs_mxu_dtype)
            wu_whole = wu_whole.astype(cfg.rhs_mxu_dtype)
        max_per_group = 4 if tm <= 384 else 2
        block_groups = [k_ranges[i:i + max_per_group] for i in range(0, len(k_ranges), max_per_group)]
        inv_q_max = jnp.float32(1.0 / q_max)
        q_max_f32 = jnp.float32(q_max)
        eps_f32 = jnp.float32(1e-12)
        acc_g = None
        acc_u = None
        for grp in block_groups:
            g_meta = []
            u_meta = []
            for k0, k1 in grp:
                xb = x_masked[:, k0:k1]
                abs_max = _jax_k_max(jnp.abs(xb), axis=-1, keepdims=True).astype(jnp.float32)
                wg_k = wg_whole[:, k0:k1] if tr else wg_whole[k0:k1, :]
                wu_k = wu_whole[:, k0:k1] if tr else wu_whole[k0:k1, :]
                g_meta.append((k0, k1, abs_max, wg_k))
                u_meta.append((k0, k1, abs_max, wu_k))
            fg_g = _next_must_fuse_group()
            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(must_fuse=True, fusion_group=fg_g)):
                for k0, k1, abs_max, wg_k in g_meta:
                    xb_in = x_masked[:, k0:k1]
                    safe_max = jnp.maximum(abs_max, eps_f32)
                    row_scale_2d = safe_max * inv_q_max
                    inv_scale = q_max_f32 / safe_max
                    inv_scale_cast = inv_scale.astype(jnp.bfloat16) if xb_in.dtype == jnp.bfloat16 else inv_scale
                    xq_2d = (xb_in * inv_scale_cast).astype(q_dt)
                    dg = _gmm_v2_dot_2d(xq_2d, wg_k, transpose_rhs=tr, precision=None)
                    pg = dg * jnp.broadcast_to(row_scale_2d, (tm, tn))
                    acc_g = pg if acc_g is None else acc_g + pg
            fg_u = _next_must_fuse_group()
            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(must_fuse=True, fusion_group=fg_u)):
                for k0, k1, abs_max, wu_k in u_meta:
                    xb_in = x_masked[:, k0:k1]
                    safe_max = jnp.maximum(abs_max, eps_f32)
                    row_scale_2d = safe_max * inv_q_max
                    inv_scale = q_max_f32 / safe_max
                    inv_scale_cast = inv_scale.astype(jnp.bfloat16) if xb_in.dtype == jnp.bfloat16 else inv_scale
                    xq_2d = (xb_in * inv_scale_cast).astype(q_dt)
                    du = _gmm_v2_dot_2d(xq_2d, wu_k, transpose_rhs=tr, precision=None)
                    pu = du * jnp.broadcast_to(row_scale_2d, (tm, tn))
                    acc_u = pu if acc_u is None else acc_u + pu
        assert acc_g is not None and acc_u is not None
        return (acc_g, acc_u)
    if not after and tk > lqb and (tk_bulk < tk or (strip_k < tk_bulk and tm < 512)) and jnp.issubdtype(cfg.lhs_quant_dtype, jnp.floating):
        x_q_bf16 = _gmm_v2_quantize_lhs_2d_bf16(x_masked, lhs_scale, cfg.lhs_quant_dtype, lqb)
        wg = slice_wg_fn(0, tk)
        wu = slice_wu_fn(0, tk)
        if cfg.rhs_mxu_dtype is not None and wg.dtype != cfg.rhs_mxu_dtype:
            wg = wg.astype(cfg.rhs_mxu_dtype)
            wu = wu.astype(cfg.rhs_mxu_dtype)
        return (_gmm_v2_dot_2d(x_q_bf16, wg, transpose_rhs=cfg.transpose_rhs, precision=None), _gmm_v2_dot_2d(x_q_bf16, wu, transpose_rhs=cfg.transpose_rhs, precision=None))
    if not after and tm >= 512 and (tk_bulk == tk) and (tk > lqb) and (sub_per_lqb == 1):
        tr = cfg.transpose_rhs
        wg = _gmm_v2_whole_k_rhs(slice_wg_fn, tk)
        wu = _gmm_v2_whole_k_rhs(slice_wu_fn, tk)
        if cfg.rhs_mxu_dtype is not None and wg.dtype != cfg.rhs_mxu_dtype:
            wg = wg.astype(cfg.rhs_mxu_dtype)
            wu = wu.astype(cfg.rhs_mxu_dtype)
        acc_g = None
        acc_u = None
        for k0 in range(0, tk, lqb):
            xq_2d, row_scale_2d = _gmm_v2_quantize_lhs_block(x_masked[:, k0:k0 + lqb], lhs_scale, cfg.lhs_quant_dtype, mul_in_input_dtype=True)
            rs_bcast = jnp.broadcast_to(row_scale_2d, (tm, tn))
            wg_k = wg[:, k0:k0 + lqb] if tr else wg[k0:k0 + lqb, :]
            wu_k = wu[:, k0:k0 + lqb] if tr else wu[k0:k0 + lqb, :]
            dg = _gmm_v2_dot_2d(xq_2d, wg_k, transpose_rhs=tr, precision=None)
            du = _gmm_v2_dot_2d(xq_2d, wu_k, transpose_rhs=tr, precision=None)
            pg = dg * rs_bcast
            pu = du * rs_bcast
            acc_g = pg if acc_g is None else acc_g + pg
            acc_u = pu if acc_u is None else acc_u + pu
        assert acc_g is not None and acc_u is not None
        return (acc_g, acc_u)
    tr = cfg.transpose_rhs
    num_k_slices = len(range(0, tk_bulk, strip_k)) + (1 if tk_bulk < tk else 0)
    wg_whole = _maybe_load_whole_k_rhs(cfg, slice_wg_fn, tk, num_k_slices)
    wu_whole = _maybe_load_whole_k_rhs(cfg, slice_wu_fn, tk, num_k_slices)
    acc_g = None
    acc_u = None
    if tk_bulk > 0:
        for k0 in range(0, tk_bulk, strip_k):
            k1 = min(tk_bulk, k0 + strip_k)
            cur_len = k1 - k0
            nb_lqb = cur_len // lqb
            xq_3d, row_scale_bt = _gmm_v2_quantize_lhs_strip(x_masked[:, k0:k1], lhs_scale, cfg.lhs_quant_dtype, nb_lqb=nb_lqb, lqb=lqb, step=step)
            sg = _gmm_v2_batch_dot_strip(cfg, xq_3d, row_scale_bt, _slice_rhs_k(wg_whole, slice_wg_fn, k0, cur_len, tr), s_g, lhs_scale, k0=k0, strip_len=cur_len, nb_lqb=nb_lqb, sub_per_lqb=sub_per_lqb, step=step, cols=tn)
            su = _gmm_v2_batch_dot_strip(cfg, xq_3d, row_scale_bt, _slice_rhs_k(wu_whole, slice_wu_fn, k0, cur_len, tr), s_u, lhs_scale, k0=k0, strip_len=cur_len, nb_lqb=nb_lqb, sub_per_lqb=sub_per_lqb, step=step, cols=tn)
            acc_g = sg if acc_g is None else acc_g + sg
            acc_u = su if acc_u is None else acc_u + su
    if tk_bulk < tk:
        rem_len = tk - tk_bulk
        rem_step = math.gcd(rem_len, qb) if after else rem_len
        xq_rem, rs_rem = _gmm_v2_quantize_lhs_strip(x_masked[:, tk_bulk:tk], lhs_scale, cfg.lhs_quant_dtype, nb_lqb=1, lqb=rem_len, step=rem_step)
        sg = _gmm_v2_batch_dot_strip(cfg, xq_rem, rs_rem, _slice_rhs_k(wg_whole, slice_wg_fn, tk_bulk, rem_len, tr), s_g, lhs_scale, k0=tk_bulk, strip_len=rem_len, nb_lqb=1, sub_per_lqb=rem_len // rem_step, step=rem_step, cols=tn)
        su = _gmm_v2_batch_dot_strip(cfg, xq_rem, rs_rem, _slice_rhs_k(wu_whole, slice_wu_fn, tk_bulk, rem_len, tr), s_u, lhs_scale, k0=tk_bulk, strip_len=rem_len, nb_lqb=1, sub_per_lqb=rem_len // rem_step, step=rem_step, cols=tn)
        acc_g = sg if acc_g is None else acc_g + sg
        acc_u = su if acc_u is None else acc_u + su
    assert acc_g is not None and acc_u is not None
    return (acc_g, acc_u)

def gmm_v2_max_tiles(size_m: int, num_local_groups: int, tile_m: int) -> int:
    """Tight static upper bound on active 8 row aligned M tiles for one shard."""
    return max(1, min(max(1, size_m), (size_m + 7 * num_local_groups) // tile_m + num_local_groups))

def build_gmm_v2_tile_meta(group_sizes: Any, group_offset: Any, *, num_local_groups: int, size_m: int, padded_m: int, tile_m: int) -> Any:
    """Builds packed SMEM metadata for `gmm_v2_jax_k` without HBM gathers.

  Layout of returned `int32[3 * stride]` SMEM array (`stride = max_tiles + 8`):
    - `[0 : stride - 1]`: `g_local`
    - `[stride - 1]`: first row of the local group range
    - `[stride : 2 * stride - 1]`: `chunk_start` (`row_start >> 3`)
    - `[2 * stride - 1]`: `total_tiles` (active M tiles on this shard)
    - `[2 * stride : 3 * stride - 1]`: `local_start | (local_end << 16)`, row
      offsets within the tile
    - `[3 * stride - 1]`: end row of the local group range

  Args:
    group_sizes: `int32[G_total]` row counts per global group.
    group_offset: Optional scalar or `int32[1]` first global group on shard.
    num_local_groups: Number of groups stored in local `rhs` (`G_local`).
    size_m: Unpadded row count of `lhs`.
    padded_m: Row count of 8 row aligned `lhs` (`>= tile_m`, divisible by 8).
    tile_m: Rows per M tile (divisible by 8).

  Returns:
    SMEM tagged `int32[3 * stride]` metadata vector.
  """
    if tile_m > 65535:
        raise ValueError(f'tile_m={tile_m} exceeds the 16 bit row offset field.')
    gs = jnp.maximum(group_sizes.astype(jnp.int32), 0)
    g_total = gs.shape[0]
    g_vec = num_local_groups
    l_ids = jnp.arange(g_vec, dtype=jnp.int32)
    loc_iota = l_ids[:, None]
    g_iota = jnp.arange(g_total, dtype=jnp.int32)[None, :]
    g_diff = g_iota - loc_iota
    if group_offset is not None:
        g_diff = g_diff - jnp.broadcast_to(jnp.reshape(group_offset, (1, 1)).astype(jnp.int32), (g_vec, g_total))
    st_mask = g_diff < jnp.int32(0)
    en_mask = g_diff <= jnp.int32(0)

    def _keep_vmem_1d(arr: Any) -> Any:
        if 1 < arr.shape[0] <= 32 and _JAX_K_LOOP_DEPTH == 0:
            return _jax_k_color(arr, 'vmem', is_output=True)
        return arr
    st_raw = _keep_vmem_1d(jnp.sum(jnp.where(st_mask, gs[None, :], jnp.int32(0)), axis=1, dtype=jnp.int32))
    en_raw = _keep_vmem_1d(jnp.sum(jnp.where(en_mask, gs[None, :], jnp.int32(0)), axis=1, dtype=jnp.int32))
    st = _keep_vmem_1d(jnp.clip(st_raw, 0, size_m))
    en = _keep_vmem_1d(jnp.clip(en_raw, 0, size_m))
    active = en > st
    aligned_chunk = st >> 3
    aligned_row = aligned_chunk << 3
    tile_m_chunks = tile_m >> 3
    num_padded_chunks = padded_m >> 3
    max_chunk = max(0, num_padded_chunks - tile_m_chunks)
    max_row = max_chunk << 3
    upper_bulk_row = max_row if max_row > 0 else padded_m
    crosses_max = (aligned_row < jnp.int32(max_row)) & (en > jnp.int32(max_row)) if max_row > 0 else jnp.zeros_like(active)
    eff_end_bulk = jnp.where(crosses_max, jnp.int32(max_row), en)
    if tile_m & tile_m - 1 == 0:
        shift_m = tile_m.bit_length() - 1
        raw_tiles = eff_end_bulk - aligned_row + jnp.int32(tile_m - 1) >> jnp.int32(shift_m)
    else:
        raw_tiles = (eff_end_bulk - aligned_row + jnp.int32(tile_m - 1)) // jnp.int32(tile_m)
    tiles_per_g = _keep_vmem_1d(jnp.where(active, raw_tiles + crosses_max.astype(jnp.int32), 0))
    cum_tiles = _keep_vmem_1d(jnp.sum(jnp.where(l_ids[:, None] >= l_ids[None, :], tiles_per_g[None, :], jnp.int32(0)), axis=1, dtype=jnp.int32))
    stride = gmm_v2_max_tiles(size_m, num_local_groups, tile_m) + 8
    t_ids = jnp.arange(stride, dtype=jnp.int32)
    base_chunks = _keep_vmem_1d(aligned_chunk - (cum_tiles - tiles_per_g) * jnp.int32(tile_m_chunks))
    g_all = jnp.sum((t_ids[:, None] >= cum_tiles[None, :]).astype(jnp.int32), axis=1, dtype=jnp.int32)
    g_t = jnp.minimum(g_all, jnp.int32(num_local_groups - 1))
    eq_mask = g_t[:, None] == l_ids[None, :]
    base_t = jnp.sum(jnp.where(eq_mask, base_chunks[None, :], jnp.int32(0)), axis=1, dtype=jnp.int32)
    st_t = jnp.sum(jnp.where(eq_mask, st[None, :], jnp.int32(0)), axis=1, dtype=jnp.int32)
    en_t = jnp.sum(jnp.where(eq_mask, en[None, :], jnp.int32(0)), axis=1, dtype=jnp.int32)
    raw_chunk = base_t + t_ids * jnp.int32(tile_m_chunks)
    chunk_start = jnp.clip(raw_chunk, 0, max_chunk)
    row_start = chunk_start << 3
    raw_row = raw_chunk << jnp.int32(3)
    in_tail = raw_chunk >= jnp.int32(max_chunk) if max_row > 0 else jnp.zeros_like(raw_chunk, dtype=jnp.bool_)
    tile_st = jnp.where(in_tail, jnp.maximum(st_t, jnp.int32(max_row)), jnp.maximum(st_t, raw_row))
    tile_en = jnp.where(in_tail, en_t, jnp.minimum(en_t, jnp.minimum(raw_row + jnp.int32(tile_m), jnp.int32(upper_bulk_row))))
    valid_slot = g_all < jnp.int32(num_local_groups)
    local_start = jnp.where(valid_slot, jnp.clip(tile_st - row_start, 0, tile_m), jnp.int32(0))
    local_end = jnp.where(valid_slot, jnp.clip(tile_en - row_start, 0, tile_m), jnp.int32(0))
    w_offs = local_start | local_end << jnp.int32(16)
    is_footer = t_ids == jnp.int32(stride - 1)
    last_crosses = (st_t >> 3 < jnp.int32(max_chunk)) & (en_t > jnp.int32(max_row)) if max_row > 0 else jnp.zeros_like(is_footer)
    last_eff_end = jnp.where(last_crosses, jnp.int32(max_row), en_t)
    if tile_m & tile_m - 1 == 0:
        shift_m = tile_m.bit_length() - 1
        footer_raw_tiles = last_eff_end - (st_t >> 3 << 3) + jnp.int32(tile_m - 1) >> jnp.int32(shift_m)
    else:
        footer_raw_tiles = (last_eff_end - (st_t >> 3 << 3) + jnp.int32(tile_m - 1)) // jnp.int32(tile_m)
    footer_tiles_last = jnp.where(en_t > st_t, footer_raw_tiles + last_crosses.astype(jnp.int32), jnp.int32(0))
    if tile_m_chunks & tile_m_chunks - 1 == 0:
        shift_m_chunks = tile_m_chunks.bit_length() - 1
        footer_prev_tiles = (st_t >> 3) - base_t >> jnp.int32(shift_m_chunks)
    else:
        footer_prev_tiles = ((st_t >> 3) - base_t) // jnp.int32(tile_m_chunks)
    footer_total_tiles = footer_prev_tiles + footer_tiles_last
    w_chunk = jnp.where(is_footer, footer_total_tiles, chunk_start)
    if num_local_groups <= 256 and max_chunk <= 4095 and (tile_m <= 255):
        pack_tag = 2
        hi_start = local_start >= jnp.int32(8)
        mid_bits = jnp.where(hi_start, (local_start & jnp.int32(255)) << jnp.int32(8) | jnp.int32(1 << 23), (chunk_start & jnp.int32(4095)) << jnp.int32(8) | (local_start & jnp.int32(7)) << jnp.int32(20))
        w_g_slot = g_t & jnp.int32(255) | mid_bits | local_end << jnp.int32(24)
    elif padded_m >= size_m + tile_m and num_local_groups <= 256 and (max_chunk <= 4095) and (tile_m <= 511):
        pack_tag = 3
        w_g_slot = g_t & jnp.int32(255) | (chunk_start & jnp.int32(4095)) << jnp.int32(8) | (local_start & jnp.int32(7)) << jnp.int32(20) | local_end << jnp.int32(23)
    elif num_local_groups <= 32767 and max_chunk <= 65535:
        pack_tag = 1
        w_g_slot = g_t & jnp.int32(32767) | chunk_start << jnp.int32(15)
    else:
        pack_tag = 0
        w_g_slot = g_t
    if pack_tag >= 2:
        w_g = jnp.where(is_footer, st[:1] | jnp.int32(pack_tag << 28), jnp.where(t_ids == jnp.int32(stride - 2), footer_total_tiles, jnp.where(t_ids == jnp.int32(stride - 3), en_t, jnp.where(t_ids == jnp.int32(stride - 4), jnp.int32(max_chunk), w_g_slot))))
        return _color_smem(w_g)
    w_g = jnp.where(is_footer, st[:1] | jnp.int32(pack_tag << 28), w_g_slot)
    w_offs = jnp.where(is_footer, en_t, w_offs)
    return (_color_smem(w_g), _color_smem(w_chunk), _color_smem(w_offs))

def _gmm_v2_meta_stride(tile_meta: Any) -> int:
    """Slots per row of `build_gmm_v2_tile_meta` output."""
    if isinstance(tile_meta, tuple):
        return tile_meta[0].shape[0]
    return tile_meta.shape[0] // 3

def _decode_gmm_v2_slot(tile_meta: Any, slot: Any, stride: int, *, pack_mode: int=0, max_chunk_val: int=0) -> Any:
    """Reads `(g_local, chunk_start, local_start, local_end)` for one slot."""
    if isinstance(tile_meta, tuple):
        w_g_arr, w_chunk_arr, w_offs_arr = tile_meta
        w0 = _read_slot_meta_scalar(w_g_arr, slot)
        if pack_mode == 1:
            g_idx = w0 & jnp.int32(32767)
            chunk_start = w0 >> jnp.int32(15) & jnp.int32(65535)
        else:
            g_idx = w0
            chunk_start = _read_slot_meta_scalar(w_chunk_arr, slot)
        offs = _read_slot_meta_scalar(w_offs_arr, slot)
        local_start = offs & jnp.int32(65535)
        local_end = offs >> jnp.int32(16)
        return (g_idx, chunk_start, local_start, local_end)
    w0 = _read_slot_meta_scalar(tile_meta, slot)
    if pack_mode == 2:
        g_idx = w0 & jnp.int32(255)
        hi_start = w0 & jnp.int32(1 << 23) != jnp.int32(0)
        chunk_start = jnp.where(hi_start, jnp.int32(max_chunk_val), w0 >> jnp.int32(8) & jnp.int32(4095))
        local_start = jnp.where(hi_start, w0 >> jnp.int32(8) & jnp.int32(255), w0 >> jnp.int32(20) & jnp.int32(7))
        local_end = jax.lax.shift_right_logical(w0.astype(jnp.uint32), jnp.uint32(24)).astype(jnp.int32)
        return (g_idx, chunk_start, local_start, local_end)
    if pack_mode == 3:
        g_idx = w0 & jnp.int32(255)
        chunk_start = w0 >> jnp.int32(8) & jnp.int32(4095)
        local_start = w0 >> jnp.int32(20) & jnp.int32(7)
        local_end = jax.lax.shift_right_logical(w0.astype(jnp.uint32), jnp.uint32(23)).astype(jnp.int32)
        return (g_idx, chunk_start, local_start, local_end)
    if pack_mode == 1:
        g_idx = w0 & jnp.int32(32767)
        chunk_start = w0 >> jnp.int32(15) & jnp.int32(65535)
    else:
        g_idx = w0
        chunk_start = _read_slot_meta_scalar(tile_meta, slot + jnp.int32(stride))
    offs = _read_slot_meta_scalar(tile_meta, slot + jnp.int32(2 * stride))
    local_start = offs & jnp.int32(65535)
    local_end = offs >> jnp.int32(16)
    return (g_idx, chunk_start, local_start, local_end)

def unpack_gmm_v2_tile_meta(tile_meta: Any) -> Any:
    """Unpacks `build_gmm_v2_tile_meta` into `(total_tiles, int32[slots, 4])`.

  Columns of the returned 2D array are `(g_local, row_start, row_lo, row_hi)` in
  global `lhs` row coordinates.
  """
    if isinstance(tile_meta, tuple):
        w_g_arr, w_chunk_arr, w_offs_arr = tile_meta
        stride = w_g_arr.shape[0]
        total = int(w_chunk_arr[stride - 1])
        pack_tag = int(w_g_arr[stride - 1]) >> 28 & 7
        raw_g = jnp.asarray(w_g_arr[:stride - 1], dtype=jnp.int32)
        g_local = raw_g & jnp.int32(32767) if pack_tag == 1 else raw_g
        chunk_start = jnp.asarray(w_chunk_arr[:stride - 1], dtype=jnp.int32)
        offs = jnp.asarray(w_offs_arr[:stride - 1], dtype=jnp.int32)
        local_start = offs & jnp.int32(65535)
        local_end = offs >> jnp.int32(16)
        row_start = chunk_start << jnp.int32(3)
        table = jnp.stack([g_local, row_start, row_start + local_start, row_start + local_end], axis=1)
        return (total, table)
    arr = jnp.asarray(tile_meta, dtype=jnp.int32)
    last_tag = int(arr[-1]) >> 28 & 7
    if last_tag >= 2:
        stride = arr.shape[0]
        total = int(arr[stride - 2])
        max_chunk_val = int(arr[stride - 4])
        w0 = arr[:stride - 4]
        g_local = w0 & jnp.int32(255)
        if last_tag == 2:
            hi_start = w0 & jnp.int32(1 << 23) != jnp.int32(0)
            chunk_start = jnp.where(hi_start, jnp.int32(max_chunk_val), w0 >> jnp.int32(8) & jnp.int32(4095))
            local_start = jnp.where(hi_start, w0 >> jnp.int32(8) & jnp.int32(255), w0 >> jnp.int32(20) & jnp.int32(7))
            local_end = jax.lax.shift_right_logical(w0.astype(jnp.uint32), jnp.uint32(24)).astype(jnp.int32)
        else:
            chunk_start = w0 >> jnp.int32(8) & jnp.int32(4095)
            local_start = w0 >> jnp.int32(20) & jnp.int32(7)
            local_end = jax.lax.shift_right_logical(w0.astype(jnp.uint32), jnp.uint32(23)).astype(jnp.int32)
        row_start = chunk_start << jnp.int32(3)
        table = jnp.stack([g_local, row_start, row_start + local_start, row_start + local_end], axis=1)
        return (total, table)
    stride = _gmm_v2_meta_stride(arr)
    total = int(arr[2 * stride - 1])
    pack_tag = int(arr[stride - 1]) >> 28 & 7
    raw_g = arr[:stride - 1]
    if pack_tag >= 2:
        g_local = raw_g & jnp.int32(255)
    elif pack_tag == 1:
        g_local = raw_g & jnp.int32(32767)
    else:
        g_local = raw_g
    chunk_start = arr[stride:2 * stride - 1]
    offs = arr[2 * stride:3 * stride - 1]
    local_start = offs & jnp.int32(65535)
    local_end = offs >> jnp.int32(16)
    row_start = chunk_start << jnp.int32(3)
    table = jnp.stack([g_local, row_start, row_start + local_start, row_start + local_end], axis=1)
    return (total, table)

def _gmm_v2_aligned_pipeline(lhs_3d: Any, rhs: Any, tile_meta: Any, rhs_scale: Any=None, rhs_bias: Any=None, lhs_scale: Any=None, partial_sum_3d: Any=None, lhs_q_3d: Any=None, lhs_s_3d: Any=None, *, cfg: Any, zero_initialize: Any=True, allow_clamped_tile: Any=True, allow_unroll_m: Any=True, lhs_chunk_offset: int=0, out_m_chunks: Any=None) -> Any:
    """Single level software pipelined jax_k kernel for `gmm_v2`."""
    m_chunks = out_m_chunks if out_m_chunks is not None else lhs_3d.shape[0]
    tm, tk, tn = (cfg.tile_m, cfg.tile_k, cfg.tile_n)
    tile_m_chunks = tm >> 3
    num_n = cfg.num_n_tiles
    num_k = cfg.num_k_tiles
    sb = cfg.scale_blocks_per_tile
    num_local_g = rhs.shape[0]
    max_chunk_val = max(0, m_chunks - tile_m_chunks)
    if num_local_g <= 256 and max_chunk_val <= 4095 and (tm <= 255):
        meta_pack_mode = 2
    elif not allow_clamped_tile and num_local_g <= 256 and (max_chunk_val <= 4095) and (tm <= 511):
        meta_pack_mode = 3
    elif num_local_g <= 32767 and max_chunk_val <= 65535:
        meta_pack_mode = 1
    else:
        meta_pack_mode = 0
    if meta_pack_mode >= 2:
        max_tiles = tile_meta.shape[0]
        num_gm = _read_slot_meta_scalar(tile_meta, max_tiles - 2)
    elif isinstance(tile_meta, tuple):
        max_tiles = tile_meta[0].shape[0]
        num_gm = _read_slot_meta_scalar(tile_meta[1], max_tiles - 1)
    else:
        max_tiles = _gmm_v2_meta_stride(tile_meta)
        num_gm = _read_slot_meta_scalar(tile_meta, 2 * max_tiles - 1)
    preserve_partial_sum = not zero_initialize and partial_sum_3d is not None
    safe_gm = jnp.maximum(num_gm, jnp.int32(1))
    use_flattened_k = num_k > 16
    use_async_wb = (not allow_clamped_tile or (not zero_initialize and partial_sum_3d is None)) and (cfg.async_levels > 0 and (not use_flattened_k))
    if preserve_partial_sum and (not use_async_wb):
        shard_lo = _read_slot_meta_scalar(tile_meta[0] if isinstance(tile_meta, tuple) else tile_meta, max_tiles - 1) & jnp.int32(268435455)
        shard_hi = _read_slot_meta_scalar(tile_meta[2] if isinstance(tile_meta, tuple) else tile_meta, max_tiles - 3 if meta_pack_mode >= 2 else max_tiles - 1 if isinstance(tile_meta, tuple) else 3 * max_tiles - 1)
    if use_flattened_k:
        total_steps = _jax_k_color(jnp.int32(num_n * num_k) * num_gm, 'smem', is_output=False)
    else:
        total_steps = num_gm if num_n == 1 else _jax_k_color(jnp.int32(num_n) * num_gm, 'smem', is_output=False)
    pad_vmem_out = allow_clamped_tile and (not use_async_wb) and (m_chunks * 8 * cfg.out_size_n <= 4 * 1024 * 1024)
    out_chunks = m_chunks + (1 if pad_vmem_out else 0)
    if zero_initialize:
        out_init_3d = jnp.zeros((out_chunks, 8, cfg.out_size_n), dtype=cfg.out_dtype)
    elif partial_sum_3d is not None:
        ps_init_3d = partial_sum_3d[lhs_chunk_offset:] if lhs_chunk_offset > 0 else partial_sum_3d
        out_init_3d = jnp.pad(ps_init_3d, ((0, 1), (0, 0), (0, 0))) if pad_vmem_out else ps_init_3d
    else:
        out_init_3d = _empty_hbm((out_chunks, 8, cfg.out_size_n), cfg.out_dtype)
    prev_chunks = tile_m_chunks if allow_clamped_tile else 1
    prev_tile_init = _jax_k_color(jnp.zeros((prev_chunks, 8, tn), dtype=cfg.out_dtype), 'vmem', is_output=False)
    prev_chunk_init = jnp.int32(-1)
    dummy_chunk = jnp.int32(max(0, m_chunks - tile_m_chunks))
    lhs_vmem = None
    if lhs_scale is not None:
        lhs_vmem = jnp.reshape(_jax_k_color(jax.lax.dynamic_slice(lhs_scale, (jnp.int32(0),), (1,), allow_negative_indices=False), 'smem', is_output=False), ())
    split_gate_up = cfg.fuse_act is not None and num_n > 1
    pq_lqb = gmm_v2_prequant_block(cfg.size_k)
    if lhs_q_3d is not None and (use_flattened_k or tk % pq_lqb != 0):
        raise ValueError('pre quantized lhs requires num_k <= 16 and tk % lqb == 0')

    def _slice_rhs_one(g_idx: Any, k_off: Any, col_off: Any, cols: int, k_len: int=tk) -> Any:
        if rhs.ndim == 4:
            lqb = rhs.shape[2]
            kb = k_off // jnp.int32(lqb)
            s = jax.lax.dynamic_slice(rhs, (jnp.asarray(g_idx, dtype=jnp.int32), jnp.asarray(kb, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(col_off, dtype=jnp.int32)), (1, 1, k_len, cols))
            return jnp.reshape(s, (k_len, cols))
        if cfg.transpose_rhs:
            s = jax.lax.dynamic_slice(rhs, (jnp.asarray(g_idx, dtype=jnp.int32), jnp.asarray(col_off, dtype=jnp.int32), jnp.asarray(k_off, dtype=jnp.int32)), (1, cols, k_len))
            return jnp.reshape(s, (cols, k_len))
        s = jax.lax.dynamic_slice(rhs, (jnp.asarray(g_idx, dtype=jnp.int32), jnp.asarray(k_off, dtype=jnp.int32), jnp.asarray(col_off, dtype=jnp.int32)), (1, k_len, cols))
        return jnp.reshape(s, (k_len, cols))
    scale_keep_3d = cfg.rhs_mode == configs.GMM_V2_RHS_BEFORE_MATMUL

    def _slice_scale_one(g_idx: Any, b_off: Any, b_cnt: int, col_off: Any, cols: int, *, keep_3d: Any=False) -> Any:
        s = jax.lax.dynamic_slice(rhs_scale, (jnp.asarray(g_idx, dtype=jnp.int32), jnp.asarray(b_off, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(col_off, dtype=jnp.int32)), (1, b_cnt, 1, cols))
        out_shape = (b_cnt, 1, cols) if keep_3d else (b_cnt, cols)
        return jnp.reshape(s, out_shape)

    def _slice_bias_one(g_idx: Any, col_off: Any, cols: int) -> Any:
        b = jax.lax.dynamic_slice(rhs_bias, (jnp.asarray(g_idx, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(col_off, dtype=jnp.int32)), (1, 1, cols))
        return jnp.reshape(b, (1, cols))

    def _epilogue_and_writeback(acc_out_3d: Any, prev_tile_3d: Any, prev_chunk_start: Any, acc_g: Any, acc_u: Any, g_idx: Any, chunk_start: Any, local_start: Any, local_end: Any, n_off: Any, is_first_m: Any, is_last_m: Any, emit_wb: Any, fallback_wb_tile: Any=None, always_active: Any=False, prefetched_s0_f32: Any=None, precomputed_my_tile: Any=None) -> Any:
        if precomputed_my_tile is not None:
            my_tile = precomputed_my_tile
        else:
            assert acc_g is not None
            cols = tn if split_gate_up else cfg.acc_cols
            col_off_0 = jnp.int32(0) if cfg.fuse_act is not None and num_n == 1 else n_off
            ep_dt = jnp.bfloat16 if cfg.fuse_act is None and acc_g.dtype == jnp.bfloat16 else jnp.float32
            res_g = acc_g.astype(ep_dt)
            res_u = acc_u.astype(ep_dt) if acc_u is not None else None
            if cfg.rhs_mode == configs.GMM_V2_RHS_PER_CHANNEL:
                s0_f32 = prefetched_s0_f32 if prefetched_s0_f32 is not None else _slice_scale_one(g_idx, jnp.int32(0), 1, col_off_0, cols).astype(jnp.float32)
                if res_u is not None:
                    s0 = jnp.broadcast_to(s0_f32, (tm, cols)).astype(ep_dt) if ep_dt != jnp.float32 else s0_f32
                    res_g = res_g * s0
                    su_f32 = _slice_scale_one(g_idx, jnp.int32(0), 1, jnp.int32(cfg.out_size_n) + n_off, tn).astype(jnp.float32)
                    su = jnp.broadcast_to(su_f32, (tm, tn)).astype(ep_dt) if ep_dt != jnp.float32 else su_f32
                    res_u = res_u * su
                elif cfg.fuse_act is not None:
                    res_g = res_g[:, :tn] * s0_f32[:, :tn]
                    res_u = acc_g.astype(ep_dt)[:, tn:] * s0_f32[:, tn:]
                else:
                    s0 = jnp.broadcast_to(s0_f32, (tm, cols)).astype(ep_dt) if ep_dt != jnp.float32 else s0_f32
                    res_g = res_g * s0
            if cfg.has_bias:
                b0_f32 = _slice_bias_one(g_idx, col_off_0, cols).astype(jnp.float32)
                if res_u is not None and (not split_gate_up):
                    res_g = res_g + b0_f32[:, :tn].astype(ep_dt)
                    res_u = res_u + b0_f32[:, tn:].astype(ep_dt)
                else:
                    b0 = jnp.broadcast_to(b0_f32, (tm, cols)).astype(ep_dt) if ep_dt != jnp.float32 else b0_f32
                    res_g = res_g + b0
                    if res_u is not None:
                        bu_f32 = _slice_bias_one(g_idx, jnp.int32(cfg.out_size_n) + n_off, tn).astype(jnp.float32)
                        bu = jnp.broadcast_to(bu_f32, (tm, tn)).astype(ep_dt) if ep_dt != jnp.float32 else bu_f32
                        res_u = res_u + bu
            ps_2d = None
            if partial_sum_3d is not None:
                ps_3d = jax.lax.dynamic_slice(partial_sum_3d, (jnp.asarray(chunk_start + jnp.int32(lhs_chunk_offset), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(n_off, dtype=jnp.int32)), (tile_m_chunks, 8, tn))
                ps_2d = jnp.reshape(ps_3d, (tm, tn))
                res_g = res_g + ps_2d.astype(ep_dt)
            if cfg.fuse_act is not None:
                if res_u is not None:
                    res_2d = _gmm_v2_apply_act(res_g, res_u, cfg.fuse_act)
                else:
                    res_2d = _gmm_v2_apply_act(res_g[:, :tn], res_g[:, tn:], cfg.fuse_act)
            else:
                res_2d = res_g
            row_iota = jax.lax.broadcasted_iota(jnp.int32, (tm, tn), 0)
            valid_out = (row_iota >= local_start) & (row_iota < local_end)
            zero_2d = jnp.zeros((tm, tn), dtype=cfg.out_dtype)
            if use_async_wb and preserve_partial_sum and (ps_2d is not None):
                keep_ps = is_first_m & (row_iota < local_start) | is_last_m & (row_iota >= local_end)
                pad_tile = jnp.where(keep_ps, ps_2d.astype(cfg.out_dtype), zero_2d)
            else:
                pad_tile = zero_2d
            my_tile = jnp.where(valid_out, res_2d.astype(cfg.out_dtype), pad_tile)
        my_tile_3d = jnp.reshape(my_tile, (tile_m_chunks, 8, tn))
        if not allow_clamped_tile:
            my_tile_3d = jax.lax.optimization_barrier(my_tile_3d)
        has_active_rows = emit_wb & (local_end > jnp.int32(0)) if emit_wb is not None else local_end > jnp.int32(0)
        eff_prev_chunk = jnp.where(is_first_m, jnp.int32(-1), prev_chunk_start)
        same_chunk = chunk_start == eff_prev_chunk
        end_chunk_in_tile = jnp.minimum(local_end >> jnp.int32(3), jnp.int32(tile_m_chunks - 1))
        is_partial_end = local_end & jnp.int32(7) != jnp.int32(0)
        if allow_clamped_tile:
            zero_tile = jnp.zeros((tile_m_chunks, 8, tn), dtype=cfg.out_dtype)
            updated_tile_3d = my_tile_3d + jnp.where(same_chunk, prev_tile_3d, zero_tile)
            if use_async_wb and cfg.fuse_act is not None:
                updated_tile_3d = jax.lax.optimization_barrier(updated_tile_3d)
            tail_chunk = jax.lax.dynamic_slice(updated_tile_3d, (jnp.asarray(end_chunk_in_tile, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (1, 8, tn))
            tail_in_chunk0 = jnp.pad(tail_chunk, ((0, tile_m_chunks - 1), (0, 0), (0, 0))) if tile_m_chunks > 1 else tail_chunk
            at_max_chunk = chunk_start == dummy_chunk
            active_prev_tile = jnp.where(at_max_chunk, updated_tile_3d, jnp.where(is_partial_end, tail_in_chunk0, zero_tile))
            active_prev_chunk = jnp.where(at_max_chunk, chunk_start, jnp.where(is_partial_end, chunk_start + end_chunk_in_tile, jnp.int32(-1)))
        else:
            zero_partial = jnp.zeros((1, 8, tn), dtype=cfg.out_dtype)
            head_chunk = jax.lax.dynamic_slice(my_tile_3d, (jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (1, 8, tn))
            merged_head = head_chunk + jnp.where(same_chunk, prev_tile_3d, zero_partial)
            updated_tile_3d = _jax_k_block_update(my_tile_3d, merged_head, (jnp.int32(0), jnp.int32(0), jnp.int32(0)), in_pipelined_loop=False)
            tail_chunk = jax.lax.dynamic_slice(updated_tile_3d, (jnp.asarray(end_chunk_in_tile, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (1, 8, tn))
            active_prev_tile = jnp.where(is_partial_end, tail_chunk, zero_partial)
            active_prev_chunk = jnp.where(is_partial_end, chunk_start + end_chunk_in_tile, jnp.int32(-1))
        raw_wb_chunks = jnp.where(is_last_m, local_end + jnp.int32(7), local_end) >> jnp.int32(3) if use_async_wb else local_end + jnp.int32(7) >> jnp.int32(3)
        if emit_wb is not None:
            runtime_m_chunks_wb = jnp.where(emit_wb, raw_wb_chunks, jnp.int32(0))
        else:
            runtime_m_chunks_wb = raw_wb_chunks
        need_wb_preserve = use_async_wb or emit_wb is not None or preserve_partial_sum
        if need_wb_preserve:
            wb_chunk_mask = jax.lax.broadcasted_iota(jnp.int32, (tile_m_chunks, 8, tn), 0) < runtime_m_chunks_wb
            if preserve_partial_sum and (not use_async_wb):
                tile_row = (chunk_start + jax.lax.broadcasted_iota(jnp.int32, (tile_m_chunks, 8, tn), 0)) * jnp.int32(8) + jax.lax.broadcasted_iota(jnp.int32, (tile_m_chunks, 8, tn), 1)
                wb_chunk_mask = wb_chunk_mask & (tile_row >= shard_lo) & (tile_row < shard_hi)
            out_wb_tile = jnp.where(wb_chunk_mask, updated_tile_3d, jax.lax.dynamic_slice(acc_out_3d, (jnp.asarray(chunk_start, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(n_off, dtype=jnp.int32)), (tile_m_chunks, 8, tn)))
        else:
            out_wb_tile = updated_tile_3d
        if fallback_wb_tile is not None:
            out_wb_tile = jnp.where(has_active_rows, out_wb_tile, fallback_wb_tile)
        next_out_3d = _jax_k_block_update(acc_out_3d, out_wb_tile, (chunk_start, jnp.int32(0), n_off), in_pipelined_loop=False, disjoint_read_write_regions=use_async_wb)
        if emit_wb is None and always_active:
            next_prev_tile = active_prev_tile
            next_prev_chunk = active_prev_chunk
        else:
            next_prev_tile = jnp.where(has_active_rows, active_prev_tile, prev_tile_3d)
            next_prev_chunk = jnp.where(has_active_rows, active_prev_chunk, eff_prev_chunk)
        return (next_out_3d, next_prev_tile, next_prev_chunk, out_wb_tile)
    if not use_flattened_k:
        unroll_m = 1
        if allow_unroll_m and cfg.async_levels == 0 and cfg.quantize_lhs and (cfg.rhs_mode in (configs.GMM_V2_RHS_PER_CHANNEL, configs.GMM_V2_RHS_AFTER_MATMUL)) and (num_n == 1) and (num_k == 1) and (partial_sum_3d is None):
            rhs_elems = tk * cfg.acc_cols
            if tm <= 64:
                if rhs_elems <= 1024 * 1024 and tm * cfg.acc_cols <= 256 * 1024:
                    unroll_m = 8
                elif rhs_elems <= 2 * 1024 * 1024:
                    unroll_m = 4
                elif rhs_elems <= 4 * 1024 * 1024:
                    unroll_m = 2
            elif rhs_elems <= 2 * 1024 * 1024:
                unroll_m = 4 if tm * cfg.acc_cols <= 64 * 1024 else 2

        def _run_one_slot(acc_out_3d: Any, prev_tile_3d: Any, prev_chunk_start: Any, g_idx: Any, chunk_start: Any, local_start: Any, local_end: Any, n_off: Any, is_first_m: Any, is_last_m: Any, fallback_wb_tile: Any=None, always_active: Any=False) -> Any:
            acc_g = None
            acc_u = None
            col_off_0 = jnp.int32(0) if cfg.fuse_act is not None and num_n == 1 else n_off
            cols = tn if split_gate_up else cfg.acc_cols
            for k_idx in range(num_k):
                k_off = jnp.int32(k_idx * tk)
                b_off = jnp.int32(k_idx * sb)
                if lhs_q_3d is not None:
                    nb_t = tk // pq_lqb
                    lhs_off = jnp.int32(lhs_chunk_offset)
                    xq_3d = _jax_k_block_slice(lhs_q_3d, (jnp.asarray(chunk_start + lhs_off, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(k_off, dtype=jnp.int32)), (tile_m_chunks, 8, tk), immediate_revisiting=False)
                    xq_2d = jnp.reshape(xq_3d, (tm, tk))
                    rs_3d = _jax_k_block_slice(lhs_s_3d, (jnp.asarray(chunk_start + lhs_off, dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32)), (tile_m_chunks, 8, lhs_s_3d.shape[2]), immediate_revisiting=False)
                    rs_2d = jnp.reshape(rs_3d, (tm, lhs_s_3d.shape[2]))[:, k_idx * nb_t:(k_idx + 1) * nb_t]

                    def _pq(slicer, s_tile, c, _xq=xq_2d, _rs=rs_2d):
                        return _gmm_v2_accum_prequant(cfg, _xq, _rs, slicer, s_tile, pq_lqb, c)
                    if split_gate_up:
                        s_g = _slice_scale_one(g_idx, b_off, sb, n_off, tn) if cfg.has_k_loop_scale else None
                        s_u = _slice_scale_one(g_idx, b_off, sb, jnp.int32(cfg.out_size_n) + n_off, tn) if cfg.has_k_loop_scale else None
                        pg = _pq(lambda sk_off, sk_len, _ko=k_off: _slice_rhs_one(g_idx, _ko + jnp.int32(sk_off), n_off, tn, sk_len), s_g, tn)
                        pu = _pq(lambda sk_off, sk_len, _ko=k_off: _slice_rhs_one(g_idx, _ko + jnp.int32(sk_off), jnp.int32(cfg.out_size_n) + n_off, tn, sk_len), s_u, tn)
                        acc_g = pg if acc_g is None else acc_g + pg
                        acc_u = pu if acc_u is None else acc_u + pu
                    else:
                        s_t = _slice_scale_one(g_idx, b_off, sb, col_off_0, cols) if cfg.has_k_loop_scale else None
                        part = _pq(lambda sk_off, sk_len, _ko=k_off: _slice_rhs_one(g_idx, _ko + jnp.int32(sk_off), col_off_0, cols, sk_len), s_t, cols)
                        acc_g = part if acc_g is None else acc_g + part
                    continue
                x_3d = _jax_k_block_slice(lhs_3d, (jnp.asarray(chunk_start + jnp.int32(lhs_chunk_offset), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(k_off, dtype=jnp.int32)), (tile_m_chunks, 8, tk), immediate_revisiting=False)
                x_2d = _jax_k_with_layout(jnp.reshape(x_3d, (tm, tk)), minor_to_major=(1, 0))
                x_masked = x_2d
                if split_gate_up:
                    s_g = _slice_scale_one(g_idx, b_off, sb, n_off, tn, keep_3d=scale_keep_3d) if cfg.has_k_loop_scale else None
                    s_u = _slice_scale_one(g_idx, b_off, sb, jnp.int32(cfg.out_size_n) + n_off, tn, keep_3d=scale_keep_3d) if cfg.has_k_loop_scale else None
                    pg, pu = _gmm_v2_accum_split_gate_up(cfg, x_masked, lambda sk_off, sk_len, _ko=k_off: _slice_rhs_one(g_idx, _ko + jnp.int32(sk_off), n_off, tn, sk_len), lambda sk_off, sk_len, _ko=k_off: _slice_rhs_one(g_idx, _ko + jnp.int32(sk_off), jnp.int32(cfg.out_size_n) + n_off, tn, sk_len), s_g, s_u, lhs_vmem)
                    acc_g = pg if acc_g is None else acc_g + pg
                    acc_u = pu if acc_u is None else acc_u + pu
                else:
                    s_t = _slice_scale_one(g_idx, b_off, sb, col_off_0, cols, keep_3d=scale_keep_3d) if cfg.has_k_loop_scale else None
                    part = _gmm_v2_accum_one_rhs(cfg, x_masked, lambda sk_off, sk_len, _ko=k_off: _slice_rhs_one(g_idx, _ko + jnp.int32(sk_off), col_off_0, cols, sk_len), s_t, lhs_vmem, cols, rhs_is_4d=rhs.ndim == 4)
                    acc_g = part if acc_g is None else acc_g + part
            assert acc_g is not None
            if cfg.acc_dtype != jnp.float32:
                acc_g = acc_g.astype(cfg.acc_dtype)
                if acc_u is not None:
                    acc_u = acc_u.astype(cfg.acc_dtype)
            return _epilogue_and_writeback(acc_out_3d, prev_tile_3d, prev_chunk_start, acc_g, acc_u, g_idx, chunk_start, local_start, local_end, n_off, is_first_m, is_last_m, None, fallback_wb_tile, always_active)

        def step_body(flat_idx, state):
            acc_out_3d, prev_tile_3d, prev_chunk_start = state
            prev_tile_3d = prev_tile_3d
            if unroll_m > 1:
                base_slot = flat_idx * jnp.int32(unroll_m)
                meta_list = []
                for u in range(unroll_m):
                    sl = base_slot + jnp.int32(u)
                    g_u, ch_u, ls_u, le_u = _decode_gmm_v2_slot(tile_meta, sl, max_tiles, pack_mode=meta_pack_mode, max_chunk_val=max_chunk_val)
                    meta_list.append((sl, g_u, ch_u, ls_u, le_u))
                with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=cfg.scoped_vmem_kib, buffering_level=2)):
                    g0_u = meta_list[0][1]
                    cur_out, cur_prev, cur_chunk = (acc_out_3d, prev_tile_3d, prev_chunk_start)
                    last_wb_tile = None
                    last_wb_chunk = meta_list[0][2]
                    for u in range(unroll_m):
                        sl_u, g_u, ch_u, ls_u, le_u = meta_list[u]
                        if u > 0:
                            act_u = sl_u < total_steps
                            g_u = _color_smem(jnp.where(act_u, g_u, g0_u))
                            ch_u = _color_smem(jnp.where(act_u, ch_u, last_wb_chunk if allow_clamped_tile else jnp.int32(dummy_chunk)))
                        cur_out, cur_prev, cur_chunk, wb_tile_u = _run_one_slot(cur_out, cur_prev, cur_chunk, g_u, ch_u, ls_u, le_u, jnp.int32(0), sl_u == jnp.int32(0), sl_u + jnp.int32(1) == total_steps, last_wb_tile if allow_clamped_tile else None)
                        last_wb_tile = wb_tile_u
                        last_wb_chunk = ch_u
                    return (cur_out, cur_prev, cur_chunk)
            if num_n == 1:
                m_slot = flat_idx
                n_off = jnp.int32(0)
                is_first_m = flat_idx == jnp.int32(0)
            else:
                m_slot = jax.lax.rem(flat_idx, safe_gm)
                n_blk = jax.lax.div(flat_idx, safe_gm)
                n_off = n_blk * jnp.int32(tn)
                is_first_m = m_slot == jnp.int32(0)
            is_last_m = m_slot + jnp.int32(1) == num_gm
            g_idx, chunk_start, local_start, local_end = _decode_gmm_v2_slot(tile_meta, m_slot, max_tiles, pack_mode=meta_pack_mode, max_chunk_val=max_chunk_val)
            rhs_tile_bytes = tk * cfg.acc_cols * max(1, (jax.dtypes.itemsize_bits(rhs.dtype) + 7) // 8)
            body_buf_level = 1 if tm >= 384 or (tm >= 256 and rhs_tile_bytes >= 10 * 1024 * 1024) else 2
            with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=cfg.scoped_vmem_kib, buffering_level=body_buf_level)):
                return _run_one_slot(acc_out_3d, prev_tile_3d, prev_chunk_start, g_idx, chunk_start, local_start, local_end, n_off, is_first_m, is_last_m, always_active=True)[:3]
        if unroll_m > 1:
            eff_steps = _jax_k_color((total_steps + jnp.int32(unroll_m - 1)) // jnp.int32(unroll_m), 'smem', is_output=False)
        elif num_n == 1 and cfg.async_levels > 0:
            pipe_unroll = 3 if cfg.async_levels > 2 else 2
            if pipe_unroll == 2:
                eff_steps = _jax_k_color(total_steps + jnp.int32(1) & jnp.int32(-2), 'smem', is_output=False)
            else:
                eff_steps = _jax_k_color((total_steps + jnp.int32(pipe_unroll - 1)) // jnp.int32(pipe_unroll) * jnp.int32(pipe_unroll), 'smem', is_output=False)
        else:
            eff_steps = total_steps
        async_levels = 0 if cfg.async_levels == 0 else cfg.async_levels if cfg.async_levels > 2 else None
        use_post_fusion_pipe = cfg.async_levels > 0
        top_rhs_bytes = tk * cfg.acc_cols * max(1, (jax.dtypes.itemsize_bits(rhs.dtype) + 7) // 8)
        final_out_3d, _, _ = _jax_k_pipeline(lower=0, upper=eff_steps, init=(out_init_3d, prev_tile_init, prev_chunk_init), body=step_body, buffering_level=1, boundary_mode='auto', scoped_vmem_limit_kib=cfg.scoped_vmem_kib, post_fusion_pipelined=use_post_fusion_pipe, pipeline_loop_carried_dus=use_post_fusion_pipe and use_async_wb and (not (not allow_clamped_tile and tm < 128 and (top_rhs_bytes >= 6 * 1024 * 1024))) and (not zero_initialize or partial_sum_3d is not None or top_rhs_bytes < 6 * 1024 * 1024), immediate_revisiting=use_post_fusion_pipe, async_pipelining_levels=async_levels, has_dus=True)
        return final_out_3d[:m_chunks] if pad_vmem_out else final_out_3d
    k_acc_cols = 2 * tn if split_gate_up else cfg.acc_cols
    k_acc_init = jnp.zeros((tm, k_acc_cols), dtype=cfg.acc_dtype)

    def flat_k_body(flat_idx, state):
        acc_out_3d, prev_tile_3d, prev_chunk_start, k_acc = state
        prev_tile_3d = prev_tile_3d
        k_acc = k_acc
        k_idx = jax.lax.rem(flat_idx, jnp.int32(num_k))
        nm_idx = jax.lax.div(flat_idx, jnp.int32(num_k))
        m_slot = nm_idx if num_n == 1 else jax.lax.rem(nm_idx, safe_gm)
        n_blk = jnp.int32(0) if num_n == 1 else jax.lax.div(nm_idx, safe_gm)
        n_off = n_blk * jnp.int32(tn)
        is_first_m = m_slot == jnp.int32(0)
        is_first_k = k_idx == jnp.int32(0)
        is_last_k = k_idx == jnp.int32(num_k - 1)
        g_idx, chunk_start, local_start, local_end = _decode_gmm_v2_slot(tile_meta, m_slot, max_tiles, pack_mode=meta_pack_mode, max_chunk_val=max_chunk_val)
        rhs_tile_bytes = tk * cfg.acc_cols * max(1, (jax.dtypes.itemsize_bits(rhs.dtype) + 7) // 8)
        flat_buf_level = 1 if tm >= 256 and rhs_tile_bytes >= 8 * 1024 * 1024 else 2
        with xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=cfg.scoped_vmem_kib, buffering_level=flat_buf_level)):
            k_off = k_idx * jnp.int32(tk)
            b_off = k_idx * jnp.int32(sb)
            x_3d = _jax_k_block_slice(lhs_3d, (jnp.asarray(chunk_start + jnp.int32(lhs_chunk_offset), dtype=jnp.int32), jnp.asarray(jnp.int32(0), dtype=jnp.int32), jnp.asarray(k_off, dtype=jnp.int32)), (tile_m_chunks, 8, tk))
            x_2d = _jax_k_with_layout(jnp.reshape(x_3d, (tm, tk)), minor_to_major=(1, 0))
            x_masked = x_2d
            base_acc = jnp.where(is_first_k, jnp.zeros((tm, k_acc_cols), dtype=jnp.float32), k_acc.astype(jnp.float32))
            if split_gate_up:
                s_g = _slice_scale_one(g_idx, b_off, sb, n_off, tn, keep_3d=scale_keep_3d) if cfg.has_k_loop_scale else None
                s_u = _slice_scale_one(g_idx, b_off, sb, jnp.int32(cfg.out_size_n) + n_off, tn, keep_3d=scale_keep_3d) if cfg.has_k_loop_scale else None
                pg, pu = _gmm_v2_accum_split_gate_up(cfg, x_masked, lambda sk_off, sk_len: _slice_rhs_one(g_idx, k_off + jnp.int32(sk_off), n_off, tn, sk_len), lambda sk_off, sk_len: _slice_rhs_one(g_idx, k_off + jnp.int32(sk_off), jnp.int32(cfg.out_size_n) + n_off, tn, sk_len), s_g, s_u, lhs_vmem)
                next_acc_f32 = base_acc + jnp.concatenate([pg, pu], axis=1)
                acc_g_out, acc_u_out = (next_acc_f32[:, :tn], next_acc_f32[:, tn:])
            else:
                col_off_0 = jnp.int32(0) if cfg.fuse_act is not None and num_n == 1 else n_off
                s_t = _slice_scale_one(g_idx, b_off, sb, col_off_0, k_acc_cols, keep_3d=scale_keep_3d) if cfg.has_k_loop_scale else None
                next_acc_f32 = base_acc + _gmm_v2_accum_one_rhs(cfg, x_masked, lambda sk_off, sk_len: _slice_rhs_one(g_idx, k_off + jnp.int32(sk_off), col_off_0, k_acc_cols, sk_len), s_t, lhs_vmem, k_acc_cols, rhs_is_4d=rhs.ndim == 4)
                acc_g_out, acc_u_out = (next_acc_f32, None)
            next_k_acc = next_acc_f32.astype(cfg.acc_dtype)
            if not use_async_wb:
                prefetched_s0 = None
                if cfg.rhs_mode == configs.GMM_V2_RHS_PER_CHANNEL and (not split_gate_up):
                    col_off_wb = jnp.int32(0) if cfg.fuse_act is not None and num_n == 1 else n_off
                    prefetched_s0 = _slice_scale_one(g_idx, jnp.int32(0), 1, col_off_wb, k_acc_cols).astype(jnp.float32)

                def _do_last_k_wb(wb_state):
                    o3d, pt, pc = wb_state
                    no, npt, npc, _ = _epilogue_and_writeback(o3d, pt, pc, acc_g_out, acc_u_out, g_idx, chunk_start, local_start, local_end, n_off, is_first_m, m_slot + jnp.int32(1) == num_gm, None, prefetched_s0_f32=prefetched_s0)
                    return (no, npt, npc)

                def _skip_wb(wb_state):
                    return wb_state
                next_out_3d, next_prev_tile, next_prev_chunk = jax.lax.cond(is_last_k, _do_last_k_wb, _skip_wb, (acc_out_3d, prev_tile_3d, prev_chunk_start))
            else:
                next_out_3d, next_prev_tile, next_prev_chunk, _ = _epilogue_and_writeback(acc_out_3d, prev_tile_3d, prev_chunk_start, acc_g_out, acc_u_out, g_idx, chunk_start, local_start, local_end, n_off, is_first_m, m_slot + jnp.int32(1) == num_gm, is_last_k)
            return (next_out_3d, next_prev_tile, next_prev_chunk, next_k_acc)
    flat_async_levels = 0 if cfg.async_levels == 0 else 2
    flat_post_pipe = cfg.async_levels > 0
    final_out_3d, _, _, _ = _jax_k_pipeline(lower=0, upper=total_steps, init=(out_init_3d, prev_tile_init, prev_chunk_init, k_acc_init), body=flat_k_body, buffering_level=1, boundary_mode='auto', scoped_vmem_limit_kib=cfg.scoped_vmem_kib, post_fusion_pipelined=flat_post_pipe, pipeline_loop_carried_dus=flat_post_pipe and use_async_wb, immediate_revisiting=False, async_pipelining_levels=flat_async_levels, has_dus=True)
    return final_out_3d[:m_chunks] if pad_vmem_out else final_out_3d

def _unpack_packed_rhs(rhs: Any, rhs_quant_dtype: Any, transpose_rhs: Any) -> Any:
    """Unpacks 32 bit packed integer `rhs` into `rhs_quant_dtype` along K."""
    q_dtype = jnp.dtype(rhs_quant_dtype)
    if rhs.dtype == q_dtype:
        return rhs
    src_bits = jax.dtypes.itemsize_bits(rhs.dtype)
    dst_bits = jax.dtypes.itemsize_bits(q_dtype)
    if src_bits % dst_bits != 0:
        raise ValueError(f'Cannot unpack rhs dtype {rhs.dtype} into {q_dtype}.')
    if transpose_rhs:
        unpacked = jax.lax.bitcast_convert_type(rhs, q_dtype)
        return jnp.reshape(unpacked, (rhs.shape[0], rhs.shape[1], rhs.shape[2] * (src_bits // dst_bits)))
    swapped = jnp.swapaxes(rhs, 1, 2)
    unpacked = jax.lax.bitcast_convert_type(swapped, q_dtype)
    reshaped = jnp.reshape(unpacked, (rhs.shape[0], rhs.shape[2], rhs.shape[1] * (src_bits // dst_bits)))
    return jnp.swapaxes(reshaped, 1, 2)

def _pad_rhs_n(arr: Any, *, orig_out_n: int, padded_out_n: int, fuse_act: Any, n_axis: int) -> Any:
    """Pads `rhs`, `rhs_scale`, or `rhs_bias` along its output column axis."""
    extra = padded_out_n - orig_out_n
    if extra == 0:
        return arr
    if fuse_act is None:
        pads = [(0, extra if ax == n_axis else 0) for ax in range(arr.ndim)]
        return jnp.pad(arr, pads)
    gate = jax.lax.slice_in_dim(arr, 0, orig_out_n, axis=n_axis)
    up = jax.lax.slice_in_dim(arr, orig_out_n, 2 * orig_out_n, axis=n_axis)
    pads = [(0, extra if ax == n_axis else 0) for ax in range(arr.ndim)]
    return jnp.concatenate([jnp.pad(gate, pads), jnp.pad(up, pads)], axis=n_axis)

def gmm_v2_jax_k(lhs: Any, rhs: Any, group_sizes: Any, rhs_scale: Any=None, rhs_bias: Any=None, group_offset: Any=None, lhs_scale: Any=None, partial_sum: Any=None, *, tile_info: Any=None, vmem_limit_bytes: Any=None, precision: Any=jax.lax.Precision.DEFAULT, preferred_element_type: Any=None, acc_dtype: Any=None, maybe_quantize_lhs: Any=True, lhs_quant_dtype: Any=jnp.float8_e4m3fn, rhs_quant_dtype: Any=None, zero_initialize: Any=True, fuse_act: Any=None, transpose_rhs: Any=False) -> Any:
    """Grouped matrix multiplication with `gmm_v2` call compatibility.

  Executes a single level software pipelined Stage 1 jax_k kernel over active
  8 row sublane aligned tiles on `[group_offset, group_offset + G_local)`,
  supporting quantized FP8/FP4/INT weights with per channel or subchannel
  scales, dynamic per block or static per tensor LHS quantization, bias,
  `partial_sum`, `transpose_rhs`, `zero_initialize`, and fused gated
  activations (`silu`, `gelu`, `gelu_tanh`, `swigluoai`,
  `silu_and_mul_with_clamp`, `situ:...`).

  Args:
    lhs: `[M, K]` input activations (`bfloat16` or `float32`).
    rhs: `[G_local, K, N]` (or `[G_local, N, K]` if `transpose_rhs`) weights.
    group_sizes: `int32[G_total]` row counts per global group.
    rhs_scale: Optional `[G_local, num_blocks, 1, N]` weight scales.
    rhs_bias: Optional `[G_local, 1, N]` bias.
    group_offset: Optional `int32[1]` or scalar first global group on shard.
    lhs_scale: Optional `[1, 1]` external per tensor LHS quantization scale.
    partial_sum: Optional `[M, out_N]` partial sum accumulated before epilogue.
    tile_info: Optional `(tile_m, tile_k, tile_n)`, `TileSizes`, or `TileFn`.
    vmem_limit_bytes: Optional VMEM budget in bytes.
    precision: `jax.lax.PrecisionLike` for unquantized / pre dequantized dots.
    preferred_element_type: Output dtype (defaults to `lhs.dtype`).
    acc_dtype: Accumulator dtype (defaults to `float32`).
    maybe_quantize_lhs: Dynamically quantize `lhs` when `rhs` is quantized and
      `quant_block_size >= 256` (or per channel).
    lhs_quant_dtype: Target dtype for LHS quantization.
    rhs_quant_dtype: Target dtype when `rhs` is bit packed in `int32`.
    zero_initialize: Zero unvisited output rows outside local groups.
    fuse_act: Optional gated activation name (`"silu"`, etc.).
    transpose_rhs: Whether `rhs` is `[G_local, N, K]`.

  Returns:
    Output array of shape `[M, N // 2]` when `fuse_act` is set, else `[M, N]`.
  """
    if lhs.ndim != 2 or rhs.ndim != 3 or group_sizes.ndim != 1:
        raise ValueError(f'Expected lhs 2D, rhs 3D, group_sizes 1D; got {lhs.shape}, {rhs.shape}, {group_sizes.shape}.')
    _gmm_v2_validate_act(fuse_act)
    if partial_sum is not None and fuse_act is not None:
        raise ValueError('partial_sum is not supported together with fuse_act.')
    if rhs_quant_dtype is not None and rhs.dtype != jnp.dtype(rhs_quant_dtype):
        rhs = _unpack_packed_rhs(rhs, rhs_quant_dtype, transpose_rhs)
    orig_m, orig_k = lhs.shape
    if transpose_rhs:
        size_group, orig_n, rhs_k = rhs.shape
    else:
        size_group, rhs_k, orig_n = rhs.shape
    if rhs_k != orig_k:
        raise ValueError(f'K mismatch between lhs {lhs.shape} and rhs {rhs.shape}.')
    if group_sizes.shape[0] < size_group:
        raise ValueError(f'group_sizes length {group_sizes.shape[0]} < rhs groups {size_group}.')
    if fuse_act is not None and orig_n % 2 != 0:
        raise ValueError(f'rhs N={orig_n} must be even when fuse_act={fuse_act!r}.')
    orig_out_n = orig_n // 2 if fuse_act is not None else orig_n
    out_dtype = jnp.dtype(lhs.dtype if preferred_element_type is None else preferred_element_type)
    eff_acc_dtype = jnp.dtype(jnp.float32 if acc_dtype is None else acc_dtype)
    if partial_sum is not None and partial_sum.shape != (orig_m, orig_out_n):
        raise ValueError(f'partial_sum shape {partial_sum.shape} != {(orig_m, orig_out_n)}.')
    if rhs_scale is None:
        rhs_mode = configs.GMM_V2_RHS_NONE
        raw_q_block = orig_k
    else:
        if rhs_scale.ndim != 4:
            raise ValueError(f'Expected 4D rhs_scale, got {rhs_scale.shape}.')
        num_blocks = rhs_scale.shape[1]
        if orig_k % num_blocks != 0:
            raise ValueError(f'K={orig_k} must be divisible by rhs_scale blocks={num_blocks}.')
        raw_q_block = orig_k // num_blocks
        if num_blocks == 1:
            rhs_mode = configs.GMM_V2_RHS_PER_CHANNEL
        elif raw_q_block < configs.gmm_v2_mxu_column_size():
            rhs_mode = configs.GMM_V2_RHS_BEFORE_MATMUL
        else:
            rhs_mode = configs.GMM_V2_RHS_AFTER_MATMUL
    quantize_lhs = (lhs_scale is not None or maybe_quantize_lhs) and lhs.dtype in (jnp.bfloat16, jnp.float32) and (rhs_scale is not None) and (rhs_mode != configs.GMM_V2_RHS_BEFORE_MATMUL)
    eff_lhs_q_dtype = jnp.dtype(lhs_quant_dtype)
    if quantize_lhs and jnp.issubdtype(rhs.dtype, jnp.integer) and (not jnp.issubdtype(eff_lhs_q_dtype, jnp.integer)):
        eff_lhs_q_dtype = jnp.dtype(jnp.int8)
    rhs_bits = jax.dtypes.itemsize_bits(rhs.dtype)
    rhs_mxu_dtype = None
    if rhs_bits == 4:
        rhs_mxu_dtype = jnp.int8 if jnp.issubdtype(rhs.dtype, jnp.integer) else jnp.float8_e4m3fn
    k_align = configs.GMM_V2_LANE_ALIGN
    if rhs_mode in (configs.GMM_V2_RHS_BEFORE_MATMUL, configs.GMM_V2_RHS_AFTER_MATMUL):
        k_align = math.lcm(k_align, raw_q_block)
    work_k = configs.align_up(orig_k, k_align)
    work_out_n = configs.align_up(orig_out_n, configs.GMM_V2_LANE_ALIGN)
    work_n = 2 * work_out_n if fuse_act is not None else work_out_n
    work_q_block = work_k if rhs_mode == configs.GMM_V2_RHS_PER_CHANNEL else raw_q_block
    tm, tk, tn, scoped_vmem_kib, async_levels = configs.select_gmm_v2_tiling(size_m=orig_m, size_k=work_k, size_n=work_n, out_size_n=work_out_n, size_group=size_group, size_lhs_group=group_sizes.shape[0], lhs_dtype=lhs.dtype, rhs_dtype=rhs.dtype, out_dtype=out_dtype, fuse_act=fuse_act, quantize_lhs=quantize_lhs, lhs_quant_dtype=eff_lhs_q_dtype, has_lhs_scale=lhs_scale is not None, rhs_mode=rhs_mode, rhs_quant_block=work_q_block, has_bias=rhs_bias is not None, has_partial_sum=partial_sum is not None, transpose_rhs=transpose_rhs, tile_info=tile_info, vmem_limit_bytes=vmem_limit_bytes)
    work_k = configs.align_up(work_k, tk)
    if rhs_mode == configs.GMM_V2_RHS_PER_CHANNEL:
        work_q_block = work_k
    work_out_n = configs.align_up(work_out_n, tn)
    work_n = 2 * work_out_n if fuse_act is not None else work_out_n
    pq_lqb = gmm_v2_prequant_block(work_k)
    use_prequant = quantize_lhs and lhs_scale is None and (size_group == group_sizes.shape[0]) and (work_out_n > tn) and (tk % pq_lqb == 0) and (work_k // tk <= 16) and (rhs_mode != configs.GMM_V2_RHS_BEFORE_MATMUL)
    use_zero_copy_split = orig_m >= 4096 and orig_m >= 4 * tm and (orig_m * work_out_n > 4 * 1024 * 1024) and (orig_m % configs.GMM_V2_SUBLANE_ALIGN == 0) and (work_k == orig_k) and (work_out_n == orig_out_n) and (not use_prequant or work_out_n >= 1024)
    padded_m = orig_m if use_zero_copy_split else max(tm, configs.align_up(orig_m, configs.GMM_V2_SUBLANE_ALIGN))
    lhs_work = lhs
    if padded_m != orig_m or work_k != orig_k:
        lhs_work = jnp.pad(lhs_work, ((0, padded_m - orig_m), (0, work_k - orig_k)))
    lhs_3d = jnp.reshape(lhs_work, (padded_m >> 3, 8, work_k))
    rhs_work = rhs
    if work_k != orig_k:
        k_pad = ((0, 0), (0, 0), (0, work_k - orig_k)) if transpose_rhs else ((0, 0), (0, work_k - orig_k), (0, 0))
        rhs_work = jnp.pad(rhs_work, k_pad)
    if work_out_n != orig_out_n:
        rhs_work = _pad_rhs_n(rhs_work, orig_out_n=orig_out_n, padded_out_n=work_out_n, fuse_act=fuse_act, n_axis=1 if transpose_rhs else 2)
    if rhs_bits == 4 and work_k % 64 != 0:
        rhs_work = rhs_work.astype(rhs_mxu_dtype)
    scale_work = None
    if rhs_scale is not None:
        scale_work = rhs_scale.astype(jnp.float32)
        if rhs_mode != configs.GMM_V2_RHS_PER_CHANNEL and work_k // work_q_block > scale_work.shape[1]:
            extra_b = work_k // work_q_block - scale_work.shape[1]
            scale_work = jnp.pad(scale_work, ((0, 0), (0, extra_b), (0, 0), (0, 0)))
        if work_out_n != orig_out_n:
            scale_work = _pad_rhs_n(scale_work, orig_out_n=orig_out_n, padded_out_n=work_out_n, fuse_act=fuse_act, n_axis=3)
    bias_work = None
    if rhs_bias is not None:
        bias_work = rhs_bias.astype(jnp.float32)
        if work_out_n != orig_out_n:
            bias_work = _pad_rhs_n(bias_work, orig_out_n=orig_out_n, padded_out_n=work_out_n, fuse_act=fuse_act, n_axis=2)
    lhs_scale_work = None
    if quantize_lhs and lhs_scale is not None:
        lhs_scale_work = jnp.reshape(lhs_scale, (1,)).astype(jnp.float32)
    ps_3d = None
    if partial_sum is not None:
        ps_work = partial_sum.astype(out_dtype)
        if padded_m != orig_m or work_out_n != orig_out_n:
            ps_work = jnp.pad(ps_work, ((0, padded_m - orig_m), (0, work_out_n - orig_out_n)))
        ps_3d = jnp.reshape(ps_work, (padded_m >> 3, 8, work_out_n))
    split_m = orig_m - tm
    gs_tail = None
    if use_zero_copy_split:
        gs_pos = jnp.maximum(group_sizes.astype(jnp.int32), 0)
        g_all_ids = jnp.arange(gs_pos.shape[0], dtype=jnp.int32)
        ends = jnp.sum(jnp.where(g_all_ids[:, None] >= g_all_ids[None, :], gs_pos[None, :], jnp.int32(0)), axis=1, dtype=jnp.int32)
        starts = ends - gs_pos
        gs_bulk = jnp.maximum(jnp.minimum(ends, jnp.int32(split_m)) - jnp.minimum(starts, jnp.int32(split_m)), jnp.int32(0))
        gs_tail = jnp.maximum(jnp.clip(ends - jnp.int32(split_m), 0, tm) - jnp.clip(starts - jnp.int32(split_m), 0, tm), jnp.int32(0))
        tile_meta = build_gmm_v2_tile_meta(gs_bulk, group_offset, num_local_groups=size_group, size_m=split_m, padded_m=orig_m, tile_m=tm)
    else:
        tile_meta = build_gmm_v2_tile_meta(group_sizes, group_offset, num_local_groups=size_group, size_m=orig_m, padded_m=padded_m, tile_m=tm)
    cfg = GmmV2Config(tile_m=tm, tile_k=tk, tile_n=tn, size_k=work_k, out_size_n=work_out_n, fuse_act=fuse_act, quantize_lhs=quantize_lhs, lhs_quant_dtype=eff_lhs_q_dtype, rhs_mode=rhs_mode, rhs_quant_block=work_q_block, has_bias=bias_work is not None, has_lhs_scale=lhs_scale_work is not None, has_partial_sum=ps_3d is not None, transpose_rhs=transpose_rhs, rhs_mxu_dtype=rhs_mxu_dtype, out_dtype=out_dtype, acc_dtype=eff_acc_dtype, precision=precision, scoped_vmem_kib=scoped_vmem_kib, async_levels=async_levels)
    if use_prequant and rhs_bits <= 8 and (cfg.async_levels > 0):
        cfg = dataclasses.replace(cfg, async_levels=0, scoped_vmem_kib=32768)
    lhs_q_3d = None
    lhs_s_3d = None
    if use_prequant:
        xq_2d, s_2d = gmm_v2_prequantize_lhs(lhs_work, eff_lhs_q_dtype, pq_lqb)
        lhs_q_3d = jnp.reshape(xq_2d, (padded_m >> 3, 8, xq_2d.shape[1]))
        nb = work_k // pq_lqb
        nb_pad = configs.align_up(nb, configs.GMM_V2_LANE_ALIGN)
        if nb_pad != nb:
            s_2d = jnp.pad(s_2d, ((0, 0), (0, nb_pad - nb)))
        lhs_s_3d = jnp.reshape(s_2d, (padded_m >> 3, 8, nb_pad))
    rhs_in = rhs_work
    lqb = configs.GMM_V2_LHS_QUANT_BLOCK
    if not transpose_rhs and (not use_prequant) and quantize_lhs and (lhs_scale is None) and (rhs_mode not in (configs.GMM_V2_RHS_BEFORE_MATMUL, configs.GMM_V2_RHS_AFTER_MATMUL)) and (tm >= 128) and (tk >= lqb) and (tk % lqb == 0) and (work_k % lqb == 0) and (cfg.num_n_tiles == 1) and (cfg.num_k_tiles <= 16) and (rhs_work.shape[2] == cfg.acc_cols):
        rhs_in = jnp.reshape(rhs_work, (rhs_work.shape[0], work_k // lqb, lqb, rhs_work.shape[2]))
    out_3d = _gmm_v2_aligned_pipeline(lhs_3d, rhs_in, tile_meta, scale_work, bias_work, lhs_scale_work, ps_3d, lhs_q_3d, lhs_s_3d, cfg=cfg, zero_initialize=zero_initialize, allow_clamped_tile=not use_zero_copy_split)
    if use_zero_copy_split:
        assert gs_tail is not None
        tm_chunks = tm >> 3
        split_chunk = split_m >> 3
        tile_meta_tail = build_gmm_v2_tile_meta(gs_tail, group_offset, num_local_groups=size_group, size_m=tm, padded_m=tm, tile_m=tm)
        tail_cfg = dataclasses.replace(cfg, async_levels=0, scoped_vmem_kib=32768) if cfg.async_levels > 0 else cfg
        tail_out_3d = _gmm_v2_aligned_pipeline(lhs_3d, rhs_in, tile_meta_tail, scale_work, bias_work, lhs_scale_work, ps_3d, lhs_q_3d, lhs_s_3d, cfg=tail_cfg, zero_initialize=zero_initialize, allow_clamped_tile=True, allow_unroll_m=False, lhs_chunk_offset=split_chunk, out_m_chunks=tm_chunks)
        out_3d = jax.lax.dynamic_update_slice(out_3d, tail_out_3d[:tm_chunks], (jnp.int32(split_chunk), jnp.int32(0), jnp.int32(0)))
        return jnp.reshape(out_3d, (orig_m, orig_out_n))
    out_2d = jnp.reshape(out_3d, (padded_m, work_out_n))
    if padded_m != orig_m or work_out_n != orig_out_n:
        out_2d = out_2d[:orig_m, :orig_out_n]
    return out_2d

gmm_v2 = gmm_v2_jax_k
ragged_dot = ragged_dot_jax_k
