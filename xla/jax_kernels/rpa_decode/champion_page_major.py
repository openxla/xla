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

"""5D page major ragged paged attention (RPA v3) decode kernel in jax_k.

Operates on the 5D page major KV caches `[P, PS, HP, KVP, D]` that
`serving` passes to `ragged_paged_attention` (K and V of a token are
interleaved along the packed head lanes), in bfloat16 and float8_e4m3fn. The
4D head major kernel lives in `champion_head_major.py`.

The kernel executes in two stages:

  Stage 1 (attention): one rolled `pipeline` over sequence groups and KV
    sub blocks, software pipelined at depth 2 or 3 by XLA's
    WhileLoopAsyncPipeliner. For single KV head caches (`H == 1`), each step
    batches `B` sequences, gathers `B * ppb_seq` pages in one asynchronous
    compact `cross_buffer_slice` DMA, extracts K (`[0:1]`) and V (`[0:2]`
    windowed contraction) directly inside the `MUST_FUSE` QK and PV fusions with
    zero standalone unpack buffer, and splices the new token V and normalizes
    once after the loop. Multi KV head caches (`H > 1`) run the general per
    sequence pipeline.
  Stage 2 (write back): one normal synchronous scatter fusion
    (`.at[...].set(..., mode="drop")`) writes the new tokens.

`ragged_paged_attention_decode_jax_k` wraps the kernel with the positional and
keyword signature of upstream `ragged_paged_attention`.

Decode only: every sequence contributes at most one query token, so the query
and new K/V token of sequence `s` are token `s` and the new token sits at
position `kv_lens[s] - 1` of its sequence.
"""


from __future__ import annotations
import functools
import inspect
import math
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
import dataclasses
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
  if not isinstance(native_bf16, bool): raise TypeError(f"@nr.fusion: native_bf16 must be a Python bool, got {type(native_bf16).__name__}.")
  if not isinstance(allow_split, bool): raise TypeError(f"@nr.fusion: allow_split must be a Python bool, got {type(allow_split).__name__}.")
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
      return xla_metadata.xla_metadata_call(_inner, **cm)(*a, **kw) if cm else _inner(*a, **kw)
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
PageMajorTuningConfig = configs.PageMajorTuningConfig
DEFAULT_PAGE_MAJOR_TUNING = configs.DEFAULT_PAGE_MAJOR_TUNING
make_rpa_dims = configs.make_rpa_dims
DEFAULT_MASK_VALUE = configs.DEFAULT_MASK_VALUE
JAX_K_PAGE_MAJOR_TUNING_ARGNAMES: tuple[str, ...] = ('tuning', 'seq_batch', 'max_kv_vmem_kib', 'helper_scoped_vmem_kib', 'pv_max_k_tiles', 'interleave_way', 'buffering_level', 'ragged_fuse_limit', 'q_vmem_max_kib', 'writeback_vmem_max_entries', 'general_vmem_max_seqs')
_BUFFERING_LEVEL = DEFAULT_PAGE_MAJOR_TUNING.buffering_level
_ASYNC_PIPELINING_LEVELS = 1
_DEFAULT_5D_MAX_KV_VMEM_BYTES = DEFAULT_PAGE_MAJOR_TUNING.max_kv_vmem_kib * 1024
_BATCHED_KV_TOK_ALIGN = 8

def _resolve_page_major_tuning(tuning: Any=None, *, pages_per_kv_block: Any=None, seq_batch: Any=None, max_kv_vmem_kib: Any=None, helper_scoped_vmem_kib: Any=None, pv_max_k_tiles: Any=None, interleave_way: Any=None, buffering_level: Any=None, ragged_fuse_limit: Any=None, q_vmem_max_kib: Any=None, writeback_vmem_max_entries: Any=None, general_vmem_max_seqs: Any=None) -> Any:
    """Merges explicit keyword overrides onto `tuning` or heuristic defaults."""
    base = DEFAULT_PAGE_MAJOR_TUNING if tuning is None else tuning
    updates: dict[str, Any] = {}
    for name, val in (('pages_per_kv_block', pages_per_kv_block), ('seq_batch', seq_batch), ('max_kv_vmem_kib', max_kv_vmem_kib), ('helper_scoped_vmem_kib', helper_scoped_vmem_kib), ('pv_max_k_tiles', pv_max_k_tiles), ('interleave_way', interleave_way), ('buffering_level', buffering_level), ('ragged_fuse_limit', ragged_fuse_limit), ('q_vmem_max_kib', q_vmem_max_kib), ('writeback_vmem_max_entries', writeback_vmem_max_entries), ('general_vmem_max_seqs', general_vmem_max_seqs)):
        if val is not None:
            updates[name] = val
    return dataclasses.replace(base, **updates) if updates else base

def _to_vmem(x: Any) -> Any:
    """Colors `x` to VMEM, coloring effective scalars to SMEM instead.

  MSA pins VMEM colored scalars from their definition to the end of the
  program, so they overflow VMEM next to large reference custom calls. Left
  uncolored they land in HBM, where every consumer stalls on a synchronous
  read, so they are colored to SMEM.

  Args:
    x: Value to color.

  Returns:
    `x` colored to VMEM, or to SMEM if it has at most one element.
  """
    if math.prod(x.shape) <= 1:
        return _jax_k_color(x, 'smem', is_output=True)
    return _jax_k_color(x, 'vmem', is_output=True)

def _color_input_vmem(x: Any) -> Any:
    """Colors downstream consumer inputs of `x` to VMEM (`is_output=False`)."""
    return _jax_k_color(x, 'vmem', is_output=False)

def _helper_scope(tuning: Any):
    """Caps the scoped VMEM of the enclosed ops outside the pipeline."""
    return xla_metadata.set_xla_metadata(**_jax_k_fusion_meta(scoped_vmem_limit_kib=tuning.helper_scoped_vmem_kib))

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
    if d == 1:
        return x
    if d & d - 1 == 0:
        return jax.lax.shift_right_logical(x, jnp.int32(d.bit_length() - 1))
    return jax.lax.div(x, jnp.int32(d))

def _mod(x: Any, d: int) -> Any:
    """Returns x % d for a non negative traced x and a static positive d."""
    if d == 1:
        return jnp.zeros_like(x)
    if d & d - 1 == 0:
        return jax.lax.bitwise_and(x, jnp.int32(d - 1))
    return jax.lax.rem(x, jnp.int32(d))

def _slice_vmem_row(table: Any, row_mask: Any) -> Any:
    """Selects one row from a VMEM table without emitting `kDynamicSlice`.

  `WhileLoopAsyncPipeliner` wraps loop body `kDynamicSlice` ops on loop
  parameters in `kAsyncStart`, and `ColorToMemPass` stamps
  `ColorInputToHBM="0"` on their source operand, conflicting with VMEM tables.
  A masked VMEM reduction avoids `kDynamicSlice` altogether; coloring the
  consumer input to VMEM keeps MSA from evicting small loop invariant tables
  when double buffered KV gathers occupy VMEM.

  Args:
    table: VMEM table `[N, ...]`.
    row_mask: One hot boolean mask `pred[N]`.

  Returns:
    Selected row `[...]` colored to VMEM.
  """
    mask = row_mask.reshape((table.shape[0],) + (1,) * (table.ndim - 1))
    zero = jnp.zeros((), dtype=table.dtype)
    return _to_vmem(jnp.sum(jnp.where(mask, table, zero), axis=0))

def _slice_page_table_row(page_table: Any, step_idx: Any, tuning: Any=DEFAULT_PAGE_MAJOR_TUNING) -> Any:
    """Selects `page_table[min(step_idx, N - 1)]` with `-1` ragged sentinels.

  The row is read with a dynamic slice, which the pipeliner advances together
  with the gather it feeds. Unused page slots after the initial two double
  buffer warm up steps store `-1` in `page_table` and pass through an explicit
  `jnp.where(..., -1, ...)` under `fuse_limit` so `TpuCrossBufferSliceRewriter`
  (`IsRaggedGather`) marks `cross_buffer_slice` as ragged
  (`pred[] constant(true)`).

  Args:
    page_table: VMEM page index table `[N, P_step]`.
    step_idx: Scalar step index `s32[]`.
    tuning: Page major kernel tuning configuration.

  Returns:
    Selected page row `s32[P_step]` with `-1` for skipped ragged slots.
  """
    num_rows, num_cols = page_table.shape

    @_jax_k_fusion(scoped_vmem_limit_kib=tuning.helper_scoped_vmem_kib, FUSE_LIMIT=tuning.ragged_fuse_limit)
    def _mark_ragged_neg_one(raw_in: Any) -> Any:
        is_neg = raw_in < jnp.int32(0)
        neg_one = lax.broadcast(jnp.int32(-1), raw_in.shape)
        return lax.select(is_neg, neg_one, raw_in)
    row = jnp.minimum(step_idx, jnp.int32(num_rows - 1))
    pages_raw = _to_vmem(lax.dynamic_slice(page_table, (row, jnp.int32(0)), (1, num_cols)))
    return _mark_ragged_neg_one(pages_raw.reshape(num_cols))

def _step_page_table(page_indices: Any, mask_lens: Any, num_pages: int, dims: Any) -> Any:
    """Builds the `[num_seqs * num_kv_blocks, pages_per_kv_block]` VMEM page table.

  Row `seq * num_kv_blocks + blk` holds the page ids of KV block `blk` of
  sequence `seq`, so each pipeline step slices one row, the index form that
  the pipeliner prefetches. Unused page slots (`page_idx >= cdiv(mask_len,
  page_size)`, which `serving` zero pads to `page 0`) are remapped to
  distinct valid page ids `slot_iota % num_pages` so dummy gathers spread
  across all HBM banks instead of serializing on page 0's single HBM bank.

  Args:
    page_indices: Flat page index table `[num_seqs * pages_per_seq]`.
    mask_lens: Number of cached tokens read per sequence `[num_seqs]` in VMEM.
    num_pages: Total number of pages `P` in `kv_cache`.
    dims: Static RPA decode dimensions.

  Returns:
    The `[num_seqs * num_kv_blocks, pages_per_kv_block]` page table in VMEM.
  """
    ppb = dims.pages_per_kv_block
    table = page_indices.reshape(dims.num_seqs, dims.pages_per_seq)
    num_blocks = configs.cdiv(dims.pages_per_seq, ppb)
    total_slots = num_blocks * ppb
    pad = total_slots - dims.pages_per_seq
    if pad:
        table = jnp.pad(table, ((0, 0), (0, pad)), mode='edge')
    used_pages = _div(mask_lens + (dims.page_size - 1), dims.page_size)
    page_in_seq = lax.broadcasted_iota(jnp.int32, (dims.num_seqs, total_slots), 1)
    flat_iota = lax.broadcasted_iota(jnp.int32, (dims.num_seqs, total_slots), 0) * total_slots + page_in_seq
    spread_pages = _mod(flat_iota, num_pages)
    table = jnp.where(page_in_seq < used_pages[:, None], table, spread_pages)
    return _to_vmem(table.reshape(dims.num_seqs * num_blocks, ppb))

def _group_step_page_table(page_indices: Any, mask_lens_pad: Any, num_pages: int, dims: Any, num_groups: int, seq_batch: int, ppb_seq: int, num_subblocks: int, interleave_way: int=1, sub_q_pages: Any=None, sub_r_pages: Any=None, writeback_vmem_max_entries: int=DEFAULT_PAGE_MAJOR_TUNING.writeback_vmem_max_entries, init_buffer_rows: int=2, extra_init_rows: Any=()) -> Any:
    """Builds the `[num_groups * num_subblocks + tail, seq_batch * ppb_seq]` table.

  Initial warm up rows (`< init_buffer_rows` and any `extra_init_rows`, such as
  the first step of a peeled remainder loop) remap unused slots to `spread` so
  every byte of every VMEM gather buffer is initialized with finite cache values
  before any page is skipped. Subsequent steps and trailing epilogue rows mark
  unused slots (`page_idx >= cdiv(mask_len, page_size)`) with `-1` so ragged
  `cross_buffer_slice` skips their HBM DMAs.

  With `sub_q_pages` (`q`) and `sub_r_pages` (`r`) of each sequence, sub block
  `b` of a sequence holds `q + (b < r)` pages starting at `b * q + min(b, r)`.
  Example: 32 used pages across 5 sub blocks (`q = 6, r = 2`): the sub blocks
  hold 7, 7, 6, 6, and 6 pages.

  Args:
    page_indices: Flat page index table `[num_seqs * pages_per_seq]`.
    mask_lens_pad: Cached token counts `s32[num_groups * seq_batch]` in VMEM.
    num_pages: Total cache pages `P`.
    dims: Static RPA decode dimensions.
    num_groups: Total sequence groups (aligned to `interleave_way`).
    seq_batch: Sequences processed together per pipeline step.
    ppb_seq: Pages per sequence gathered per pipeline step.
    num_subblocks: KV sub blocks per sequence group.
    interleave_way: Number of sequence groups interleaved across pipeline steps.
    sub_q_pages: Optional `s32[num_groups * seq_batch]` quotient of each
      sequence's used pages over the used sub blocks.
    sub_r_pages: Optional `s32[num_groups * seq_batch]` remainder of each
      sequence's used pages over the used sub blocks.
    writeback_vmem_max_entries: Maximum `num_seqs * pages_per_seq` for staging
      `page_indices` in VMEM.
    init_buffer_rows: Number of leading rows (`0 .. init_buffer_rows - 1`) whose
      unused slots are filled with `spread` to initialize pipelined buffers.
    extra_init_rows: Optional dynamic row indices (such as the first step of a
      peeled remainder loop) that also initialize a separate gather buffer.

  Returns:
    VMEM colored `s32[num_groups * num_subblocks + tail, seq_batch * ppb_seq]`
    table.
  """
    s_pad = num_groups * seq_batch
    pad_seqs = s_pad - dims.num_seqs
    total_table_entries = dims.num_seqs * dims.pages_per_seq
    if total_table_entries <= writeback_vmem_max_entries:
        table = _to_vmem(jnp.maximum(page_indices[:total_table_entries].reshape(dims.num_seqs, dims.pages_per_seq), jnp.int32(0)))
    else:
        table = page_indices.reshape(dims.num_seqs, dims.pages_per_seq)
    if pad_seqs:
        table = jnp.pad(table, ((0, pad_seqs), (0, 0)))
    total_slots = num_subblocks * ppb_seq
    used_pages = _div(mask_lens_pad + (dims.page_size - 1), dims.page_size)
    num_base_rows = num_groups * num_subblocks
    row_cols = seq_batch * ppb_seq
    if sub_q_pages is None:
        if dims.pages_per_seq > total_slots:
            table = table[:, :total_slots]
        elif dims.pages_per_seq < total_slots:
            table = jnp.pad(table, ((0, 0), (0, total_slots - dims.pages_per_seq)), mode='edge')
        page_in_seq = lax.broadcasted_iota(jnp.int32, (s_pad, total_slots), 1)
        is_valid = page_in_seq < used_pages[:, None]
        table_ragged = jnp.where(is_valid, table, jnp.int32(-1))
        if interleave_way > 1:
            grp_shape = (num_groups // interleave_way, interleave_way, seq_batch, num_subblocks, ppb_seq)
            step_ragged = table_ragged.reshape(grp_shape).transpose(0, 3, 1, 2, 4).reshape(num_base_rows, row_cols)
        else:
            grp_shape = (num_groups, seq_batch, num_subblocks, ppb_seq)
            step_ragged = table_ragged.reshape(grp_shape).transpose(0, 2, 1, 3).reshape(num_base_rows, row_cols)
    else:
        assert sub_r_pages is not None
        q_col = sub_q_pages[:, None, None]
        r_col = sub_r_pages[:, None, None]
        used_col = used_pages[:, None, None]
        sub_idx = lax.broadcasted_iota(jnp.int32, (s_pad, num_subblocks, ppb_seq), 1)
        slot_col = lax.broadcasted_iota(jnp.int32, (s_pad, num_subblocks, ppb_seq), 2)
        pages_in_sub = q_col + jnp.where(sub_idx < r_col, 1, 0)
        start_page = sub_idx * q_col + jnp.minimum(sub_idx, r_col)
        src_page = start_page + slot_col
        is_valid = (slot_col < pages_in_sub) & (src_page < used_col)
        src_clamped = jnp.minimum(src_page, dims.pages_per_seq - 1)
        valid_onehot = is_valid[:, None, :, :] & (src_clamped[:, None, :, :] == lax.broadcasted_iota(jnp.int32, (s_pad, dims.pages_per_seq, num_subblocks, ppb_seq), 1))
        table_ragged = jnp.sum(jnp.where(valid_onehot, table[:, :, None, None] + 1, 0), axis=1) - 1
        if interleave_way > 1:
            grp_shape = (num_groups // interleave_way, interleave_way, seq_batch, num_subblocks, ppb_seq)
            step_ragged = table_ragged.reshape(grp_shape).transpose(0, 3, 1, 2, 4).reshape(num_base_rows, row_cols)
        else:
            grp_shape = (num_groups, seq_batch, num_subblocks, ppb_seq)
            step_ragged = table_ragged.reshape(grp_shape).transpose(0, 2, 1, 3).reshape(num_base_rows, row_cols)
    init_rows = min(init_buffer_rows, num_base_rows)
    row_iota = lax.broadcasted_iota(jnp.int32, (num_base_rows, row_cols), 0)
    col_iota = lax.broadcasted_iota(jnp.int32, (num_base_rows, row_cols), 1)
    spread = _mod(row_iota * row_cols + col_iota, num_pages)
    is_init_row = row_iota < init_rows
    for extra_row in extra_init_rows:
        is_init_row = is_init_row | (row_iota == extra_row)
    step_ragged = jnp.where(is_init_row & (step_ragged < 0), spread, step_ragged)
    tail_rows = max(2, init_buffer_rows)
    return _to_vmem(jnp.pad(step_ragged, ((0, tail_rows), (0, 0)), constant_values=jnp.int32(-1)))

def _gather_rows(operand: Any, rows: Any, row_shape: Any) -> Any:
    """Gathers `operand[rows, :row_shape[0], :row_shape[1], ...]`.

  Emits a plain row gather (one collapsed major dimension, one index per
  row) that XLA's cross buffer slice rewriter lowers to an asynchronous
  compact gather from HBM into VMEM that stages the whole index vector with
  one DMA, so the number of scalar buffers does not grow with the number of
  pages.

  Args:
    operand: Array whose major dimension is gathered.
    rows: `[N]` int32 in range row indices.
    row_shape: Leading part of each row to gather, one size per minor dimension
      of `operand`.

  Returns:
    `[N, *row_shape]` gathered rows.
  """
    dnums = lax.GatherDimensionNumbers(offset_dims=tuple(range(1, operand.ndim)), collapsed_slice_dims=(0,), start_index_map=(0,))
    return lax.gather(operand, rows[:, None], dimension_numbers=dnums, slice_sizes=(1,) + tuple(row_shape), mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS)

def _unit_head_axes(kv_cache: Any) -> Any:
    """Returns the unit `HP` / `KVP` axes of a 5D cache `[P, PS, HP, KVP, D]`."""
    return tuple((a for a in (2, 3) if kv_cache.shape[a] == 1))
_BLOCK_5D_MAJOR_TO_MINOR = (0, 1, 2, 3, 4)

def _block_5d_tiling(kv_packing: int) -> Any:
    if kv_packing == 1:
        return ((1, 128),)
    return ((kv_packing, 128), (kv_packing, 1))

def _gather_kv_block_5d(kv_cache: Any, pages: Any, dims: Any, dropped_axes: Any=()) -> Any:
    """Gathers both K and V pages of a 5D page major KV block in one gather.

  Args:
    kv_cache: Page major 5D KV cache `[P, PS, HP, KVP, D]`, or that cache with
      the unit axes `dropped_axes` squeezed out.
    pages: `[pages_per_kv_block]` page ids of the block.
    dims: Static RPA decode dimensions.
    dropped_axes: Unit axes of the 5D cache missing from `kv_cache`.

  Returns:
    `[pages_per_kv_block, page_size, num_kv_heads_x2_packed, kv_packing, D]`
    in VMEM.
  """
    block_shape = (dims.page_size, dims.num_kv_heads_x2_packed, dims.kv_packing, dims.head_dim)
    row_shape = tuple((size for a, size in enumerate(block_shape, 1) if a not in dropped_axes))
    gathered = _gather_rows(kv_cache, pages, row_shape)
    if dropped_axes:
        gathered = gathered.reshape((pages.shape[0],) + block_shape)
    return _jax_k_with_layout(gathered, major_to_minor=_BLOCK_5D_MAJOR_TO_MINOR, tiling=_block_5d_tiling(dims.kv_packing))

def _interleave_kv_tokens(k: Any, v: Any, dims: Any, cache_dtype: Any, tuning: Any) -> Any:
    """Stacks `k` and `v` `[S, H, D]` into `[S, H, 2, D]` in `cache_dtype`."""
    kv_pair = jnp.stack([k[:dims.num_seqs].astype(cache_dtype), v[:dims.num_seqs].astype(cache_dtype)], axis=2)
    if dims.num_seqs * dims.num_kv_heads * 2 * dims.head_dim * jnp.dtype(cache_dtype).itemsize <= tuning.q_vmem_max_kib * 1024:
        kv_pair = _to_vmem(kv_pair)
    return kv_pair

def _pack_kv_tokens_5d(k_tokens: Any, v_tokens: Any, dims: Any, kv_pair: Any=None) -> Any:
    """Interleaves `k_tokens` and `v_tokens` `[N, H, D]` into `[N, HP, KVP, D]`."""
    n = k_tokens.shape[0]
    h = dims.num_kv_heads
    d = dims.head_dim
    hp_used = dims.num_kv_heads_x2_packed
    kvp = dims.kv_packing
    if kv_pair is None:
        kv_pair = jnp.stack([k_tokens, v_tokens], axis=2)
    interleaved = kv_pair.reshape(n, 2 * h, d)
    pad_lanes = hp_used * kvp - 2 * h
    if pad_lanes > 0:
        interleaved = jnp.pad(interleaved, ((0, 0), (0, pad_lanes), (0, 0)))
    return interleaved.reshape(n, hp_used, kvp, d)

def _batch_dims(*sizes: int) -> Any:
    """Returns the batch dimensions of the attention dots with unit sizes dropped.

  The PV dot lowering fails on a batch dimension of size 1 (for example a
  single KV head), so size 1 batch dimensions are folded away.

  Args:
    *sizes: Batch dimension sizes, major to minor.

  Returns:
    The sizes greater than 1, in order.
  """
    return tuple((s for s in sizes if s > 1))

def _preferred_seq_batches(num_q_heads: int) -> Any:
    """Orders candidate sequence batch sizes to fill 16 sublane query rows."""
    saturating = tuple((b for b in (1, 2, 4) if b * num_q_heads >= 16))
    remaining = tuple((b for b in (4, 2, 1) if b not in saturating))
    return saturating + remaining

def _default_5d_pages_per_step(pages_per_kv_len: int, num_seqs: int, num_q_heads: int, num_kv_heads: int, head_dim: int, page_size: int, kv_dtype: Any, max_kv_vmem_bytes: int=_DEFAULT_5D_MAX_KV_VMEM_BYTES, seq_batch_override: Any=None) -> int:
    """Selects total pages per 5D pipeline step (`seq_batch * ppb_seq`)."""
    kv_packing = configs.get_dtype_packing(kv_dtype)
    if kv_packing >= 2:
        q_per_kv = max(1, num_q_heads // max(1, num_kv_heads))
        gathered_bytes = page_size * configs.kv_bytes_per_token(num_kv_heads, head_dim, kv_dtype)
        vmem_per_page = max(1, 2 * gathered_bytes)
        max_total_pages = max(2, max_kv_vmem_bytes // vmem_per_page)
        s_eff = max(2, num_seqs)
        best_saturating = 0
        best_fallback = 0
        batch_candidates = (seq_batch_override,) if seq_batch_override is not None and seq_batch_override <= s_eff else _preferred_seq_batches(q_per_kv)
        for b in batch_candidates:
            if b > s_eff or (seq_batch_override is None and b > 1 and (b * q_per_kv > 32)):
                continue
            max_ppb_seq = max_total_pages // b
            if max_ppb_seq < 1:
                continue
            divisors = [d for d in range(1, min(pages_per_kv_len, max_ppb_seq) + 1) if pages_per_kv_len % d == 0 and b * d >= 2 and (d * page_size >= _BATCHED_KV_TOK_ALIGN) and (d * page_size % _BATCHED_KV_TOK_ALIGN == 0)]
            if not divisors:
                continue
            cand = b * divisors[-1]
            if b * q_per_kv >= 16:
                if cand > best_saturating:
                    best_saturating = cand
            elif best_fallback == 0:
                best_fallback = cand
        if best_saturating > 0:
            return best_saturating
        if best_fallback > 0:
            return best_fallback
    return configs.default_pages_per_kv_block(pages_per_kv_len, kv_dtype=kv_dtype, num_kv_heads=num_kv_heads, head_dim=head_dim, page_size=page_size, page_major=True)

def _select_batched_1head_split(dims: Any, max_kv_len: int, seq_batch_override: Any=None) -> Any:
    """Chooses `(seq_batch, ppb_seq)` for zero unpack batched multi sequence steps.

  Splits `dims.pages_per_kv_block` across `seq_batch` sequences so each step
  gathers `dims.pages_per_kv_block` pages total while packing
  `seq_batch * H * x` query rows into 8-sublane VPU and MXU tiles and
  minimizing padded KV pages. Works for any `H >= 1` when `kv_packing >= 2`
  (BF16 and FP8 packed 5D caches). Returns `(0, 0)` when `kv_packing < 2` or
  when no valid split fits.

  Args:
    dims: Static RPA decode dimensions.
    max_kv_len: Static upper bound on `kv_lens`.
    seq_batch_override: Optional explicit sequence batch size override.

  Returns:
    `(seq_batch, ppb_seq)` or `(0, 0)`.
  """
    if dims.kv_packing < 2 or dims.num_kv_heads_x2_packed != configs.cdiv(2 * dims.num_kv_heads, dims.kv_packing):
        return (0, 0)
    ppb_total = dims.pages_per_kv_block
    q_per_kv = dims.num_q_heads_per_kv_head

    def _x_pad_fits(b: int) -> Any:
        pair_fp8 = dims.kv_packing == 4 and dims.num_kv_heads >= 2
        h_pad = dims.num_kv_heads_x2_packed * 2 if pair_fp8 else dims.num_kv_heads
        x_step = 8 // math.gcd(b * h_pad, 8)
        x_pad = configs.align_to(q_per_kv, x_step)
        q_rows_g = 2 * x_pad if pair_fp8 else x_pad
        return q_rows_g <= dims.head_dim
    if seq_batch_override is not None and seq_batch_override <= dims.num_seqs:
        if ppb_total % seq_batch_override != 0:
            raise ValueError(f'pages_per_kv_block ({ppb_total}) must be divisible by seq_batch ({seq_batch_override}).')
        ppb_seq = ppb_total // seq_batch_override
        s_sub = ppb_seq * dims.page_size
        if s_sub < _BATCHED_KV_TOK_ALIGN or s_sub % _BATCHED_KV_TOK_ALIGN != 0:
            raise ValueError(f'(pages_per_kv_block // seq_batch) * page_size ({s_sub}) must be a positive multiple of {_BATCHED_KV_TOK_ALIGN}.')
        if not _x_pad_fits(seq_batch_override):
            return (0, 0)
        return (seq_batch_override, ppb_seq)
    pages_per_kv_len = configs.cdiv(max_kv_len, dims.page_size)
    best_key: tuple[int, int, int] | None = None
    best_split = (0, 0)
    for rank, b in enumerate(_preferred_seq_batches(q_per_kv)):
        if b > dims.num_seqs or (b > 1 and b * q_per_kv > 32):
            continue
        if ppb_total % b != 0 or not _x_pad_fits(b):
            continue
        ppb_seq = ppb_total // b
        s_sub = ppb_seq * dims.page_size
        if s_sub < _BATCHED_KV_TOK_ALIGN or s_sub % _BATCHED_KV_TOK_ALIGN != 0:
            continue
        padded_kv_pages = configs.cdiv(pages_per_kv_len, ppb_seq) * ppb_seq
        padded_seqs = configs.cdiv(dims.num_seqs, b) * b
        not_saturating = 0 if b * q_per_kv >= 16 else 1
        key = (not_saturating, padded_kv_pages * padded_seqs, rank)
        if best_key is None or key < best_key:
            best_key = key
            best_split = (b, ppb_seq)
    return best_split

def _mxu_unpack_tokens(dims: Any) -> int:
    """Returns the tokens per MXU unpack tile of a 5D block, or 0 if unsupported.

  The MXU lane unpack views the gathered `[T, HP, KVP, D]` block as tiles of
  128 rows (`u` tokens x `D / 128` lane folds x `KVP` packed lanes) by 128
  lanes and multiplies each tile with a 0/1 selection matrix that moves every
  head's K and V lanes into dense bf16 columns. It needs the 2H lanes of a
  token in one packed group (`HP == 1`), whole tokens per tile, tiles made of
  whole (8, 128) sublane groups, and whole tiles per block.

  Args:
    dims: Static RPA decode dimensions of a 5D page major call.

  Returns:
    Tokens per tile `u`, or 0 when the block must be unpacked in the dots.
  """
    folds = dims.head_dim // 128
    rows_per_token = folds * dims.kv_packing
    if dims.kv_packing > 1:
        return 0
    if dims.num_kv_heads_x2_packed != 1 or 128 % rows_per_token:
        return 0
    u_tok = 128 // rows_per_token
    if u_tok % 8 or dims.num_tokens_in_block % u_tok:
        return 0
    return u_tok

def _lane_selection_matrix(dims: Any, u_tok: int, dtype: Any) -> Any:
    """Builds the `[2 * H * folds * u, 128]` 0/1 MXU unpack selection matrix.

  Row `((kv * H + h) * folds + f) * u + t` selects tile row
  `(t * folds + f) * KVP + 2 * h + kv`: lane `2 * h + kv` (K of head `h` for
  `kv = 0`, V for `kv = 1`) of fold `f` of token `t`.

  Args:
    dims: Static RPA decode dimensions of a 5D page major call.
    u_tok: Tokens per tile (see `_mxu_unpack_tokens`).
    dtype: Cache dtype.

  Returns:
    The (uncolored, constant) selection matrix.
  """
    h = dims.num_kv_heads
    folds = dims.head_dim // 128
    kvp = dims.kv_packing
    rows = [[0.0] * 128 for _ in range(2 * h * folds * u_tok)]
    for kv in range(2):
        for head in range(h):
            for f in range(folds):
                for t in range(u_tok):
                    rows[((kv * h + head) * folds + f) * u_tok + t][(t * folds + f) * kvp + 2 * head + kv] = 1.0
    return jnp.asarray(rows, dtype=dtype)

def _view_kv_5d_as_tiles(kv_5d: Any, dims: Any) -> Any:
    """Views a gathered `[ppb, PS, 1, KVP, D]` block as `[T / u, 128, 128]` tiles."""
    kvp = dims.kv_packing
    folds = dims.head_dim // 128
    s_blk = dims.num_tokens_in_block
    n_tiles = s_blk // _mxu_unpack_tokens(dims)
    block_tiling = _block_5d_tiling(kvp)
    tile_tiling = ((8, 128), (kvp, 1))
    if folds == 1:
        return _jax_k_with_layout(kv_5d.reshape(n_tiles, 128, 128), minor_to_major=(2, 1, 0), tiling=tile_tiling)
    by_fold = _jax_k_with_layout(kv_5d.reshape(s_blk, kvp, folds, 128), minor_to_major=(3, 1, 2, 0), tiling=block_tiling)
    fold_major = _jax_k_with_layout(by_fold.transpose(0, 2, 1, 3), minor_to_major=(3, 2, 1, 0), tiling=block_tiling)
    return _jax_k_with_layout(fold_major.reshape(n_tiles, 128, 128), minor_to_major=(2, 1, 0), tiling=tile_tiling)

def _kv_from_unpacked(kv_unpacked: Any, kv: int, dims: Any, u_tok: int) -> Any:
    """Extracts K (`kv = 0`) or V (`kv = 1`) from the MXU unpacked block.

  Args:
    kv_unpacked: `[T / u, 2 * H * folds * u, 128]` MXU unpack output.
    kv: 0 for K, 1 for V.
    dims: Static RPA decode dimensions.
    u_tok: Tokens per tile.

  Returns:
    `_batch_dims(H) + (T, D)` keys or values.
  """
    h = dims.num_kv_heads
    folds = dims.head_dim // 128
    s_blk = dims.num_tokens_in_block
    heads = []
    for head in range(h):
        parts = [lax.slice_in_dim(kv_unpacked, ((kv * h + head) * folds + f) * u_tok, ((kv * h + head) * folds + f + 1) * u_tok, axis=1).reshape(s_blk, 128) for f in range(folds)]
        heads.append(jnp.concatenate(parts, axis=-1) if folds > 1 else parts[0])
    mat = jnp.stack(heads) if h > 1 else heads[0]
    return mat.reshape(_batch_dims(h) + (s_blk, dims.head_dim))

def _kv_planes(kv_5d: Any, dims: Any) -> Any:
    """Relayouts the used K / V lanes of a packed block into dense planes.

  Args:
    kv_5d: Gathered `[ppb, PS, HP, KVP, D]` block.
    dims: Static RPA decode dimensions.

  Returns:
    `[T, 2H, D]` K / V lanes. For bf16 they are pinned to a `(2, 0, 1)`
    (plane major) layout with 16 row bf16 tiles: one relayout copy that the
    QK and PV dots both read (left to XLA, the bf16 V slice gets a (2, 128)
    tiling whose copy alone takes ~11 us per 9216 token block). fp8 is left
    to XLA, which emits one fused slice + relayout copy; pinning it makes XLA
    relayout the whole 4 lane block first and costs ~2x.
  """
    kv_flat = kv_5d.reshape(dims.num_tokens_in_block, dims.num_kv_heads_x2_packed * dims.kv_packing, dims.head_dim)
    kv_lanes = kv_flat[:, :2 * dims.num_kv_heads, :]
    if dims.kv_packing == 2:
        return _jax_k_with_layout(kv_lanes, minor_to_major=(2, 0, 1), tiling=((16, 128), (2, 1)))
    return kv_lanes

def _kv_from_packed(kv_5d: Any, kv: int, dims: Any) -> Any:
    """Extracts K (`kv = 0`) or V (`kv = 1`) from a gathered block in a dot.

  Args:
    kv_5d: Gathered 5D block, or its `_kv_planes`.
    kv: 0 for K, 1 for V.
    dims: Static RPA decode dimensions.

  Returns:
    `_batch_dims(H) + (T, D)` keys or values.
  """
    h = dims.num_kv_heads
    s_blk = dims.num_tokens_in_block
    d = dims.head_dim
    kv_lanes = kv_5d if kv_5d.ndim == 3 else _kv_planes(kv_5d, dims)
    mat = kv_lanes.reshape(s_blk, h, 2, d)[:, :, kv, :].transpose(1, 0, 2)
    return mat.reshape(_batch_dims(h) + (s_blk, d))

def _quantize_q(q_rows: Any, dims: Any, cache_dtype: Any) -> Any:
    """Applies `q_scale` like reference: divide, clip to the cache dtype, cast."""
    if dims.q_scale is None:
        return q_rows
    q_rows = q_rows / dims.q_scale
    if jnp.issubdtype(cache_dtype, jnp.floating):
        finfo = jnp.finfo(cache_dtype)
        q_rows = jnp.clip(q_rows, float(finfo.min), float(finfo.max))
    return q_rows.astype(cache_dtype)

def _new_token_init_tables(q_quant: Any, k: Any, v: Any, active_seq: Any, dims: Any, cache_dtype: Any, stats_shape: Any, in_vmem: Any) -> Any:
    """Online softmax state of every sequence after its new token alone.

  Seeding each sequence's first KV block with this state lets the kernel
  read the gathered cache blocks as is (no splice of the new token), with the
  cache masked to the `kv_len - 1` tokens before the new one.

  Args:
    q_quant: Quantized query tokens `[S, HQ, D]`.
    k: New key tokens `[T, H, D]`.
    v: New value tokens `[T, H, D]`.
    active_seq: Active sequence mask `pred[S]` (`kv_lens > 0`).
    dims: Static RPA decode dimensions.
    cache_dtype: Cache dtype (the new token is rounded to it first, as the cache
      write rounds it).
    stats_shape: Per sequence softmax statistics shape (`_batch_dims(H) +
      (X,)`).
    in_vmem: Whether to place `(m_init, acc_init)` in VMEM (`num_seqs <= 32`) or
      leave `(m_init, l_init, acc_init)` in HBM for async row slicing.

  Returns:
    `(m_init, acc_init)` in VMEM when `in_vmem` is True, else `(m_init, l_init,
    acc_init)` in HBM. Inactive sequences (`kv_len == 0`) get the empty state.
  """
    s = dims.num_seqs
    h = dims.num_kv_heads
    x = dims.num_q_heads_per_kv_head
    d = dims.head_dim
    q_all = q_quant.reshape(s, h, x, d)
    k_all = k[:s].astype(cache_dtype).astype(jnp.bfloat16).astype(jnp.float32)
    v_all = v[:s].astype(cache_dtype).astype(jnp.bfloat16).astype(jnp.float32)
    if dims.v_scale is not None:
        v_all = v_all * dims.v_scale
    logit_scale = dims.sm_scale * (dims.q_scale if dims.q_scale is not None else 1.0) * (dims.k_scale if dims.k_scale is not None else 1.0)
    s_new = jnp.einsum('shxd,shd->shx', q_all.astype(jnp.float32), k_all) * logit_scale
    active = active_seq[:, None, None]
    m_init = jnp.where(active, s_new, jnp.float32(dims.mask_value)).reshape((s,) + stats_shape)
    acc_init = jnp.where(jnp.broadcast_to(active[..., None], (s, h, x, d)), jnp.broadcast_to(v_all[:, :, None, :], (s, h, x, d)), 0.0).reshape((s,) + stats_shape + (d,))
    if in_vmem:
        return (_to_vmem(m_init), _to_vmem(acc_init))
    l_init = jnp.broadcast_to(jnp.where(active, jnp.float32(1.0), jnp.float32(0.0)), (s, h, x)).reshape((s,) + stats_shape)
    return (m_init, l_init, acc_init)

def _pow2_fp8_scale(amax: Any) -> Any:
    """Returns the largest power of two `<= amax / 128` (or `1.0` when zero)."""
    scaled = amax * jnp.float32(1.0 / 128.0)
    exp_bits = jnp.bitwise_and(lax.bitcast_convert_type(scaled, jnp.uint32), jnp.uint32(2139095040))
    pow2 = lax.bitcast_convert_type(exp_bits, jnp.float32)
    return jnp.where(scaled > jnp.float32(2.0 ** (-126)), pow2, jnp.float32(1.0))

def _attention_stage_batched_1head(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, dims: Any, max_kv_len: int, seq_batch: int, ppb_seq: int, decode_end: Any=None, tuning: Any=DEFAULT_PAGE_MAJOR_TUNING) -> Any:
    """Stage 1 for `H >= 1`, `kv_packing >= 2`: zero unpack batched attention."""
    h = dims.num_kv_heads
    hp = dims.num_kv_heads_x2_packed
    hq = dims.num_q_heads
    x = dims.num_q_heads_per_kv_head
    d = dims.head_dim
    kvp = dims.kv_packing
    s_sub = ppb_seq * dims.page_size
    pair_fp8 = kvp == 4 and h >= 2
    g_heads = hp if pair_fp8 else h
    heads_per_g = 2 if pair_fp8 else 1
    h_pad = g_heads * heads_per_g
    h_extra = h_pad - h
    bg = seq_batch * g_heads
    x_step = 8 // math.gcd(seq_batch * h_pad, 8)
    x_pad = configs.align_to(x, x_step)
    x_extra = x_pad - x
    q_rows_g = heads_per_g * x_pad
    pv_lanes = 4 if pair_fp8 else 2
    cache_dtype = kv_cache.dtype
    pages_per_kv_len = configs.cdiv(max_kv_len, dims.page_size)
    num_subblocks = configs.cdiv(pages_per_kv_len, ppb_seq)
    multi_subblocks = num_subblocks > 1
    raw_groups = configs.cdiv(dims.num_seqs, seq_batch)
    if tuning.interleave_way is not None:
        interleave_way = tuning.interleave_way if multi_subblocks and raw_groups >= tuning.interleave_way else 1
    elif multi_subblocks and raw_groups >= 2:
        interleave_way = 2
    else:
        interleave_way = 1
    num_groups = configs.align_to(raw_groups, interleave_way)
    s_pad = num_groups * seq_batch
    pad_seqs = s_pad - dims.num_seqs
    num_steps = num_groups * num_subblocks
    mask_value = dims.mask_value
    half_mask = 0.5 * mask_value
    logit_scale = dims.sm_scale * (dims.q_scale if dims.q_scale is not None else 1.0) * (dims.k_scale if dims.k_scale is not None else 1.0)
    use_fp8_dots = cache_dtype == jnp.float8_e4m3fn
    use_fp8_p = use_fp8_dots
    use_scaled_fp8_q = use_fp8_dots and dims.q_scale is None
    q_rows_grp = bg * q_rows_g
    v_rows_grp = bg * heads_per_g
    kv_tiling = _block_5d_tiling(kvp)
    stats_grp_shape = (bg, q_rows_g)
    acc_grp_shape = (bg, q_rows_g, d)

    def _prep_q_padded(arr_3d: Any) -> Any:
        if h == 1:
            return jnp.pad(arr_3d, ((0, 0), (0, x_extra), (0, 0))) if x_extra else arr_3d
        q_4d = arr_3d.reshape(s_pad, h, x, d)
        if h_extra or x_extra:
            q_4d = jnp.pad(q_4d, ((0, 0), (0, h_extra), (0, x_extra), (0, 0)))
        return q_4d.reshape(s_pad * g_heads, q_rows_g, d)
    with _helper_scope(tuning):
        kv_lens_unpadded = _to_vmem(jnp.maximum(kv_lens[:dims.num_seqs], 0))
        kv_lens_vmem = _to_vmem(jnp.pad(kv_lens_unpadded, (0, pad_seqs))) if pad_seqs else kv_lens_unpadded
        active_seq = kv_lens_vmem > 0
        active_bg = active_seq if g_heads == 1 else jnp.repeat(active_seq, g_heads)
        q_quant = _quantize_q(q[:dims.num_seqs], dims, cache_dtype)
        if pad_seqs:
            q_quant = jnp.pad(q_quant, ((0, pad_seqs), (0, 0), (0, 0)))
        q_quant_active = jnp.where(active_seq[:, None, None], q_quant, jnp.zeros((), dtype=q_quant.dtype))
        if s_pad * hq * d * q_quant_active.dtype.itemsize <= tuning.q_vmem_max_kib * 1024:
            q_quant_active = _to_vmem(q_quant_active)
        q_f32_padded = _prep_q_padded(q_quant_active.astype(jnp.float32))
        can_pack_hi_lo_cols = d >= 256 and q_rows_g <= 128
        rows_per_vec_slot = bg if can_pack_hi_lo_cols else 2 * bg

        def _pack_grp_vecs_bf16(vecs_2d: Any) -> Any:
            num_vecs = len(vecs_2d)
            if can_pack_hi_lo_cols:
                grp_vecs_128 = [(jnp.pad(v2d, ((0, 0), (0, 128 - v2d.shape[1]))) if v2d.shape[1] < 128 else v2d[:, :128]).reshape(num_groups, bg, 128) for v2d in vecs_2d]
                slot_128 = jnp.concatenate(grp_vecs_128, axis=1)
                hi_u32 = jnp.bitwise_and(lax.bitcast_convert_type(slot_128, jnp.uint32), jnp.uint32(4294901760))
                hi_f32 = lax.bitcast_convert_type(hi_u32, jnp.float32)
                hi = hi_f32.astype(jnp.bfloat16)
                lo = (slot_128 - hi_f32).astype(jnp.bfloat16)
                if d > 256:
                    lo = jnp.pad(lo, ((0, 0), (0, 0), (0, d - 256)))
                return jnp.concatenate([hi, lo], axis=2)
            grp_vecs = [vec_2d.reshape(num_groups, bg, q_rows_g) for vec_2d in vecs_2d]
            slot_3d = jnp.concatenate(grp_vecs, axis=1)
            hi_u32 = jnp.bitwise_and(lax.bitcast_convert_type(slot_3d, jnp.uint32), jnp.uint32(4294901760))
            hi_f32 = lax.bitcast_convert_type(hi_u32, jnp.float32)
            hi = hi_f32.astype(jnp.bfloat16)
            lo = (slot_3d - hi_f32).astype(jnp.bfloat16)
            hi_row = (jnp.pad(hi, ((0, 0), (0, 0), (0, d - q_rows_g))) if q_rows_g < d else hi).reshape(num_groups, num_vecs, bg, d)
            lo_row = (jnp.pad(lo, ((0, 0), (0, 0), (0, d - q_rows_g))) if q_rows_g < d else lo).reshape(num_groups, num_vecs, bg, d)
            return jnp.concatenate([hi_row, lo_row], axis=2).reshape(num_groups, num_vecs * 2 * bg, d)
        if use_scaled_fp8_q:
            q_amax = jnp.max(jnp.abs(q_f32_padded), axis=-1, keepdims=True)
            s_q_seq = _pow2_fp8_scale(q_amax)
            q_fp8_seq = (q_f32_padded / s_q_seq).astype(jnp.float8_e4m3fn)
            q_grp_bf16 = q_fp8_seq.astype(jnp.bfloat16).reshape(num_groups, q_rows_grp, d)
            s_q_vec = s_q_seq.squeeze(-1) * jnp.float32(logit_scale)
        elif use_fp8_dots:
            q_only_fp8 = _prep_q_padded(jnp.where(active_seq[:, None, None], q_quant, jnp.float8_e4m3fn(0)))
            q_grp_bf16 = q_only_fp8.astype(jnp.bfloat16).reshape(num_groups, q_rows_grp, d)
            s_q_vec = None
        else:
            q_grp_bf16 = q_f32_padded.astype(jnp.bfloat16).reshape(num_groups, q_rows_grp, d)
            s_q_vec = None
        v_scale_val = float(dims.v_scale) if dims.v_scale is not None else 1.0
        pv_hi_scale = 1.0 / 256.0 * v_scale_val
        pv_lo_scale = 1.0 / 8192.0 * v_scale_val
        qv_parts = [q_grp_bf16]
        vec_slots: list[jax.Array] = []
        if dims.update_kv_cache:
            kv_pair = _interleave_kv_tokens(k, v, dims, cache_dtype, tuning)
            if pad_seqs or h_extra:
                kv_pair = jnp.pad(kv_pair, ((0, pad_seqs), (0, h_extra), (0, 0), (0, 0)))
            k_pad = kv_pair[:, :, 0, :].reshape(s_pad * g_heads, heads_per_g, d)
            v_pad = kv_pair[:, :, 1, :].reshape(s_pad * g_heads, heads_per_g, d)
            k_f32 = k_pad.astype(jnp.bfloat16).astype(jnp.float32)
            v_new_bf16 = jnp.where(active_bg[:, None, None], v_pad.astype(jnp.bfloat16), jnp.bfloat16(0)).reshape(num_groups, v_rows_grp, d)
            qv_parts.append(v_new_bf16)
            vec_row_base = q_rows_grp + v_rows_grp
            q_f32_by_head = q_f32_padded.reshape(s_pad * g_heads, heads_per_g, x_pad, d)
            s_new = jnp.einsum('bpxd,bpd->bpx', q_f32_by_head, k_f32).reshape(s_pad * g_heads, q_rows_g) * logit_scale
            s_new_safe = jnp.maximum(s_new, jnp.float32(half_mask))
            m_init_seq = jnp.where(active_bg[:, None], s_new_safe, jnp.float32(0.0))
            vec_slots.append(m_init_seq)
            mask_lens = jnp.maximum(kv_lens_vmem - 1, 0)
            m_vec_idx = 0
            len_vec_idx = 1
        else:
            vec_row_base = q_rows_grp
            mask_lens = kv_lens_vmem
            m_vec_idx = -1
            len_vec_idx = 0

        def _broadcast_seq_vec(seq_f32: Any) -> Any:
            per_bg = seq_f32 if g_heads == 1 else jnp.repeat(seq_f32, g_heads)
            return jnp.broadcast_to(per_bg[:, None], (s_pad * g_heads, q_rows_g))
        len_seq = _broadcast_seq_vec(mask_lens.astype(jnp.float32))
        vec_slots.append(len_seq)
        sq_vec_idx = len_vec_idx + 1
        if use_scaled_fp8_q:
            assert s_q_vec is not None
            vec_slots.append(s_q_vec)

        @_jax_k_fusion(scoped_vmem_limit_kib=tuning.helper_scoped_vmem_kib)
        def _build_qv_table(*inputs: jax.Array) -> Any:
            num_prefix = 2 if dims.update_kv_cache else 1
            prefix_parts = list(inputs[:num_prefix])
            vecs_2d = list(inputs[num_prefix:])
            packed_vecs = _pack_grp_vecs_bf16(vecs_2d)
            qv_grp = jnp.concatenate(prefix_parts + [packed_vecs], axis=1)
            aligned_rows = configs.align_to(qv_grp.shape[1], 8)
            if aligned_rows > qv_grp.shape[1]:
                qv_grp = jnp.pad(qv_grp, ((0, 0), (0, aligned_rows - qv_grp.shape[1]), (0, 0)))
            return _jax_k_with_layout(qv_grp, minor_to_major=(2, 1, 0), tiling=((8, 128), (2, 1)))
        used_subblocks = None
        sub_q_pages = None
        sub_r_pages = None
        sub_q_vec_idx = -1
        sub_r_vec_idx = -1
        if multi_subblocks and interleave_way > 1:
            used_subs = jnp.where(kv_lens_vmem > 0, _div(mask_lens + (s_sub - 1), s_sub), 0)
            used_subblocks = _to_vmem(jnp.clip(_to_vmem(jnp.max(used_subs)), 1, num_subblocks))
            used_pages = jnp.minimum(_div(mask_lens + (dims.page_size - 1), dims.page_size), used_subblocks * ppb_seq)
            n_bcast = jnp.broadcast_to(used_subblocks, used_pages.shape)
            sub_q_pages = lax.div(used_pages, n_bcast)
            sub_r_pages = lax.rem(used_pages, n_bcast)
            sub_q_vec_idx = len(vec_slots)
            vec_slots.append(_broadcast_seq_vec((sub_q_pages * dims.page_size).astype(jnp.float32)))
            sub_r_vec_idx = len(vec_slots)
            vec_slots.append(_broadcast_seq_vec(sub_r_pages.astype(jnp.float32)))
        qv_inputs = [_to_vmem(p) for p in qv_parts] + [_to_vmem(v) for v in vec_slots]
        qv_table_vmem = _color_input_vmem(_to_vmem(_build_qv_table(*qv_inputs)))
        if decode_end is not None:
            active_seq_bound = jnp.minimum(decode_end, jnp.int32(dims.num_seqs))
        else:
            kv_lens_in = _color_input_vmem(kv_lens_unpadded)
            active_seq_bound = _to_vmem(jnp.max(jnp.where(kv_lens_in > 0, lax.broadcasted_iota(jnp.int32, (dims.num_seqs,), 0) + jnp.int32(1), jnp.int32(0))))
        active_groups = _div(active_seq_bound + jnp.int32(seq_batch - 1), seq_batch)
        can_pipeline_3x = interleave_way == 3 and num_steps >= 6
        can_pipeline_2x = num_steps >= 4
        eff_buffering = max(3, tuning.buffering_level) if can_pipeline_3x else tuning.buffering_level
        eff_async_levels = 3 if can_pipeline_3x else 2 if can_pipeline_2x else None
        unroll_levels = max(eff_buffering, eff_async_levels or 2)
        if used_subblocks is not None:
            active_bundles = jnp.maximum(_div(active_groups + jnp.int32(interleave_way - 1), interleave_way), 1)
            total_steps = active_bundles * used_subblocks * jnp.int32(interleave_way)
            step_multiple = interleave_way
        elif interleave_way > 1:
            active_bundles = _div(active_groups + jnp.int32(interleave_way - 1), interleave_way)
            total_steps = active_bundles * jnp.int32(interleave_way * num_subblocks)
            step_multiple = interleave_way * num_subblocks
        elif can_pipeline_3x:
            third_groups = _div(active_groups + jnp.int32(2), 3)
            total_steps = third_groups * jnp.int32(3 * num_subblocks)
            step_multiple = 3 * num_subblocks
        elif can_pipeline_2x and num_subblocks % 2 == 0:
            total_steps = active_groups * jnp.int32(num_subblocks)
            step_multiple = num_subblocks
        elif can_pipeline_2x and num_groups % 2 == 0:
            half_groups = jax.lax.shift_right_logical(active_groups + jnp.int32(1), jnp.int32(1))
            total_steps = half_groups * jnp.int32(2 * num_subblocks)
            step_multiple = 2 * num_subblocks
        else:
            total_steps = active_groups * jnp.int32(num_subblocks)
            step_multiple = num_subblocks

        def _step_to_page_row(s_idx: Any) -> Any:
            if used_subblocks is None:
                return s_idx
            u_s = _div(s_idx, interleave_way)
            lane_s = _mod(s_idx, interleave_way)
            bundle_s = lax.div(u_s, used_subblocks)
            sub_s = lax.rem(u_s, used_subblocks)
            return (bundle_s * jnp.int32(num_subblocks) + sub_s) * jnp.int32(interleave_way) + lane_s
        init_buffer_rows = min(unroll_levels, interleave_way) if used_subblocks is not None else unroll_levels
        extra_init_list: list[jax.Array] = [_step_to_page_row(jnp.int32(s)) for s in range(init_buffer_rows, min(unroll_levels, num_steps))]
        if unroll_levels > 1 and step_multiple % unroll_levels != 0:
            rem_steps = _mod(total_steps, unroll_levels)
            extra_init_list.append(jnp.where(rem_steps != 0, _step_to_page_row(total_steps - rem_steps), jnp.int32(-1)))
        page_table_vmem = _group_step_page_table(page_indices, mask_lens, kv_cache.shape[0], dims, num_groups, seq_batch, ppb_seq, num_subblocks, interleave_way=interleave_way, sub_q_pages=sub_q_pages, sub_r_pages=sub_r_pages, writeback_vmem_max_entries=tuning.writeback_vmem_max_entries, init_buffer_rows=init_buffer_rows, extra_init_rows=tuple(extra_init_list))
        dropped_axes = _unit_head_axes(kv_cache)
        gather_src = jnp.squeeze(kv_cache, axis=dropped_axes) if dropped_axes else kv_cache
    attn_fusion = _jax_k_fusion(vmem_kib=None)
    pv_q_rows = 2 * q_rows_g if use_fp8_p else q_rows_g
    s_tiles = s_sub // 8
    d_tiles = d // 128
    q_tiles = configs.cdiv(pv_q_rows, 8)
    max_k_tiles = max(1, tuning.pv_max_k_tiles // (max(1, bg) * d_tiles * (pv_lanes // 2)))
    k_tok_tiles = max((k for k in range(1, min(s_tiles, max_k_tiles) + 1) if s_tiles % k == 0))
    pv_batch_bounds = _batch_dims(seq_batch, g_heads)
    pv_out_bounds = pv_batch_bounds + (pv_lanes, q_tiles, d_tiles)
    pv_ker_bounds = pv_batch_bounds + (pv_lanes, k_tok_tiles, d_tiles)
    pv_fusion = _jax_k_fusion(vmem_kib=None, output_window_bounds=pv_out_bounds, kernel_window_bounds=pv_ker_bounds)

    def _slice_vec_slot(qv_2d_in: Any, idx: int) -> Any:
        row_off = vec_row_base + idx * rows_per_vec_slot
        if can_pack_hi_lo_cols:
            hi = lax.slice(qv_2d_in, (row_off, 0), (row_off + bg, q_rows_g)).astype(jnp.float32)
            lo = lax.slice(qv_2d_in, (row_off, 128), (row_off + bg, 128 + q_rows_g)).astype(jnp.float32)
            return hi + lo
        hi = lax.slice(qv_2d_in, (row_off, 0), (row_off + bg, q_rows_g)).astype(jnp.float32)
        lo = lax.slice(qv_2d_in, (row_off + bg, 0), (row_off + 2 * bg, q_rows_g)).astype(jnp.float32)
        return hi + lo

    def _qk_dot(qv_2d_in: Any, kv_in: Any) -> Any:
        if h == 1:
            q_bf16_3d = lax.slice(qv_2d_in, (0, 0), (q_rows_grp, d)).reshape(seq_batch, q_rows_g, d)
            q_3d = q_bf16_3d.astype(jnp.float8_e4m3fn) if use_fp8_dots else q_bf16_3d
            k_3d = lax.slice(kv_in, (0, 0, 0, 0), (seq_batch, s_sub, 1, d)).reshape(seq_batch, s_sub, d)
            return lax.dot_general(q_3d, k_3d, dimension_numbers=(((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32)
        q_bf16_4d = lax.slice(qv_2d_in, (0, 0), (q_rows_grp, d)).reshape(seq_batch, g_heads, q_rows_g, d)
        q_4d = q_bf16_4d.astype(jnp.float8_e4m3fn) if use_fp8_dots else q_bf16_4d
        if not pair_fp8:
            k_4d = lax.slice(kv_in, (0, 0, 0, 0, 0), (seq_batch, s_sub, g_heads, 1, d)).reshape(seq_batch, s_sub, g_heads, d)
            if seq_batch > 1 and g_heads > 1:
                qk = lax.dot_general(q_4d, k_4d, dimension_numbers=(((3,), (3,)), ((0, 1), (0, 2))), preferred_element_type=jnp.float32)
            elif g_heads > 1:
                qk = lax.dot_general(q_4d.reshape(g_heads, q_rows_g, d), k_4d.reshape(s_sub, g_heads, d), dimension_numbers=(((2,), (2,)), ((0,), (1,))), preferred_element_type=jnp.float32)
            else:
                qk = lax.dot_general(q_4d.reshape(seq_batch, q_rows_g, d), k_4d.reshape(seq_batch, s_sub, d), dimension_numbers=(((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32)
            return qk.reshape(bg, q_rows_g, s_sub)
        q_bcast = jnp.broadcast_to(q_4d[:, :, :, None, :], (seq_batch, g_heads, q_rows_g, 3, d))
        want_k = jnp.where(lax.broadcasted_iota(jnp.int32, (1, 1, q_rows_g, 1, 1), 2) < jnp.int32(x_pad), jnp.int32(0), jnp.int32(2))
        is_k = lax.broadcasted_iota(jnp.int32, (1, 1, 1, 3, 1), 3) == want_k
        q_masked = jnp.where(is_k, q_bcast, jnp.zeros((), dtype=q_4d.dtype))
        if seq_batch > 1 and g_heads > 1:
            kv_3lane = lax.slice(kv_in, (0, 0, 0, 0, 0), (seq_batch, s_sub, g_heads, 3, d))
            qk = lax.dot_general(q_masked, kv_3lane, dimension_numbers=(((3, 4), (3, 4)), ((0, 1), (0, 2))), preferred_element_type=jnp.float32)
        elif g_heads > 1:
            kv_3lane = lax.slice(kv_in.reshape(s_sub, g_heads, 4, d), (0, 0, 0, 0), (s_sub, g_heads, 3, d))
            qk = lax.dot_general(q_masked.reshape(g_heads, q_rows_g, 3, d), kv_3lane, dimension_numbers=(((2, 3), (2, 3)), ((0,), (1,))), preferred_element_type=jnp.float32)
        elif seq_batch > 1:
            kv_3lane = lax.slice(kv_in.reshape(seq_batch, s_sub, 4, d), (0, 0, 0, 0), (seq_batch, s_sub, 3, d))
            qk = lax.dot_general(q_masked.reshape(seq_batch, q_rows_g, 3, d), kv_3lane, dimension_numbers=(((2, 3), (2, 3)), ((0,), (0,))), preferred_element_type=jnp.float32)
        else:
            kv_3lane = lax.slice(kv_in.reshape(s_sub, 4, d), (0, 0, 0), (s_sub, 3, d))
            qk = lax.dot_general(q_masked.reshape(q_rows_g, 3, d), kv_3lane, dimension_numbers=(((1, 2), (1, 2)), ((), ())), preferred_element_type=jnp.float32)
        return qk.reshape(bg, q_rows_g, s_sub)

    def _compute_logits(qk_3d_in: Any, qv_2d_in: Any) -> Any:
        if use_scaled_fp8_q:
            s_q_2d = _slice_vec_slot(qv_2d_in, sq_vec_idx)
            return qk_3d_in * s_q_2d[:, :, None]
        return qk_3d_in * jnp.float32(logit_scale) if logit_scale != 1.0 else qk_3d_in

    def _first_m(qv_2d_in: Any) -> Any:
        if dims.update_kv_cache:
            return _slice_vec_slot(qv_2d_in, m_vec_idx)
        kv_len_2d = _slice_vec_slot(qv_2d_in, len_vec_idx)
        return jnp.where(kv_len_2d > jnp.float32(0.0), jnp.float32(half_mask), jnp.float32(0.0))

    @attn_fusion
    def qk_logits_multiblock_fusion(qv_2d_in: Any, kv_in: Any, sub_in: Any) -> Any:
        qk_3d = _qk_dot(qv_2d_in, kv_in)
        s_logits = _compute_logits(qk_3d, qv_2d_in)
        kv_len_2d = _slice_vec_slot(qv_2d_in, len_vec_idx)
        if used_subblocks is None:
            rel_kv_len_2d = kv_len_2d - (sub_in * s_sub).astype(jnp.float32)
        else:
            q_tok_2d = _slice_vec_slot(qv_2d_in, sub_q_vec_idx)
            r_pages_2d = _slice_vec_slot(qv_2d_in, sub_r_vec_idx)
            sub_f32 = sub_in.astype(jnp.float32)
            ps_f32 = jnp.float32(dims.page_size)
            start_tok_2d = sub_f32 * q_tok_2d + jnp.minimum(sub_f32, r_pages_2d) * ps_f32
            sub_len_2d = q_tok_2d + jnp.where(sub_f32 < r_pages_2d, ps_f32, jnp.float32(0.0))
            rel_kv_len_2d = jnp.minimum(kv_len_2d - start_tok_2d, sub_len_2d)
        tok_b = lax.broadcasted_iota(jnp.float32, (bg, q_rows_g, s_sub), 2)
        is_masked = tok_b >= rel_kv_len_2d[:, :, None]
        masked_fill = lax.broadcast(jnp.float32(mask_value), s_logits.shape)
        logits = lax.select(is_masked, masked_fill, s_logits)
        m_blk = jnp.max(logits, axis=2)
        return (logits, m_blk)

    @attn_fusion
    def update_m_multiblock_fusion(m_blk_in: Any, qv_2d_in: Any, m_carry_in: Any, is_first_in: Any) -> Any:
        m_first_2d = _first_m(qv_2d_in)
        first_mask = lax.broadcast(is_first_in, stats_grp_shape)
        m_prev_2d = lax.select(first_mask, m_first_2d, m_carry_in)
        m_new = jnp.maximum(jnp.maximum(m_prev_2d, m_blk_in), jnp.float32(half_mask))
        return (m_new, m_prev_2d)

    @attn_fusion
    def qk_logits_1block_fusion(qv_2d_in: Any, kv_in: Any) -> Any:
        qk_3d = _qk_dot(qv_2d_in, kv_in)
        s_logits = _compute_logits(qk_3d, qv_2d_in)
        kv_len_2d = _slice_vec_slot(qv_2d_in, len_vec_idx)
        tok_b = lax.broadcasted_iota(jnp.float32, (bg, q_rows_g, s_sub), 2)
        is_masked = tok_b >= kv_len_2d[:, :, None]
        masked_fill = lax.broadcast(jnp.float32(mask_value), s_logits.shape)
        logits = lax.select(is_masked, masked_fill, s_logits)
        m_blk = jnp.max(logits, axis=2)
        return (logits, m_blk)

    @attn_fusion
    def update_m_1block_fusion(m_blk_in: Any, qv_2d_in: Any) -> Any:
        m_prev_2d = _first_m(qv_2d_in)
        m_new = jnp.maximum(jnp.maximum(m_prev_2d, m_blk_in), jnp.float32(half_mask))
        return (m_new, m_prev_2d)

    @attn_fusion
    def softmax_p_fp8_fusion(logits: Any, m_new: Any) -> Any:
        p = jnp.exp(logits - m_new[:, :, None])
        l_j = jnp.sum(p, axis=2)
        p_hi = (p * jnp.float32(256.0)).astype(jnp.float8_e4m3fn)
        p_rem = p - p_hi.astype(jnp.float32) * jnp.float32(1.0 / 256.0)
        p_lo = (p_rem * jnp.float32(8192.0)).astype(jnp.float8_e4m3fn)
        return (p_hi, p_lo, l_j)

    def _pv_dot_lane1(p_3d: Any, kv_in: Any, q_out_rows: int) -> Any:
        if h == 1:
            kv_2lane = kv_in if kvp == 2 else lax.slice(kv_in, (0, 0, 0, 0), (seq_batch, s_sub, 2, d))
            if seq_batch == 1:
                pkv = lax.dot_general(p_3d.reshape(q_out_rows, s_sub), kv_2lane.reshape(s_sub, 2, d), dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
                is_v = lax.broadcasted_iota(jnp.int32, pkv.shape, 1) == jnp.int32(1)
                return jnp.sum(jnp.where(is_v, pkv, jnp.float32(0.0)), axis=1).reshape(1, q_out_rows, d)
            pkv = lax.dot_general(p_3d, kv_2lane, dimension_numbers=(((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32)
            is_v = lax.broadcasted_iota(jnp.int32, pkv.shape, 2) == jnp.int32(1)
            return jnp.sum(jnp.where(is_v, pkv, jnp.float32(0.0)), axis=2)
        p_4d = p_3d.reshape(seq_batch, g_heads, q_out_rows, s_sub)
        if seq_batch > 1 and g_heads > 1:
            pkv = lax.dot_general(p_4d, kv_in, dimension_numbers=(((3,), (1,)), ((0, 1), (0, 2))), preferred_element_type=jnp.float32)
            row_axis = 2
            lane_axis = 3
        elif g_heads > 1:
            pkv = lax.dot_general(p_4d.reshape(g_heads, q_out_rows, s_sub), kv_in.reshape(s_sub, g_heads, pv_lanes, d), dimension_numbers=(((2,), (0,)), ((0,), (1,))), preferred_element_type=jnp.float32)
            row_axis = 1
            lane_axis = 2
        elif seq_batch > 1:
            pkv = lax.dot_general(p_4d.reshape(seq_batch, q_out_rows, s_sub), kv_in.reshape(seq_batch, s_sub, pv_lanes, d), dimension_numbers=(((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32)
            row_axis = 1
            lane_axis = 2
        else:
            pkv = lax.dot_general(p_4d.reshape(q_out_rows, s_sub), kv_in.reshape(s_sub, pv_lanes, d), dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            row_axis = 0
            lane_axis = 1
        if pair_fp8:
            row_in_pair = lax.rem(lax.broadcasted_iota(jnp.int32, pkv.shape, row_axis), jnp.int32(q_rows_g))
            want_v = jnp.where(row_in_pair < jnp.int32(x_pad), jnp.int32(1), jnp.int32(3))
        else:
            want_v = jnp.int32(1)
        is_v = lax.broadcasted_iota(jnp.int32, pkv.shape, lane_axis) == want_v
        return jnp.sum(jnp.where(is_v, pkv, jnp.float32(0.0)), axis=lane_axis).reshape(bg, q_out_rows, d)

    @pv_fusion
    def pv_fp8_batched_fusion(p_hi_in: Any, p_lo_in: Any, kv_in: Any) -> Any:
        p_cat = jnp.concatenate([p_hi_in, p_lo_in], axis=1)
        return _pv_dot_lane1(p_cat, kv_in, 2 * q_rows_g)

    @attn_fusion
    def softmax_p_bf16_fusion(logits: Any, m_new: Any) -> Any:
        p = jnp.exp(logits - m_new[:, :, None])
        l_j = jnp.sum(p, axis=2)
        return (p.astype(jnp.bfloat16), l_j)

    @pv_fusion
    def pv_bf16_batched_fusion(p_bf16_in: Any, kv_in: Any) -> Any:
        return _pv_dot_lane1(p_bf16_in, kv_in, q_rows_g)

    def _combine_pv_scaled(pv_in: Any) -> Any:
        if use_fp8_p:
            pv_hi = lax.slice(pv_in, (0, 0, 0), (bg, q_rows_g, d))
            pv_lo = lax.slice(pv_in, (0, q_rows_g, 0), (bg, 2 * q_rows_g, d))
            return pv_hi * jnp.float32(pv_hi_scale) + pv_lo * jnp.float32(pv_lo_scale)
        return pv_in * jnp.float32(v_scale_val) if dims.v_scale is not None else pv_in

    def _first_acc_and_l(qv_2d_in: Any) -> Any:
        if dims.update_kv_cache:
            v_raw = lax.slice(qv_2d_in, (q_rows_grp, 0), (q_rows_grp + v_rows_grp, d))
            if pair_fp8:
                v_new_3d = jnp.broadcast_to(v_raw.reshape(bg, heads_per_g, 1, d), (bg, heads_per_g, x_pad, d)).reshape(acc_grp_shape).astype(jnp.float32)
            else:
                v_new_3d = jnp.broadcast_to(v_raw[:, None, :], acc_grp_shape).astype(jnp.float32)
            acc_first = v_new_3d * jnp.float32(v_scale_val) if dims.v_scale is not None else v_new_3d
            l_first = jnp.ones(stats_grp_shape, dtype=jnp.float32)
            return (acc_first, l_first)
        kv_len_2d = _slice_vec_slot(qv_2d_in, len_vec_idx)
        acc_first = jnp.zeros(acc_grp_shape, dtype=jnp.float32)
        l_first = jnp.where(kv_len_2d > jnp.float32(0.0), jnp.float32(0.0), jnp.float32(1.0))
        return (acc_first, l_first)
    out_grp_rows = bg * q_rows_g

    @attn_fusion
    def epilogue_multiblock_fusion(pv_in: Any, qv_2d_in: Any, m_prev_in: Any, m_new_in: Any, l_carry_in: Any, l_j_in: Any, acc_carry_in: Any, is_first_in: Any) -> Any:
        pv_scaled = _combine_pv_scaled(pv_in)
        acc_first, l_first = _first_acc_and_l(qv_2d_in)
        acc_prev = lax.select(lax.broadcast(is_first_in, acc_grp_shape), acc_first, acc_carry_in)
        l_prev = lax.select(lax.broadcast(is_first_in, stats_grp_shape), l_first, l_carry_in)
        alpha = jnp.exp(m_prev_in - m_new_in)
        l_new = l_prev * alpha + l_j_in
        acc_new = acc_prev * alpha[:, :, None] + pv_scaled
        inv_l = jnp.reciprocal(jnp.maximum(l_new, jnp.float32(1e-30)))
        o_grp_2d = (acc_new * inv_l[:, :, None]).astype(q.dtype).reshape(out_grp_rows, d)
        return (o_grp_2d, acc_new, l_new)

    @attn_fusion
    def epilogue_1block_fusion(pv_in: Any, qv_2d_in: Any, m_prev_in: Any, m_new_in: Any, l_j_in: Any) -> Any:
        pv_scaled = _combine_pv_scaled(pv_in)
        acc_first, l_first = _first_acc_and_l(qv_2d_in)
        alpha = jnp.exp(m_prev_in - m_new_in)
        l_new = l_first * alpha + l_j_in
        acc_new = acc_first * alpha[:, :, None] + pv_scaled
        inv_l = jnp.reciprocal(jnp.maximum(l_new, jnp.float32(1e-30)))
        return (acc_new * inv_l[:, :, None]).astype(q.dtype).reshape(out_grp_rows, d)

    def step(tables, step_idx, carry):
        page_table, qv_table = tables
        if interleave_way == 3:
            out_outputs, m_lag1_in, m_lag2_in, m_lag3, l_lag1_in, l_lag2_in, l_lag3, acc_lag1_in, acc_lag2_in, acc_lag3 = carry
            m_lag1 = m_lag1_in
            m_lag2 = m_lag2_in
            l_lag1 = l_lag1_in
            l_lag2 = l_lag2_in
            acc_lag1 = acc_lag1_in
            acc_lag2 = acc_lag2_in
            m_carry = m_lag3
            l_carry = l_lag3
            acc_carry = acc_lag3
        elif interleave_way == 2:
            out_outputs, m_lag1_in, m_lag2, l_lag1_in, l_lag2, acc_lag1_in, acc_lag2 = carry
            m_lag1 = m_lag1_in
            l_lag1 = l_lag1_in
            acc_lag1 = acc_lag1_in
            m_carry = m_lag2
            l_carry = l_lag2
            acc_carry = acc_lag2
            m_lag2 = l_lag2 = acc_lag2 = out_outputs
        elif multi_subblocks:
            out_outputs, m_carry, l_carry, acc_carry = carry
            m_lag1 = l_lag1 = acc_lag1 = out_outputs
            m_lag2 = l_lag2 = acc_lag2 = out_outputs
        else:
            out_outputs = carry
            m_carry = l_carry = acc_carry = out_outputs
            m_lag1 = l_lag1 = acc_lag1 = out_outputs
            m_lag2 = l_lag2 = acc_lag2 = out_outputs
        page_row = step_idx
        if used_subblocks is not None:
            u = _div(step_idx, interleave_way)
            lane = _mod(step_idx, interleave_way)
            bundle = lax.div(u, used_subblocks)
            sub = lax.rem(u, used_subblocks)
            grp = bundle * jnp.int32(interleave_way) + lane
            page_row = (bundle * jnp.int32(num_subblocks) + sub) * jnp.int32(interleave_way) + lane
        elif interleave_way > 1:
            u = _div(step_idx, interleave_way)
            lane = _mod(step_idx, interleave_way)
            bundle = _div(u, num_subblocks)
            sub = _mod(u, num_subblocks)
            grp = bundle * jnp.int32(interleave_way) + lane
        else:
            grp = _div(step_idx, num_subblocks)
            sub = _mod(step_idx, num_subblocks)
        pages = _slice_page_table_row(page_table, page_row, tuning=tuning)
        kv_block = _gather_kv_block_5d(gather_src, pages, dims, dropped_axes)
        if h == 1:
            kv_in = _jax_k_with_layout(kv_block.reshape(seq_batch, s_sub, kvp, d), minor_to_major=(3, 2, 1, 0), tiling=kv_tiling)
        else:
            kv_in = _jax_k_with_layout(kv_block.reshape(seq_batch, s_sub, hp, kvp, d), minor_to_major=(4, 3, 2, 1, 0), tiling=kv_tiling)
        grp_mask = lax.broadcasted_iota(jnp.int32, (num_groups,), 0) == grp
        qv_2d = _jax_k_with_layout(_slice_vmem_row(qv_table, grp_mask), minor_to_major=(1, 0), tiling=((8, 128), (2, 1)))
        k_step = kv_in
        v_step = kv_in
        if multi_subblocks:
            is_first = sub == 0
            logits_raw, m_blk_raw = qk_logits_multiblock_fusion(qv_2d, k_step, sub)
            logits = _to_vmem(logits_raw)
            m_blk = _to_vmem(m_blk_raw)
            m_new_raw, m_prev_raw = update_m_multiblock_fusion(m_blk, qv_2d, m_carry, is_first)
        else:
            is_first = jnp.bool_(True)
            logits_raw, m_blk_raw = qk_logits_1block_fusion(qv_2d, k_step)
            logits = _to_vmem(logits_raw)
            m_blk = _to_vmem(m_blk_raw)
            m_new_raw, m_prev_raw = update_m_1block_fusion(m_blk, qv_2d)
        m_new = m_new_raw
        m_prev = _to_vmem(m_prev_raw)
        if use_fp8_p:
            p_hi_raw, p_lo_raw, l_j_raw = softmax_p_fp8_fusion(logits, m_new)
            p_hi = _to_vmem(p_hi_raw)
            p_lo = _to_vmem(p_lo_raw)
            l_j = _to_vmem(l_j_raw)
            pv_raw = _to_vmem(pv_fp8_batched_fusion(p_hi, p_lo, v_step))
        else:
            p_bf16_raw, l_j_raw = softmax_p_bf16_fusion(logits, m_new)
            p_bf16 = _to_vmem(p_bf16_raw)
            l_j = _to_vmem(l_j_raw)
            pv_raw = _to_vmem(pv_bf16_batched_fusion(p_bf16, v_step))
        if multi_subblocks:
            o_grp_raw, acc_new_raw, l_new_raw = epilogue_multiblock_fusion(pv_raw, qv_2d, m_prev, m_new, l_carry, l_j, acc_carry, is_first)
            o_grp_1d = _to_vmem(o_grp_raw)
            acc_new = acc_new_raw
            l_new = l_new_raw
        else:
            o_grp_1d = _to_vmem(epilogue_1block_fusion(pv_raw, qv_2d, m_prev, m_new, l_j))
            acc_new = l_new = o_grp_1d
        out_outputs = lax.dynamic_update_slice(out_outputs, o_grp_1d[None, :, :], (grp, jnp.int32(0), jnp.int32(0)))
        if interleave_way == 3:
            return (out_outputs, m_new, m_lag1, m_lag2, l_new, l_lag1, l_lag2, acc_new, acc_lag1, acc_lag2)
        if interleave_way == 2:
            return (out_outputs, m_new, m_lag1, l_new, l_lag1, acc_new, acc_lag1)
        if multi_subblocks:
            return (out_outputs, m_new, l_new, acc_new)
        return out_outputs
    with _helper_scope(tuning):

        def _alloc_init_bufs(shape: Any, fill_vals: Any, dtype: Any, base_tag: int) -> Any:

            @_jax_k_fusion(scoped_vmem_limit_kib=tuning.helper_scoped_vmem_kib)
            def _fill_group(seed_in: Any) -> Any:
                zero_elem = lax.slice(seed_in, (0,), (1,)).reshape(())
                outs = []
                for offset, fill_val in enumerate(fill_vals):
                    tag = base_tag + offset
                    val = jnp.where(zero_elem >= jnp.int32(-tag - 1), jnp.asarray(fill_val, dtype=dtype), jnp.asarray(0, dtype=dtype))
                    outs.append(lax.broadcast(val, shape))
                return tuple(outs)
            return tuple((_to_vmem(x) for x in _fill_group(kv_lens_unpadded)))
        out_outputs_init, = _alloc_init_bufs((num_groups, out_grp_rows, d), (0.0,), q.dtype, 0)
        if interleave_way == 3:
            stats_init = _alloc_init_bufs(stats_grp_shape, (half_mask, 0.25 * mask_value, 0.125 * mask_value, 0.0, 1e-30, 2e-30), jnp.float32, 1)
            acc_init = _alloc_init_bufs(acc_grp_shape, (0.0, 1e-30, 2e-30), jnp.float32, 7)
            loop_init: Any = (out_outputs_init, *stats_init, *acc_init)
        elif interleave_way == 2:
            stats_init = _alloc_init_bufs(stats_grp_shape, (half_mask, 0.25 * mask_value, 0.0, 1e-30), jnp.float32, 1)
            acc_init = _alloc_init_bufs(acc_grp_shape, (0.0, 1e-30), jnp.float32, 5)
            loop_init = (out_outputs_init, *stats_init, *acc_init)
        elif multi_subblocks:
            stats_init = _alloc_init_bufs(stats_grp_shape, (half_mask, 0.0), jnp.float32, 1)
            acc_init_single, = _alloc_init_bufs(acc_grp_shape, (0.0,), jnp.float32, 3)
            loop_init = (out_outputs_init, *stats_init, acc_init_single)
        else:
            loop_init = out_outputs_init
    loop_out = _jax_k_pipeline(grid=total_steps, init=loop_init, body=functools.partial(step, (page_table_vmem, qv_table_vmem)), buffering_level=eff_buffering, boundary_mode='peel', immediate_revisiting=False, async_pipelining_levels=eff_async_levels)
    helper_fusion = _jax_k_fusion(scoped_vmem_limit_kib=tuning.helper_scoped_vmem_kib)
    with _helper_scope(tuning):
        out_table = _color_input_vmem(loop_out[0] if multi_subblocks else loop_out)
        num_pad_tokens = q.shape[0] - dims.num_seqs
        if decode_end is not None:

            @helper_fusion
            def finalize_prefix_fusion(out_table_in: Any, q_in: Any, dec_end_in: Any) -> Any:
                if h == 1:
                    seq_out = out_table_in[:raw_groups].reshape(raw_groups * seq_batch, x_pad, d)[:dims.num_seqs, :hq, :]
                else:
                    seq_out = out_table_in[:raw_groups].reshape(raw_groups * seq_batch, h_pad, x_pad, d)[:dims.num_seqs, :h, :x, :].reshape(dims.num_seqs, hq, d)
                if num_pad_tokens:
                    seq_out = jnp.pad(seq_out, ((0, num_pad_tokens), (0, 0), (0, 0)))
                eff_end = jnp.minimum(dec_end_in, jnp.int32(dims.num_seqs))
                row_mask = lax.broadcasted_iota(jnp.int32, (q_in.shape[0],), 0) < eff_end
                mask_3d = lax.broadcast_in_dim(row_mask, q_in.shape, (0,))
                return lax.select(mask_3d, seq_out, q_in)
            return finalize_prefix_fusion(out_table, q, decode_end)

        @helper_fusion
        def finalize_out_fusion(out_table_in: Any) -> Any:
            if h == 1:
                seq_out = out_table_in[:raw_groups].reshape(raw_groups * seq_batch, x_pad, d)[:dims.num_seqs, :hq, :]
            else:
                seq_out = out_table_in[:raw_groups].reshape(raw_groups * seq_batch, h_pad, x_pad, d)[:dims.num_seqs, :h, :x, :].reshape(dims.num_seqs, hq, d)
            if num_pad_tokens:
                seq_out = jnp.pad(seq_out, ((0, num_pad_tokens), (0, 0), (0, 0)))
            return seq_out
        return finalize_out_fusion(out_table)

def _attention_stage_general(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, dims: Any, decode_end: Any=None, tuning: Any=DEFAULT_PAGE_MAJOR_TUNING) -> Any:
    """Stage 1: attention over the (not yet updated) cache plus the new token.

  K and V are gathered together, the gathered block stays read only, and the
  online softmax state is seeded with the new token (see
  `_new_token_init_tables`).

  Args:
    q: Query tokens `[T, HQ, D]`.
    k: New key tokens `[T, H, D]`.
    v: New value tokens `[T, H, D]`.
    kv_cache: Page major KV cache `[P, PS, HP, KVP, D]`.
    kv_lens: Sequence KV lengths `[S]`.
    page_indices: Flat page index table `[S * pages_per_seq]`.
    dims: Static RPA decode dimensions.
    decode_end: Optional active decode prefix length.
    tuning: Page major kernel tuning configuration.

  Returns:
    The attention output `[T, HQ, D]`.
  """
    x = dims.num_q_heads_per_kv_head
    d = dims.head_dim
    s_blk = dims.num_tokens_in_block
    head_dims = _batch_dims(dims.num_kv_heads)
    stats_shape = head_dims + (x,)
    acc_shape = stats_shape + (d,)
    mask_value = dims.mask_value
    half_mask = 0.5 * mask_value
    logit_scale = dims.sm_scale * (dims.q_scale if dims.q_scale is not None else 1.0) * (dims.k_scale if dims.k_scale is not None else 1.0)
    cache_dtype = kv_cache.dtype
    u_tok = _mxu_unpack_tokens(dims)
    sel_kv_mat = _lane_selection_matrix(dims, u_tok, cache_dtype) if u_tok else None
    if sel_kv_mat is not None and (not _JAX_K_PAD_DISC):
        keep = kv_lens[0] >= 0
        sel_kv_mat = _to_vmem(jnp.where(keep, sel_kv_mat, jnp.zeros_like(sel_kv_mat)))
    fusion = _jax_k_fusion(vmem_kib=None, allow_split=True)

    @fusion
    def unpack_kv_5d_mxu_fusion(kv_tiles, sel_kv):
        return lax.dot_general(sel_kv, kv_tiles, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.bfloat16).transpose(1, 0, 2)

    def _kv_mat(kv_operand: Any, kv: int) -> Any:
        if isinstance(kv_operand, tuple):
            return kv_operand[kv]
        if u_tok:
            return _kv_from_unpacked(kv_operand, kv, dims, u_tok)
        return _kv_from_packed(kv_operand, kv, dims)

    @fusion
    def qk_softmax_fusion(q_row, k_operand, kv_len_vec, blk, m_prev, l_prev):
        q_seq = q_row.reshape(stats_shape + (d,))
        k_mat = _kv_mat(k_operand, 0)
        if q_seq.dtype != k_mat.dtype:
            k_mat = k_mat.astype(q_seq.dtype)
        token_pos = blk * s_blk + jnp.arange(s_blk, dtype=jnp.int32)
        s = jnp.matmul(q_seq.squeeze(0) if q_seq.ndim == 3 and q_seq.shape[0] == 1 and (k_mat.ndim == 2) else q_seq, jnp.swapaxes(k_mat.squeeze(0) if k_mat.ndim == 3 and k_mat.shape[0] == 1 and (q_seq.ndim == 2) else k_mat, -1, -2), precision=None, preferred_element_type=jnp.float32)
        if logit_scale != 1.0:
            s = s * logit_scale
        lead = (1,) * len(stats_shape)
        is_masked = token_pos.reshape(lead + (s_blk,)) >= kv_len_vec.reshape(lead + (1,))
        s = jnp.where(is_masked, mask_value, s)
        m_j = jnp.maximum(_jax_k_max(s, axis=-1), jnp.full(stats_shape, half_mask, jnp.float32))
        p = jnp.exp(s - m_j[..., None])
        l_j = _jax_k_sum(p, axis=-1)
        m_new = jnp.maximum(m_prev, m_j)
        alpha = jnp.exp(m_prev - m_new)
        beta = jnp.exp(m_j - m_new)
        l_new = l_prev * alpha + l_j * beta
        return (p, alpha, beta, m_new, l_new)
    if u_tok:
        pv_decorator = fusion
    else:
        pv_decorator = _jax_k_fusion(vmem_kib=None, output_window_bounds=head_dims + (configs.cdiv(x, 8), d // 128), kernel_window_bounds=head_dims + (s_blk // 8, d // 128), allow_split=True)

    @pv_decorator
    def pv_fusion(p, v_operand, acc_prev, alpha, beta):
        pv = jnp.matmul(p, _kv_mat(v_operand, 1), precision=None, preferred_element_type=jnp.float32)
        if dims.v_scale is not None:
            pv = pv * dims.v_scale
        return acc_prev * alpha[..., None] + pv * beta[..., None]
    kv_lens_vmem = _to_vmem(jnp.maximum(kv_lens, 0))
    active_seq = kv_lens_vmem > 0
    use_vmem_row_tables = dims.num_seqs <= tuning.general_vmem_max_seqs
    q_quant = _quantize_q(q[:dims.num_seqs], dims, cache_dtype)
    q_table_dtype = jnp.float32 if q_quant.dtype == jnp.float32 else jnp.bfloat16
    q_vmem = _to_vmem(jnp.where(active_seq[:, None, None], q_quant.astype(q_table_dtype), jnp.zeros((), dtype=q_table_dtype))) if use_vmem_row_tables else None
    if dims.update_kv_cache:
        init_tables = _new_token_init_tables(q_quant, k, v, active_seq, dims, cache_dtype, stats_shape, in_vmem=use_vmem_row_tables)
        mask_lens = jnp.maximum(kv_lens_vmem - 1, 0)
    else:
        init_tables = None
        mask_lens = kv_lens_vmem
    kv_lens_col = _to_vmem(mask_lens.reshape(dims.num_seqs, 1))

    def _select_masked_vmem_row(table: Any, seq_mask: Any) -> Any:
        """Selects row `seq` from a VMEM table without emitting `kDynamicSlice`."""
        mask = seq_mask.reshape((dims.num_seqs,) + (1,) * (table.ndim - 1))
        zero = jnp.zeros((), dtype=table.dtype)
        return _to_vmem(jnp.sum(jnp.where(mask, table, zero), axis=0))

    def _own(x: Any) -> Any:
        return _to_vmem(jnp.where(jnp.isnan(x), jnp.zeros_like(x), x))

    def _first_block_state(seq: Any, seq_mask: Any) -> Any:
        """Softmax state that the first KV block of sequence `seq` starts from."""
        if init_tables is None:
            return (jnp.full(stats_shape, mask_value, jnp.float32), jnp.zeros(stats_shape, jnp.float32), jnp.zeros(acc_shape, jnp.float32))
        if use_vmem_row_tables:
            assert seq_mask is not None
            m_init, acc_init = init_tables
            m_first = _select_masked_vmem_row(m_init, seq_mask).reshape(stats_shape)
            acc_first = _select_masked_vmem_row(acc_init, seq_mask).reshape(acc_shape)
        else:
            m_first, l_unused, acc_first = (jax.lax.dynamic_slice_p.bind(table, seq, *[0] * (table.ndim - 1), slice_sizes=(1,) + table.shape[1:]).reshape(table.shape[1:]) for table in init_tables)
            del l_unused
            m_first, acc_first = (_own(m_first), _own(acc_first))
        l_first = jnp.where(m_first > half_mask, jnp.full(stats_shape, 1.0, jnp.float32), jnp.zeros(stats_shape, jnp.float32))
        return (m_first, l_first, acc_first)
    dropped_axes = _unit_head_axes(kv_cache)
    gather_src = jnp.squeeze(kv_cache, axis=dropped_axes) if dropped_axes else kv_cache
    multi_kv_blocks = dims.num_kv_blocks > 1

    def step(tables, coords, carry):
        page_table, kv_lens_col = tables
        seq, blk = coords
        if multi_kv_blocks:
            outputs, m_carry, l_carry, acc_carry = carry
        else:
            outputs = carry
            m_carry = l_carry = acc_carry = outputs
        if use_vmem_row_tables:
            assert q_vmem is not None
            seq_mask = lax.broadcasted_iota(jnp.int32, (dims.num_seqs,), 0) == seq
            q_row = _select_masked_vmem_row(q_vmem, seq_mask).astype(q_quant.dtype)
        else:
            seq_mask = None
            q_slice = jax.lax.dynamic_slice_p.bind(q, seq, jnp.int32(0), jnp.int32(0), slice_sizes=(1, dims.num_q_heads, d))
            q_row = _quantize_q(_own(q_slice), dims, cache_dtype)
        pages = jax.lax.dynamic_slice_p.bind(page_table, seq * dims.num_kv_blocks + blk, jnp.int32(0), slice_sizes=(1, dims.pages_per_kv_block)).reshape(dims.pages_per_kv_block)
        kv_block = _gather_kv_block_5d(gather_src, pages, dims, dropped_axes)
        kv_operand: Any
        if u_tok:
            assert sel_kv_mat is not None
            kv_operand = _to_vmem(_jax_k_with_layout(unpack_kv_5d_mxu_fusion(_view_kv_5d_as_tiles(kv_block, dims), sel_kv_mat), minor_to_major=(2, 1, 0), tiling=((8, 128), (2, 1))))
        elif dims.kv_packing == 2:
            kv_operand = lax.optimization_barrier(_kv_planes(kv_block, dims))
        else:
            kv_operand = lax.optimization_barrier(_kv_planes(kv_block, dims))
        m_first, l_first, acc_first = _first_block_state(seq, seq_mask)
        if multi_kv_blocks:
            is_first_block = blk == 0
            m_prev = jnp.where(is_first_block, m_first, m_carry)
            l_prev = jnp.where(is_first_block, l_first, l_carry)
            acc_prev = jnp.where(is_first_block, acc_first, acc_carry)
        else:
            m_prev, l_prev, acc_prev = (m_first, l_first, acc_first)
        kv_len_vec = _to_vmem(jax.lax.dynamic_slice_p.bind(kv_lens_col, seq, 0, slice_sizes=(1, 1)))
        p, alpha, beta, m_new, l_new = qk_softmax_fusion(q_row, kv_operand, kv_len_vec, blk, m_prev, l_prev)
        acc_new = pv_fusion(_to_vmem(p), kv_operand, acc_prev, alpha, beta)
        acc_new = _to_vmem(acc_new)
        l_safe = jnp.maximum(l_new, jnp.full(stats_shape, 1e-30, jnp.float32))
        o = (acc_new / l_safe[..., None]).reshape(1, dims.num_q_heads, d)
        if multi_kv_blocks:
            out_row = jnp.where(blk == dims.num_kv_blocks - 1, seq, dims.num_seqs)
        else:
            out_row = seq
        row_ids = lax.broadcasted_iota(jnp.int32, outputs.shape, 0)
        outputs = jnp.where(row_ids == out_row, o.astype(outputs.dtype), outputs)
        if multi_kv_blocks:
            return (outputs, m_new, l_new, acc_new)
        return outputs
    num_rows = dims.num_seqs + (1 if multi_kv_blocks else 0)
    outputs_init = jnp.zeros((num_rows, dims.num_q_heads, d), dtype=q.dtype)
    loop_init: Any = (outputs_init, jnp.full(stats_shape, mask_value, jnp.float32), jnp.zeros(stats_shape, jnp.float32), jnp.zeros(acc_shape, jnp.float32)) if multi_kv_blocks else outputs_init
    active_seq_bound = jnp.max(jnp.where(kv_lens[:dims.num_seqs] > 0, jnp.arange(1, dims.num_seqs + 1, dtype=jnp.int32), jnp.int32(0)))
    loop_out = _jax_k_pipeline(grid=(active_seq_bound, dims.num_kv_blocks), init=loop_init, body=functools.partial(step, (_step_page_table(page_indices, mask_lens, kv_cache.shape[0], dims), kv_lens_col)), buffering_level=tuning.buffering_level, boundary_mode='peel', immediate_revisiting=False, async_pipelining_levels=_ASYNC_PIPELINING_LEVELS if dims.num_seqs * dims.num_kv_blocks >= 4 else None)
    outputs = loop_out[0] if multi_kv_blocks else loop_out
    if multi_kv_blocks:
        outputs = outputs[:dims.num_seqs]
    num_pad_tokens = q.shape[0] - dims.num_seqs
    if num_pad_tokens:
        outputs = jnp.pad(outputs, ((0, num_pad_tokens), (0, 0), (0, 0)))
    if decode_end is not None:
        eff_end = jnp.minimum(decode_end, jnp.int32(dims.num_seqs))
        is_decode = (lax.broadcasted_iota(jnp.int32, (q.shape[0],), 0) < eff_end)[:, None, None]
        return jnp.where(is_decode, outputs, q)
    return outputs

def _attention_stage(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, dims: Any, max_kv_len: int, decode_end: Any=None, tuning: Any=DEFAULT_PAGE_MAJOR_TUNING) -> Any:
    """Stage 1: attention over the (not yet updated) cache plus the new token."""
    seq_batch, ppb_seq = _select_batched_1head_split(dims, max_kv_len, seq_batch_override=tuning.seq_batch)
    if seq_batch > 0:
        return _attention_stage_batched_1head(q, k, v, kv_cache, kv_lens, page_indices, dims, max_kv_len, seq_batch, ppb_seq, decode_end=decode_end, tuning=tuning)
    return _attention_stage_general(q, k, v, kv_cache, kv_lens, page_indices, dims, decode_end=decode_end, tuning=tuning)

def _write_back_stage(kv_cache: Any, k: Any, v: Any, kv_lens: Any, page_indices: Any, dims: Any, tuning: Any=DEFAULT_PAGE_MAJOR_TUNING) -> Any:
    """Stage 2: scatters every active sequence's new K/V token into a 5D cache."""
    if not dims.update_kv_cache:
        return kv_cache
    num_pages, ps, hp_total, kvp, d = kv_cache.shape
    hp_used = dims.num_kv_heads_x2_packed
    pos = _to_vmem(kv_lens - 1)
    safe_pos = jnp.maximum(pos, 0)
    page_col = _div(safe_pos, ps)
    total_table_entries = dims.num_seqs * dims.pages_per_seq
    if total_table_entries <= tuning.writeback_vmem_max_entries:
        col_iota = lax.broadcasted_iota(jnp.int32, (dims.num_seqs, dims.pages_per_seq), 1)
        pages_2d = _to_vmem(jnp.maximum(page_indices[:total_table_entries].reshape(dims.num_seqs, dims.pages_per_seq), jnp.int32(0)))
        pages = _to_vmem(jnp.sum(jnp.where(col_iota == page_col[:, None], pages_2d, 0), axis=1))
    else:
        seq_page_starts = jnp.arange(dims.num_seqs, dtype=jnp.int32) * dims.pages_per_seq
        pages = _to_vmem(page_indices[seq_page_starts + page_col])
    kv_pair = _interleave_kv_tokens(k, v, dims, kv_cache.dtype, tuning)
    merged_kv = _pack_kv_tokens_5d(kv_pair[:, :, 0, :], kv_pair[:, :, 1, :], dims, kv_pair=kv_pair)
    if dims.num_seqs * hp_used * kvp * d * jnp.dtype(kv_cache.dtype).itemsize <= tuning.q_vmem_max_kib * 1024:
        merged_kv = _to_vmem(merged_kv)
    if hp_total == hp_used:
        out_of_range_slot = num_pages * ps
        token_flat_idx = jnp.where(pos >= 0, pages * ps + _mod(safe_pos, ps), out_of_range_slot)
        return kv_cache.reshape(num_pages * ps, hp_total, kvp, d).at[token_flat_idx].set(merged_kv, mode='drop').reshape(kv_cache.shape)
    out_of_range_row = num_pages * ps * hp_total
    row_base = jnp.where(pos >= 0, (pages * ps + _mod(safe_pos, ps)) * hp_total, out_of_range_row)
    flat_indices = (row_base[:, None] + jnp.arange(hp_used, dtype=jnp.int32)[None, :]).reshape(-1)
    return kv_cache.reshape(-1, kvp, d).at[flat_indices].set(merged_kv.reshape(-1, kvp, d), mode='drop').reshape(kv_cache.shape)

def rpa_v3_page_major_jax_k(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, max_kv_len: int, pages_per_kv_block: int, sm_scale: Any=1.0, q_scale: Any=None, k_scale: Any=None, v_scale: Any=None, mask_value: Any=None, update_kv_cache: Any=True, tuning: Any=None) -> Any:
    """Decode only 5D page major RPA v3 supporting bf16 and f8e4m3fn caches.

  Input contract: every page table entry, including the unused ones past a
  sequence's last page, must be a valid page id (the gathers run without a
  bounds check). Cache slots past each kv_len must hold finite values (V is
  not masked). kv_len 0 marks an inactive slot (no cache write, zero output
  row).

  Compiling: the kernel needs the per compile XLA options of
  `configs.compiler_options(max_kv_len, page_major=True)` and the process flags
  in the BUILD file's `_RPA_DECODE_XLA_ARGS`. `compile_rpa_v3_page_major_jax_k`
  applies the options.

  Args:
    q: Query tokens.
    k: New key tokens.
    v: New value tokens.
    kv_cache: Page major cache [total_num_pages, page_size, HP, KVP, head_dim]
      with the K and V lanes of each head interleaved along (HP, KVP).
    kv_lens: KV length of every sequence, including the new token.
    page_indices: Cache page ids of every sequence, pages_per_seq per sequence.
    cu_q_lens: Cumulative query lengths. Unused: in decode, sequence s owns
      token s.
    max_kv_len: Static upper bound on kv_lens.
    pages_per_kv_block: Static number of pages processed per pipeline step.
    sm_scale: Static softmax scale applied to the QK logits.
    q_scale: Optional query scale (queries are divided by it and rounded to the
      cache dtype).
    k_scale: Optional key scale applied to the QK logits.
    v_scale: Optional value scale applied to the PV product.
    mask_value: Logit of masked positions (defaults to
      `configs.DEFAULT_MASK_VALUE`).
    update_kv_cache: Whether to attend to and write back the new K/V tokens.
    tuning: Optional page major kernel tuning parameters.

  Returns:
    (outputs [T, HQ, D], updated kv_cache).
  """
    del cu_q_lens
    if v.shape != k.shape:
        raise ValueError(f'v shape {v.shape} must match k shape {k.shape}.')
    if v.dtype != k.dtype:
        raise ValueError(f'v dtype {v.dtype} must match k dtype {k.dtype}.')
    eff_tuning = DEFAULT_PAGE_MAJOR_TUNING if tuning is None else tuning
    dims = make_rpa_dims(q, k, kv_cache, page_indices, num_seqs=kv_lens.shape[0], max_kv_len=max_kv_len, pages_per_kv_block=pages_per_kv_block, use_scatter_kv_cache_update=True, sm_scale=sm_scale, update_kv_cache=update_kv_cache, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, mask_value=mask_value)
    outputs = _attention_stage(q, k, v, kv_cache, kv_lens, page_indices, dims, max_kv_len, tuning=eff_tuning)
    with _helper_scope(eff_tuning):
        kv_cache = _write_back_stage(kv_cache, k, v, kv_lens, page_indices, dims, tuning=eff_tuning)
    return (outputs, kv_cache)

def _rpa_v3_page_major_prefix_jax_k(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, distribution: Any, max_kv_len: int, pages_per_kv_block: int, sm_scale: Any=1.0, q_scale: Any=None, k_scale: Any=None, v_scale: Any=None, mask_value: Any=None, update_kv_cache: Any=True, tuning: Any=None) -> Any:
    """Decode prefix `[0, distribution[0])` kernel preserving tail rows of `q`."""
    if v.shape != k.shape:
        raise ValueError(f'v shape {v.shape} must match k shape {k.shape}.')
    if v.dtype != k.dtype:
        raise ValueError(f'v dtype {v.dtype} must match k dtype {k.dtype}.')
    eff_tuning = DEFAULT_PAGE_MAJOR_TUNING if tuning is None else tuning
    dims = make_rpa_dims(q, k, kv_cache, page_indices, num_seqs=kv_lens.shape[0], max_kv_len=max_kv_len, pages_per_kv_block=pages_per_kv_block, use_scatter_kv_cache_update=True, sm_scale=sm_scale, update_kv_cache=update_kv_cache, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, mask_value=mask_value)
    with _helper_scope(eff_tuning):
        decode_end = _to_vmem(jnp.maximum(distribution[0], jnp.int32(0)))
        seq_iota = lax.broadcasted_iota(jnp.int32, kv_lens.shape, 0)
        decode_kv_lens = _to_vmem(jnp.where(seq_iota < decode_end, kv_lens, jnp.int32(0)))
    outputs = _attention_stage(q, k, v, kv_cache, decode_kv_lens, page_indices, dims, max_kv_len, decode_end=decode_end, tuning=eff_tuning)
    with _helper_scope(eff_tuning):
        kv_cache = _write_back_stage(kv_cache, k, v, decode_kv_lens, page_indices, dims, tuning=eff_tuning)
    return (outputs, kv_cache)

def ragged_paged_attention_decode_jax_k(queries: Any, keys: Any, values: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, *, use_causal_mask: Any=True, update_kv_cache: Any=True, skip_kv_mask: Any=False, sm_scale: Any=1.0, sliding_window: Any=None, soft_cap: Any=None, out_dtype: Any=None, mask_value: Any=None, q_scale: Any=None, k_scale: Any=None, v_scale: Any=None, chunk_prefill_size: Any=None, d_block_sizes: Any=None, p_block_sizes: Any=None, m_block_sizes: Any=None, vmem_limit_bytes: Any=None, debug_mode: Any=False, disable_bounds_checks: Any=True, disable_semaphore_checks: Any=True, max_kv_len: Any=None, pages_per_kv_block: Any=None, tuning: Any=None, seq_batch: Any=None, max_kv_vmem_kib: Any=None, helper_scoped_vmem_kib: Any=None, pv_max_k_tiles: Any=None, interleave_way: Any=None, buffering_level: Any=None, ragged_fuse_limit: Any=None, q_vmem_max_kib: Any=None, writeback_vmem_max_entries: Any=None, general_vmem_max_seqs: Any=None) -> Any:
    """Executes the decode prefix `[0, distribution[0])` using jax_k RPA decode.

  Matches the positional and keyword signature of upstream
  `ragged_paged_attention` on 5D page major caches while leaving token rows
  `>= distribution[0]` untouched equal to `queries` (cast to `out_dtype`) so a
  downstream `RPAm` call can process any prefill or mixed tail.

  Args:
    queries: Query tokens `[max_num_tokens, num_q_heads, head_dim]`.
    keys: New key tokens `[max_num_tokens, num_kv_heads, head_dim]`.
    values: New value tokens `[max_num_tokens, num_kv_heads, head_dim]`.
    kv_cache: 5D page major KV cache `[P, PS, HP, KVP, D]`.
    kv_lens: Sequence KV lengths `i32[max_num_seqs]`.
    page_indices: Flattened page index table `i32[max_num_seqs *
      pages_per_seq]`.
    cu_q_lens: Cumulative query lengths `i32[max_num_seqs + 1]`.
    distribution: `(decode_end, prefill_end, mixed_end)` `i32[3]`.
    use_causal_mask: Unused compatibility flag (single token decode is causal).
    update_kv_cache: Whether to splice and scatter new K/V tokens into
      `kv_cache`.
    skip_kv_mask: Unused compatibility flag.
    sm_scale: Softmax scale factor.
    sliding_window: Unsupported; raises `NotImplementedError` if not None.
    soft_cap: Unsupported; raises `NotImplementedError` if not None.
    out_dtype: Output dtype (defaults to `float32` if `queries` is `float32`
      else `bfloat16`).
    mask_value: Causal mask fill value.
    q_scale: Optional query scale factor.
    k_scale: Optional key scale factor.
    v_scale: Optional value scale factor.
    chunk_prefill_size: Unused compatibility parameter for `RPAp`.
    d_block_sizes: Optional `(bq_sz, bkv_sz, bq_csz, bkv_csz)`; `bkv_sz` sets
      `pages_per_kv_block` when `pages_per_kv_block` is None.
    p_block_sizes: Unused compatibility parameter for `RPAp`.
    m_block_sizes: Unused compatibility parameter for `RPAm`.
    vmem_limit_bytes: Unused compatibility parameter.
    debug_mode: Unused compatibility parameter.
    disable_bounds_checks: Unused compatibility parameter.
    disable_semaphore_checks: Unused compatibility parameter.
    max_kv_len: Optional static upper bound on `kv_lens` (defaults to
      `pages_per_seq * page_size`).
    pages_per_kv_block: Optional static override for pages per KV block
      (defaults to `_default_5d_pages_per_step` for the shape).
    tuning: Optional `PageMajorTuningConfig` grouping kernel tunables.
    seq_batch: Optional explicit sequence batch size per step (`H == 1`).
    max_kv_vmem_kib: Optional KV double buffer VMEM budget in KiB.
    helper_scoped_vmem_kib: Optional scoped VMEM cap in KiB on helper fusions.
    pv_max_k_tiles: Optional PV kernel window token tile budget.
    interleave_way: Optional sequence group interleave factor (`1`, `2`, `3`).
    buffering_level: Optional pipeline buffering level.
    ragged_fuse_limit: Optional `FUSE_LIMIT` on ragged `-1` sentinel fusions.
    q_vmem_max_kib: Optional VMEM staging size cap in KiB for active queries.
    writeback_vmem_max_entries: Optional entry cap for VMEM write back lookup.
    general_vmem_max_seqs: Optional max sequence count for `H > 1` VMEM tables.

  Returns:
    `(outputs, updated_kv_cache)` where `outputs[:distribution[0]]` holds the
    decoded query outputs and `outputs[distribution[0]:]` preserves `queries`.
  """
    del use_causal_mask, skip_kv_mask, chunk_prefill_size
    del p_block_sizes, m_block_sizes, vmem_limit_bytes
    del debug_mode, disable_bounds_checks, disable_semaphore_checks
    if sliding_window is not None:
        raise NotImplementedError('sliding_window is not supported by jax_k RPA decode.')
    if soft_cap is not None:
        raise NotImplementedError('soft_cap is not supported by jax_k RPA decode.')
    if kv_cache.ndim != 5:
        raise ValueError(f'Expected a 5D page major kv_cache [P, PS, HP, KVP, D], got shape {kv_cache.shape}. Use champion_head_major for 4D head major caches.')
    if distribution.shape != (3,):
        raise ValueError(f'Expected distribution shape (3,), got {distribution.shape}.')
    eff_tuning = _resolve_page_major_tuning(tuning, pages_per_kv_block=pages_per_kv_block, seq_batch=seq_batch, max_kv_vmem_kib=max_kv_vmem_kib, helper_scoped_vmem_kib=helper_scoped_vmem_kib, pv_max_k_tiles=pv_max_k_tiles, interleave_way=interleave_way, buffering_level=buffering_level, ragged_fuse_limit=ragged_fuse_limit, q_vmem_max_kib=q_vmem_max_kib, writeback_vmem_max_entries=writeback_vmem_max_entries, general_vmem_max_seqs=general_vmem_max_seqs)
    total_tokens = queries.shape[0]
    max_num_seqs = kv_lens.shape[0]
    if page_indices.shape[0] % max_num_seqs != 0:
        raise ValueError(f'page_indices ({page_indices.shape[0]}) must be divisible by max_num_seqs ({max_num_seqs}).')
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    page_size = kv_cache.shape[1]
    effective_max_kv_len = pages_per_seq * page_size if max_kv_len is None else max_kv_len
    s_eff = min(total_tokens, max_num_seqs)
    pages_per_kv_len = configs.cdiv(effective_max_kv_len, page_size)
    if eff_tuning.pages_per_kv_block is not None:
        ppb = eff_tuning.pages_per_kv_block
    elif d_block_sizes is not None and configs.cdiv(d_block_sizes[1], page_size) < pages_per_kv_len:
        ppb = max(2, configs.cdiv(d_block_sizes[1], page_size))
    else:
        ppb = _default_5d_pages_per_step(pages_per_kv_len, num_seqs=s_eff, num_q_heads=queries.shape[1], num_kv_heads=keys.shape[1], head_dim=queries.shape[2], page_size=page_size, kv_dtype=kv_cache.dtype, max_kv_vmem_bytes=eff_tuning.max_kv_vmem_kib * 1024, seq_batch_override=eff_tuning.seq_batch)
    actual_out_dtype = (jnp.float32 if queries.dtype == jnp.float32 else jnp.bfloat16) if out_dtype is None else out_dtype
    decode_page_indices = page_indices[:s_eff * pages_per_seq]
    padded_single_seq = s_eff == 1
    if not padded_single_seq and jnp.dtype(actual_out_dtype) == jnp.dtype(queries.dtype):
        return _rpa_v3_page_major_prefix_jax_k(queries, keys, values, kv_cache, kv_lens[:s_eff], decode_page_indices, distribution, max_kv_len=effective_max_kv_len, pages_per_kv_block=ppb, sm_scale=sm_scale, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, mask_value=mask_value, update_kv_cache=update_kv_cache, tuning=eff_tuning)
    seq_iota = jnp.arange(s_eff, dtype=jnp.int32)
    decode_kv_lens = jnp.where(seq_iota < distribution[0], kv_lens[:s_eff], 0)
    if padded_single_seq:
        pad_tokens = max(0, 2 - total_tokens)
        q_in = jnp.pad(queries, ((0, pad_tokens), (0, 0), (0, 0))) if pad_tokens else queries
        k_in = jnp.pad(keys, ((0, pad_tokens), (0, 0), (0, 0))) if pad_tokens else keys
        v_in = jnp.pad(values, ((0, pad_tokens), (0, 0), (0, 0))) if pad_tokens else values
        decode_kv_lens = jnp.pad(decode_kv_lens, (0, 1))
        if max_num_seqs >= 2:
            decode_page_indices = page_indices[:2 * pages_per_seq]
        else:
            decode_page_indices = jnp.concatenate([decode_page_indices, decode_page_indices], axis=0)
        decode_cu_q_lens = jnp.arange(3, dtype=jnp.int32)
    else:
        q_in = queries
        k_in = keys
        v_in = values
        decode_cu_q_lens = cu_q_lens[:s_eff + 1]
    jax_k_out, updated_kv_cache = rpa_v3_page_major_jax_k(q_in, k_in, v_in, kv_cache, decode_kv_lens, decode_page_indices, decode_cu_q_lens, max_kv_len=effective_max_kv_len, pages_per_kv_block=ppb, sm_scale=sm_scale, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, mask_value=mask_value, update_kv_cache=update_kv_cache, tuning=eff_tuning)
    if padded_single_seq:
        jax_k_out = jax_k_out[:total_tokens]
    is_decode_token = (jnp.arange(total_tokens, dtype=jnp.int32) < distribution[0])[:, None, None]
    outputs = jnp.where(is_decode_token, jax_k_out.astype(actual_out_dtype), queries.astype(actual_out_dtype))
    return (outputs, updated_kv_cache)
_STATIC_ARGNAMES = ('max_kv_len', 'pages_per_kv_block', 'sm_scale', 'q_scale', 'k_scale', 'v_scale', 'mask_value', 'update_kv_cache', 'tuning')
_jax_k_jit = jax.jit(rpa_v3_page_major_jax_k, static_argnames=_STATIC_ARGNAMES, donate_argnames=('kv_cache',))
_exe_cache: dict[Any, Any] = {}

def compile_rpa_v3_page_major_jax_k(inputs: Any, kv_cache: Any) -> Any:
    """Compiles `rpa_v3_page_major_jax_k` once per config with its XLA options."""
    config = inputs.config
    args = (inputs.q, inputs.k, inputs.v, kv_cache, inputs.kv_lens, inputs.page_indices, inputs.cu_q_lens)
    arg_signature = tuple(((a.shape, a.dtype) for a in args))
    cache_key = (config, arg_signature)
    if cache_key not in _exe_cache:
        eff_ppb = config.pages_per_kv_block
        if config.kv_block_pages is None and config.jax_k_tuning is not None and (config.jax_k_tuning.pages_per_kv_block is not None):
            eff_ppb = config.jax_k_tuning.pages_per_kv_block
        lowered = _jax_k_jit.lower(*args, max_kv_len=config.kv_len, pages_per_kv_block=eff_ppb, sm_scale=config.sm_scale, q_scale=config.q_scale, k_scale=config.k_scale, v_scale=config.v_scale, tuning=config.jax_k_tuning)
        _exe_cache[cache_key] = lowered.compile(compiler_options=dataclasses.replace(config, page_major=True).compiler_options)
    return _exe_cache[cache_key]

def run_rpa_v3_page_major_jax_k(inputs: Any, kv_cache: Any) -> Any:
    """Runs the jax_k 5D page major RPA v3 decode kernel, donating `kv_cache`."""
    exe = compile_rpa_v3_page_major_jax_k(inputs, kv_cache)
    return exe(inputs.q, inputs.k, inputs.v, kv_cache, inputs.kv_lens, inputs.page_indices, inputs.cu_q_lens)

ragged_paged_attention_decode = ragged_paged_attention_decode_jax_k
rpa_v3_page_major = rpa_v3_page_major_jax_k
