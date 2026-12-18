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

"""Ragged paged attention (RPA) prefill, written in jax_k.

The kernel takes the RPA v3 arguments (queries, new keys and values, a paged KV
cache, kv_lens, page_indices, cu_q_lens, distribution) for one or more
sequences. It writes the new keys and values into the cache and returns the
attention output together with the updated cache. As in RPA v3, sequence `s`
owns query tokens `[cu_q_lens[s], cu_q_lens[s + 1])` and the last of its
`kv_lens[s]` KV positions, and `distribution[2]` is the number of sequences.

KV cache layout: `[2, num_kv_heads, total_num_pages, page_size, head_dim]`,
with keys at index 0 and values at index 1 (`kv_cache_from_5d` and
`kv_cache_to_5d` convert from and to the packed 5D packed RPA v3 layout). For
direct in place 5D page major execution, see `champion_page_major.py`.

Algorithm. Query rows are grouped by KV head: row `t * G + g` of KV head `h` is
query token `t` and query head `h * G + g`, where `G` is the number of query
heads per KV head. A row group is one KV head and a chunk of `tq` query tokens,
so its `tq * G` rows share every key and value they read. Sequences are
processed one after another; for each row group of a sequence:

1. Pipelined loop over the KV blocks that lie entirely before the new tokens.
   Each step reads one contiguous KV block, computes `S = Q K^T` in one fusion
   and the online softmax plus `P V` in a second one.
2. Masked loop over the remaining one or two KV blocks, which hold the newly
   written tokens and need the causal mask.
3. Normalization and write back of the row group's output rows.

Before a sequence's row groups, one XLA gather copies its pages into a
contiguous `[2, num_kv_heads, pages, page_size, head_dim]` buffer, so every KV
block read is a plain contiguous slice instead of one small DMA per page. The
new keys and values of all sequences are written into the cache page by page
before attention.

Values carry an extra column of ones, so the `P V` contraction also produces
the softmax row sum. The accumulator is laid out with the query rows minor,
which keeps the extra column cheap and makes the per row rescale lane aligned.

fp8 KV cache. With a `float8_e4m3fn` cache (standard serving
`--kv_cache_dtype=fp8`), the new keys and values arrive already quantized and
are copied into the cache as they are. KV blocks stay fp8 in HBM and VMEM and
are converted to bf16 inside the QK and PV fusions that read them. The
softmax scale times `k_scale` (and `q_scale`) multiplies the f32 scores in
the QK fusions instead of being folded into q, and `v_scale` is applied once
at normalization. `q_scale` quantizes q to the cache dtype first, as RPA v3
does. The softmax exponent is base 2 f32 at every head size.

Sliding window. With `sliding_window=W`, query `q` attends to keys `k` with
`q - W < k <= q`, as in RPA v3. A sequence gathers only the pages from its
first query's window on. Each row group skips the blocks before its window,
runs the unmasked loop over the blocks fully inside it, and sends the
partially masked blocks at the window's left edge through the masked loop
along with the causal diagonal blocks.
"""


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


@dataclasses.dataclass(frozen=True)
class PipelinerOptions:
  """Loop pipeliner tuning hints for plain JAX while loops."""

  pipeline_loop_carried_dus: bool = False
  immediate_revisiting: bool | None = None
  async_pipelining_levels: int | None = None
  post_fusion_pipelined: bool = False
  disable_loop_instr_hoisting: bool = False
  allow_nested: bool = False
from typing import Callable
from jax.experimental import layout as jax_layout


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


_JAX_K_LOOP_COLOR_CTX = None
def _jax_k_while_loop(cond_fn: Any, body_fn: Any, init: Any, *, disable_while_loop_copies: bool = False, scoped_vmem_limit_kib: Any = None, post_fusion_pipelined: bool = False, pipeline_loop_carried_dus: bool = False, immediate_revisiting: Any = None, async_pipelining_levels: Any = None, disable_loop_instr_hoisting: bool = False, allow_nested: bool = False, pipeliner: Any = None) -> Any:
  if pipeliner is not None: pipeline_loop_carried_dus, immediate_revisiting, async_pipelining_levels, post_fusion_pipelined, disable_loop_instr_hoisting, allow_nested = (pipeliner[k] if isinstance(pipeliner, dict) else getattr(pipeliner, k) for k in ('pipeline_loop_carried_dus', 'immediate_revisiting', 'async_pipelining_levels', 'post_fusion_pipelined', 'disable_loop_instr_hoisting', 'allow_nested'))
  if allow_nested: raise TypeError("while_loop: allow_nested applies to pipeline loops only.")
  if post_fusion_pipelined and not disable_while_loop_copies: raise TypeError("while_loop: post_fusion_pipelined=True requires disable_while_loop_copies=True.")
  if globals().get("_JAX_K_PAD_DISC", False):
    gc, sc = globals().get("_jax_k_get_cidx"), globals().get("_jax_k_set_cidx")
    def _ts(s: Any) -> Any:
      if gc is None or sc is None: return s
      sl, sd = jax.tree.flatten(s)
      for src, lv in zip(jax.tree.leaves(init), sl):
        ci = gc(src)
        if ci is not None: sc(lv, ci)
      return jax.tree.unflatten(sd, sl)
    cond_fn(_ts(init)); body_fn(_ts(init))
    return init
  b_m = dict({'buffering_level': None, 'xla_disable_while_loop_copies': None, 'xla_while_loop_async_pipelining_levels': None, 'xla_pipeline_loop_carried_dus': None, 'xla_while_loop_async_immediate_revisiting': None, 'xla_post_fusion_pipelined_loop': None, '_xla_disable_loop_instr_hoisting': None}, **({} if scoped_vmem_limit_kib is None else {"scoped_vmem_limit_kib": str(scoped_vmem_limit_kib)}))
  def _cond_fn(state: Any) -> jax.Array:
    global _JAX_K_LOOP_COLOR_CTX
    prev_lc = _JAX_K_LOOP_COLOR_CTX
    _JAX_K_LOOP_COLOR_CTX = None
    try:
      with xla_metadata.set_xla_metadata(**{'buffering_level': None, 'xla_disable_while_loop_copies': None, 'xla_while_loop_async_pipelining_levels': None, 'xla_pipeline_loop_carried_dus': None, 'xla_while_loop_async_immediate_revisiting': None, 'xla_post_fusion_pipelined_loop': None, '_xla_disable_loop_instr_hoisting': None}): return jnp.asarray(cond_fn(state), dtype=jnp.bool_)
    finally:
      _JAX_K_LOOP_COLOR_CTX = prev_lc
  def _body_fn(state: Any) -> Any:
    global _JAX_K_LOOP_COLOR_CTX
    prev_lc = _JAX_K_LOOP_COLOR_CTX
    _JAX_K_LOOP_COLOR_CTX = None
    _g = globals()
    _had_cp = "_JAX_K_LOOP_CAN_PIPE" in _g
    _prev_cp = _g.get("_JAX_K_LOOP_CAN_PIPE", False)
    if _had_cp: _g["_JAX_K_LOOP_CAN_PIPE"] = False
    try:
      with xla_metadata.set_xla_metadata(**b_m): return body_fn(state)
    finally:
      _JAX_K_LOOP_COLOR_CTX = prev_lc
      if _had_cp: _g["_JAX_K_LOOP_CAN_PIPE"] = _prev_cp
  w_m = {"xla_disable_while_loop_copies": "true"} if disable_while_loop_copies else {}
  if disable_loop_instr_hoisting: w_m["_xla_disable_loop_instr_hoisting"] = "true"
  if disable_while_loop_copies:
    if pipeline_loop_carried_dus: w_m["xla_pipeline_loop_carried_dus"] = "true"
    if post_fusion_pipelined: w_m["xla_post_fusion_pipelined_loop"] = "true"
    if immediate_revisiting is not None: w_m["xla_while_loop_async_immediate_revisiting"] = "true" if immediate_revisiting else "false"
    if async_pipelining_levels is not None: w_m["xla_while_loop_async_pipelining_levels"] = str(async_pipelining_levels)
  with xla_metadata.set_xla_metadata(**w_m): return jax.lax.while_loop(_cond_fn, _body_fn, init)


LOG2E = 1.4426950408889634
MASK_VALUE = -0.7 * float(jnp.finfo(jnp.dtype('float32')).max)
_ROW_MAJOR_2D = (1, 0)
_MAX_SCORES_PER_BLOCK = 4 * 1024 * 1024
_MIN_ASYNC_KV_TOKENS = 8192
MAX_STAGED_UPDATE_BYTES = 8 * 1024 * 1024
_MIN_ASYNC_KV_ELEMENTS = 8 * 1024 * 1024
_MAX_STAGED_ACC_ELEMS = 512 * 1024
FP8_KV_DTYPE = jnp.dtype(jnp.float8_e4m3fn)

@dataclasses.dataclass(frozen=True)
class RpaPrefillPlan:
    """Static tiling plan of one RPA prefill call.

  Attributes:
    num_tokens: Static query token capacity over all sequences.
    num_q_heads: Query heads.
    num_kv_heads: KV heads.
    head_dim: Size of each head.
    page_size: Tokens per cache page.
    max_num_seqs: Capacity of `kv_lens`.
    pages_per_seq: Page table width per sequence.
    tokens_per_chunk: Query tokens per row group.
    pages_per_block: Pages gathered per KV block.
    chunk_outer: Loop over query chunks, then KV heads, with each chunk's
      queries and output staged in VMEM. Otherwise one loop over (head, chunk)
      row groups reads q and writes the output per row group.
    async_kv: Prefetch KV blocks asynchronously through one pipelined loop over
      every block up to the causal bound. Pays off once a sequence has many
      blocks; with few, the prologue and epilogue waits per row group dominate.
    kv_loop_hints: Pipeliner options of the KV loop over unmasked blocks. By
      default `async_pipelining_levels=0` keeps `WhileLoopAsyncPipeliner` and
      `PostFusionSubgraphPipeliner` off it: unrolled, its live f32 score tiles
      spill, and on some head dim 256 shapes it fails to compile with an HBM to
      HBM DMA. The async KV loop uses one level unless this sets more.
    sliding_window: Query `q` attends to keys `k` with `q - W < k <= q` when set
      to `W`; plain causal attention when None.
    page_major: Whether `kv_cache` is in the 5D page major layout `[total_pages,
      page_size, words, packing, head_dim]` instead of `[2, num_kv_heads,
      total_pages, page_size, head_dim]`.
  """
    num_tokens: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    max_num_seqs: int
    pages_per_seq: int
    tokens_per_chunk: int
    pages_per_block: int
    chunk_outer: bool = False
    async_kv: bool = False
    kv_loop_hints: PipelinerOptions = PipelinerOptions(async_pipelining_levels=0)
    sliding_window: int | None = None
    page_major: bool = False

    @property
    def q_per_kv(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def rows_per_group(self) -> int:
        return self.tokens_per_chunk * self.q_per_kv

    @property
    def block_tokens(self) -> int:
        return self.pages_per_block * self.page_size

    @property
    def max_kv_blocks(self) -> int:
        return math.ceil(self.pages_per_seq * self.page_size / self.block_tokens)

    @property
    def page_table_len(self) -> int:
        """Pages gathered per sequence: whole KV blocks, and at least two.

    With a single entry XLA turns the page gather into a dynamic slice whose
    start index is an SMEM operand, and the TPU emitter cannot clamp that.
    The extra entry gathers a page past `kv_len`, which is masked.
    """
        return max(2, self.max_kv_blocks * self.pages_per_block)

    @property
    def gather_pages(self) -> int:
        """Pages gathered per sequence.

    Without a window, `page_table_len`. With one, the gather starts at the
    page holding the first key in the window of the sequence's first query,
    `W - 1` tokens before it. From that page on, at most `W - 1 + T` tokens
    plus less than a page are read, rounded up to whole KV blocks.
    """
        if self.sliding_window is None:
            return self.page_table_len
        pages = math.ceil((self.sliding_window - 1 + self.num_tokens) / self.page_size) + 1
        pages = math.ceil(pages / self.pages_per_block) * self.pages_per_block
        return min(self.page_table_len, max(2, pages))

    @property
    def num_update_pages(self) -> int:
        """Upper bound on pages that receive new tokens, over all sequences.

    New tokens start partway into a page, so sequence s with q_s of them
    touches at most `ceil((q_s - 1) / ps) + 1` pages. Summed over S sequences
    with at most T tokens, that is at most `ceil(T / ps) + 2 * S - 1`, and
    never more than the page tables hold. At least two, since a cache write
    group holds at least two pages; extra entries repeat the last page.
    """
        bound = math.ceil(self.num_tokens / self.page_size) + 2 * self.max_num_seqs - 1
        return max(2, min(bound, self.max_num_seqs * self.pages_per_seq))

def _smaller_chunk(tokens: int) -> int:
    """Next smaller chunk size: half of an even size, else a power of two.

  Chunks need not divide the token count, since a partial last chunk is
  padded or clamped, so an odd size steps down to the largest power of two
  below it instead of getting stuck.

  Args:
    tokens: Current chunk size, at least 2.

  Returns:
    The smaller chunk size, at least half of `tokens`.
  """
    return tokens // 2 if tokens % 2 == 0 else 1 << tokens.bit_length() - 1

def build_plan_from_dims(*, num_tokens: int, num_q_heads: int, num_kv_heads: int, head_dim: int, cache_head_dim: int, page_size: int, num_page_indices: int, max_num_seqs: int, max_rows_per_group: int=4096, pages_per_block: Any=None, async_kv: Any=None, sliding_window: Any=None, page_major: Any=False) -> Any:
    """Builds an `RpaPrefillPlan` once cache layout dimensions are validated."""
    if cache_head_dim != head_dim or head_dim % 128:
        raise ValueError(f'head_dim must match the cache and be a multiple of 128, got q {head_dim} and cache {cache_head_dim}.')
    if num_q_heads % num_kv_heads:
        raise ValueError(f'num_q_heads={num_q_heads!r} is not a multiple of num_kv_heads={num_kv_heads!r}.')
    if num_page_indices % max_num_seqs:
        raise ValueError(f'num_page_indices={num_page_indices!r} is not a multiple of max_num_seqs={max_num_seqs!r}.')
    pages_per_seq = num_page_indices // max_num_seqs
    q_per_kv = num_q_heads // num_kv_heads
    large_kv = pages_per_seq * page_size >= _MIN_ASYNC_KV_TOKENS or pages_per_seq * page_size * num_kv_heads * head_dim >= _MIN_ASYNC_KV_ELEMENTS
    if pages_per_block is None:
        if num_tokens // max_num_seqs >= 1024 and q_per_kv <= 16:
            pages_per_block = max(1, 1024 // page_size) if page_size >= 256 else 4
        elif q_per_kv >= 64 and max_num_seqs == 1 and (num_tokens == pages_per_seq * page_size) and (pages_per_seq <= 32):
            pages_per_block = 4
        else:
            pages_per_block = 16 if head_dim == 128 and pages_per_seq >= 32 and (large_kv or num_kv_heads < 8) else 8
    pages_per_block = max(1, min(pages_per_block, pages_per_seq))
    max_rows = min(max_rows_per_group, _MAX_SCORES_PER_BLOCK // (pages_per_block * page_size))
    max_chunk = num_tokens
    while max_chunk > 1 and _smaller_chunk(max_chunk) >= num_tokens / max_num_seqs:
        max_chunk = _smaller_chunk(max_chunk)
    if sliding_window is not None:
        max_chunk = min(max_chunk, sliding_window)
    tokens_per_chunk = num_tokens
    while tokens_per_chunk > 1 and (tokens_per_chunk * q_per_kv > max_rows or tokens_per_chunk > max_chunk):
        tokens_per_chunk = _smaller_chunk(tokens_per_chunk)
    if async_kv is None and sliding_window is not None:
        async_kv = tokens_per_chunk >= 64
    return RpaPrefillPlan(num_tokens=num_tokens, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, head_dim=head_dim, page_size=page_size, max_num_seqs=max_num_seqs, pages_per_seq=pages_per_seq, tokens_per_chunk=tokens_per_chunk, pages_per_block=pages_per_block, async_kv=(pages_per_seq * page_size >= _MIN_ASYNC_KV_TOKENS or pages_per_seq * page_size * num_kv_heads * head_dim >= _MIN_ASYNC_KV_ELEMENTS) and tokens_per_chunk >= 64 if async_kv is None else async_kv, chunk_outer=max_num_seqs > 1 and tokens_per_chunk * q_per_kv * head_dim <= _MAX_STAGED_ACC_ELEMS, sliding_window=sliding_window, page_major=page_major)

def make_plan(q_shape: Any, kv_cache_shape: Any, num_page_indices: int, max_num_seqs: int, *, max_rows_per_group: int=4096, pages_per_block: Any=None, async_kv: Any=None, sliding_window: Any=None) -> Any:
    """Chooses row group and KV block sizes for one head major prefill shape.

  Args:
    q_shape: `[num_tokens, num_q_heads, head_dim]`.
    kv_cache_shape: `[2, num_kv_heads, total_pages, page_size, head_dim]`. Any
      page size and page count work.
    num_page_indices: Length of the flat page table, `max_num_seqs` times the
      pages per sequence.
    max_num_seqs: Capacity of `kv_lens`.
    max_rows_per_group: Upper bound on query rows per row group.
    pages_per_block: KV pages per block, capped at the sequence's pages. By
      default 16 for head_dim 128 with at least 32 pages and 8 otherwise, which
      was fastest on the tuned TPU7x prefill configs.
    async_kv: Whether KV blocks are prefetched asynchronously; by default for
      sequences of at least `_MIN_ASYNC_KV_TOKENS` tokens, and with a sliding
      window unless chunks are under 64 tokens.
    sliding_window: Sliding window size, or None. With a window, chunks are at
      most the window long and KV blocks are prefetched asynchronously: most
      blocks of a row group then lie at the window's left edge or on the causal
      diagonal, so nearly all of them run the masked step, which only the async
      pipeline prefetches. On the gemma-4 sliding layer shapes this was about 6%
      faster overall and up to 33% on two prompts.

  Returns:
    The static `RpaPrefillPlan`.
  """
    if len(q_shape) != 3 or len(kv_cache_shape) != 5:
        raise ValueError(f'Expected 3D q_shape and 5D kv_cache_shape, got {q_shape} and {kv_cache_shape}.')
    if kv_cache_shape[0] != 2:
        raise ValueError(f'Head major kv_cache axis 0 must be 2, got {kv_cache_shape}.')
    num_tokens, num_q_heads, head_dim = q_shape
    _, num_kv_heads, _, page_size, cache_head_dim = kv_cache_shape
    return build_plan_from_dims(num_tokens=num_tokens, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, head_dim=head_dim, cache_head_dim=cache_head_dim, page_size=page_size, num_page_indices=num_page_indices, max_num_seqs=max_num_seqs, max_rows_per_group=max_rows_per_group, pages_per_block=pages_per_block, async_kv=async_kv, sliding_window=sliding_window)

def check_dtypes(q: Any, k: Any, v: Any, kv_cache: Any) -> Any:
    """Raises ValueError unless the dtypes are a supported combination.

  q must be bf16, and k, v and the cache must all be bf16 or all
  `FP8_KV_DTYPE`. Only these are tuned and tested; a cache dtype other than
  the new keys' fails to compile.

  Args:
    q: Queries.
    k: New keys.
    v: New values.
    kv_cache: KV cache.
  """
    dtypes = {name: jnp.dtype(x.dtype) for name, x in (('q', q), ('k', k), ('v', v), ('kv_cache', kv_cache))}
    kv_dtypes = {dtypes['k'], dtypes['v'], dtypes['kv_cache']}
    if dtypes['q'] != jnp.bfloat16 or len(kv_dtypes) != 1 or kv_dtypes.pop() not in (jnp.dtype(jnp.bfloat16), FP8_KV_DTYPE):
        raise ValueError(f'q must be bfloat16, and k, v and kv_cache must all be bfloat16 or all {FP8_KV_DTYPE}, got {dtypes}.')

def kv_cache_from_5d(kv_cache: Any, num_kv_heads: Any=None) -> Any:
    """Converts a 5D packed RPA v3 cache to `[2, kvh, pages, page_size, hd]`.

  The 5D packed layout is `[pages, page_size, words, packing, hd]` with
  `packing = 4 // itemsize` values per 32 bit word. Flattened, its middle axes
  hold `k0, v0, k1, v1, ...`, padded to a whole number of words. For bf16
  that is `[pages, page_size, kvh, 2, hd]`; an 8 bit cache packs the keys
  and values of two heads into each word.

  Args:
    kv_cache: 5D packed cache.
    num_kv_heads: KV heads. Required for an 8 bit cache: `2h - 1` and `2h` heads
      both fill `h` words, the first with half a word of padding.

  Returns:
    The head major cache.

  Raises:
    ValueError: For an 8 bit cache without `num_kv_heads`, or whose shape does
      not hold `num_kv_heads` heads.
  """
    if jnp.dtype(kv_cache.dtype).itemsize != 1:
        return kv_cache.transpose(3, 2, 0, 1, 4)
    pages, page_size, words, packing, hd = kv_cache.shape
    if num_kv_heads is None:
        raise ValueError(f'num_kv_heads is required for an 8 bit cache: its layout holds {2 * words - 1} or {2 * words} heads.')
    if packing != 4 or words != -(-2 * num_kv_heads // packing):
        raise ValueError(f'An 8 bit cache of shape {kv_cache.shape} does not hold num_kv_heads={num_kv_heads!r} heads in words of 4.')
    kv = kv_cache.reshape(pages, page_size, words * packing, hd)
    kv = kv[:, :, :2 * num_kv_heads].reshape(pages, page_size, num_kv_heads, 2, hd)
    return kv.transpose(3, 2, 0, 1, 4)

def cache_tiling(dtype: Any) -> Any:
    """Tiling of a head major cache; None keeps XLA's default.

  bf16 uses the default. For fp8 XLA defaults to `(32, 128)(4, 1)` tiles for
  the cache parameter but `(8, 128)(4, 1)` inside the kernel, and converting
  between them copied the whole cache in every page write step.

  Args:
    dtype: Cache dtype.

  Returns:
    The tiling, or None.
  """
    return ((8, 128), (4, 1)) if jnp.dtype(dtype) == FP8_KV_DTYPE else None

def kv_cache_format(sharding: Any=None, dtype: Any=None) -> Any:
    """Cache format `rpa_prefill_jax_k` takes and returns.

  The cache is `[2, num_kv_heads, total_pages, page_size, head_dim]`, row
  major with XLA's default tiling for bf16 and `(8, 128)(4, 1)` tiles for
  fp8, so a page is `page_size` rows padded to whole tiles. Any page size
  works.

  Args:
    sharding: Sharding of the cache; by default the first device.
    dtype: Cache dtype; bf16 when None.

  Returns:
    The row major format.
  """
    return jax_layout.Format(jax_layout.Layout(major_to_minor=(0, 1, 2, 3, 4), tiling=cache_tiling(dtype)), sharding or jax.sharding.SingleDeviceSharding(jax.devices()[0]))

def place_kv_cache(kv_cache: Any, sharding: Any=None) -> Any:
    """Relays out a head major cache once into `kv_cache_format`.

  Args:
    kv_cache: `[2, num_kv_heads, total_pages, page_size, head_dim]` cache.
    sharding: Target sharding; by default the cache's own.

  Returns:
    The cache in `kv_cache_format(sharding)`.
  """
    return jax.device_put(kv_cache, kv_cache_format(sharding or kv_cache.sharding, kv_cache.dtype))

def kv_cache_to_5d(kv_cache: Any) -> Any:
    """Inverse of `kv_cache_from_5d`; 8 bit padding words come back zero."""
    if jnp.dtype(kv_cache.dtype).itemsize != 1:
        return kv_cache.transpose(2, 3, 1, 0, 4)
    _, nkv, pages, page_size, hd = kv_cache.shape
    packing = 4
    words = -(-2 * nkv // packing)
    kv = kv_cache.transpose(2, 3, 1, 0, 4).reshape(pages, page_size, 2 * nkv, hd)
    kv = jnp.pad(kv, ((0, 0), (0, 0), (0, words * packing - 2 * nkv), (0, 0)))
    return kv.reshape(pages, page_size, words, packing, hd)

def quantize_q(q: Any, q_scale: Any, kv_dtype: Any) -> Any:
    """Quantizes q to `kv_dtype` as RPA v3 does; returns it in q's dtype.

  q is divided by `q_scale`, clipped to the range of `kv_dtype` and cast.
  The quantized values are exact in bf16.

  Args:
    q: Queries.
    q_scale: Quantization scale of q.
    kv_dtype: Cache dtype that q is quantized to.

  Returns:
    The quantized q, in q's dtype.
  """
    info = jnp.finfo(kv_dtype)
    q_quant = jnp.clip(q / q_scale, float(info.min), float(info.max))
    return q_quant.astype(kv_dtype).astype(q.dtype)

def scale_q(q: Any, scale: Any, q_scale: Any=None, kv_dtype: Any=None) -> Any:
    """Multiplies q by `scale` in f32 and rounds back to q's dtype.

  With `q_scale`, q is first quantized to `kv_dtype` by `quantize_q`.

  Args:
    q: Queries.
    scale: Scale folded into q.
    q_scale: Quantization scale of q, or None.
    kv_dtype: Cache dtype that q is quantized to with `q_scale`.

  Returns:
    The scaled q in q's dtype.
  """
    if q_scale is not None:
        q = quantize_q(q, q_scale, kv_dtype)
    return (q.astype(jnp.float32) * scale).astype(q.dtype)

def smem_scalar(table: Any, idx: Any) -> Any:
    """Reads `table[idx]` with a one element SMEM slice."""
    return jnp.reshape(_jax_k_color(jax.lax.dynamic_slice(table, (jnp.asarray(idx, dtype=jnp.int32),), (1,)), 'smem', is_output=False), ())

def smem_for_loop(lower: Any, upper: Any, init: Any, body: Any) -> Any:
    """`nr.for_loop(lower, upper, init, body)` lowered as an `while_loop`.

  In an `pipeline` or `nr.for_loop` body, `color(x, SMEM)` is only a
  tag, so a scalar sliced from an SMEM table lands in HBM and every read of it
  is a synchronous DMA. `while_loop` does not count as a loop level: its body
  colors SMEM scalars for real, and pipelined loops inside it keep the multi
  buffering that jax_k allows only near the top of the loop nest.

  Args:
    lower: First index.
    upper: End index, exclusive; may be traced.
    init: Initial carry.
    body: `body(i, carry)` returns the next carry.

  Returns:
    The final carry.
  """

    def step(state: Any) -> Any:
        i, carry = state
        return (i + 1, body(i, carry))
    return _jax_k_while_loop(lambda state: state[0] < upper, step, (jnp.asarray(lower, dtype=jnp.int32), init))[1]

def _write_new_tokens(kv_cache: Any, k: Any, v: Any, upd_pages: Any, upd_page_rows: Any, upd_tokens: Any, plan: Any) -> Any:
    """Writes the new tokens of all sequences into their pages.

  The touched pages are merged in VMEM, cached slots then new tokens, with two
  gathers and a select, and written back one whole page at a time.

  Args:
    kv_cache: `[2, kvh, pages, ps, hd]` cache.
    k: `[T, kvh, hd]` new keys.
    v: `[T, kvh, hd]` new values.
    upd_pages: See `update_tables`.
    upd_page_rows: See `update_tables`.
    upd_tokens: See `update_tables`.
    plan: Static plan.

  Returns:
    The updated cache.
  """
    ps, nkv, hd = (plan.page_size, plan.num_kv_heads, plan.head_dim)
    page_bytes = 2 * nkv * ps * hd * jnp.dtype(kv_cache.dtype).itemsize
    max_group = max(2, MAX_STAGED_UPDATE_BYTES // page_bytes)
    for first, count in update_page_groups(plan.num_update_pages, max_group):
        kv_cache = _write_page_group(kv_cache, k, v, upd_pages, upd_page_rows, upd_tokens, first, count, plan)
    return kv_cache

def update_page_groups(num_pages: int, max_group: int) -> Any:
    """Splits the updated pages into `(first, count)` write groups.

  Groups hold 2 to `max_group` pages, so the staging buffer of every group is
  sliced along its page dimension. A single page left at the end joins the
  page before it in a group of two. Writing that page again is harmless: the
  second merge reads the cache that the first group already updated.

  Args:
    num_pages: Updated pages, at least 2.
    max_group: Most pages per group, at least 2.

  Returns:
    The groups in page order. Only the last may overlap the one before it.
  """
    size = math.ceil(num_pages / math.ceil(num_pages / max_group))
    return [(min(first, num_pages - 2), max(min(size, num_pages - first), 2)) for first in range(0, num_pages, size)]

def _write_page_group(kv_cache: Any, k: Any, v: Any, upd_pages: Any, upd_page_rows: Any, upd_tokens: Any, first: int, num_upd: int, plan: Any) -> Any:
    """Writes updated pages `first` to `first + num_upd`, one page per step."""
    ps, nkv, hd = (plan.page_size, plan.num_kv_heads, plan.head_dim)
    total = plan.num_update_pages
    upd_page_rows = jnp.reshape(jnp.reshape(upd_page_rows, (2 * nkv, total))[:, first:first + num_upd], (-1,))
    upd_tokens = upd_tokens[first * ps:(first + num_upd) * ps]
    if nkv >= 8:
        idx = jnp.maximum(upd_tokens, 0)
        fresh = jnp.stack([jnp.take(k, idx, axis=0, mode='clip'), jnp.take(v, idx, axis=0, mode='clip')], axis=0)
        fresh = jnp.reshape(fresh.transpose(0, 2, 1, 3), (2 * nkv, num_upd * ps, hd))
    else:
        new_kv = jnp.stack([k, v], axis=0).transpose(0, 2, 1, 3)
        new_kv = jnp.reshape(new_kv, (2 * nkv, plan.num_tokens, hd))
        fresh = jnp.take(new_kv, jnp.maximum(upd_tokens, 0), axis=1, mode='clip')
    cache_rows = jnp.reshape(kv_cache, (2 * nkv * kv_cache.shape[2], ps, hd))
    old = jnp.take(cache_rows, upd_page_rows, axis=0, mode='clip')
    old = jnp.reshape(old, (2 * nkv, num_upd * ps, hd))
    src = jnp.where((upd_tokens >= 0)[None, :, None], fresh, old)
    src = jnp.reshape(src, (2, nkv, num_upd, ps, hd))
    tiling = cache_tiling(kv_cache.dtype)
    if kv_cache.shape[2] == 1:
        return _jax_k_with_layout(src[:, :, :1], major_to_minor=(0, 1, 2, 3, 4), tiling=tiling)
    src = _jax_k_color(src, 'vmem', is_output=True)
    src = _jax_k_with_layout(src, major_to_minor=(0, 1, 2, 3, 4), tiling=tiling)
    dest = _jax_k_with_layout(kv_cache, major_to_minor=(0, 1, 2, 3, 4), tiling=tiling)

    def page_step(u: Any, cache: Any) -> Any:
        page = jax.lax.dynamic_slice(src, (0, 0, u, 0, 0), (2, nkv, 1, ps, hd))
        return jax.lax.dynamic_update_slice(cache, page, (0, 0, smem_scalar(upd_pages, first + u), 0, 0))
    return smem_for_loop(0, num_upd, dest, page_step)

def _linearize_pages(kv_cache: Any, page_table: Any, plan: Any) -> Any:
    """Gathers the sequence's pages into a contiguous `[2 * kvh, L, ps, hd]` buffer."""
    nkv, ps, hd = (plan.num_kv_heads, plan.page_size, plan.head_dim)
    return jnp.reshape(jnp.take(kv_cache, page_table, axis=2, mode='clip'), (2 * nkv, -1, ps, hd))

def zero_stale_values(kv_lin: Any, kv_len: Any, plan: Any) -> Any:
    """Zeroes the value rows of the last KV block at or past `kv_len`.

  Only the last block holds such rows. Zeroing them once per sequence keeps
  stale NaN or Inf cache contents out of the accumulator, so every block can
  use the PV fusion without a per block select on the values.

  Args:
    kv_lin: `[2 * kvh, L, ps, hd]` linearized cache.
    kv_len: KV length of the sequence.
    plan: The kernel plan.

  Returns:
    `kv_lin` with those value rows zeroed.
  """
    nkv, ppb, ps, hd = (plan.num_kv_heads, plan.pages_per_block, plan.page_size, plan.head_dim)
    last = jnp.maximum((kv_len + plan.block_tokens - 1) // plan.block_tokens - 1, 0)
    start = last * ppb
    origin = (nkv, start, 0, 0)
    size = (nkv, ppb, ps, hd)
    v = jax.lax.dynamic_slice(kv_lin, origin, size)
    tok_dims = (1, 2)
    tok = start * ps + (jax.lax.broadcasted_iota(jnp.int32, v.shape, tok_dims[0]) * ps + jax.lax.broadcasted_iota(jnp.int32, v.shape, tok_dims[1]))
    v = jnp.where(tok < kv_len, v, jnp.zeros_like(v))
    return jax.lax.dynamic_update_slice(kv_lin, v, origin)

def zero_values_before(kv_lin: Any, start: Any, plan: Any) -> Any:
    """Zeroes the value rows of the first KV block before `start`.

  With a sliding window, the gather starts at the page that holds the first
  key in any window of the sequence, so only the first block holds rows
  outside every window. Their weight is zero, but stale NaN or Inf contents
  would still poison the accumulator through `0 * NaN`.

  Args:
    kv_lin: `[2 * kvh, L, ps, hd]` linearized cache.
    start: Position of the first key in a window, less than a page in.
    plan: The kernel plan.

  Returns:
    `kv_lin` with those value rows zeroed.
  """
    nkv, ppb, ps = (plan.num_kv_heads, plan.pages_per_block, plan.page_size)
    v = kv_lin[nkv:, :ppb]
    tok = jax.lax.broadcasted_iota(jnp.int32, v.shape, 1) * ps + jax.lax.broadcasted_iota(jnp.int32, v.shape, 2)
    v = jnp.where(tok >= start, v, jnp.zeros_like(v))
    return jax.lax.dynamic_update_slice(kv_lin, v, (nkv, 0, 0, 0))

def _read_linear_kv_block(kv_lin: Any, head: Any, block: Any, plan: Any) -> Any:
    """Reads one KV block of one head from the linearized buffer."""
    ppb, ps, hd = (plan.pages_per_block, plan.page_size, plan.head_dim)

    def part(row):
        if plan.async_kv:
            blk = jax.lax.dynamic_slice(kv_lin, (row, block * ppb, 0, 0), (1, ppb, ps, hd))
        else:
            blk = jax.lax.dynamic_slice(kv_lin, (jnp.asarray(row, dtype=jnp.int32), jnp.asarray(block * ppb, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32), jnp.asarray(0, dtype=jnp.int32)), (1, ppb, ps, hd))
        return jnp.reshape(blk, (plan.block_tokens, hd))
    return (part(head), part(plan.num_kv_heads + head))

def _upcast(x: Any, dtype: Any) -> Any:
    """Converts an fp8 KV block to `dtype`; bf16 blocks pass through as is.

  Called inside the fusions that consume the block, so the convert is the
  matmul operand's producer: the block is read as fp8 and no bf16 copy of it
  is ever stored.

  Args:
    x: KV block.
    dtype: Compute dtype, bf16.

  Returns:
    The block in `dtype`.
  """
    return x if x.dtype == dtype else x.astype(dtype)

@functools.partial(xla_metadata.xla_metadata_call, buffering_level='3')
def _qk_fusion(q_tile: Any, k_blk: Any) -> Any:
    """Unmasked scores `[R, bkv]` and their row maxima.

  `q_tile` already carries `sm_scale * log2(e)`.

  Args:
    q_tile: `[R, hd]` scaled queries.
    k_blk: `[bkv, hd]` keys.

  Returns:
    `(scores, row_max)`.
  """
    with xla_metadata.set_xla_metadata(MUST_FUSE=None, MAXIMAL_FUSE=_jax_k_next_fuid(), FUSE_LIMIT=None, scoped_vmem_limit_kib=None, buffering_level=None, output_window_bounds=None, kernel_window_bounds=None, input_window_bounds=None, integer=None, _xla_tpu_native_bf16=None, xla_disable_while_loop_copies=None, xla_while_loop_async_pipelining_levels=None, xla_pipeline_loop_carried_dus=None, xla_while_loop_async_immediate_revisiting=None, xla_post_fusion_pipelined_loop=None, _xla_disable_loop_instr_hoisting=None, xla_disjoint_read_write_regions=None, slice_sizes=None, ColorToVMEM=None, ColorInputToHBM=None, explicit_layout=None):
        s = jnp.einsum('rd,kd->rk', q_tile, _upcast(k_blk, q_tile.dtype), preferred_element_type=jnp.float32)
        return (s, _jax_k_max(s, axis=-1))

@functools.cache
def _make_qk_fusion(scale: Any=None) -> Any:
    """Returns the unmasked QK fusion, scaling the f32 scores when given."""
    if scale is None:
        return _qk_fusion

    @functools.partial(xla_metadata.xla_metadata_call, buffering_level='3')
    def _qk_scaled_fusion(q_tile: Any, k_blk: Any) -> Any:
        """Unmasked scores of unscaled queries, times `scale`."""
        with xla_metadata.set_xla_metadata(MUST_FUSE=None, MAXIMAL_FUSE=_jax_k_next_fuid(), FUSE_LIMIT=None, scoped_vmem_limit_kib=None, buffering_level=None, output_window_bounds=None, kernel_window_bounds=None, input_window_bounds=None, integer=None, _xla_tpu_native_bf16=None, xla_disable_while_loop_copies=None, xla_while_loop_async_pipelining_levels=None, xla_pipeline_loop_carried_dus=None, xla_while_loop_async_immediate_revisiting=None, xla_post_fusion_pipelined_loop=None, _xla_disable_loop_instr_hoisting=None, xla_disjoint_read_write_regions=None, slice_sizes=None, ColorToVMEM=None, ColorInputToHBM=None, explicit_layout=None):
            s = jnp.einsum('rd,kd->rk', q_tile, _upcast(k_blk, q_tile.dtype), preferred_element_type=jnp.float32)
            s = s * scale
            return (s, _jax_k_max(s, axis=-1))
    return _qk_scaled_fusion

@functools.cache
def _make_qk_masked_fusion(q_per_kv: int, sliding_window: Any=None, scale: Any=None) -> Any:
    """Returns the masked QK fusion for `q_per_kv` heads per KV head.

  Args:
    q_per_kv: Query heads per KV head.
    sliding_window: Window size `W`; keys at or before `q - W` are masked as
      well when set.
    scale: Scale of the f32 scores, when it is not folded into q.

  Returns:
    The fusion.
  """

    @functools.partial(xla_metadata.xla_metadata_call, buffering_level='3')
    def _qk_masked_fusion(q_tile: Any, k_blk: Any, q_pos0: Any, kv_pos0: Any) -> Any:
        """Masked scores: row r is token q_pos0 + r // q_per_kv."""
        with xla_metadata.set_xla_metadata(MUST_FUSE=None, MAXIMAL_FUSE=_jax_k_next_fuid(), FUSE_LIMIT=None, scoped_vmem_limit_kib=None, buffering_level=None, output_window_bounds=None, kernel_window_bounds=None, input_window_bounds=None, integer=None, _xla_tpu_native_bf16=None, xla_disable_while_loop_copies=None, xla_while_loop_async_pipelining_levels=None, xla_pipeline_loop_carried_dus=None, xla_while_loop_async_immediate_revisiting=None, xla_post_fusion_pipelined_loop=None, _xla_disable_loop_instr_hoisting=None, xla_disjoint_read_write_regions=None, slice_sizes=None, ColorToVMEM=None, ColorInputToHBM=None, explicit_layout=None):
            s = jnp.einsum('rd,kd->rk', q_tile, _upcast(k_blk, q_tile.dtype), preferred_element_type=jnp.float32)
            if scale is not None:
                s = s * scale
            row = jax.lax.broadcasted_iota(jnp.int32, s.shape, 0)
            q_pos = q_pos0 + jax.lax.div(row, jnp.int32(q_per_kv))
            kv_pos = kv_pos0 + jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
            keep = kv_pos <= q_pos
            if sliding_window is not None:
                keep &= q_pos < kv_pos + sliding_window
            s = jnp.where(keep, s, MASK_VALUE)
            return (s, _jax_k_max(s, axis=-1))
    return _qk_masked_fusion

def _packed_exp(head_dim: int, kv_dtype: Any=jnp.bfloat16) -> Any:
    """Whether scores are natural log with a packed bf16 exponent.

  Up to head_dim 128 the PV fusion is bound by the EUP, so halving its pushes
  pays. With wider heads the matmul binds and base 2 f32 is faster. An fp8
  cache always uses base 2 f32: rounding `s - max` to bf16 before the exponent
  made its error exceed RPA v3's on long context batches, for about 2% more
  time at head_dim 128.

  Args:
    head_dim: Head size.
    kv_dtype: Cache dtype.

  Returns:
    Whether the exponent is packed bf16.
  """
    return head_dim <= 128 and jnp.dtype(kv_dtype) != FP8_KV_DTYPE

def score_scale(sm_scale: Any, head_dim: int, k_scale: Any=None, q_scale: Any=None, kv_dtype: Any=jnp.bfloat16) -> Any:
    """Scale of the scores: base 2 scores carry log2(e) as well.

  The dequantization scales of k and of a quantized q multiply the scores, so
  they are folded in too, in RPA v3's order.

  Args:
    sm_scale: Softmax scale.
    head_dim: Head size.
    k_scale: Key dequantization scale, or None.
    q_scale: Query quantization scale, or None.
    kv_dtype: Cache dtype.

  Returns:
    The scale.
  """
    if k_scale is not None:
        sm_scale *= k_scale
    if q_scale is not None:
        sm_scale *= q_scale
    return sm_scale if _packed_exp(head_dim, kv_dtype) else sm_scale * LOG2E

def _online_softmax_pv(s: Any, v_blk: Any, acc_prev: Any, m_prev: Any, m_cur: Any) -> Any:
    """Online softmax update of the augmented accumulator `[R, hd + 1]`.

  A ones column appended to `v_blk` makes the contraction also produce
  `rowsum(P)` in the last accumulator column. An fp8 `v_blk` is converted to
  bf16 here, so `p`, the ones column and the matmul stay bf16.

  Args:
    s: `[R, bkv]` scores, base 2 or natural log per `_packed_exp`.
    v_blk: `[bkv, hd]` values.
    acc_prev: `[R, hd + 1]` accumulator.
    m_prev: `[R]` running row max.
    m_cur: `[R]` row max of `s`.

  Returns:
    `(acc_next, m_next)`.
  """
    packed_exp = _packed_exp(v_blk.shape[-1], v_blk.dtype)
    v_blk = _upcast(v_blk, jnp.bfloat16)
    ones = jnp.ones((v_blk.shape[0], 1), dtype=v_blk.dtype)
    v_aug = jnp.concatenate([v_blk, ones], axis=1)
    m_next = jnp.maximum(m_prev, m_cur)
    d = s - m_next[:, None]
    if packed_exp:
        alpha = jnp.exp(m_prev - m_next)
        p = jnp.exp(d.astype(v_blk.dtype))
    else:
        alpha = jnp.exp2(m_prev - m_next)
        p = jnp.exp2(d).astype(v_blk.dtype)
    pv = jnp.einsum('rk,kc->rc', p, v_aug, preferred_element_type=jnp.float32)
    pv = _jax_k_with_layout(pv, major_to_minor=_ROW_MAJOR_2D)
    acc_next = alpha[:, None] * acc_prev + pv
    return (_jax_k_with_layout(acc_next, major_to_minor=_ROW_MAJOR_2D), m_next)
_pv_fusion = _jax_k_fusion(buffering_level=3, allow_split=True)(_online_softmax_pv)
_pv_fusion_packed_exp = _jax_k_fusion(buffering_level=3, native_bf16=True, allow_split=True)(_online_softmax_pv)

def _pv_step(s: Any, v_blk: Any, acc_prev: Any, m_prev: Any, m_cur: Any) -> Any:
    """Runs the PV fusion that matches the head size and dtype of `v_blk`."""
    fusion = _pv_fusion_packed_exp if _packed_exp(v_blk.shape[-1], v_blk.dtype) else _pv_fusion
    return fusion(s, v_blk, acc_prev, m_prev, m_cur)

@dataclasses.dataclass(frozen=True)
class RowGroupInputs:
    """Per call tensors and scalars every row group reads."""
    kv_lin: jax.Array
    num_blocks: jax.Array

def _normalize(acc: Any, head_dim: int, v_scale: Any, out_dtype: Any=None) -> Any:
    """Divides by the row sum column; applies the value dequantization scale."""
    out = acc[:, :head_dim] / acc[:, head_dim:]
    if v_scale is not None:
        out = out * v_scale
    if out_dtype is not None:
        out = out.astype(out_dtype)
    return out

def attend_row_group(q_tile: Any, head: Any, q_pos0: Any, inputs: Any, plan: Any, v_scale: Any=None, fusion_score_scale: Any=None, out_dtype: Any=None) -> Any:
    """Returns the normalized `[R, hd]` output of one row group.

  Args:
    q_tile: `[R, hd]` queries, scaled unless `fusion_score_scale` is set.
    head: KV head.
    q_pos0: Position of the row group's first query token.
    inputs: Per sequence inputs.
    plan: Static plan.
    v_scale: Value dequantization scale applied to the output, or None.
    fusion_score_scale: Scale of the f32 scores when it is not folded into q.

  Returns:
    The output rows in f32.
  """
    rows, hd, bkv = (plan.rows_per_group, plan.head_dim, plan.block_tokens)
    acc_init = _jax_k_with_layout(jnp.zeros((rows, hd + 1), dtype=jnp.float32), major_to_minor=_ROW_MAJOR_2D)
    m_init = jnp.full((rows,), MASK_VALUE, jnp.float32)
    num_unmasked = jnp.maximum(q_pos0 + 1, 0) // bkv
    num_blocks = jnp.minimum(inputs.num_blocks, (q_pos0 + plan.tokens_per_chunk - 1) // bkv + 1)
    qk_fusion = _make_qk_fusion(fusion_score_scale)
    masked_fusion = _make_qk_masked_fusion(plan.q_per_kv, plan.sliding_window, fusion_score_scale)
    first_block = first_unmasked = 0
    if plan.sliding_window is not None:
        first_block = jnp.maximum(q_pos0 - plan.sliding_window + 1, 0) // bkv
        first_unmasked = jnp.clip((jnp.maximum(q_pos0 + plan.tokens_per_chunk - plan.sliding_window, 0) + bkv - 1) // bkv, first_block, num_unmasked)

    def unmasked_step(block: Any, carry: Any) -> Any:
        acc, m = carry
        k_blk, v_blk = _read_linear_kv_block(inputs.kv_lin, head, block, plan)
        s, m_cur = qk_fusion(q_tile, k_blk)
        return _pv_step(s, v_blk, acc, m, m_cur)

    def masked_step(block: Any, carry: Any) -> Any:
        acc, m = carry
        k_blk, v_blk = _read_linear_kv_block(inputs.kv_lin, head, block, plan)
        kv_pos0 = block * bkv
        s, m_cur = masked_fusion(q_tile, k_blk, q_pos0, kv_pos0)
        return _pv_step(s, v_blk, acc, m, m_cur)
    if plan.async_kv:
        hints = plan.kv_loop_hints
        acc, _ = _jax_k_pipeline(lower=first_block, upper=num_blocks, init=(acc_init, m_init), body=masked_step, buffering_level=2, pipeliner=dataclasses.replace(hints, async_pipelining_levels=hints.async_pipelining_levels or 1))
        return _normalize(acc, hd, v_scale, out_dtype)
    carry = _jax_k_pipeline(lower=first_unmasked, upper=num_unmasked, init=(acc_init, m_init), body=unmasked_step, buffering_level=2, pipeliner=plan.kv_loop_hints)
    if plan.sliding_window is None:
        acc, _ = _jax_k_pipeline(num_unmasked, num_blocks, carry, masked_step, buffering_level=1)
        return _normalize(acc, hd, v_scale, out_dtype)
    num_left = first_unmasked - first_block

    def edge_or_diagonal_step(i: Any, carry: Any) -> Any:
        block = jnp.where(i < num_left, first_block + i, num_unmasked + (i - num_left))
        return masked_step(block, carry)
    acc, _ = _jax_k_pipeline(0, num_left + num_blocks - num_unmasked, carry, edge_or_diagonal_step, buffering_level=1)
    return _normalize(acc, hd, v_scale, out_dtype)

def update_tables(kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, total_pages: int, plan: Any) -> Any:
    """Lists the pages that receive new tokens, sequence by sequence.

  Args:
    kv_lens: `[max_num_seqs]` KV lengths.
    page_indices: Flat `[max_num_seqs * pages_per_seq]` page table.
    cu_q_lens: `[max_num_seqs + 1]` cumulative query lengths.
    distribution: The `[3]` RPA distribution; entry 2 is the sequence count.
    total_pages: Pages in the cache.
    plan: Static plan.

  Returns:
    `(pages, page_rows, tokens)`, int32. U is `plan.num_update_pages`, and
    unused entries repeat the last live page. `pages` is `[U]`, the cache page
    of each updated page. `page_rows` is `[2 * kvh * U]`, the same pages as
    rows of the cache viewed as `[2 * kvh * total_pages, ps, hd]`. `tokens` is
    `[U * ps]`: the new token in each slot, or -1 where the cached value stays.
  """
    ns, ps, nkv = (plan.max_num_seqs, plan.page_size, plan.num_kv_heads)
    live = jnp.arange(ns) < distribution[2]
    q_lens = jnp.where(live, cu_q_lens[1:] - cu_q_lens[:-1], 0)
    kv = jnp.where(live, kv_lens, 0)
    ctx = kv - q_lens
    first_page = ctx // ps
    seq_pages = jnp.where(live, (kv + ps - 1) // ps - first_page, 0)
    pages_end = jnp.cumsum(seq_pages)
    u = jnp.minimum(jnp.arange(plan.num_update_pages), jnp.maximum(pages_end[-1] - 1, 0))
    u_seq = jnp.minimum(jnp.searchsorted(pages_end, u, side='right'), ns - 1)
    lp = first_page[u_seq] + u - (pages_end - seq_pages)[u_seq]
    table = jnp.reshape(page_indices, (ns, plan.pages_per_seq))
    pages = jnp.clip(table[u_seq, jnp.minimum(lp, plan.pages_per_seq - 1)], 0, total_pages - 1)
    flat = lambda x: jnp.reshape(x, (-1,)).astype(jnp.int32)
    page_rows = flat(jnp.arange(2 * nkv)[:, None] * total_pages + pages[None, :])
    pos = lp[:, None] * ps + jnp.arange(ps)
    is_new = (pos >= ctx[u_seq][:, None]) & (pos < kv[u_seq][:, None])
    is_new &= pages_end[-1] > 0
    tokens = jnp.where(is_new, cu_q_lens[u_seq][:, None] + pos - ctx[u_seq][:, None], -1)
    return (flat(pages), page_rows, flat(tokens))

def run_prefill_sequences(q: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, *, sm_scale: Any, plan: Any, linearize_fn: Any, q_scale: Any=None, k_scale: Any=None, v_scale: Any=None, skip_decode_prefix: Any=False) -> Any:
    """Runs the sequence and row group attention loops after KV cache writeback.

  Shared by both head major (`champion.py`) and 5D page major
  (`champion_page_major.py`) jax_k prefill kernels.

  Args:
    q: `[T, num_q_heads, head_dim]` queries.
    kv_cache: Updated KV cache (head major or 5D page major).
    kv_lens: SMEM `[max_num_seqs]` KV lengths.
    page_indices: SMEM `[max_num_seqs * pages_per_seq]` flat page table.
    cu_q_lens: SMEM `[max_num_seqs + 1]` cumulative query lengths.
    distribution: SMEM `[3]` RPA distribution.
    sm_scale: Softmax scale.
    plan: Static `RpaPrefillPlan`.
    linearize_fn: Gathers one sequence's pages from `kv_cache` into `[2 *
      num_kv_heads, L, page_size, head_dim]`.
    q_scale: Optional query quantization scale.
    k_scale: Optional key dequantization scale.
    v_scale: Optional value dequantization scale.
    skip_decode_prefix: Whether to start at `distribution[0]` instead of `0`.

  Returns:
    Attention output `[T, num_q_heads, head_dim]`.
  """
    t, nkv, hd, g = (plan.num_tokens, plan.num_kv_heads, plan.head_dim, plan.q_per_kv)
    rows, tq = (plan.rows_per_group, plan.tokens_per_chunk)
    pl = plan.page_table_len
    kv_lens = _jax_k_color(jnp.maximum(kv_lens, 0), 'smem', is_output=False)
    cu_q_lens = _jax_k_color(jnp.maximum(cu_q_lens, 0), 'smem', is_output=False)
    start_seq = smem_scalar(distribution, 0) if skip_decode_prefix else None
    num_seqs = smem_scalar(distribution, 2)
    if plan.sliding_window is None:
        pad = pl - plan.pages_per_seq
    else:
        pad = plan.gather_pages
    page_table = jnp.pad(page_indices, (0, pad))
    page_table = _jax_k_color(jnp.maximum(page_table, 0), 'smem', is_output=False)
    slack = 0
    sc_scale = score_scale(sm_scale, hd, k_scale, q_scale, kv_cache.dtype)
    fusion_scale = sc_scale if kv_cache.dtype == FP8_KV_DTYPE else None

    def prepare_q(x: Any) -> Any:
        if fusion_scale is None:
            return scale_q(x, sc_scale, q_scale, kv_cache.dtype)
        if q_scale is None:
            return x
        return quantize_q(x, q_scale, kv_cache.dtype)
    q_scaled = jnp.pad(q, ((0, slack), (0, 0), (0, 0))) if slack else q
    if not plan.chunk_outer:
        q_scaled = prepare_q(q_scaled)
    q_rows = _jax_k_with_layout(q_scaled.reshape(t + slack, nkv, g, hd), major_to_minor=(0, 1, 2, 3))

    def seq_step(seq: Any, out_rows: Any) -> Any:
        q_start = smem_scalar(cu_q_lens, seq)
        q_end = smem_scalar(cu_q_lens, seq + 1)
        kv_len = smem_scalar(kv_lens, seq)
        ctx_len = kv_len - (q_end - q_start)
        window_start = None
        if plan.sliding_window is None:
            table = jax.lax.dynamic_slice(page_table, (seq * plan.pages_per_seq,), (pl,))
        else:
            first_page = jnp.maximum(ctx_len - plan.sliding_window + 1, 0) // plan.page_size
            offset = first_page * plan.page_size
            table = jax.lax.dynamic_slice(page_table, (seq * plan.pages_per_seq + first_page,), (plan.gather_pages,))
            window_start = ctx_len - plan.sliding_window + 1 - offset
            kv_len = kv_len - offset
            ctx_len = ctx_len - offset
        table, _ = jax.lax.optimization_barrier((table, seq))
        kv_lin = linearize_fn(kv_cache, table, plan)
        kv_lin = zero_stale_values(kv_lin, kv_len, plan)
        if window_start is not None:
            kv_lin = zero_values_before(kv_lin, window_start, plan)
        inputs = RowGroupInputs(kv_lin=kv_lin, num_blocks=(kv_len + plan.block_tokens - 1) // plan.block_tokens)
        num_chunks = (q_end - q_start + tq - 1) // tq

        def make_chunk_step(cplan: Any, base: Any, clamp: Any=False) -> Any:
            """Chunk step for chunks of `cplan.tokens_per_chunk` from `base`.

      With `clamp`, the chunk is pulled back to end at T and only its rows of
      the current sequence are written.
      """
            ctq, crows = (cplan.tokens_per_chunk, cplan.rows_per_group)

            def chunk_step(chunk: Any, out_rows: Any) -> Any:
                tok0 = base + chunk * ctq
                if clamp:
                    tok0 = jnp.minimum(tok0, t - ctq)
                q_chunk = _jax_k_with_layout(jax.lax.dynamic_slice(q_rows, (tok0, 0, 0, 0), (ctq, nkv, g, hd)), major_to_minor=(0, 1, 2, 3))
                q_chunk = _jax_k_with_layout(prepare_q(q_chunk).transpose(1, 0, 2, 3), major_to_minor=(0, 1, 2, 3))
                out_chunk = _jax_k_with_layout(jnp.zeros((nkv, ctq, g, hd), dtype=q.dtype), major_to_minor=(0, 1, 2, 3))

                def head_step(head: Any, out_chunk: Any) -> Any:
                    q_tile = jax.lax.dynamic_slice(q_chunk, (head, 0, 0, 0), (1, ctq, g, hd))
                    out_tile = attend_row_group(jnp.reshape(q_tile, (crows, hd)), head, ctx_len + (tok0 - q_start), inputs, cplan, v_scale, fusion_scale)
                    out_tile = jnp.reshape(out_tile.astype(q.dtype), (1, ctq, g, hd))
                    out_chunk = jax.lax.dynamic_update_slice(out_chunk, out_tile, (head, 0, 0, 0))
                    return _jax_k_with_layout(out_chunk, major_to_minor=(0, 1, 2, 3))
                out_chunk = smem_for_loop(0, nkv, out_chunk, head_step)
                out_chunk = out_chunk.transpose(1, 0, 2, 3)
                if clamp:
                    old = jax.lax.dynamic_slice(out_rows, (tok0, 0, 0, 0), (ctq, nkv, g, hd))
                    tok = tok0 + jax.lax.broadcasted_iota(jnp.int32, (ctq, 1, 1, 1), 0)
                    mine = (tok >= q_start) & (tok < q_end)
                    out_chunk = jnp.where(mine, out_chunk, old)
                out_rows = jax.lax.dynamic_update_slice(out_rows, out_chunk, (tok0, 0, 0, 0))
                return _jax_k_with_layout(out_rows, major_to_minor=(0, 1, 2, 3))
            return chunk_step
        full_chunks = (q_end - q_start) // tq
        safe_full_chunks = jnp.maximum(full_chunks, 1)
        has_tail = jnp.where(q_end - q_start > full_chunks * tq, 1, 0)

        def row_group_step(rg: Any, out_rows: Any) -> Any:
            head = rg // safe_full_chunks
            chunk = rg % safe_full_chunks
            tok0 = q_start + chunk * tq
            q_tile = jax.lax.dynamic_slice(q_rows, (tok0, head, 0, 0), (tq, 1, g, hd))
            q_tile = jnp.reshape(q_tile, (rows, hd))
            out_tile = attend_row_group(q_tile, head, ctx_len + chunk * tq, inputs, plan, v_scale, fusion_scale, out_dtype=out_rows.dtype)
            out_tile = jnp.reshape(out_tile, (tq, 1, g, hd))
            out_rows = jax.lax.dynamic_update_slice(out_rows, out_tile, (tok0, head, 0, 0))
            return _jax_k_with_layout(out_rows, major_to_minor=(0, 1, 2, 3))

        def tail_row_group_step(head: Any, out_rows: Any) -> Any:
            raw_tok0 = q_start + full_chunks * tq
            tok0 = jnp.minimum(raw_tok0, t - tq)
            q_tile = jax.lax.dynamic_slice(q_rows, (tok0, head, 0, 0), (tq, 1, g, hd))
            q_tile = jnp.reshape(q_tile, (rows, hd))
            out_tile = attend_row_group(q_tile, head, ctx_len + (tok0 - q_start), inputs, plan, v_scale, fusion_scale, out_dtype=out_rows.dtype)
            out_tile = jnp.reshape(out_tile, (tq, 1, g, hd))
            old = jax.lax.dynamic_slice(out_rows, (tok0, head, 0, 0), (tq, 1, g, hd))
            tok = tok0 + jax.lax.broadcasted_iota(jnp.int32, (tq, 1, 1, 1), 0)
            mine = (tok >= raw_tok0) & (tok < q_end)
            out_tile = jnp.where(mine, out_tile, old)
            out_rows = jax.lax.dynamic_update_slice(out_rows, out_tile, (tok0, head, 0, 0))
            return _jax_k_with_layout(out_rows, major_to_minor=(0, 1, 2, 3))
        if plan.chunk_outer:
            if tq % 16:
                return _jax_k_pipeline(0, num_chunks, out_rows, make_chunk_step(plan, q_start, clamp=True), buffering_level=1, has_nested=True)
            left = q_end - q_start
            sizes = [tq]
            while sizes[-1] % 32 == 0:
                sizes.append(sizes[-1] // 2)
            base = q_start
            for i, size in enumerate(sizes):
                count = left // size if i == 0 else jnp.where(left >= size, 1, 0)
                cplan = dataclasses.replace(plan, tokens_per_chunk=size)
                out_rows = _jax_k_pipeline(0, count, out_rows, make_chunk_step(cplan, base), buffering_level=1, has_nested=True)
                base = base + count * size
                left = left - count * size
            last_plan = dataclasses.replace(plan, tokens_per_chunk=sizes[-1])
            return _jax_k_pipeline(0, jnp.where(left > 0, 1, 0), out_rows, make_chunk_step(last_plan, base, clamp=True), buffering_level=1, has_nested=True)
        out_rows = _jax_k_pipeline(0, nkv * full_chunks, out_rows, row_group_step, buffering_level=1, has_nested=True)
        return _jax_k_pipeline(0, nkv * has_tail, out_rows, tail_row_group_step, buffering_level=1, has_nested=True)
    out_rows = jnp.zeros((t + slack, nkv, g, hd), dtype=q.dtype)
    out_rows = _jax_k_with_layout(out_rows, major_to_minor=(0, 1, 2, 3))
    if start_seq is None:
        out_rows = smem_for_loop(0, num_seqs, out_rows, seq_step)
    else:
        seq_count = jnp.maximum(num_seqs - start_seq, 0)
        out_rows = smem_for_loop(0, seq_count, out_rows, lambda idx, r: seq_step(start_seq + idx, r))
    if slack:
        out_rows = out_rows[:t]
    return out_rows.reshape(t, nkv * g, hd)

def _rpa_prefill_jax_k(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, schedule: Any=None, *, sm_scale: Any=1.0, max_rows_per_group: int=4096, pages_per_block: Any=None, async_kv: Any=None, kv_loop_hints: Any=None, sliding_window: Any=None, q_scale: Any=None, k_scale: Any=None, v_scale: Any=None) -> Any:
    """Head major RPA prefill over one or more sequences, with KV cache update.

  Args:
    q: `[T, num_q_heads, head_dim]` queries of all sequences.
    k: `[T, num_kv_heads, head_dim]` new keys.
    v: `[T, num_kv_heads, head_dim]` new values.
    kv_cache: `[2, num_kv_heads, total_pages, page_size, head_dim]` cache.
    kv_lens: `[max_num_seqs]` KV length of each sequence, including its new
      tokens.
    page_indices: `[max_num_seqs * pages_per_seq]` flat page table.
    cu_q_lens: `[max_num_seqs + 1]` cumulative query lengths.
    distribution: `[3]` RPA v3 distribution; entry 2 is the sequence count.
    schedule: `rpa_prefill_schedule` of the same metadata; built here when None.
    sm_scale: Softmax scale applied to `Q K^T`.
    max_rows_per_group: Upper bound on query rows per row group.
    pages_per_block: KV pages per block; chosen by `make_plan` when None.
    async_kv: Async KV prefetch; chosen by `make_plan` when None.
    kv_loop_hints: Pipeliner options of the KV loop; by default
      `RpaPrefillPlan.kv_loop_hints`.
    sliding_window: RPA v3's `sliding_window`: query `q` attends to keys `k`
      with `q - sliding_window < k <= q`. Plain causal attention when None.
    q_scale: RPA v3's `q_scale`: q is quantized to the cache dtype with it
      before `Q K^T`, which is scaled back by it.
    k_scale: Dequantization scale of the cached keys, applied to `Q K^T`.
    v_scale: Dequantization scale of the cached values, applied to the output.

  Returns:
    `(output [T, num_q_heads, head_dim], updated kv_cache)`.
  """
    check_dtypes(q, k, v, kv_cache)
    if kv_cache.ndim != 5 or kv_cache.shape[0] != 2:
        raise ValueError(f'Head major rpa_prefill_jax_k expects kv_cache shape [2, num_kv_heads, total_pages, page_size, head_dim], got {kv_cache.shape}. Use champion_page_major for 5D page major caches.')
    if k.shape[1] != kv_cache.shape[1]:
        raise ValueError(f'k has {k.shape[1]} KV heads but the cache has {kv_cache.shape[1]}.')
    if sliding_window is not None and sliding_window <= 0:
        raise ValueError(f'sliding_window={sliding_window!r} must be positive.')
    plan = make_plan(q.shape, kv_cache.shape, page_indices.shape[0], kv_lens.shape[0], max_rows_per_group=max_rows_per_group, pages_per_block=pages_per_block, async_kv=async_kv, sliding_window=sliding_window)
    if kv_loop_hints is not None:
        plan = dataclasses.replace(plan, kv_loop_hints=kv_loop_hints)
    if schedule is not None:
        upd_tables = schedule
    else:
        upd_tables = update_tables(kv_lens, page_indices, cu_q_lens, distribution, kv_cache.shape[2], plan)
    return _rpa_prefill_kernel(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution, *upd_tables, sm_scale=sm_scale, plan=plan, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)

@functools.cache
def _jitted_rpa_prefill(with_schedule: Any=False, cache_sharding: Any=None, cache_dtype: Any=None, **static_kwargs: Any) -> Any:
    """Returns the jitted `_rpa_prefill_jax_k` for one cache sharding and dtype."""
    cache_spec = None if cache_sharding is None else kv_cache_format(cache_sharding, cache_dtype)
    in_shardings = (None, None, None, cache_spec) + (None,) * (5 if with_schedule else 4)
    return jax.jit(functools.partial(_rpa_prefill_jax_k, **static_kwargs), donate_argnums=(3,), in_shardings=in_shardings, out_shardings=(None, cache_spec))

def rpa_prefill_jax_k(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, schedule: Any=None, **options: Any) -> Any:
    """Jitted head major RPA prefill with the KV cache update; donates `kv_cache`.

  The cache must be `[2, num_kv_heads, total_pages, page_size, head_dim]`, keys
  at index 0, in `kv_cache_format` (see `kv_cache_from_5d` and
  `place_kv_cache`). The kernel runs on the device of the cache and returns
  the updated cache there in the same format. For 5D page major caches, use
  `champion_page_major.rpa_prefill_page_major_jax_k`.

  Args:
    q: `[T, num_q_heads, head_dim]` queries of all sequences.
    k: `[T, num_kv_heads, head_dim]` new keys.
    v: `[T, num_kv_heads, head_dim]` new values.
    kv_cache: The head major KV cache, donated.
    kv_lens: `[max_num_seqs]` KV length of each sequence, new tokens included.
    page_indices: `[max_num_seqs * pages_per_seq]` flat page table.
    cu_q_lens: `[max_num_seqs + 1]` cumulative query lengths.
    distribution: `[3]` RPA v3 distribution; entry 2 is the sequence count.
    schedule: `rpa_prefill_schedule` of the same shapes and metadata; built
      inside the call when None.
    **options: Static keyword options of `_rpa_prefill_jax_k`.

  Returns:
    `(output [T, num_q_heads, head_dim], updated kv_cache)`.
  """
    args = (q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution)
    if schedule is not None:
        args += (tuple(schedule),)
    jitted = _jitted_rpa_prefill(schedule is not None, getattr(kv_cache, 'sharding', None), jnp.dtype(kv_cache.dtype), **options)
    return jitted(*args)

@functools.cache
def _jitted_schedule(q_shape: Any, kv_cache_shape: Any) -> Any:
    """Returns the jitted head major schedule builder for static shapes."""

    def build(kv_lens, page_indices, cu_q_lens, distribution):
        plan = make_plan(q_shape, kv_cache_shape, page_indices.shape[0], kv_lens.shape[0])
        return update_tables(kv_lens, page_indices, cu_q_lens, distribution, kv_cache_shape[2], plan)
    return jax.jit(build)

def rpa_prefill_schedule(q: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any) -> Any:
    """Builds the head major cache update tables that `rpa_prefill_jax_k` accepts.

  They depend only on the batch metadata and the shapes, not on the kernel
  options, so a model builds them once per step and shares them across
  layers.

  Args:
    q: Queries; only the shape is used.
    kv_cache: Head major KV cache; only the shape is used.
    kv_lens: As in `rpa_prefill_jax_k`.
    page_indices: As in `rpa_prefill_jax_k`.
    cu_q_lens: As in `rpa_prefill_jax_k`.
    distribution: As in `rpa_prefill_jax_k`.

  Returns:
    The `update_tables` tables.
  """
    return _jitted_schedule(tuple(q.shape), tuple(kv_cache.shape))(kv_lens, page_indices, cu_q_lens, distribution)

def _rpa_prefill_kernel(q: Any, k: Any, v: Any, kv_cache: Any, kv_lens: Any, page_indices: Any, cu_q_lens: Any, distribution: Any, upd_pages: Any, upd_page_rows: Any, upd_tokens: Any, *, sm_scale: Any, plan: Any, q_scale: Any=None, k_scale: Any=None, v_scale: Any=None) -> Any:
    """jax_k kernel body of `rpa_prefill_jax_k`."""
    upd_pages = _jax_k_color(jnp.maximum(upd_pages, 0), 'smem', is_output=False)
    kv_cache = _write_new_tokens(kv_cache, k, v, upd_pages, upd_page_rows, upd_tokens, plan)
    out = run_prefill_sequences(q, kv_cache, kv_lens, page_indices, cu_q_lens, distribution, sm_scale=sm_scale, plan=plan, linearize_fn=_linearize_pages, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)
    return (out, kv_cache)

rpa_prefill = rpa_prefill_jax_k
