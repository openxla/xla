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

"""Plain JAX VMEM resident MoE decode megakernel for TPU7x.

Eliminates token sort, ragged gather, intermediate gmm1 and gmm2 HBM round
trips, and ragged gather reduce in decode by keeping small token activations
and the f32 output accumulator resident in VMEM while double buffering only
active local experts' weights through an async pipelined `while_loop` and
scoped VMEM `MAXIMAL_FUSE` expert body.
"""

from collections.abc import Callable
import functools
from typing import Any

import jax
from jax import lax
from jax.interpreters import ad as jax_ad
from jax.interpreters import batching as jax_batching
from jax.interpreters import mlir as jax_mlir
import jax.numpy as jnp

try:
  from jax.experimental import xla_metadata  # pylint: disable=g-import-not-at-top
except ImportError:
  from jax._src import xla_metadata  # pylint: disable=g-import-not-at-top  # pytype: disable=import-error


_FP8_DTYPE = jnp.float8_e4m3fn
_FP8_MAX = 448.0
# Leaves headroom for accumulator, activations, and scales in 64 MiB VMEM.
_TOTAL_WEIGHT_VMEM_BUDGET_BYTES = 46 * 1024 * 1024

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

_FUSION_UID = 0


def _next_fusion_uid() -> str:
  global _FUSION_UID
  _FUSION_UID += 1
  return str(_FUSION_UID)


def _color_smem(x: jax.Array) -> jax.Array:
  """Emits a layout free StableHLO SMEM input coloring custom call."""
  with xla_metadata.set_xla_metadata(**_CLEAR_ALL_META):
    return _memory_space_coloring_p.bind(
        x, memory_space="smem", is_output=False
    )


def _scoped_fusion(
    *,
    scoped_vmem_limit_kib: int,
    buffering_level: int,
    allow_split: bool = True,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
  """Wraps the expert step in a scoped VMEM fusion region."""
  call_meta = {
      "scoped_vmem_limit_kib": str(scoped_vmem_limit_kib),
      "buffering_level": str(buffering_level),
  }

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


def _pipelined_dynamic_loop(
    upper: jax.Array,
    init: jax.Array,
    body: Callable[[jax.Array, jax.Array], jax.Array],
    *,
    buffering_level: int,
    scoped_vmem_limit_kib: int,
) -> jax.Array:
  """Executes a dynamic trip count `while_loop` with async DMA pipelining."""
  hi = jnp.asarray(upper, dtype=jnp.int32)
  while_meta: dict[str, str] = {}
  if buffering_level >= 1:
    while_meta["xla_disable_while_loop_copies"] = "true"
    while_meta["xla_while_loop_async_pipelining_levels"] = str(buffering_level)
  body_meta: dict[str, Any] = dict(_CLEAR_LOOP_META)
  body_meta["scoped_vmem_limit_kib"] = str(scoped_vmem_limit_kib)

  def _cond_fn(state: tuple[jax.Array, jax.Array]) -> jax.Array:
    with xla_metadata.set_xla_metadata(**_CLEAR_LOOP_META):
      return state[0] < hi

  def _body_fn(
      state: tuple[jax.Array, jax.Array]
  ) -> tuple[jax.Array, jax.Array]:
    with xla_metadata.set_xla_metadata(**body_meta):
      step, carry = state
      next_carry = body(step, carry)
      return (step + jnp.int32(1), next_carry)

  with xla_metadata.set_xla_metadata(**while_meta):
    _, final_carry = jax.lax.while_loop(_cond_fn, _body_fn, (jnp.int32(0), init))
  return final_carry


def _block_slice(
    src: jax.Array,
    index: tuple[Any, ...],
    block_shape: tuple[int, ...],
) -> jax.Array:
  idx = tuple(jnp.asarray(i, dtype=jnp.int32) for i in index)
  return lax.dynamic_slice(src, idx, block_shape)


def _quantize_rows_fp8(x_f32: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Per row dynamic FP8 quantization returning `(x_fp8, restoring_scale)`."""
  amax = jnp.max(jnp.abs(x_f32), axis=1, keepdims=True)
  scale = jnp.maximum(amax, jnp.float32(1e-12)) / jnp.float32(_FP8_MAX)
  return (x_f32 / scale).astype(_FP8_DTYPE), scale


def _build_routing_and_active_experts(
    local_ids: jax.Array,
    local_weights: jax.Array,
    num_local_experts: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Builds `(T, E_local)` routing table and compacted hit list without sort."""
  valid = local_ids >= jnp.int32(0)
  safe_ids = jnp.where(valid, local_ids, jnp.int32(0))
  onehot = jax.nn.one_hot(safe_ids, num_local_experts, dtype=jnp.float32)
  weights = jnp.where(
      valid, local_weights.astype(jnp.float32), jnp.float32(0.0)
  )
  wtab = jnp.einsum("tke,tk->te", onehot, weights)
  is_hit = jnp.any(wtab > jnp.float32(0.0), axis=0)
  prefix = jnp.cumsum(is_hit.astype(jnp.int32))
  num_active = prefix[-1]
  slots = jnp.arange(num_local_experts, dtype=jnp.int32)
  # Slot `s` maps to the first expert `e` with `prefix[e] > s`, equivalently
  # the count of earlier experts with `prefix[e] <= s` (branchless, no sort).
  active_ids = jnp.sum(
      (slots[:, None] >= prefix[None, :-1]).astype(jnp.int32), axis=1
  )
  return active_ids, wtab, num_active


def _elem_bits(dtype: jax.typing.DTypeLike) -> int:
  return jax.dtypes.itemsize_bits(jnp.dtype(dtype))


def _choose_i_tiles(
    hidden_size: int,
    intermediate_size: int,
    w1_dtype: jax.typing.DTypeLike,
    w2_dtype: jax.typing.DTypeLike,
    s1_blocks: int,
    s2_blocks: int,
    buffering_level: int,
) -> int:
  """Picks the smallest divisor of `intermediate_size` fitting VMEM slots."""
  # XLA async loop pipelining at depth `L >= 2` overlaps `L` prefetches with
  # the currently executing iteration (`L + 1` simultaneously live weight slots).
  live_slots = buffering_level + 1 if buffering_level >= 2 else 1
  step_budget = _TOTAL_WEIGHT_VMEM_BUDGET_BYTES // live_slots
  w1_bytes = (hidden_size * 2 * intermediate_size * _elem_bits(w1_dtype)) // 8
  w2_bytes = (intermediate_size * hidden_size * _elem_bits(w2_dtype)) // 8
  s1_bytes = s1_blocks * 2 * intermediate_size * 4
  s2_bytes = s2_blocks * hidden_size * 4
  total = w1_bytes + w2_bytes + s1_bytes + s2_bytes
  if total <= step_budget:
    return 1
  min_tiles = (total + step_budget - 1) // step_budget
  for n in range(min_tiles, intermediate_size + 1):
    if intermediate_size % n == 0 and (intermediate_size // n) % 128 == 0:
      return n
  return 1


def _dot_2d(lhs: jax.Array, rhs: jax.Array) -> jax.Array:
  return lax.dot_general(
      lhs,
      rhs,
      dimension_numbers=(((1,), (0,)), ((), ())),
      preferred_element_type=jnp.float32,
  )


def _dequant_and_dot(
    lhs: jax.Array,
    w_e: jax.Array,
    s_e: jax.Array | None,
) -> jax.Array:
  """Contracts `(T, K)` with `(K, N)`, applying optional subchannel scales."""
  k_dim, n_dim = w_e.shape
  if s_e is None:
    return _dot_2d(lhs.astype(w_e.dtype), w_e)
  num_blocks = s_e.shape[0]
  sub = k_dim // num_blocks
  compute_dtype = lhs.dtype
  w_sub = jnp.reshape(w_e.astype(compute_dtype), (num_blocks, sub, n_dim))
  s_sub = jnp.reshape(
      s_e[:, 0, :].astype(compute_dtype), (num_blocks, 1, n_dim)
  )
  w_deq = jnp.reshape(w_sub * s_sub, (k_dim, n_dim))
  return _dot_2d(lhs, w_deq)


def _align_trip_count(num_steps: jax.Array, factor: int) -> jax.Array:
  """Rounds `num_steps` up to a provable multiple of `factor`."""
  if factor <= 1:
    return num_steps
  if (factor & (factor - 1)) == 0:
    return (num_steps + jnp.int32(factor - 1)) & jnp.int32(-factor)
  return ((num_steps + jnp.int32(factor - 1)) // jnp.int32(factor)) * jnp.int32(
      factor
  )


def moe_decode_megakernel(
    hidden_states: jax.Array,
    w1: jax.Array,
    w2: jax.Array,
    w1_scale: jax.Array | None,
    w2_scale: jax.Array | None,
    local_ids: jax.Array,
    local_weights: jax.Array,
    *,
    vmem_kib: int | None = None,
    buffering_level: int = 2,
    num_i_tiles: int | None = None,
    pad_to_unroll: bool = True,
    use_pyllo_fp8: bool = False,
) -> jax.Array:
  """Plain JAX VMEM resident active expert MoE decode megakernel.

  Args:
    hidden_states: Token activations `(T, H)` in bf16.
    w1: Local gate and up weights `(E_local, H, 2 * I)` (FP8, FP4, or bf16).
    w2: Local down weights `(E_local, I, H)` (FP8, FP4, or bf16).
    w1_scale: Optional `(E_local, B1, 1, 2 * I)` weight scales.
    w2_scale: Optional `(E_local, B2, 1, H)` weight scales.
    local_ids: `(T, K)` int32 local expert indices in `[-1, E_local)`.
    local_weights: `(T, K)` routing weights (`0` for non local experts).
    vmem_kib: Optional scoped VMEM budget in KiB for the fused expert body.
    buffering_level: Async DMA pipelining depth for weight streaming.
    num_i_tiles: Optional number of intermediate tiles per expert. Defaults to
      automatic selection from expert weight byte size.
    pad_to_unroll: When True, rounds dynamic trip count up to a multiple of
      `buffering_level` (masking dummy slots) so XLA elides the unpipelined
      remainder loop.
    use_pyllo_fp8: Must remain False in the standalone plain JAX implementation.

  Returns:
    EP shard partial sum `(T, H)` in `hidden_states.dtype`.
  """
  if use_pyllo_fp8:
    raise ValueError(
        "use_pyllo_fp8=True is not supported in standalone plain JAX."
    )

  num_tokens, hidden_size = hidden_states.shape
  num_local_experts = w1.shape[0]
  inter = w2.shape[1]
  out_dtype = hidden_states.dtype
  s1_blocks = 0 if w1_scale is None else w1_scale.shape[1]
  s2_blocks = 0 if w2_scale is None else w2_scale.shape[1]
  use_fp8_w8a8 = (
      w1.dtype == _FP8_DTYPE
      and w2.dtype == _FP8_DTYPE
      and s1_blocks == 1
      and s2_blocks == 1
  )

  i_tiles = (
      _choose_i_tiles(
          hidden_size,
          inter,
          w1.dtype,
          w2.dtype,
          s1_blocks,
          s2_blocks,
          buffering_level,
      )
      if num_i_tiles is None
      else num_i_tiles
  )
  if inter % i_tiles != 0:
    raise ValueError(
        f"intermediate_size={inter} must be divisible by num_i_tiles={i_tiles}"
    )
  i_tile = inter // i_tiles
  # Keep scoped VMEM compact so MSA can hold full double or triple buffered
  # expert weight slices (up to ~56 MiB out of 64 MiB TPU7x VMEM).
  eff_vmem_kib = (
      vmem_kib
      if vmem_kib is not None
      else (8192 if use_fp8_w8a8 else 16384)
  )

  active_ids, wtab, num_active = _build_routing_and_active_experts(
      local_ids, local_weights, num_local_experts
  )
  active_ids_smem = _color_smem(active_ids)
  expert_iota = jnp.arange(num_local_experts, dtype=jnp.int32)

  if use_fp8_w8a8:
    x_in, x_scale = _quantize_rows_fp8(hidden_states.astype(jnp.float32))
  else:
    x_in = hidden_states
    x_scale = jnp.ones((num_tokens, 1), dtype=jnp.float32)

  init_acc = jnp.zeros((num_tokens, hidden_size), dtype=jnp.float32)

  def _extract_w_tok(e: Any, is_valid: Any) -> jax.Array:
    w_raw = jnp.sum(
        jnp.where(expert_iota[None, :] == e, wtab, jnp.float32(0.0)),
        axis=1,
        keepdims=True,
    )
    return jnp.where(is_valid, w_raw, jnp.float32(0.0))

  if i_tiles == 1:
    total_steps = (
        _align_trip_count(num_active, buffering_level)
        if pad_to_unroll
        else num_active
    )

    @_scoped_fusion(
        scoped_vmem_limit_kib=eff_vmem_kib,
        buffering_level=buffering_level,
        allow_split=True,
    )
    def _fused_expert_step(
        acc_v: Any,
        x_cur: Any,
        xs_cur: Any,
        e_cur: Any,
        is_valid: Any,
        w1_e: Any,
        w2_e: Any,
        s1_e: Any,
        s2_e: Any,
    ) -> Any:
      w_tok = _extract_w_tok(e_cur, is_valid)
      if use_fp8_w8a8:
        h1 = _dot_2d(x_cur, w1_e) * (xs_cur * s1_e[0].astype(jnp.float32))
        gate = h1[:, :inter]
        up = h1[:, inter:]
        act = gate * lax.logistic(gate) * up
        a_q, a_s = _quantize_rows_fp8(act)
        y = _dot_2d(a_q, w2_e)
        row_scale = a_s * w_tok
        return acc_v + (y * s2_e[0].astype(jnp.float32)) * row_scale
      h1 = _dequant_and_dot(x_cur, w1_e, s1_e)
      gate = h1[:, :inter]
      up = h1[:, inter:]
      act = (gate * lax.logistic(gate) * up).astype(out_dtype)
      y = _dequant_and_dot(act, w2_e, s2_e)
      return acc_v + y * w_tok

    def _body_full(i: jax.Array, acc: jax.Array) -> jax.Array:
      safe_i = jnp.minimum(i, jnp.int32(num_local_experts - 1))
      e = active_ids_smem[safe_i]
      w1_e = _block_slice(w1, (e, 0, 0), (1, hidden_size, 2 * inter))[0]
      w2_e = _block_slice(w2, (e, 0, 0), (1, inter, hidden_size))[0]
      s1_e = (
          None
          if w1_scale is None
          else _block_slice(
              w1_scale, (e, 0, 0, 0), (1, s1_blocks, 1, 2 * inter)
          )[0]
      )
      s2_e = (
          None
          if w2_scale is None
          else _block_slice(
              w2_scale, (e, 0, 0, 0), (1, s2_blocks, 1, hidden_size)
          )[0]
      )
      return _fused_expert_step(
          acc, x_in, x_scale, e, i < num_active, w1_e, w2_e, s1_e, s2_e
      )

    final_acc = _pipelined_dynamic_loop(
        total_steps,
        init_acc,
        _body_full,
        buffering_level=buffering_level,
        scoped_vmem_limit_kib=eff_vmem_kib,
    )
    return final_acc.astype(out_dtype)

  # Tiled intermediate path: flattens `(active_expert, i_chunk)` into one
  # double buffered pipeline loop so every weight slice stays within VMEM.
  s2_blocks_per_tile = s2_blocks // i_tiles if s2_blocks > 1 else 1
  raw_steps = num_active * jnp.int32(i_tiles)
  total_steps = (
      raw_steps
      if (i_tiles % buffering_level == 0 or not pad_to_unroll)
      else _align_trip_count(raw_steps, buffering_level)
  )

  @_scoped_fusion(
      scoped_vmem_limit_kib=eff_vmem_kib,
      buffering_level=buffering_level,
      allow_split=True,
  )
  def _fused_tiled_step(
      acc_v: Any,
      x_cur: Any,
      xs_cur: Any,
      e_cur: Any,
      is_valid: Any,
      wg_e: Any,
      wu_e: Any,
      w2_e: Any,
      sg_e: Any,
      su_e: Any,
      s2_e: Any,
  ) -> Any:
    w_tok = _extract_w_tok(e_cur, is_valid)
    if use_fp8_w8a8:
      gate = _dot_2d(x_cur, wg_e) * (xs_cur * sg_e[0].astype(jnp.float32))
      up = _dot_2d(x_cur, wu_e) * (xs_cur * su_e[0].astype(jnp.float32))
      act = gate * lax.logistic(gate) * up
      a_q, a_s = _quantize_rows_fp8(act)
      y = _dot_2d(a_q, w2_e)
      return acc_v + (y * s2_e[0].astype(jnp.float32)) * (a_s * w_tok)
    gate = _dequant_and_dot(x_cur, wg_e, sg_e)
    up = _dequant_and_dot(x_cur, wu_e, su_e)
    act = (gate * lax.logistic(gate) * up).astype(out_dtype)
    y = _dequant_and_dot(act, w2_e, s2_e)
    return acc_v + y * w_tok

  def _body_tiled(step: jax.Array, acc: jax.Array) -> jax.Array:
    i = step // i_tiles
    ic = step % i_tiles
    safe_i = jnp.minimum(i, jnp.int32(num_local_experts - 1))
    e = active_ids_smem[safe_i]
    i0 = ic * i_tile
    wg_e = _block_slice(w1, (e, 0, i0), (1, hidden_size, i_tile))[0]
    wu_e = _block_slice(w1, (e, 0, inter + i0), (1, hidden_size, i_tile))[0]
    w2_e = _block_slice(w2, (e, i0, 0), (1, i_tile, hidden_size))[0]
    sg_e = (
        None
        if w1_scale is None
        else _block_slice(w1_scale, (e, 0, 0, i0), (1, s1_blocks, 1, i_tile))[0]
    )
    su_e = (
        None
        if w1_scale is None
        else _block_slice(
            w1_scale, (e, 0, 0, inter + i0), (1, s1_blocks, 1, i_tile)
        )[0]
    )
    s2_b0 = ic * s2_blocks_per_tile if s2_blocks > 1 else jnp.int32(0)
    s2_e = (
        None
        if w2_scale is None
        else _block_slice(
            w2_scale,
            (e, s2_b0, 0, 0),
            (1, s2_blocks_per_tile, 1, hidden_size),
        )[0]
    )
    return _fused_tiled_step(
        acc, x_in, x_scale, e, i < num_active, wg_e, wu_e, w2_e, sg_e, su_e, s2_e
    )

  final_acc = _pipelined_dynamic_loop(
      total_steps,
      init_acc,
      _body_tiled,
      buffering_level=buffering_level,
      scoped_vmem_limit_kib=eff_vmem_kib,
  )
  return final_acc.astype(out_dtype)


jax_k_moe_decode_megakernel = moe_decode_megakernel
