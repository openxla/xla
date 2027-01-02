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

"""Pure JAX reference implementations for gmm and gmm_v2."""

import functools
from typing import Any

import jax
import jax.numpy as jnp

try:
  from xla.jax_kernels.gmm import configs
except ImportError:
  from . import configs  # type: ignore[no-redef]


def gmm_reference(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    return_residuals: bool = False,
) -> Any:
  """Reference forward ragged_dot in JAX with zeroed rows past sum(group_sizes)."""
  raw_out = jax.lax.ragged_dot(
      lhs, rhs, group_sizes, preferred_element_type=jnp.float32
  ).astype(lhs.dtype)
  covered = jnp.sum(jnp.maximum(group_sizes.astype(jnp.int32), 0))
  row_idx = jax.lax.broadcasted_iota(jnp.int32, raw_out.shape, 0)
  out = jnp.where(row_idx < covered, raw_out, jnp.zeros_like(raw_out))
  return (out, out) if return_residuals else out


gmm_ref = gmm_reference


def _apply_ref_act(gate: jax.Array, up: jax.Array, fuse_act: str) -> jax.Array:
  """Applies a gated activation in float32."""
  if fuse_act == "silu":
    return jax.nn.silu(gate) * up
  if fuse_act == "gelu":
    return jax.nn.gelu(gate, approximate=False) * up
  if fuse_act == "gelu_tanh":
    return jax.nn.gelu(gate, approximate=True) * up
  if fuse_act == "swigluoai":
    gate = jnp.minimum(gate, 7.0)
    up = jnp.clip(up, -7.0, 7.0)
    return (up + 1.0) * (gate * jax.nn.sigmoid(1.702 * gate))
  if fuse_act == "silu_and_mul_with_clamp":
    gate = jnp.minimum(gate, 10.0)
    up = jnp.clip(up, -10.0, 10.0)
    return jax.nn.silu(gate) * up
  if fuse_act.startswith("situ:"):
    _, beta_s, linear_beta_s = fuse_act.split(":")
    beta = float(beta_s)
    act_gate = beta * jnp.tanh(gate / beta) * jax.nn.sigmoid(gate)
    if linear_beta_s != "none":
      linear_beta = float(linear_beta_s)
      up = linear_beta * jnp.tanh(up / linear_beta)
    return act_gate * up
  raise ValueError(f"Unsupported activation: {fuse_act!r}")


@functools.partial(
    jax.jit,
    static_argnames=(
        "fuse_act",
        "maybe_quantize_lhs",
        "transpose_rhs",
        "zero_initialize",
        "mxu_col_size",
    ),
)
def _gmm_v2_reference_f32_jit(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    *,
    fuse_act: str | None,
    maybe_quantize_lhs: bool,
    transpose_rhs: bool,
    lhs_scale: jax.Array | None,
    partial_sum: jax.Array | None,
    zero_initialize: bool,
    mxu_col_size: int,
) -> jax.Array:
  """Independent float32 HIGHEST precision JAX oracle for `gmm_v2`."""
  if transpose_rhs:
    rhs = jnp.swapaxes(rhs, 1, 2)
  size_m, size_k = lhs.shape
  g_local, _, size_n = rhs.shape
  local_gid, valid = configs.row_local_group(
      size_m, group_sizes, group_offset, g_local
  )
  x = jnp.where(valid[:, None], lhs.astype(jnp.float32), 0.0)

  is_channelwise = rhs_scale is not None and rhs_scale.shape[1] == 1
  q_block = size_k if rhs_scale is None else size_k // rhs_scale.shape[1]
  deq_before = (
      rhs_scale is not None and not is_channelwise and q_block < mxu_col_size
  )
  quant_lhs = (
      (lhs_scale is not None or maybe_quantize_lhs)
      and rhs_scale is not None
      and not deq_before
  )

  if quant_lhs:
    # Integer weights pair with int8 lhs.
    q_dtype = (
        jnp.int8
        if jnp.issubdtype(rhs.dtype, jnp.integer)
        else jnp.float8_e4m3fn
    )
    if jnp.issubdtype(q_dtype, jnp.integer):
      q_max = float(jnp.iinfo(q_dtype).max)
    else:
      q_max = float(jnp.finfo(q_dtype).max)
    xq_parts = []
    lqb = configs.GMM_V2_LHS_QUANT_BLOCK
    for k0 in range(0, size_k, lqb):
      k1 = min(size_k, k0 + lqb)
      xb = x[:, k0:k1]
      if lhs_scale is not None:
        sc = jnp.broadcast_to(
            jnp.reshape(lhs_scale.astype(jnp.float32), (1, 1)),
            (size_m, 1),
        )
        inv = jnp.where(sc == 0.0, 0.0, 1.0 / sc)
        xq = jnp.clip(xb * inv, -q_max, q_max)
      else:
        sc = jnp.max(jnp.abs(xb), axis=1, keepdims=True) / q_max
        inv = jnp.where(sc == 0.0, 0.0, 1.0 / sc)
        xq = xb * inv
      xq = xq.astype(q_dtype)
      xq_parts.append(xq.astype(jnp.float32) * sc)
    x_eff = jnp.concatenate(xq_parts, axis=1)
  else:
    x_eff = x

  w_f32 = rhs.astype(jnp.float32)
  if rhs_scale is not None and not is_channelwise:
    nb = rhs_scale.shape[1]
    w_f32 = jnp.reshape(
        jnp.reshape(w_f32, (g_local, nb, q_block, size_n))
        * rhs_scale.astype(jnp.float32),
        (g_local, size_k, size_n),
    )

  # Scan over groups keeps compile time flat in G.
  safe_gid = jnp.clip(local_gid, 0, g_local - 1)

  def _group_step(acc, g):
    g_mask = valid & (safe_gid == g)
    xg = jnp.where(g_mask[:, None], x_eff, 0.0)
    part = jax.lax.dot(
        xg,
        jax.lax.dynamic_index_in_dim(w_f32, g, axis=0, keepdims=False),
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )
    if is_channelwise:
      assert rhs_scale is not None
      s_g = jax.lax.dynamic_index_in_dim(rhs_scale, g, 0, keepdims=False)
      part = part * s_g[0, 0, :][None, :].astype(jnp.float32)
    if rhs_bias is not None:
      b_g = jax.lax.dynamic_index_in_dim(rhs_bias, g, 0, keepdims=False)
      part = part + b_g[0, :][None, :].astype(jnp.float32)
    return jnp.where(g_mask[:, None], part, acc), None

  acc, _ = jax.lax.scan(
      _group_step,
      jnp.zeros((size_m, size_n), dtype=jnp.float32),
      jnp.arange(g_local, dtype=jnp.int32),
  )

  if partial_sum is not None:
    acc = acc + jnp.where(valid[:, None], partial_sum.astype(jnp.float32), 0.0)

  if fuse_act is not None:
    half = size_n // 2
    acc = _apply_ref_act(acc[:, :half], acc[:, half:], fuse_act)

  out = jnp.where(valid[:, None], acc, 0.0)
  if not zero_initialize and partial_sum is not None:
    out = jnp.where(valid[:, None], out, partial_sum.astype(jnp.float32))
  return out


def gmm_v2_reference_f32(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    group_offset: jax.Array,
    rhs_scale: jax.Array | None,
    rhs_bias: jax.Array | None,
    *,
    fuse_act: str | None,
    maybe_quantize_lhs: bool = True,
    transpose_rhs: bool = False,
    lhs_scale: jax.Array | None = None,
    partial_sum: jax.Array | None = None,
    zero_initialize: bool = True,
) -> jax.Array:
  """Float32 HIGHEST precision JAX oracle for `gmm_v2`."""
  return _gmm_v2_reference_f32_jit(
      lhs,
      rhs,
      group_sizes,
      group_offset,
      rhs_scale,
      rhs_bias,
      fuse_act=fuse_act,
      maybe_quantize_lhs=maybe_quantize_lhs,
      transpose_rhs=transpose_rhs,
      lhs_scale=lhs_scale,
      partial_sum=partial_sum,
      zero_initialize=zero_initialize,
      mxu_col_size=configs.gmm_v2_mxu_column_size(),
  )
