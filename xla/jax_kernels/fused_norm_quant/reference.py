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

"""Pure JAX reference implementations for fused RMSNorm and FP8 quant."""

from typing import Any

import jax
import jax.numpy as jnp


def baseline_quantize_tensor(
    x: jax.Array, target_dtype: Any = jnp.float8_e4m3fn
) -> tuple[jax.Array, jax.Array]:
  """Reference dynamic per token quantization along the last dimension."""
  abs_max = jnp.max(jnp.abs(x), axis=-1, keepdims=True)
  dtype_max = jnp.finfo(target_dtype).max.astype(jnp.float32)
  dtype_min = jnp.finfo(target_dtype).min.astype(jnp.float32)
  scale = abs_max / dtype_max
  scale = jnp.where(scale == 0, 1.0, scale)
  data_q = (x / scale).clip(dtype_min, dtype_max).astype(target_dtype)
  return data_q, scale.astype(jnp.float32)


def baseline_rms_norm(
    x: jax.Array,
    weight: jax.Array | None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> jax.Array:
  """Reference RMSNorm matching standard float32 variance semantics."""
  orig_dtype = x.dtype
  x_f32 = x.astype(jnp.float32)
  variance = jnp.mean(jnp.power(x_f32, 2), axis=-1, keepdims=True)
  normed = x_f32 * jax.lax.rsqrt(variance + eps)
  if weight is None:
    return normed.astype(orig_dtype)
  if weight_offset != 0.0:
    w = weight.astype(jnp.float32) + weight_offset
    return (normed.astype(w.dtype) * w).astype(orig_dtype)
  return (normed.astype(weight.dtype) * weight).astype(orig_dtype)


def baseline_fused_add_rms_norm(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array | None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
  """Reference fused residual addition followed by RMSNorm."""
  orig_dtype = x.dtype
  x_f32 = x.astype(jnp.float32) + residual.astype(jnp.float32)
  new_residual = x_f32.astype(orig_dtype)
  variance = jnp.mean(jnp.power(x_f32, 2), axis=-1, keepdims=True)
  normed = x_f32 * jax.lax.rsqrt(variance + eps)
  if weight is None:
    out = normed.astype(orig_dtype)
  elif weight_offset != 0.0:
    w = weight.astype(jnp.float32) + weight_offset
    out = (normed.astype(w.dtype) * w).astype(orig_dtype)
  else:
    out = (normed.astype(weight.dtype) * weight).astype(orig_dtype)
  return out, new_residual


def baseline_add_norm_quant(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array | None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    target_dtype: Any = jnp.float8_e4m3fn,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Reference residual addition, RMSNorm, and dynamic per token FP8 quant."""
  h_norm, new_res = baseline_fused_add_rms_norm(
      x, residual, weight, eps, weight_offset
  )
  x_q, x_scale = baseline_quantize_tensor(h_norm, target_dtype)
  return x_q, x_scale, new_res


def baseline_rms_norm_gated(
    x: jax.Array,
    z: jax.Array | None,
    weight: jax.Array,
    eps: float = 1e-6,
    group_size: int | None = None,
    norm_before_gate: bool = True,
    activation: str = "swish",
) -> jax.Array:
  """Reference gated RMSNorm with optional group normalization."""
  orig_dtype = x.dtype
  orig_shape = x.shape
  xf = x.astype(jnp.float32)
  wf = weight.astype(jnp.float32)
  zf = z.astype(jnp.float32) if z is not None else None
  act_fn = jax.nn.sigmoid if activation == "sigmoid" else jax.nn.silu
  if zf is not None and not norm_before_gate:
    xf = xf * act_fn(zf)
  if group_size is not None:
    xg = xf.reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
    v = jnp.mean(xg * xg, axis=-1, keepdims=True)
    out = (xg * jax.lax.rsqrt(v + eps)).reshape(orig_shape) * wf
  else:
    v = jnp.mean(xf * xf, axis=-1, keepdims=True)
    out = xf * jax.lax.rsqrt(v + eps) * wf
  if zf is not None and norm_before_gate:
    out = out * act_fn(zf)
  return out.astype(orig_dtype)
