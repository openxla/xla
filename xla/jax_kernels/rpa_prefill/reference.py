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

"""Pure JAX float32 reference implementation for RPA prefill."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np

from xla.jax_kernels.rpa_prefill import configs


def reference(
    inputs: configs.PrefillInputs,
    sm_scale: float = 1.0,
    *,
    sliding_window: int | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Float32 multi sequence prefill: `(f32 out, updated 5D packed layout cache)`.

  Runs on the CPU: the kernel's XLA flags rewrite TPU gathers into cross
  buffer slices, which only lower inside the kernel's own patterns.

  Cached keys and values are dequantized with `k_scale` and `v_scale`. With
  `q_scale`, q is quantized to the cache dtype as RPA v3 does it and
  dequantized again, so the reference sees the same inputs as the kernels.
  Keys outside every window of a sequence, which carry zero weight, are
  zeroed first, so stale NaN contents there do not reach the output.

  Args:
    inputs: RPA v3 arguments.
    sm_scale: Softmax scale.
    sliding_window: RPA v3 `sliding_window`.
    q_scale: RPA v3 `q_scale`.
    k_scale: RPA v3 `k_scale`.
    v_scale: RPA v3 `v_scale`.

  Returns:
    The float32 output and the updated cache.
  """
  with jax.default_device(jax.devices("cpu")[0]):
    cpu = dataclasses.replace(
        inputs,
        **{
            f.name: jnp.asarray(np.asarray(getattr(inputs, f.name)))
            for f in dataclasses.fields(inputs)
        },
    )
    return _reference(
        cpu,
        sm_scale,
        sliding_window=sliding_window,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )


# Query tokens per step of the reference attention, which bounds the f32
# score tile to [heads, _REF_Q_CHUNK, kv_len].
_REF_Q_CHUNK = 512


def _reference(
    inputs: configs.PrefillInputs,
    sm_scale: float,
    *,
    sliding_window: int | None,
    q_scale: float | None,
    k_scale: float | None,
    v_scale: float | None,
) -> tuple[jax.Array, jax.Array]:
  q, k, v = inputs.q, inputs.k, inputs.v
  num_q_heads, hd = q.shape[1:]
  num_kv_heads = k.shape[1]
  page_size = inputs.kv_cache.shape[1]
  num_seqs = int(inputs.distribution[2])
  table = inputs.page_indices.reshape(inputs.kv_lens.shape[0], -1)
  cache = configs.unpack_kv_cache_5d(inputs.kv_cache, num_kv_heads)
  bounds = []
  for s in range(num_seqs):
    q_start, q_end = int(inputs.cu_q_lens[s]), int(inputs.cu_q_lens[s + 1])
    kv_len = int(inputs.kv_lens[s])
    pages = table[s, : math.ceil(kv_len / page_size)]
    pos = jnp.arange(kv_len - (q_end - q_start), kv_len)
    cache = cache.at[pages[pos // page_size], pos % page_size].set(
        jnp.stack([k[q_start:q_end], v[q_start:q_end]], axis=2)
    )
    bounds.append((q_start, q_end, kv_len, pages))

  if q_scale is not None:
    info = jnp.finfo(cache.dtype)
    q_quant = jnp.clip(q / q_scale, float(info.min), float(info.max))
    qf = q_quant.astype(cache.dtype).astype(jnp.float32) * q_scale
  else:
    qf = q.astype(jnp.float32)
  out = jnp.zeros(q.shape, jnp.float32)
  g = num_q_heads // num_kv_heads
  for q_start, q_end, kv_len, pages in bounds:
    t = q_end - q_start
    seq = cache[pages].reshape(-1, num_kv_heads, 2, hd)[:kv_len]
    keys = seq[:, :, 0].astype(jnp.float32)
    values = seq[:, :, 1].astype(jnp.float32)
    if k_scale is not None:
      keys *= k_scale
    if v_scale is not None:
      values *= v_scale
    if sliding_window is not None:
      live = jnp.arange(kv_len) > kv_len - t - sliding_window
      keys = jnp.where(live[:, None, None], keys, 0.0)
      values = jnp.where(live[:, None, None], values, 0.0)
    for c0 in range(0, t, _REF_Q_CHUNK):
      c1 = min(t, c0 + _REF_Q_CHUNK)
      # Keys past the chunk's last query are masked; they are not read.
      kv_end = kv_len - t + c1
      qc = qf[q_start + c0 : q_start + c1].reshape(c1 - c0, num_kv_heads, g, hd)
      s = jnp.einsum(
          "tkgd,skd->kgts",
          qc,
          keys[:kv_end],
          precision=jax.lax.Precision.HIGHEST,
      )
      s *= sm_scale
      q_pos = kv_len - t + c0 + jnp.arange(c1 - c0)[:, None]
      k_pos = jnp.arange(kv_end)[None, :]
      mask = k_pos <= q_pos
      if sliding_window is not None:
        mask &= q_pos < k_pos + sliding_window
      s = jnp.where(mask, s, -jnp.inf)
      o = jnp.einsum(
          "kgts,skd->tkgd",
          jax.nn.softmax(s, axis=-1),
          values[:kv_end],
          precision=jax.lax.Precision.HIGHEST,
      )
      out = out.at[q_start + c0 : q_start + c1].set(
          o.reshape(c1 - c0, num_q_heads, hd)
      )
  return out, configs.pack_kv_cache_5d(cache)
