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

"""Pure NumPy and JAX reference implementations for RPA v3 decode and mixed steps."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from xla.jax_kernels.rpa_decode import configs


def reference_outputs(inputs: configs.RpaDecodeInputs) -> np.ndarray:
  """Computes float32 reference decode attention for all active sequences."""
  config = inputs.config
  h = config.num_kv_heads
  x = config.num_q_heads // h
  ps = config.page_size
  n = config.pages_per_seq
  kv_lens = np.asarray(inputs.kv_lens)
  page_indices = np.asarray(inputs.page_indices)
  cache = np.asarray(inputs.kv_cache_head_major)
  kv_dtype = inputs.kv_cache_head_major.dtype
  q = np.asarray(inputs.q, dtype=np.float32)
  k_new = np.asarray(inputs.k, dtype=np.float32)
  v_new = np.asarray(inputs.v, dtype=np.float32)
  logit_scale = (
      config.sm_scale
      * (config.q_scale if config.q_scale is not None else 1.0)
      * (config.k_scale if config.k_scale is not None else 1.0)
  )
  outputs = []
  for seq in range(config.num_active_seqs):
    kv_len = int(kv_lens[seq])
    pages = page_indices[seq * n : seq * n + configs.cdiv(kv_len, ps)]
    kv = (
        cache[:, pages]
        .astype(np.float32)
        .reshape(2 * h, -1, config.head_dim)[:, :kv_len]
    )
    k_seq, v_seq = kv[:h].copy(), kv[h:].copy()
    k_seq[:, kv_len - 1] = k_new[seq]
    v_seq[:, kv_len - 1] = v_new[seq]
    q_seq = q[seq].reshape(h, x, config.head_dim)
    if config.q_scale is not None:
      finfo = jnp.finfo(kv_dtype)
      q_scaled = np.clip(
          q_seq / config.q_scale, float(finfo.min), float(finfo.max)
      )
      q_seq = np.asarray(
          jnp.asarray(q_scaled).astype(kv_dtype), dtype=np.float32
      )
    logits = np.einsum("hxd,htd->hxt", q_seq, k_seq) * logit_scale
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    out = np.einsum("hxt,htd->hxd", probs, v_seq)
    if config.v_scale is not None:
      out = out * config.v_scale
    outputs.append(out.reshape(config.num_q_heads, -1))
  return np.stack(outputs)


def reference_rpa_v3(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array,
    kv_cache_5d: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    sm_scale: float = 1.0,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    update_kv_cache: bool = True,
) -> tuple[jax.Array, jax.Array]:
  """Pure NumPy/JAX reference for 5D page major RPA v3 (decode, prefill, mixed).

  Matches RPA v3 `distribution = (decode_end, prefill_end, mixed_end)` semantics:
  updates the 5D cache for active sequences in `[0, mixed_end)` and computes
  float32 causal attention (preserving raw `queries` on inactive rows).
  """
  num_tokens, num_q_heads, head_dim = queries.shape
  num_kv_heads = keys.shape[1]
  x = num_q_heads // num_kv_heads
  _, page_size, hp, packing, _ = kv_cache_5d.shape
  max_num_seqs = kv_lens.shape[0]
  pages_per_seq = page_indices.shape[0] // max_num_seqs
  kv_dtype = kv_cache_5d.dtype

  kv_lens_np = np.asarray(kv_lens, dtype=np.int32)
  page_table = np.asarray(page_indices, dtype=np.int32).reshape(
      max_num_seqs, pages_per_seq
  )
  cu_q_np = np.asarray(cu_q_lens, dtype=np.int32)
  dist_np = np.asarray(distribution, dtype=np.int32)
  num_active = int(dist_np[2])

  # Unpack raw bytes/values in 5D layout to update bit exactly.
  cache_flat = np.array(
      np.asarray(kv_cache_5d).reshape(-1, page_size, hp * packing, head_dim),
      copy=True,
  )
  k_raw = np.asarray(keys.astype(kv_dtype))
  v_raw = np.asarray(values.astype(kv_dtype))
  q_f32 = np.asarray(queries, dtype=np.float32)
  out_full = np.array(q_f32, copy=True)

  logit_scale = (
      sm_scale
      * (q_scale if q_scale is not None else 1.0)
      * (k_scale if k_scale is not None else 1.0)
  )

  for seq in range(num_active):
    q_start = int(cu_q_np[seq])
    q_end = int(cu_q_np[seq + 1])
    q_len = q_end - q_start
    kv_len = int(kv_lens_np[seq])
    if kv_len <= 0 or q_len <= 0:
      continue
    if update_kv_cache:
      start_pos = kv_len - q_len
      for off in range(q_len):
        pos = start_pos + off
        pg = int(page_table[seq, pos // page_size])
        po = pos % page_size
        tok = q_start + off
        for h_idx in range(num_kv_heads):
          cache_flat[pg, po, 2 * h_idx, :] = k_raw[tok, h_idx, :]
          cache_flat[pg, po, 2 * h_idx + 1, :] = v_raw[tok, h_idx, :]

    num_pg = configs.cdiv(kv_len, page_size)
    pgs = page_table[seq, :num_pg]
    kv_seq = (
        cache_flat[pgs, :, : 2 * num_kv_heads, :]
        .astype(np.float32)
        .reshape(-1, 2 * num_kv_heads, head_dim)[:kv_len]
    )
    k_seq = kv_seq[:, 0 : 2 * num_kv_heads : 2, :]  # [kv_len, H, D]
    v_seq = kv_seq[:, 1 : 2 * num_kv_heads : 2, :]  # [kv_len, H, D]
    q_seq = q_f32[q_start:q_end].reshape(q_len, num_kv_heads, x, head_dim)
    if q_scale is not None:
      finfo = jnp.finfo(kv_dtype)
      q_scaled = np.clip(q_seq / q_scale, float(finfo.min), float(finfo.max))
      q_seq = np.asarray(
          jnp.asarray(q_scaled).astype(kv_dtype), dtype=np.float32
      )
    # logits: [H, q_len, X, kv_len]
    logits = np.einsum("thxd,shd->htxs", q_seq, k_seq) * logit_scale
    if q_len > 1:
      q_pos = (kv_len - q_len) + np.arange(q_len)[:, None]
      k_pos = np.arange(kv_len)[None, :]
      causal = k_pos <= q_pos
      logits = np.where(causal[None, :, None, :], logits, -np.inf)
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    att = np.einsum("htxs,shd->thxd", probs, v_seq)
    if v_scale is not None:
      att = att * v_scale
    out_full[q_start:q_end] = att.reshape(q_len, num_q_heads, head_dim)

  out_arr = jnp.asarray(out_full, dtype=queries.dtype)
  updated_cache = jnp.asarray(
      cache_flat.reshape(kv_cache_5d.shape), dtype=kv_dtype
  )
  return out_arr, updated_cache


def run_reference_rpa_v3(
    inputs: configs.RpaDecodeInputs,
    kv_cache_5d: jax.Array,
    *,
    use_default_d_block_sizes: bool = False,
    vmem_limit_bytes: int | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Runs pure NumPy/JAX 5D RPA v3 reference on `inputs`."""
  del use_default_d_block_sizes, vmem_limit_bytes
  return reference_rpa_v3(
      inputs.q,
      inputs.k,
      inputs.v,
      kv_cache_5d,
      inputs.kv_lens,
      inputs.page_indices,
      inputs.cu_q_lens,
      inputs.distribution,
      sm_scale=inputs.config.sm_scale,
      q_scale=inputs.config.q_scale,
      k_scale=inputs.config.k_scale,
      v_scale=inputs.config.v_scale,
  )


def reference_rpa_decode(
    inputs: configs.RpaDecodeInputs,
    kv_cache_5d: jax.Array,
) -> tuple[jax.Array, jax.Array]:
  """Alias for `run_reference_rpa_v3`."""
  return run_reference_rpa_v3(inputs, kv_cache_5d)
