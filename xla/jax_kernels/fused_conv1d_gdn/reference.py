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

"""Pure JAX reference implementation for Fused Causal Conv1D and GDN."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def _l2_normalize(x: jax.Array, eps: float = 1e-6) -> jax.Array:
  x_f32 = x.astype(jnp.float32)
  norm = jnp.sqrt(jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
  return (x_f32 / norm).astype(x.dtype)


def _gdn_step(carry_state: jax.Array, xs: tuple[jax.Array, ...], d_k: int, out_dtype: Any, state_dtype: Any):
  q_t, k_t, v_t, beta_t, g_t = xs
  q_t = q_t * (d_k**-0.5)
  exp_g = jnp.exp(g_t)

  k_state = jnp.einsum("hd, hdm -> hm", k_t, carry_state)
  v_diff = v_t - exp_g[:, None] * k_state
  v_new = beta_t[:, None] * v_diff

  q_state = jnp.einsum("hd, hdm -> hm", q_t, carry_state)
  q_k = jnp.sum(q_t * k_t, axis=-1, keepdims=True)
  out_step = exp_g[:, None] * q_state + q_k * v_new

  k_v_new = jnp.einsum("hd, hm -> hdm", k_t, v_new)
  new_state = carry_state * exp_g[:, None, None] + k_v_new
  new_state_cast = new_state.astype(state_dtype)
  return new_state.astype(jnp.float32), (
      out_step.astype(out_dtype),
      new_state_cast,
  )


def _scan_seq(r_state, q_seq, k_seq, v_seq, beta_seq, g_seq, d_k, out_dtype, state_dtype):
  def step_fn(carry, xs):
    return _gdn_step(carry, xs, d_k, out_dtype, state_dtype)
  _, (out_seq, states_seq) = jax.lax.scan(
      step_fn,
      r_state.astype(jnp.float32),
      (q_seq, k_seq, v_seq, beta_seq, g_seq),
  )
  return out_seq, states_seq


_jit_scan_seq = jax.jit(_scan_seq, static_argnums=(6, 7, 8))


def _decode_batch_ref(
    qkv_b, b_b, a_b, c_states, r_states, conv_weight, conv_bias, a_log, dt_bias,
    has_init, n_kq, n_v, d_k, d_v, kernel_size, out_dtype, state_dtype
):
  c_states = jnp.where(has_init[:, None, None], c_states, jnp.zeros_like(c_states))
  r_states = jnp.where(has_init[:, None, None, None], r_states, jnp.zeros_like(r_states))
  x_full = jnp.concatenate([c_states, qkv_b[:, None, :]], axis=1)
  w_t = conv_weight[:, 0, :].T.astype(jnp.float32)  # [K, D]
  acc = jnp.einsum("bkd,kd->bd", x_full.astype(jnp.float32), w_t)
  if conv_bias is not None:
    acc = acc + conv_bias.astype(jnp.float32)[None, :]
  conv_out = jax.nn.silu(acc).astype(out_dtype)
  new_c = x_full[:, 1:kernel_size, :].astype(c_states.dtype)

  key_dim = n_kq * d_k
  q_seq = conv_out[:, :key_dim].reshape(-1, n_kq, d_k)
  k_seq = conv_out[:, key_dim : key_dim * 2].reshape(-1, n_kq, d_k)
  v_seq = conv_out[:, key_dim * 2 :].reshape(-1, n_v, d_v)
  repeat_factor = n_v // n_kq
  if repeat_factor > 1:
    q_seq = jnp.repeat(q_seq, repeat_factor, axis=1)
    k_seq = jnp.repeat(k_seq, repeat_factor, axis=1)
  q_seq = _l2_normalize(q_seq).astype(jnp.float32) * (d_k**-0.5)
  k_seq = _l2_normalize(k_seq).astype(jnp.float32)
  v_seq = v_seq.astype(jnp.float32)
  beta = jax.nn.sigmoid(b_b.astype(jnp.float32))
  g = -jnp.exp(a_log.astype(jnp.float32))[None, :] * jax.nn.softplus(
      a_b.astype(jnp.float32) + dt_bias.astype(jnp.float32)[None, :]
  )
  exp_g = jnp.exp(g)
  r_f32 = r_states.astype(jnp.float32)
  k_state = jnp.einsum("bhd,bhdm->bhm", k_seq, r_f32)
  v_new = beta[:, :, None] * (v_seq - exp_g[:, :, None] * k_state)
  q_state = jnp.einsum("bhd,bhdm->bhm", q_seq, r_f32)
  q_k = jnp.sum(q_seq * k_seq, axis=-1, keepdims=True)
  out = (exp_g[:, :, None] * q_state + q_k * v_new).astype(out_dtype)
  new_r = (
      r_f32 * exp_g[:, :, None, None] + jnp.einsum("bhd,bhm->bhdm", k_seq, v_new)
  ).astype(state_dtype)
  return new_c, new_r, out.reshape(-1, n_v * d_v)


_jit_decode_batch_ref = jax.jit(
    _decode_batch_ref, static_argnums=(10, 11, 12, 13, 14, 15, 16)
)


def fused_conv1d_gdn_reference(
    qkv: jax.Array,
    b: jax.Array,
    a: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None,
    a_log: jax.Array,
    dt_bias: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    read_state_indices: jax.Array | None = None,
    read_offsets: jax.Array | None = None,
    ckpt_indices: jax.Array | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    num_spec_tokens: int = 0,
    zero_initialize_out: bool = True,
    compute_precision: Any = jnp.float32.dtype,
    decode_tile_size: int | None = None,
    mixed_tile_size: int | None = None,
) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
  """Runs eager sequence by sequence GDN reference for fused_conv1d_gdn."""
  del zero_initialize_out, compute_precision, decode_tile_size, mixed_tile_size
  num_tokens = qkv.shape[0]
  max_reqs = state_indices.shape[0]
  dist_np = np.asarray(distribution, dtype=np.int32)
  num_spec_seqs = int(np.clip(dist_np[0], 0, max_reqs))
  num_valid_seqs = int(np.clip(dist_np[2], 0, max_reqs))

  if read_state_indices is None:
    read_state_indices = state_indices
  if read_offsets is None:
    read_offsets = jnp.zeros((max_reqs,), dtype=jnp.int32)

  q_loc_np = np.asarray(query_start_loc, dtype=np.int32)
  s_idx_np = np.asarray(state_indices, dtype=np.int32)
  rs_idx_np = np.asarray(read_state_indices, dtype=np.int32)
  ro_np = np.asarray(read_offsets, dtype=np.int32)
  sl_np = np.asarray(seq_lens, dtype=np.int32)
  ckpt_np = np.asarray(ckpt_indices, dtype=np.int32) if ckpt_indices is not None else None

  new_conv_state = jnp.array(conv_state)
  new_recurrent_state = jnp.array(recurrent_state)
  output = jnp.zeros((num_tokens, n_v * d_v), dtype=qkv.dtype)

  # Fast vectorized path for non speculative single token decode sequences.
  decode_toks, decode_r_slots, decode_w_slots, decode_has_init = [], [], [], []
  slow_reqs = []
  for req_idx in range(num_valid_seqs):
    is_spec = req_idx < num_spec_seqs and num_spec_tokens > 0
    start = int(q_loc_np[req_idx])
    end = int(q_loc_np[req_idx + 1])
    qlen = end - start
    if qlen <= 0:
      continue
    if (not is_spec) and qlen == 1 and ckpt_np is None:
      s_write = int(s_idx_np[req_idx])
      r_off = int(ro_np[req_idx]) if req_idx < num_spec_seqs else 0
      s_read = int(rs_idx_np[req_idx]) + r_off
      decode_toks.append(start)
      decode_r_slots.append(s_read)
      decode_w_slots.append(s_write)
      decode_has_init.append(bool((int(sl_np[req_idx]) - 1) > 0))
    else:
      slow_reqs.append(req_idx)

  if decode_toks:
    tok_idx = jnp.asarray(decode_toks, dtype=jnp.int32)
    r_idx = jnp.asarray(decode_r_slots, dtype=jnp.int32)
    w_idx = jnp.asarray(decode_w_slots, dtype=jnp.int32)
    hi_arr = jnp.asarray(decode_has_init, dtype=jnp.bool_)
    new_c_b, new_r_b, out_b = _jit_decode_batch_ref(
        qkv[tok_idx], b[tok_idx], a[tok_idx],
        conv_state[r_idx], recurrent_state[r_idx],
        conv_weight, conv_bias, a_log, dt_bias, hi_arr,
        n_kq, n_v, d_k, d_v, kernel_size, qkv.dtype, recurrent_state.dtype,
    )
    new_conv_state = new_conv_state.at[w_idx].set(new_c_b)
    new_recurrent_state = new_recurrent_state.at[w_idx].set(new_r_b)
    output = output.at[tok_idx].set(out_b)

  for req_idx in slow_reqs:
    is_spec = req_idx < num_spec_seqs and num_spec_tokens > 0
    s_write = int(s_idx_np[req_idx])
    r_off = int(ro_np[req_idx]) if req_idx < num_spec_seqs else 0
    if ckpt_np is not None and req_idx < num_spec_seqs:
      s_read = int(ckpt_np[req_idx, r_off])
    else:
      s_read = int(rs_idx_np[req_idx]) + r_off
    start = int(q_loc_np[req_idx])
    end = int(q_loc_np[req_idx + 1])
    query_len = end - start
    has_init = bool((int(sl_np[req_idx]) - query_len) > 0)
    c_state = (
        conv_state[s_read] if has_init else jnp.zeros_like(conv_state[s_read])
    )
    r_state = (
        recurrent_state[s_read]
        if has_init
        else jnp.zeros_like(recurrent_state[s_read])
    )
    x_seq = qkv[start:end]
    x_full = jnp.concatenate([c_state, x_seq], axis=0)
    acc = jnp.zeros((query_len, qkv.shape[-1]), dtype=jnp.float32)
    for k in range(kernel_size):
      acc += (
          x_full[k : k + query_len].astype(jnp.float32)
          * conv_weight[:, 0, k].astype(jnp.float32)[None, :]
      )
    if conv_bias is not None:
      acc += conv_bias.astype(jnp.float32)[None, :]
    conv_out = jax.nn.silu(acc).astype(qkv.dtype)

    def spec_slot(t: int) -> int:
      if ckpt_np is not None:
        return int(ckpt_np[req_idx, t])
      return s_write + t

    if is_spec:
      for t in range(query_len):
        new_conv_state = new_conv_state.at[spec_slot(t)].set(
            x_full[t + 1 : t + kernel_size]
        )
    else:
      new_conv_state = new_conv_state.at[s_write].set(
          x_full[-(kernel_size - 1) :]
      )

    key_dim = n_kq * d_k
    q_seq = conv_out[:, :key_dim].reshape(query_len, n_kq, d_k)
    k_seq = conv_out[:, key_dim : key_dim * 2].reshape(query_len, n_kq, d_k)
    v_seq = conv_out[:, key_dim * 2 :].reshape(query_len, n_v, d_v)

    repeat_factor = n_v // n_kq
    if repeat_factor > 1:
      q_seq = jnp.repeat(q_seq, repeat_factor, axis=1)
      k_seq = jnp.repeat(k_seq, repeat_factor, axis=1)

    q_seq = _l2_normalize(q_seq).astype(jnp.float32)
    k_seq = _l2_normalize(k_seq).astype(jnp.float32)
    v_seq = v_seq.astype(jnp.float32)
    beta_seq = jax.nn.sigmoid(b[start:end].astype(jnp.float32))
    g_seq = -jnp.exp(a_log.astype(jnp.float32))[None, :] * jax.nn.softplus(
        a[start:end].astype(jnp.float32) + dt_bias.astype(jnp.float32)[None, :]
    )
    out_seq, states_seq = _jit_scan_seq(
        r_state, q_seq, k_seq, v_seq, beta_seq, g_seq,
        d_k, qkv.dtype, recurrent_state.dtype,
    )
    if is_spec:
      for t in range(query_len):
        new_recurrent_state = new_recurrent_state.at[spec_slot(t)].set(
            states_seq[t]
        )
    else:
      new_recurrent_state = new_recurrent_state.at[s_write].set(states_seq[-1])
    output = output.at[start:end].set(out_seq.reshape(query_len, n_v * d_v))

  return (new_conv_state, new_recurrent_state), output


fused_conv1d_gdn_ref = fused_conv1d_gdn_reference
