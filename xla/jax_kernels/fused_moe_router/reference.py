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

"""Pure JAX reference oracles for MoE router selection and permutation."""

import jax
import jax.numpy as jnp


def reference_select_experts(
    gating_output: jax.Array,
    topk: int,
    renormalize: bool = True,
    scoring_fn: str = "softmax",
) -> tuple[jax.Array, jax.Array]:
  """Reference MoE expert selection computing full scoring before top k.

  Args:
    gating_output: Router logits of shape `(num_tokens, num_experts)`.
    topk: Number of experts selected per token.
    renormalize: Whether to normalize selected weights to sum to one.
    scoring_fn: Scoring function name (`"softmax"`, `"sigmoid"`, or
      `"sqrtsoftplus"`).

  Returns:
    Tuple `(topk_weights, topk_indices)` of shapes `(num_tokens, topk)`.
  """
  if scoring_fn == "softmax":
    probs = jax.nn.softmax(gating_output, axis=-1)
  elif scoring_fn == "sigmoid":
    probs = jax.nn.sigmoid(gating_output.astype(jnp.float32)).astype(
        gating_output.dtype
    )
  elif scoring_fn == "sqrtsoftplus":
    probs = jnp.sqrt(
        jax.nn.softplus(gating_output.astype(jnp.float32))
    ).astype(gating_output.dtype)
  else:
    raise NotImplementedError(
        f"Unsupported MoE router scoring function: {scoring_fn}"
    )
  weights, indices = jax.lax.top_k(probs, k=topk)
  if renormalize:
    w_f32 = weights.astype(jnp.float32)
    weights = (w_f32 / jnp.sum(w_f32, axis=-1, keepdims=True)).astype(
        gating_output.dtype
    )
  return weights, indices.astype(jnp.int32)


def reference_permute_and_group_sizes(
    topk_indices: jax.Array,
    num_experts: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Reference stable argsort MoE permutation and expert histogram.

  Args:
    topk_indices: `[num_tokens, topk]` int32 expert indices in `[0, E)`.
    num_experts: Total number of experts `E`.

  Returns:
    Tuple `(sorted_indices, revert_indices, token_indices_sorted, group_sizes)`.
  """
  num_tokens, topk = topk_indices.shape
  flat = topk_indices.astype(jnp.int32).reshape(-1)
  sorted_idx = jnp.argsort(flat, stable=True).astype(jnp.int32)
  tok_ids = jnp.repeat(jnp.arange(num_tokens, dtype=jnp.int32), topk)
  tok_sorted = tok_ids[sorted_idx]
  revert_idx = jnp.argsort(sorted_idx, stable=True).astype(jnp.int32)
  group_sizes = jax.nn.one_hot(flat, num_experts, dtype=jnp.int32).sum(axis=0)
  return sorted_idx, revert_idx, tok_sorted, group_sizes
