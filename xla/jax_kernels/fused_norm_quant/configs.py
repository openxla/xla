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

"""Test and benchmark shapes for fused RMSNorm and FP8 quantization."""

import dataclasses

import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class NormQuantConfig:
  """One fused RMSNorm and dynamic FP8 quantization shape configuration.

  Attributes:
    name: Unique shape label.
    num_tokens: Batch or sequence token count.
    hidden_size: Hidden dimension size.
    weight_offset: Additive offset applied to norm weights (e.g. 1.0 for Qwen).
  """

  name: str
  num_tokens: int
  hidden_size: int
  weight_offset: float = 0.0


TARGET_SHAPES: tuple[NormQuantConfig, ...] = (
    NormQuantConfig("decode_30b", num_tokens=16, hidden_size=2048),
    NormQuantConfig(
        "decode_397b", num_tokens=16, hidden_size=4096, weight_offset=1.0
    ),
    NormQuantConfig("decode_480b", num_tokens=16, hidden_size=6144),
    NormQuantConfig(
        "prefill_2048_4096",
        num_tokens=2048,
        hidden_size=4096,
        weight_offset=1.0,
    ),
    NormQuantConfig("prefill_16384_2048", num_tokens=16384, hidden_size=2048),
    NormQuantConfig(
        "prefill_16384_4096",
        num_tokens=16384,
        hidden_size=4096,
        weight_offset=1.0,
    ),
    NormQuantConfig("prefill_16384_6144", num_tokens=16384, hidden_size=6144),
)


def make_inputs(
    cfg: NormQuantConfig, seed: int = 42
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Creates deterministic bf16 `(x, residual, weight)` tensors for `cfg`."""
  k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
  x = jax.random.normal(k1, (cfg.num_tokens, cfg.hidden_size), dtype=jnp.bfloat16)
  residual = jax.random.normal(
      k2, (cfg.num_tokens, cfg.hidden_size), dtype=jnp.bfloat16
  )
  base_w = 0.0 if cfg.weight_offset != 0.0 else 1.0
  weight = (
      jax.random.normal(k3, (cfg.hidden_size,), dtype=jnp.bfloat16) * 0.1
      + base_w
  )
  return x, residual, weight
