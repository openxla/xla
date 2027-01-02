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

"""Shape, tuning, and benchmark configurations for plain JAX ragged_gather_reduce."""

import dataclasses
from typing import Any

import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class RaggedGatherReduceTiling:
  """Tunable TensorCore tiling parameters for `jax_k_ragged_gather_reduce`."""

  block_tokens: int = 512
  window_rows: int = 256
  buffering_level: int = 1
  scoped_vmem_kib: int = 24576
  small_token_threshold: int = 128
  small_vmem_bytes: int = 4 * 1024 * 1024


def select_tiling(
    *,
    num_tokens: int,
    hidden_size: int,
    dtype: Any,
) -> RaggedGatherReduceTiling:
  """Selects VMEM aware `(block_tokens, window_rows)` tiling for TC combine."""
  elem_bytes = jnp.dtype(dtype).itemsize
  # `B=256, W=512` (`eff_win=496`) fits roughly 1 window per block under EP=8
  # (`256 * 1.0..1.25 = 256..320 <= 496`) on all hidden sizes (2048..6144),
  # keeps `W` power of 2 aligned, and holds total MSA buffers well inside
  # `64 MiB - scoped_vmem_kib`.
  block_tokens = min(256, max(128, ((num_tokens + 127) // 128) * 128))
  if hidden_size >= 6144 and elem_bytes >= 4:
    window_rows = 256
  else:
    window_rows = 512
  return RaggedGatherReduceTiling(
      block_tokens=block_tokens,
      window_rows=window_rows,
      buffering_level=2,
      scoped_vmem_kib=24576,
  )


@dataclasses.dataclass(frozen=True)
class RaggedGatherReduceBenchmarkConfig:
  """Benchmark workload matching production MoE EP=8 combine shapes."""

  name: str
  num_tokens: int
  reduce_group_size: int
  hidden_size: int
  active_fraction: float = 0.125
  dtype: Any = jnp.bfloat16
  weights_dtype: Any = jnp.bfloat16
  skew_hot_fraction: float = 0.0

  @property
  def input_size(self) -> int:
    return self.num_tokens * self.reduce_group_size

  @property
  def num_rows(self) -> int:
    return self.input_size

  @property
  def active_rows(self) -> int:
    return max(1, int(round(self.input_size * self.active_fraction)))

  @property
  def bytes_moved(self) -> float:
    elem_bytes = jnp.dtype(self.dtype).itemsize
    read_bytes = self.active_rows * self.hidden_size * elem_bytes
    write_bytes = self.num_tokens * self.hidden_size * 2
    return float(read_bytes + write_bytes)


BENCHMARK_CONFIGS: tuple[RaggedGatherReduceBenchmarkConfig, ...] = (
    # Qwen3.5 397B EP=8 prefill (c=16 T=16384, c=4 T=8192) and decode (T=16)
    RaggedGatherReduceBenchmarkConfig(
        name="prod_qwen35_397b_ep8_t16384_bf16",
        num_tokens=16384,
        reduce_group_size=10,
        hidden_size=4096,
        active_fraction=0.125,
    ),
    RaggedGatherReduceBenchmarkConfig(
        name="prod_qwen35_397b_ep8_t8192_bf16",
        num_tokens=8192,
        reduce_group_size=10,
        hidden_size=4096,
        active_fraction=0.125,
    ),
    RaggedGatherReduceBenchmarkConfig(
        name="prod_qwen35_397b_ep8_t16_decode_bf16",
        num_tokens=16,
        reduce_group_size=10,
        hidden_size=4096,
        active_fraction=0.125,
    ),
    # Qwen3 Coder 480B EP=8 prefill (c=16 T=16384)
    RaggedGatherReduceBenchmarkConfig(
        name="prod_coder_480b_ep8_t16384_bf16",
        num_tokens=16384,
        reduce_group_size=8,
        hidden_size=6144,
        active_fraction=0.125,
    ),
    # Qwen3 Coder 30B / NVFP4 30B EP=8 prefill (c=16 T=16384)
    RaggedGatherReduceBenchmarkConfig(
        name="prod_coder_30b_ep8_t16384_bf16",
        num_tokens=16384,
        reduce_group_size=8,
        hidden_size=2048,
        active_fraction=0.125,
    ),
)
