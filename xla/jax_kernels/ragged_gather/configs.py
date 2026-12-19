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

"""Mixture of Experts dispatch shape configurations for plain JAX ragged gather."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np


@dataclasses.dataclass(frozen=True)
class RaggedGatherShapeConfig:
  """Specification for a single 2D ragged gather workload shape.

  Attributes:
    name: Unique identifier for the benchmark configuration.
    src_rows: Number of rows `M` in the 2D source activation matrix.
    out_rows: Total length `N` of the 1D output row index vector.
    row_width: Hidden dimension `K` (number of columns per row).
    active_rows: Number of active output rows inside `[start_offset,
      end_offset)`.
    start_offset: Inclusive starting output row index of the active window.
    dtype: Element data type of the source and output activation matrices.
  """

  name: str
  src_rows: int
  out_rows: int
  row_width: int
  active_rows: int
  start_offset: int = 0
  dtype: jax.typing.DTypeLike = jnp.bfloat16

  @property
  def src_shape(self) -> tuple[int, int]:
    """Returns the 2D source tensor shape `(src_rows, row_width)`."""
    return (self.src_rows, self.row_width)

  @property
  def indices_shape(self) -> tuple[int]:
    """Returns the 1D index tensor shape `(out_rows,)`."""
    return (self.out_rows,)

  @property
  def end_offset(self) -> int:
    """Returns the exclusive end row index of the active window."""
    return self.start_offset + self.active_rows

  @property
  def shape_key(self) -> tuple[int, int, int, str]:
    """Returns `(src_rows, out_rows, row_width, dtype name)`."""
    return (
        self.src_rows,
        self.out_rows,
        self.row_width,
        jnp.dtype(self.dtype).name,
    )


TARGET_SHAPES: tuple[RaggedGatherShapeConfig, ...] = (
    RaggedGatherShapeConfig(
        name="prod_gemma4_26b_ep8_t8192_bf16",
        src_rows=8192,
        out_rows=65536,
        row_width=2816,
        active_rows=8192,
        start_offset=8192,
        dtype=jnp.bfloat16,
    ),
    RaggedGatherShapeConfig(
        name="prod_gemma4_26b_ep8_t1024_bf16",
        src_rows=1024,
        out_rows=8192,
        row_width=2816,
        active_rows=1024,
        start_offset=1024,
        dtype=jnp.bfloat16,
    ),
    RaggedGatherShapeConfig(
        name="prod_qwen35_397b_ep8_t8192_bf16",
        src_rows=8192,
        out_rows=81920,
        row_width=4096,
        active_rows=10240,
        start_offset=10240,
        dtype=jnp.bfloat16,
    ),
    RaggedGatherShapeConfig(
        name="prod_qwen35_397b_ep8_t8192_skewed_bf16",
        src_rows=8192,
        out_rows=81920,
        row_width=4096,
        active_rows=335,
        start_offset=3,
        dtype=jnp.bfloat16,
    ),
    RaggedGatherShapeConfig(
        name="prod_qwen3_ep8_t2048_k4096_bf16",
        src_rows=2048,
        out_rows=16384,
        row_width=4096,
        active_rows=2048,
        start_offset=2048,
        dtype=jnp.bfloat16,
    ),
    RaggedGatherShapeConfig(
        name="prod_qwen3_ep8_t1024_k4096_bf16",
        src_rows=1024,
        out_rows=8192,
        row_width=4096,
        active_rows=1024,
        start_offset=1024,
        dtype=jnp.bfloat16,
    ),
    RaggedGatherShapeConfig(
        name="prod_qwen3_ep32_t4096_capped_bf16",
        src_rows=4096,
        out_rows=1536,
        row_width=4096,
        active_rows=1005,
        start_offset=0,
        dtype=jnp.bfloat16,
    ),
    RaggedGatherShapeConfig(
        name="prod_qwen3_ep8_t4096_capped_bf16",
        src_rows=4096,
        out_rows=5120,
        row_width=4096,
        active_rows=4128,
        start_offset=0,
        dtype=jnp.bfloat16,
    ),
    RaggedGatherShapeConfig(
        name="prod_dsv3_ep32_t4096_capped_bf16",
        src_rows=4096,
        out_rows=1536,
        row_width=7168,
        active_rows=1044,
        start_offset=0,
        dtype=jnp.bfloat16,
    ),
    RaggedGatherShapeConfig(
        name="prod_moe_ep8_t512_k2048_bf16",
        src_rows=512,
        out_rows=4096,
        row_width=2048,
        active_rows=512,
        start_offset=512,
        dtype=jnp.bfloat16,
    ),
    RaggedGatherShapeConfig(
        name="prod_moe_1024_to_2048x8192_bf16",
        src_rows=1024,
        out_rows=2048,
        row_width=8192,
        active_rows=2048,
        start_offset=0,
        dtype=jnp.bfloat16,
    ),
    RaggedGatherShapeConfig(
        name="prod_moe_2048_to_4096x8192_bf16",
        src_rows=2048,
        out_rows=4096,
        row_width=8192,
        active_rows=4096,
        start_offset=0,
        dtype=jnp.bfloat16,
    ),
)


def make_ragged_gather_inputs(
    cfg: RaggedGatherShapeConfig,
    seed: int = 42,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Creates deterministic random inputs for a `RaggedGatherShapeConfig`.

  Args:
    cfg: Shape configuration specifying source, index, and active window bounds.
    seed: Random seed for reproducible input and index generation.

  Returns:
    A tuple `(x, indices, start, end)` containing the 2D source tensor `x` of
    shape `cfg.src_shape`, the 1D `int32` index vector `indices` of shape
    `cfg.indices_shape`, the scalar `int32` start offset `start`, and the scalar
    `int32` end offset `end`.
  """
  key = jax.random.PRNGKey(seed)
  x = jax.random.normal(key, cfg.src_shape, dtype=cfg.dtype) * 0.1
  indices_np = np.random.default_rng(seed).integers(
      0, cfg.src_rows, size=cfg.indices_shape, dtype=np.int32
  )
  indices = jnp.asarray(indices_np, dtype=jnp.int32)
  start = jnp.int32(cfg.start_offset)
  end = jnp.int32(cfg.end_offset)
  return x, indices, start, end
