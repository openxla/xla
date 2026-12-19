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

"""Pure JAX reference oracle for ragged gather over rows in `[start, end)`."""

import jax
import jax.numpy as jnp


def ragged_gather_reference(
    x: jax.Array,
    indices: jax.Array,
    start: jax.Array | int,
    end: jax.Array | int,
) -> jax.Array:
  """Computes the reference oracle for ragged gather over rows in `[start, end)`.

  For each output row index `r` in `[0, out_rows)`, gathers `out[r] =
  x[indices[r]]` when `start <= r < end`, where active `indices[r]` values lie
  in `[0, src_rows)` (clamped to `[0, src_rows - 1]` for safety). In the TPU
  kernel (`champion.py`), output rows outside `[start, end)` (and any `-1`
  sentinel index) are unspecified and may be left unwritten in HBM; this
  reference oracle maps inactive rows to `x[0]` so all indices remain in bounds
  on CPU. Runs on CPU so TPU compiler flags do not rewrite the reference gather.

  Args:
    x: Source activation tensor of shape `(src_rows, *trailing_dims)` with
      floating point or integer element type.
    indices: 1D `int32` row index tensor of shape `(out_rows,)` with values in
      `[0, src_rows)`.
    start: Scalar or 1 element `int32` inclusive start of the active output row
      window.
    end: Scalar or 1 element `int32` exclusive end of the active output row
      window.

  Returns:
    Gathered tensor of shape `(out_rows, *trailing_dims)` and dtype `x.dtype`
    matching `x[indices]` for output rows in `[start, end)`.
  """
  cpu = jax.devices("cpu")[0]
  with jax.default_device(cpu):
    x_cpu = jax.device_put(x, cpu)
    idx_cpu = jax.device_put(jnp.asarray(indices, dtype=jnp.int32), cpu)
    start_idx = jnp.reshape(
        jax.device_put(jnp.asarray(start, dtype=jnp.int32), cpu), ()
    )
    end_idx = jnp.reshape(
        jax.device_put(jnp.asarray(end, dtype=jnp.int32), cpu), ()
    )
    row_ids = jax.lax.iota(jnp.int32, idx_cpu.shape[0])
    in_range = (row_ids >= start_idx) & (row_ids < end_idx)
    # Clamp inactive row indices to 0 so out of window lookups stay in bounds.
    safe_idx = jnp.where(
        in_range,
        jnp.clip(idx_cpu, 0, max(0, x_cpu.shape[0] - 1)),
        0,
    )
    return x_cpu[safe_idx]
