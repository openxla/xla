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

"""Plain JAX Ragged Paged Attention (RPA) prefill kernel package."""

from typing import Any

import jax

from xla.jax_kernels.rpa_prefill import champion
from xla.jax_kernels.rpa_prefill import champion_page_major
from xla.jax_kernels.rpa_prefill import configs
from xla.jax_kernels.rpa_prefill import reference

baseline = reference
PipelinerOptions = champion.PipelinerOptions
kv_cache_format = champion.kv_cache_format
kv_cache_from_5d = champion.kv_cache_from_5d
kv_cache_to_5d = champion.kv_cache_to_5d
make_plan = champion.make_plan
place_kv_cache = champion.place_kv_cache

make_page_major_plan = champion_page_major.make_page_major_plan
ragged_paged_attention_prefill_jax_k = (
    champion_page_major.ragged_paged_attention_prefill_jax_k
)
ragged_paged_attention_prefill = (
    champion_page_major.ragged_paged_attention_prefill
)
rpa_prefill_page_major_jax_k = champion_page_major.rpa_prefill_page_major_jax_k
rpa_prefill_page_major = champion_page_major.rpa_prefill_page_major
rpa_prefill_page_major_schedule = (
    champion_page_major.rpa_prefill_page_major_schedule
)

SHAPES = configs.SHAPES
PrefillCase = configs.PrefillCase
PrefillInputs = configs.PrefillInputs
make_inputs = configs.make_inputs


def rpa_prefill_jax_k(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    schedule: tuple[jax.Array, ...] | None = None,
    *,
    page_major: bool = False,
    **options: Any,
) -> tuple[jax.Array, jax.Array]:
  """Dispatches plain JAX RPA prefill to head major or 5D page major champion."""
  if page_major:
    return champion_page_major.rpa_prefill_page_major_jax_k(
        q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution,
        schedule=schedule, **options,
    )
  return champion.rpa_prefill_jax_k(
      q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution,
      schedule=schedule, **options,
  )


rpa_prefill = rpa_prefill_jax_k


def rpa_prefill_schedule(
    q: jax.Array,
    kv_cache: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    distribution: jax.Array,
    *,
    page_major: bool = False,
    num_kv_heads: int | None = None,
) -> tuple[jax.Array, ...]:
  """Builds cache update schedule tables for head major or 5D page major."""
  if page_major:
    return champion_page_major.rpa_prefill_page_major_schedule(
        q, kv_cache, kv_lens, page_indices, cu_q_lens, distribution,
        num_kv_heads=num_kv_heads,
    )
  return champion.rpa_prefill_schedule(
      q, kv_cache, kv_lens, page_indices, cu_q_lens, distribution
  )


__all__ = [
    "PipelinerOptions",
    "PrefillCase",
    "PrefillInputs",
    "SHAPES",
    "baseline",
    "champion",
    "champion_page_major",
    "configs",
    "kv_cache_format",
    "kv_cache_from_5d",
    "kv_cache_to_5d",
    "make_inputs",
    "make_page_major_plan",
    "make_plan",
    "place_kv_cache",
    "ragged_paged_attention_prefill",
    "ragged_paged_attention_prefill_jax_k",
    "reference",
    "rpa_prefill",
    "rpa_prefill_jax_k",
    "rpa_prefill_page_major",
    "rpa_prefill_page_major_jax_k",
    "rpa_prefill_page_major_schedule",
    "rpa_prefill_schedule",
]
