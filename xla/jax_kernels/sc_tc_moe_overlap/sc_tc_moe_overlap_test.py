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

"""TPU7x parity and HLO metadata tests for chunked SC/TC overlapped EP MoE."""

import re

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental import scheduling_groups as jax_sched
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P
import numpy as np

from xla.jax_kernels.sc_tc_moe_overlap import champion
from xla.jax_kernels.sc_tc_moe_overlap import configs
from xla.jax_kernels.sc_tc_moe_overlap import reference


class ScTcMoeOverlapTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("default_no_sched_group", False, False),
      ("with_sched_group", True, False),
      ("with_sched_group_and_shared_expert", True, True),
  )
  def test_chunked_sc_tc_overlap_matches_unchunked(
      self, use_sched_group: bool, with_shared_expert: bool
  ):
    devices = jax.devices()
    num_devices = len(devices)
    self.assertEqual(num_devices % 2, 0, "Need even device count for SC AR.")
    mesh = Mesh(np.array(devices), ("ep",))

    cfg = configs.TARGET_SHAPES[0]
    global_e = cfg.local_num_experts * num_devices
    x, ids, weights, w1, w2 = configs.make_inputs(cfg, num_devices, seed=7)
    rng = np.random.default_rng(19)
    w_se = jnp.asarray(
        rng.normal(0.0, 0.05, size=(cfg.hidden_size, cfg.hidden_size)),
        dtype=jnp.bfloat16,
    )

    def _run(num_chunks: int, use_sc: bool, sched_grp: bool):
      def _sharded(x_l, ids_l, w_l, w1_l, w2_l, w_se_l):
        se_fn = (
            (lambda xc: (xc @ w_se_l).astype(xc.dtype))
            if with_shared_expert
            else None
        )
        return champion.chunked_sc_tc_overlapped_moe(
            x_l,
            ids_l,
            w_l,
            lambda xc, ic, wc: reference.local_ep_moe_chunk_reference(
                xc,
                ic,
                wc,
                w1_l,
                w2_l,
                cfg.local_num_experts,
                global_e,
                axis_name="ep",
            ),
            axis_name="ep",
            num_chunks=num_chunks,
            shared_expert_fn=se_fn,
            use_sparsecore_ar=use_sc,
            use_sched_group=sched_grp,
        )

      return jax.jit(
          jax.shard_map(
              _sharded,
              mesh=mesh,
              in_specs=(P(), P(), P(), P("ep"), P("ep"), P()),
              out_specs=P(),
              check_vma=False,
          )
      )(x, ids, weights, w1, w2, w_se).block_until_ready()

    ref = np.asarray(
        _run(num_chunks=1, use_sc=False, sched_grp=False), dtype=np.float32
    )
    got = np.asarray(
        _run(
            num_chunks=cfg.num_chunks,
            use_sc=True,
            sched_grp=use_sched_group,
        ),
        dtype=np.float32,
    )
    self.assertTrue(np.all(np.isfinite(got)))
    rel_l2 = float(
        np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-6)
    )
    self.assertLess(rel_l2, 0.02, f"rel_l2={rel_l2} too high")

  def test_hlo_emits_distinct_scheduling_group_ids_and_sparsecore_ar(self):
    devices = jax.devices()
    num_devices = len(devices)
    self.assertEqual(num_devices % 2, 0)
    mesh = Mesh(np.array(devices), ("ep",))

    num_tokens, hidden = 128, 256
    x = jnp.ones((num_tokens, hidden), dtype=jnp.bfloat16)
    ids = jnp.zeros((num_tokens, 2), dtype=jnp.int32)
    weights = jnp.full((num_tokens, 2), 0.5, dtype=jnp.bfloat16)

    def _sharded(x_l, ids_l, w_l):
      return champion.chunked_sc_tc_overlapped_moe(
          x_l,
          ids_l,
          w_l,
          lambda xc, ic, wc: (xc * jnp.bfloat16(0.5)),
          axis_name="ep",
          num_chunks=4,
          use_sparsecore_ar=True,
          use_sched_group=True,
      )

    lowered = jax.jit(
        jax.shard_map(
            _sharded,
            mesh=mesh,
            in_specs=(P(), P(), P()),
            out_specs=P(),
            check_vma=False,
        )
    ).lower(x, ids, weights)
    stablehlo = lowered.as_text()
    self.assertIn('_xla_compute_type = "sparseoffload"', stablehlo)
    group_ids = set(re.findall(r'_scheduling_group_id = "(\d+)"', stablehlo))
    # 4 chunks produce 3 overlapped pairs (c = 1, 2, 3), each with a distinct id.
    self.assertLen(group_ids, 3, f"Expected 3 distinct group ids: {group_ids}")

    # Confirm JAX scheduling_groups emits the mismatched `scheduling_group` key
    # rather than XLA's `_scheduling_group_id` key.
    @jax.jit
    @jax_sched.scheduling_group("g1")
    def _jax_sched_probe(a):
      return a + jnp.bfloat16(1.0)

    probe_text = _jax_sched_probe.lower(x).as_text()
    self.assertIn('scheduling_group = "g1"', probe_text)
    self.assertNotIn("_scheduling_group_id", probe_text)


if __name__ == "__main__":
  absltest.main()
