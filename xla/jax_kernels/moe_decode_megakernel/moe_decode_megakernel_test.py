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

"""TPU7x numerical parity and HLO tests for VMEM MoE decode megakernel."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from xla.jax_kernels.moe_decode_megakernel import champion
from xla.jax_kernels.moe_decode_megakernel import configs
from xla.jax_kernels.moe_decode_megakernel import reference


class MoeDecodeMegakernelTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("397b_c4_fp8", "qwen35_397b_c4_t4_e64_h4096_i1024_fp8"),
      ("397b_c16_fp8", "qwen35_397b_c16_t16_e64_h4096_i1024_fp8"),
      ("480b_c16_fp8", "coder_480b_c16_t16_e20_h6144_i2560_fp8"),
      ("coder_30b_c16_fp8", "coder_30b_c16_t16_e16_h2048_i768_fp8"),
      ("nvfp4_30b_c16_fp4", "nvfp4_30b_c16_t16_e16_h2048_i768_fp4"),
  )
  def test_megakernel_matches_reference(self, shape_name: str):
    cfg = next(c for c in configs.TARGET_SHAPES if c.name == shape_name)
    x, w1, w2, s1, s2, local_ids, local_w = configs.make_inputs(cfg, seed=101)

    ref = np.asarray(
        jax.jit(reference.reference_moe_decode_local)(
            x, w1, w2, s1, s2, local_ids, local_w
        ).block_until_ready(),
        dtype=np.float32,
    )
    got = np.asarray(
        jax.jit(champion.moe_decode_megakernel)(
            x, w1, w2, s1, s2, local_ids, local_w
        ).block_until_ready(),
        dtype=np.float32,
    )
    self.assertTrue(np.all(np.isfinite(got)))
    rel_l2 = float(
        np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-6)
    )
    self.assertLess(rel_l2, 0.05, f"rel_l2={rel_l2} too high for {shape_name}")

  def test_zero_active_experts_returns_zeros(self):
    cfg = configs.TARGET_SHAPES[3]  # coder_30b_c16
    x, w1, w2, s1, s2, local_ids, local_w = configs.make_inputs(cfg, seed=7)
    empty_ids = jnp.full_like(local_ids, -1)
    empty_w = jnp.zeros_like(local_w)
    got = np.asarray(
        jax.jit(champion.moe_decode_megakernel)(
            x, w1, w2, s1, s2, empty_ids, empty_w
        ).block_until_ready(),
        dtype=np.float32,
    )
    np.testing.assert_array_equal(got, np.zeros_like(got))

  @parameterized.named_parameters(
      ("fp8_tiled", "coder_30b_c16_t16_e16_h2048_i768_fp8", 2, True),
      ("fp4_tiled", "nvfp4_30b_c16_t16_e16_h2048_i768_fp4", 2, True),
      ("fp8_unpadded", "qwen35_397b_c4_t4_e64_h4096_i1024_fp8", 1, False),
  )
  def test_tiled_and_unpadded_paths_match_reference(
      self, shape_name: str, num_i_tiles: int, pad_to_unroll: bool
  ):
    cfg = next(c for c in configs.TARGET_SHAPES if c.name == shape_name)
    x, w1, w2, s1, s2, local_ids, local_w = configs.make_inputs(cfg, seed=55)

    ref = np.asarray(
        jax.jit(reference.reference_moe_decode_local)(
            x, w1, w2, s1, s2, local_ids, local_w
        ).block_until_ready(),
        dtype=np.float32,
    )
    got = np.asarray(
        jax.jit(
            lambda a, b, c, d, e, f, g: champion.moe_decode_megakernel(
                a,
                b,
                c,
                d,
                e,
                f,
                g,
                num_i_tiles=num_i_tiles,
                pad_to_unroll=pad_to_unroll,
            )
        )(x, w1, w2, s1, s2, local_ids, local_w).block_until_ready(),
        dtype=np.float32,
    )
    self.assertTrue(np.all(np.isfinite(got)))
    rel_l2 = float(
        np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-6)
    )
    self.assertLess(rel_l2, 0.05, f"rel_l2={rel_l2} too high")

  def test_hlo_invariants(self):
    cfg = configs.TARGET_SHAPES[1]  # 397b_c16_fp8
    x = jax.ShapeDtypeStruct((cfg.num_tokens, cfg.hidden_size), jnp.bfloat16)
    w1 = jax.ShapeDtypeStruct(
        (cfg.num_local_experts, cfg.hidden_size, 2 * cfg.intermediate_size),
        jnp.float8_e4m3fn,
    )
    w2 = jax.ShapeDtypeStruct(
        (cfg.num_local_experts, cfg.intermediate_size, cfg.hidden_size),
        jnp.float8_e4m3fn,
    )
    s1 = jax.ShapeDtypeStruct(
        (cfg.num_local_experts, 1, 1, 2 * cfg.intermediate_size), jnp.float32
    )
    s2 = jax.ShapeDtypeStruct(
        (cfg.num_local_experts, 1, 1, cfg.hidden_size), jnp.float32
    )
    ids = jax.ShapeDtypeStruct((cfg.num_tokens, cfg.topk), jnp.int32)
    weights = jax.ShapeDtypeStruct((cfg.num_tokens, cfg.topk), jnp.bfloat16)

    stablehlo = jax.jit(champion.moe_decode_megakernel).lower(
        x, w1, w2, s1, s2, ids, weights
    ).as_text()
    self.assertIn("@xla_color_next_input_smem", stablehlo)
    self.assertIn('xla_coloring_hint = "true"', stablehlo)
    self.assertIn("MAXIMAL_FUSE", stablehlo)
    self.assertIn('scoped_vmem_limit_kib = "8192"', stablehlo)
    self.assertIn('buffering_level = "2"', stablehlo)
    self.assertIn('xla_disable_while_loop_copies = "true"', stablehlo)
    self.assertIn('xla_while_loop_async_pipelining_levels = "2"', stablehlo)
    for line in stablehlo.splitlines():
      if "xla_color_" in line:
        self.assertNotIn("operand_layouts", line)
        self.assertNotIn("result_layouts", line)


if __name__ == "__main__":
  absltest.main()
