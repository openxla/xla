/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/array2d.h"
#include "xla/array4d.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/error_spec.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/tests/aot_compatibility/gpu/gpu_aot_test_params.h"
#include "xla/tests/aot_compatibility/test_lib.h"
#include "xla/tests/aot_interception_pjrt_client.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla.pb.h"

namespace xla {
namespace aot_compatibility {
namespace {

using ::testing::ValuesIn;

constexpr absl::string_view kTargetBase = "cudnn_recompile_aot_test";
constexpr int kM = 48;
constexpr int kK = 96;
constexpr int kN = 64;

// The goldens of this target are compiled with another cuDNN version (9.15.0)
// than the ones the test runs with, so loading them has to recompile the cuDNN
// graphs. To dump new ones, build with `--define=use_legacy_cudnn=1`.
class CuDnnRecompileAotTest
    : public AotCompatibilityTest,
      public ::testing::WithParamInterface<AotTestParam> {
 public:
  CuDnnRecompileAotTest() : AotCompatibilityTest(GetParam()) {}

  // Only lets the cuDNN backend claim the GEMM fusions.
  HloModuleConfig CudnnOnlyConfig() {
    HloModuleConfig config = GetModuleConfigForTest();
    DebugOptions& debug_options = config.mutable_debug_options();
    debug_options.set_xla_gpu_autotune_level(0);
    debug_options.set_xla_gpu_cudnn_gemm_fusion_level(2);
    debug_options.clear_xla_config_assigner_backends();
    debug_options.add_xla_config_assigner_backends(autotuner::Backend::CUDNN);
    return config;
  }

  // Multiples of 1/8 in [-1, 1], which are exact in BF16 and TF32 (and so are
  // their products and partial sums in F32).
  static Array2D<float> Pattern(int rows, int cols, int a, int b) {
    Array2D<float> values(rows, cols);
    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j < cols; ++j) {
        values(i, j) = static_cast<float>((i * a + j * b) % 17 - 8) / 8.0f;
      }
    }
    return values;
  }

  static Array2D<float> Dot(const Array2D<float>& lhs,
                            const Array2D<float>& rhs) {
    Array2D<float> result(lhs.height(), rhs.width(), 0.0f);
    for (int i = 0; i < lhs.height(); ++i) {
      for (int j = 0; j < rhs.width(); ++j) {
        for (int k = 0; k < lhs.width(); ++k) {
          result(i, j) += lhs(i, k) * rhs(k, j);
        }
      }
    }
    return result;
  }
};

TEST_P(CuDnnRecompileAotTest, DotF32) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule test
    ENTRY main {
      lhs = f32[32,32] parameter(0)
      rhs = f32[32,32] parameter(1)
      ROOT dot = f32[32,32] dot(lhs, rhs), lhs_contracting_dims={1},
                                           rhs_contracting_dims={0}
    }
  )hlo";
  const Array2D<float> lhs_values = Pattern(32, 32, 17, 13);
  const Array2D<float> rhs_values = Pattern(32, 32, 7, 31);
  Literal lhs = LiteralUtil::CreateR2FromArray2D(lhs_values);
  Literal rhs = LiteralUtil::CreateR2FromArray2D(rhs_values);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo, CudnnOnlyConfig()));
  ASSERT_OK_AND_ASSIGN(Literal result,
                       Execute(std::move(module), {&lhs, &rhs}));
  LiteralTestUtil::ExpectR2NearArray2D<float>(Dot(lhs_values, rhs_values),
                                              result, ErrorSpec{1e-4});
}

TEST_P(CuDnnRecompileAotTest, DotAddRelu) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule test
    ENTRY main {
      lhs = f32[48,96] parameter(0)
      rhs = f32[96,64] parameter(1)
      dot = f32[48,64] dot(lhs, rhs), lhs_contracting_dims={1},
                                      rhs_contracting_dims={0}
      bias = f32[] constant(-0.5)
      bias_bc = f32[48,64] broadcast(bias), dimensions={}
      sum = f32[48,64] add(dot, bias_bc)
      zero = f32[] constant(0)
      zero_bc = f32[48,64] broadcast(zero), dimensions={}
      ROOT relu = f32[48,64] maximum(sum, zero_bc)
    }
  )hlo";
  const Array2D<float> lhs_values = Pattern(kM, kK, 37, 11);
  const Array2D<float> rhs_values = Pattern(kK, kN, 5, 29);
  Array2D<float> expected = Dot(lhs_values, rhs_values);
  for (int i = 0; i < kM; ++i) {
    for (int j = 0; j < kN; ++j) {
      expected(i, j) = std::max(expected(i, j) - 0.5f, 0.0f);
    }
  }
  Literal lhs = LiteralUtil::CreateR2FromArray2D(lhs_values);
  Literal rhs = LiteralUtil::CreateR2FromArray2D(rhs_values);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo, CudnnOnlyConfig()));
  ASSERT_OK_AND_ASSIGN(Literal result,
                       Execute(std::move(module), {&lhs, &rhs}));
  LiteralTestUtil::ExpectR2NearArray2D<float>(expected, result,
                                              ErrorSpec{1e-4});
}

TEST_P(CuDnnRecompileAotTest, DotBF16) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule test
    ENTRY main {
      lhs = f32[48,96] parameter(0)
      rhs = f32[96,64] parameter(1)
      lhs_bf16 = bf16[48,96] convert(lhs)
      rhs_bf16 = bf16[96,64] convert(rhs)
      dot = bf16[48,64] dot(lhs_bf16, rhs_bf16), lhs_contracting_dims={1},
                                                 rhs_contracting_dims={0}
      ROOT result = f32[48,64] convert(dot)
    }
  )hlo";
  const Array2D<float> lhs_values = Pattern(kM, kK, 23, 7);
  const Array2D<float> rhs_values = Pattern(kK, kN, 3, 41);
  Literal lhs = LiteralUtil::CreateR2FromArray2D(lhs_values);
  Literal rhs = LiteralUtil::CreateR2FromArray2D(rhs_values);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo, CudnnOnlyConfig()));
  ASSERT_OK_AND_ASSIGN(Literal result,
                       Execute(std::move(module), {&lhs, &rhs}));
  // The output is rounded to BF16, which has 8 bits of mantissa.
  LiteralTestUtil::ExpectR2NearArray2D<float>(
      Dot(lhs_values, rhs_values), result, ErrorSpec{1.0 / 128, 1.0 / 128});
}

TEST_P(CuDnnRecompileAotTest, Fmha) {
  constexpr int kHeads = 2;
  constexpr int kSeq = 32;
  constexpr int kDim = 64;
  constexpr float kScale = 0.125f;
  constexpr absl::string_view kHlo = R"hlo(
    HloModule test
    ENTRY main {
      q = f32[1,2,32,64] parameter(0)
      k = f32[1,2,32,64] parameter(1)
      v = f32[1,2,32,64] parameter(2)
      q_bf16 = bf16[1,2,32,64] convert(q)
      k_bf16 = bf16[1,2,32,64] convert(k)
      v_bf16 = bf16[1,2,32,64] convert(v)
      fmha = (bf16[1,2,32,64], u8[0]) custom-call(q_bf16, k_bf16, v_bf16), custom_call_target="__cudnn$fmhaSoftmax", operand_layout_constraints={bf16[1,2,32,64]{3,2,1,0}, bf16[1,2,32,64]{3,2,1,0}, bf16[1,2,32,64]{3,2,1,0}}, backend_config={"cudnn_fmha_backend_config":{"fmha_scale":0.125,"bmm1_dot_dimension_numbers":{"lhs_contracting_dimensions":["3"],"rhs_contracting_dimensions":["3"],"lhs_batch_dimensions":["0","1"],"rhs_batch_dimensions":["0","1"]},"bmm2_dot_dimension_numbers":{"lhs_contracting_dimensions":["3"],"rhs_contracting_dimensions":["2"],"lhs_batch_dimensions":["0","1"],"rhs_batch_dimensions":["0","1"]},"intermediate_tensor_shape":{"element_type":"BF16","dimensions":["1","2","32","32"],"layout":{"minor_to_major":["3","2","1","0"]},"is_dynamic_dimension":[false,false,false,false]},"mask_type":"NO_MASK"}}
      out = bf16[1,2,32,64] get-tuple-element(fmha), index=0
      ROOT result = f32[1,2,32,64] convert(out)
    }
  )hlo";
  auto pattern = [&](int a, int b, int c) {
    Array4D<float> values(1, kHeads, kSeq, kDim);
    values.Each([&](absl::Span<const int64_t> index, float* value) {
      *value = static_cast<float>(
                   (index[1] * a + index[2] * b + index[3] * c) % 17 - 8) /
               8.0f;
    });
    return values;
  };
  const Array4D<float> q_values = pattern(3, 37, 11);
  const Array4D<float> k_values = pattern(7, 5, 29);
  const Array4D<float> v_values = pattern(13, 23, 41);
  Array4D<float> expected(1, kHeads, kSeq, kDim, 0.0f);
  for (int h = 0; h < kHeads; ++h) {
    for (int s = 0; s < kSeq; ++s) {
      std::vector<float> weights(kSeq, 0.0f);
      float sum = 0.0f;
      for (int t = 0; t < kSeq; ++t) {
        for (int d = 0; d < kDim; ++d) {
          weights[t] += q_values(0, h, s, d) * k_values(0, h, t, d);
        }
        weights[t] = std::exp(kScale * weights[t]);
        sum += weights[t];
      }
      for (int t = 0; t < kSeq; ++t) {
        for (int d = 0; d < kDim; ++d) {
          expected(0, h, s, d) += weights[t] / sum * v_values(0, h, t, d);
        }
      }
    }
  }
  Literal q = LiteralUtil::CreateR4FromArray4D(q_values);
  Literal k = LiteralUtil::CreateR4FromArray4D(k_values);
  Literal v = LiteralUtil::CreateR4FromArray4D(v_values);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo, CudnnOnlyConfig()));
  ASSERT_OK_AND_ASSIGN(Literal result,
                       Execute(std::move(module), {&q, &k, &v}));
  LiteralTestUtil::ExpectR4NearArray4D<float>(expected, result,
                                              ErrorSpec{1.0 / 32, 1.0 / 32});
}

// A fresh compilation uses the current cuDNN, so it can't match the goldens.
// We only keep this suite to dump new goldens.
std::vector<AotTestParam> UpdateGoldenParams() {
  std::vector<AotTestParam> params =
      GpuGoldenFileVerificationParams(kTargetBase);
  if (params.empty() || params.front().mode != AOTTestMode::kUpdateGolden) {
    return {};
  }
  return params;
}

INSTANTIATE_TEST_SUITE_P(BackwardsCompatibility, CuDnnRecompileAotTest,
                         ValuesIn(GpuBackwardsCompatibilityParams(kTargetBase)),
                         AotTestParamName);
INSTANTIATE_TEST_SUITE_P(GoldenFileVerification, CuDnnRecompileAotTest,
                         ValuesIn(UpdateGoldenParams()), AotTestParamName);

}  // namespace
}  // namespace aot_compatibility
}  // namespace xla
