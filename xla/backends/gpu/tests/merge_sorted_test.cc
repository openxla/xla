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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "Eigen/Core"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/types.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

class MergeSortedTest : public HloInterpreterReferenceMixin<HloTestBase> {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        HloInterpreterReferenceMixin<HloTestBase>::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_enable_merge_sorted_emitter(true);
    return debug_options;
  }

  void RunAndVerifyMerge(const std::string& hlo,
                         absl::Span<const Literal* const> args,
                         const std::optional<ErrorSpec>& error = std::nullopt) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    EXPECT_TRUE(RunAndCompare(std::move(module), args, error));
  }
};

std::string MakeFloatMergeHlo(int64_t n, int64_t m,
                              const std::string& batch_prefix = "",
                              int64_t dimension = 0,
                              const std::string& dtype = "f32") {
  int64_t total = n + m;
  std::string lhs_shape = absl::StrFormat("%s[%s%d]", dtype, batch_prefix, n);
  std::string rhs_shape = absl::StrFormat("%s[%s%d]", dtype, batch_prefix, m);
  std::string out_k = absl::StrFormat("%s[%s%d]", dtype, batch_prefix, total);
  std::string out_i = absl::StrFormat("s32[%s%d]", batch_prefix, total);
  return absl::StrFormat(
      R"hlo(
HloModule merge_sorted_test

%%compare {
  p0 = %s[] parameter(0)
  p1 = %s[] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  zero = %s[] constant(0.0)
  nan_val = %s[] constant(nan)
  p0_eq_z = pred[] compare(p0, zero), direction=EQ
  p0_z = %s[] select(p0_eq_z, zero, p0)
  p0_ne = pred[] compare(p0, p0), direction=NE
  p0_c = %s[] select(p0_ne, nan_val, p0_z)
  p1_eq_z = pred[] compare(p1, zero), direction=EQ
  p1_z = %s[] select(p1_eq_z, zero, p1)
  p1_ne = pred[] compare(p1, p1), direction=NE
  p1_c = %s[] select(p1_ne, nan_val, p1_z)
  ROOT lt = pred[] compare(p0_c, p1_c), direction=LT, type=TOTALORDER
}

%%xla.merge_sorted.impl {
  a = %s parameter(0)
  b = %s parameter(1)
  cat = %s concatenate(a, b), dimensions={%d}
  idx = %s iota(), iota_dimension=%d
  ROOT sorted = (%s, %s) sort(cat, idx), dimensions={%d}, is_stable=true, to_apply=%%compare
}

ENTRY main {
  a = %s parameter(0)
  b = %s parameter(1)
  ROOT call = (%s, %s) call(a, b), to_apply=%%xla.merge_sorted.impl, is_composite=true,
    frontend_attributes={composite.attributes="{dimension = %d : i64}",composite.name="xla.merge_sorted",composite.version="0"}
}
)hlo",
      dtype, dtype, dtype, dtype, dtype, dtype, dtype, dtype, lhs_shape,
      rhs_shape, out_k, dimension, out_i, dimension, out_k, out_i, dimension,
      lhs_shape, rhs_shape, out_k, out_i, dimension);
}

std::string MakeIntMergeHlo(int64_t n, int64_t m, const std::string& dtype) {
  int64_t total = n + m;
  return absl::StrFormat(
      R"hlo(
HloModule merge_sorted_%s

%%compare {
  p0 = %s[] parameter(0)
  p1 = %s[] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  ROOT lt = pred[] compare(p0, p1), direction=LT
}

%%xla.merge_sorted.impl {
  a = %s[%d] parameter(0)
  b = %s[%d] parameter(1)
  cat = %s[%d] concatenate(a, b), dimensions={0}
  idx = s32[%d] iota(), iota_dimension=0
  ROOT sorted = (%s[%d], s32[%d]) sort(cat, idx), dimensions={0}, is_stable=true, to_apply=%%compare
}

ENTRY main {
  a = %s[%d] parameter(0)
  b = %s[%d] parameter(1)
  ROOT call = (%s[%d], s32[%d]) call(a, b), to_apply=%%xla.merge_sorted.impl, is_composite=true,
    frontend_attributes={composite.attributes="{dimension = 0 : i64}",composite.name="xla.merge_sorted",composite.version="0"}
}
)hlo",
      dtype, dtype, dtype, dtype, n, dtype, m, dtype, total, total, dtype,
      total, total, dtype, n, dtype, m, dtype, total, total);
}

template <typename T>
void VerifyHostStableMerge(absl::Span<const T> a, absl::Span<const T> b,
                           absl::Span<const T> got_keys,
                           absl::Span<const int32_t> got_perm) {
  const size_t total = a.size() + b.size();
  ASSERT_EQ(got_keys.size(), total);
  ASSERT_EQ(got_perm.size(), total);

  std::vector<T> concat;
  concat.reserve(total);
  concat.insert(concat.end(), a.begin(), a.end());
  concat.insert(concat.end(), b.begin(), b.end());

  std::vector<int32_t> expected_perm(total);
  std::iota(expected_perm.begin(), expected_perm.end(), 0);
  absl::c_stable_sort(expected_perm, [&](int32_t i, int32_t j) {
    T x = concat[i];
    T y = concat[j];
    if constexpr (std::is_floating_point_v<T>) {
      if (std::isnan(x)) {
        return false;
      }
      if (std::isnan(y)) {
        return true;
      }
    }
    return x < y;
  });

  EXPECT_EQ(got_perm, absl::MakeConstSpan(expected_perm));
  for (size_t i = 0; i < total; ++i) {
    if constexpr (std::is_same_v<T, float>) {
      EXPECT_EQ(absl::bit_cast<uint32_t>(got_keys[i]),
                absl::bit_cast<uint32_t>(concat[expected_perm[i]]))
          << "Bit mismatch at index " << i;
    } else if constexpr (std::is_same_v<T, double>) {
      EXPECT_EQ(absl::bit_cast<uint64_t>(got_keys[i]),
                absl::bit_cast<uint64_t>(concat[expected_perm[i]]))
          << "Bit mismatch at index " << i;
    } else {
      EXPECT_EQ(got_keys[i], concat[expected_perm[i]])
          << "Mismatch at index " << i;
    }
  }
}

TEST_F(MergeSortedTest, Float32SpecialValuesAndBitPreservation) {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> av = {-inf, -1.0f, 0.0f, -0.0f, 0.0f,
                           2.0f, inf,   inf,  qnan,  -qnan};
  std::vector<float> bv = {-inf, -2.0f, -0.0f, 0.0f, 2.0f, inf, -qnan, qnan};
  Literal a = LiteralUtil::CreateR1<float>(av);
  Literal b = LiteralUtil::CreateR1<float>(bv);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod_for_exec,
                       ParseAndReturnVerifiedModule(MakeFloatMergeHlo(10, 8)));
  ASSERT_OK_AND_ASSIGN(Literal result,
                       Execute(std::move(mod_for_exec), {&a, &b}));

  auto gpu_parts = result.DecomposeTuple();
  ASSERT_EQ(gpu_parts.size(), 2);

  const std::vector<int32_t> expected_perm = {0, 10, 11, 1, 2,  3, 4, 12, 13,
                                              5, 14, 6,  7, 15, 8, 9, 16, 17};
  EXPECT_EQ(gpu_parts[1].data<int32_t>(), absl::MakeConstSpan(expected_perm));
  VerifyHostStableMerge<float>(av, bv, gpu_parts[0].data<float>(),
                               gpu_parts[1].data<int32_t>());
}

TEST_F(MergeSortedTest, MultiTileSpecialValuesAndDisjointNaNs) {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  // Multi-tile interleaved merge with -0.0/+0.0/±inf/±NaN.
  {
    std::vector<float> av(1500), bv(1500);
    for (int i = 0; i < 1500; ++i) {
      if (i < 10) {
        av[i] = -inf;
        bv[i] = -inf;
      } else if (i < 600) {
        av[i] = static_cast<float>(i - 600);
        bv[i] = static_cast<float>(i - 605);
      } else if (i < 700) {
        av[i] = (i % 2 == 0) ? -0.0f : 0.0f;
        bv[i] = (i % 2 == 0) ? 0.0f : -0.0f;
      } else if (i < 1480) {
        av[i] = static_cast<float>(i - 699);
        bv[i] = static_cast<float>(i - 695);
      } else if (i < 1490) {
        av[i] = inf;
        bv[i] = inf;
      } else {
        av[i] = (i % 2 == 0) ? qnan : -qnan;
        bv[i] = (i % 2 == 0) ? -qnan : qnan;
      }
    }
    Literal a = LiteralUtil::CreateR1<float>(av);
    Literal b = LiteralUtil::CreateR1<float>(bv);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> mod,
        ParseAndReturnVerifiedModule(MakeFloatMergeHlo(1500, 1500)));
    ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(mod), {&a, &b}));
    auto parts = result.DecomposeTuple();
    ASSERT_EQ(parts.size(), 2);
    VerifyHostStableMerge<float>(av, bv, parts[0].data<float>(),
                                 parts[1].data<int32_t>());
  }

  // Disjoint fast path with NaNs vs finite values (right-first and left-first).
  {
    std::vector<float> finite_vals(1200);
    std::vector<float> nan_vals(1200);
    for (int i = 0; i < 1200; ++i) {
      finite_vals[i] = static_cast<float>(i);
      nan_vals[i] = (i % 2 == 0) ? qnan : -qnan;
    }
    Literal a = LiteralUtil::CreateR1<float>(finite_vals);
    Literal b = LiteralUtil::CreateR1<float>(nan_vals);
    std::string hlo = MakeFloatMergeHlo(1200, 1200);

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod1,
                         ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(Literal r1, Execute(std::move(mod1), {&a, &b}));
    auto p1 = r1.DecomposeTuple();
    VerifyHostStableMerge<float>(finite_vals, nan_vals, p1[0].data<float>(),
                                 p1[1].data<int32_t>());

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod2,
                         ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(Literal r2, Execute(std::move(mod2), {&b, &a}));
    auto p2 = r2.DecomposeTuple();
    VerifyHostStableMerge<float>(nan_vals, finite_vals, p2[0].data<float>(),
                                 p2[1].data<int32_t>());
  }
}

TEST_F(MergeSortedTest, DisjointAndInterleavedBoundarySizes) {
  std::mt19937 rng(42);
  for (auto [n, m] : std::vector<std::pair<int64_t, int64_t>>{{1, 1},
                                                              {1, 511},
                                                              {255, 256},
                                                              {256, 257},
                                                              {512, 512},
                                                              {513, 512},
                                                              {1023, 1},
                                                              {1024, 1024},
                                                              {2048, 2048},
                                                              {5000, 5000}}) {
    std::vector<float> av(n), bv(m);
    std::uniform_int_distribution<int> dist(-50, 50);
    for (float& x : av) {
      x = static_cast<float>(dist(rng));
    }
    for (float& x : bv) {
      x = static_cast<float>(dist(rng));
    }
    absl::c_sort(av);
    absl::c_sort(bv);
    Literal a = LiteralUtil::CreateR1<float>(av);
    Literal b = LiteralUtil::CreateR1<float>(bv);
    RunAndVerifyMerge(MakeFloatMergeHlo(n, m), {&a, &b});
  }

  // Disjoint left-first and right-first (multi-tile > 1024).
  {
    std::vector<float> av(1500), bv(1500);
    for (int i = 0; i < 1500; ++i) {
      av[i] = static_cast<float>(i);
      bv[i] = static_cast<float>(2000 + i);
    }
    Literal a = LiteralUtil::CreateR1<float>(av);
    Literal b = LiteralUtil::CreateR1<float>(bv);
    std::string hlo = MakeFloatMergeHlo(1500, 1500);
    RunAndVerifyMerge(hlo, {&a, &b});
    RunAndVerifyMerge(hlo, {&b, &a});
  }
}

TEST_F(MergeSortedTest, Float16AndBfloat16AndFloat64) {
  std::vector<Eigen::half> ah(600), bh(700);
  std::vector<bfloat16> ab(600), bb(700);
  std::vector<double> ad(600), bd(700);
  for (int i = 0; i < 600; ++i) {
    float v = static_cast<float>((i / 3) - 100);
    ah[i] = Eigen::half(v);
    ab[i] = bfloat16(v);
    ad[i] = static_cast<double>(v);
  }
  for (int i = 0; i < 700; ++i) {
    float v = static_cast<float>((i / 4) - 90);
    bh[i] = Eigen::half(v);
    bb[i] = bfloat16(v);
    bd[i] = static_cast<double>(v);
  }
  {
    Literal a = LiteralUtil::CreateR1<Eigen::half>(ah);
    Literal b = LiteralUtil::CreateR1<Eigen::half>(bh);
    RunAndVerifyMerge(MakeFloatMergeHlo(600, 700, "", 0, "f16"), {&a, &b});
  }
  {
    Literal a = LiteralUtil::CreateR1<bfloat16>(ab);
    Literal b = LiteralUtil::CreateR1<bfloat16>(bb);
    RunAndVerifyMerge(MakeFloatMergeHlo(600, 700, "", 0, "bf16"), {&a, &b});
  }
  {
    Literal a = LiteralUtil::CreateR1<double>(ad);
    Literal b = LiteralUtil::CreateR1<double>(bd);
    RunAndVerifyMerge(MakeFloatMergeHlo(600, 700, "", 0, "f64"), {&a, &b});
  }
}

TEST_F(MergeSortedTest, AllSupportedIntegerTypes) {
  {
    std::vector<int8_t> av = {-128, -5, 0, 0, 7, 127};
    std::vector<int8_t> bv = {-128, -50, -5, 0, 127};
    Literal a = LiteralUtil::CreateR1<int8_t>(av);
    Literal b = LiteralUtil::CreateR1<int8_t>(bv);
    RunAndVerifyMerge(MakeIntMergeHlo(av.size(), bv.size(), "s8"), {&a, &b});
  }
  {
    std::vector<uint8_t> av = {0, 10, 10, 128, 255};
    std::vector<uint8_t> bv = {5, 10, 128, 254};
    Literal a = LiteralUtil::CreateR1<uint8_t>(av);
    Literal b = LiteralUtil::CreateR1<uint8_t>(bv);
    RunAndVerifyMerge(MakeIntMergeHlo(av.size(), bv.size(), "u8"), {&a, &b});
  }
  {
    std::vector<int16_t> av = {-32768, -5, 0, 0, 7, 32767};
    std::vector<int16_t> bv = {-32768, -50, -5, 0, 32767};
    Literal a = LiteralUtil::CreateR1<int16_t>(av);
    Literal b = LiteralUtil::CreateR1<int16_t>(bv);
    RunAndVerifyMerge(MakeIntMergeHlo(av.size(), bv.size(), "s16"), {&a, &b});
  }
  {
    std::vector<uint16_t> av = {0, 10, 10, 0x8000, 0xFFFF};
    std::vector<uint16_t> bv = {5, 10, 0x8000, 0xFFFE};
    Literal a = LiteralUtil::CreateR1<uint16_t>(av);
    Literal b = LiteralUtil::CreateR1<uint16_t>(bv);
    RunAndVerifyMerge(MakeIntMergeHlo(av.size(), bv.size(), "u16"), {&a, &b});
  }
  {
    std::vector<int32_t> av = {-100, -5, 0, 0, 7, 100};
    std::vector<int32_t> bv = {-50, -5, 0, 8, 100};
    Literal a = LiteralUtil::CreateR1<int32_t>(av);
    Literal b = LiteralUtil::CreateR1<int32_t>(bv);
    RunAndVerifyMerge(MakeIntMergeHlo(av.size(), bv.size(), "s32"), {&a, &b});
  }
  {
    std::vector<uint32_t> av = {0u, 10u, 10u, 0x80000000u, 0xFFFFFFFFu};
    std::vector<uint32_t> bv = {5u, 10u, 0x80000000u, 0xFFFFFFFEu};
    Literal a = LiteralUtil::CreateR1<uint32_t>(av);
    Literal b = LiteralUtil::CreateR1<uint32_t>(bv);
    RunAndVerifyMerge(MakeIntMergeHlo(av.size(), bv.size(), "u32"), {&a, &b});
  }
  {
    std::vector<int64_t> av = {std::numeric_limits<int64_t>::min(), -5, 0, 0,
                               std::numeric_limits<int64_t>::max()};
    std::vector<int64_t> bv = {std::numeric_limits<int64_t>::min(), -10, 0, 42,
                               std::numeric_limits<int64_t>::max()};
    Literal a = LiteralUtil::CreateR1<int64_t>(av);
    Literal b = LiteralUtil::CreateR1<int64_t>(bv);
    RunAndVerifyMerge(MakeIntMergeHlo(av.size(), bv.size(), "s64"), {&a, &b});
  }
  {
    std::vector<uint64_t> av = {0ULL, 10ULL, 1ULL << 63,
                                std::numeric_limits<uint64_t>::max()};
    std::vector<uint64_t> bv = {5ULL, 10ULL, 1ULL << 63,
                                std::numeric_limits<uint64_t>::max() - 1};
    Literal a = LiteralUtil::CreateR1<uint64_t>(av);
    Literal b = LiteralUtil::CreateR1<uint64_t>(bv);
    RunAndVerifyMerge(MakeIntMergeHlo(av.size(), bv.size(), "u64"), {&a, &b});
  }
}

TEST_F(MergeSortedTest, Batched2DAnd3DMerge) {
  {
    constexpr int64_t kBatch = 8;
    constexpr int64_t kN = 1500;
    constexpr int64_t kM = 1700;
    std::mt19937 rng(123);
    std::uniform_int_distribution<int> dist(-100, 100);
    std::vector<float> av(kBatch * kN), bv(kBatch * kM);
    for (int64_t r = 0; r < kBatch; ++r) {
      for (int64_t i = 0; i < kN; ++i) {
        av[r * kN + i] = static_cast<float>(dist(rng));
      }
      for (int64_t i = 0; i < kM; ++i) {
        bv[r * kM + i] = static_cast<float>(dist(rng));
      }
      std::sort(av.begin() + r * kN, av.begin() + (r + 1) * kN);
      std::sort(bv.begin() + r * kM, bv.begin() + (r + 1) * kM);
    }
    ASSERT_OK_AND_ASSIGN(
        Literal a, LiteralUtil::CreateR1<float>(av).Reshape({kBatch, kN}));
    ASSERT_OK_AND_ASSIGN(
        Literal b, LiteralUtil::CreateR1<float>(bv).Reshape({kBatch, kM}));
    RunAndVerifyMerge(MakeFloatMergeHlo(kN, kM, "8,", /*dimension=*/1),
                      {&a, &b});
  }

  // 3D batch tests multi-dimension batch coordinate delinearization.
  {
    constexpr int64_t kD0 = 3;
    constexpr int64_t kD1 = 4;
    constexpr int64_t kN = 300;
    constexpr int64_t kM = 350;
    std::mt19937 rng(321);
    std::uniform_int_distribution<int> dist(-50, 50);
    std::vector<float> av(kD0 * kD1 * kN), bv(kD0 * kD1 * kM);
    for (int64_t r = 0; r < kD0 * kD1; ++r) {
      for (int64_t i = 0; i < kN; ++i) {
        av[r * kN + i] = static_cast<float>(dist(rng));
      }
      for (int64_t i = 0; i < kM; ++i) {
        bv[r * kM + i] = static_cast<float>(dist(rng));
      }
      std::sort(av.begin() + r * kN, av.begin() + (r + 1) * kN);
      std::sort(bv.begin() + r * kM, bv.begin() + (r + 1) * kM);
    }
    ASSERT_OK_AND_ASSIGN(
        Literal a, LiteralUtil::CreateR1<float>(av).Reshape({kD0, kD1, kN}));
    ASSERT_OK_AND_ASSIGN(
        Literal b, LiteralUtil::CreateR1<float>(bv).Reshape({kD0, kD1, kM}));
    RunAndVerifyMerge(MakeFloatMergeHlo(kN, kM, "3,4,", /*dimension=*/2),
                      {&a, &b});
  }
}

TEST_F(MergeSortedTest, GridStrideBatchLoopOverMaxGridY) {
  // Exceeds kMaxGridY (65535) to exercise the batch grid-stride loop and
  // multi-iteration shared memory reuse.
  constexpr int64_t kBatch = 65540;
  constexpr int64_t kN = 2;
  constexpr int64_t kM = 2;
  std::vector<float> av(kBatch * kN), bv(kBatch * kM);
  for (int64_t r = 0; r < kBatch; ++r) {
    float base = static_cast<float>(r % 17);
    av[r * kN] = base;
    av[r * kN + 1] = base + 2.0f;
    bv[r * kM] = base + 1.0f;
    bv[r * kM + 1] = base + 2.0f;
  }
  ASSERT_OK_AND_ASSIGN(Literal a,
                       LiteralUtil::CreateR1<float>(av).Reshape({kBatch, kN}));
  ASSERT_OK_AND_ASSIGN(Literal b,
                       LiteralUtil::CreateR1<float>(bv).Reshape({kBatch, kM}));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
                       ParseAndReturnVerifiedModule(MakeFloatMergeHlo(
                           kN, kM, "65540,", /*dimension=*/1)));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(mod), {&a, &b}));
  auto parts = result.DecomposeTuple();
  ASSERT_EQ(parts.size(), 2);
  auto keys = parts[0].data<float>();
  auto perm = parts[1].data<int32_t>();
  ASSERT_EQ(keys.size(), static_cast<size_t>(kBatch * (kN + kM)));
  ASSERT_EQ(perm.size(), static_cast<size_t>(kBatch * (kN + kM)));
  for (int64_t r : {int64_t{0}, int64_t{1}, int64_t{65534}, int64_t{65535},
                    int64_t{65536}, kBatch - 1}) {
    float base = static_cast<float>(r % 17);
    size_t off = static_cast<size_t>(r * 4);
    EXPECT_EQ(keys[off + 0], base);
    EXPECT_EQ(keys[off + 1], base + 1.0f);
    EXPECT_EQ(keys[off + 2], base + 2.0f);
    EXPECT_EQ(keys[off + 3], base + 2.0f);
    EXPECT_EQ(perm[off + 0], 0);
    EXPECT_EQ(perm[off + 1], 2);
    EXPECT_EQ(perm[off + 2], 1);
    EXPECT_EQ(perm[off + 3], 3);
  }
}

TEST_F(MergeSortedTest, LargeTileTiersAndFloat64MaxTile) {
  // Exercises total > 32768 (tile_size = 512).
  {
    constexpr int64_t kN = 20000;
    constexpr int64_t kM = 20000;
    std::mt19937 rng(77);
    std::uniform_int_distribution<int> dist(-500, 500);
    std::vector<float> av(kN), bv(kM);
    for (float& x : av) {
      x = static_cast<float>(dist(rng));
    }
    for (float& x : bv) {
      x = static_cast<float>(dist(rng));
    }
    absl::c_sort(av);
    absl::c_sort(bv);
    Literal a = LiteralUtil::CreateR1<float>(av);
    Literal b = LiteralUtil::CreateR1<float>(bv);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> mod,
        ParseAndReturnVerifiedModule(MakeFloatMergeHlo(kN, kM)));
    ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(mod), {&a, &b}));
    auto parts = result.DecomposeTuple();
    ASSERT_EQ(parts.size(), 2);
    VerifyHostStableMerge<float>(av, bv, parts[0].data<float>(),
                                 parts[1].data<int32_t>());
  }

  // Exercises total > 262144 (tile_size = 1024) with f64 (peak 20,488 B SMEM).
  {
    constexpr int64_t kN = 140000;
    constexpr int64_t kM = 140000;
    std::mt19937 rng(88);
    std::uniform_int_distribution<int> dist(-1000, 1000);
    std::vector<double> av(kN), bv(kM);
    for (double& x : av) {
      x = static_cast<double>(dist(rng));
    }
    for (double& x : bv) {
      x = static_cast<double>(dist(rng));
    }
    absl::c_sort(av);
    absl::c_sort(bv);
    Literal a = LiteralUtil::CreateR1<double>(av);
    Literal b = LiteralUtil::CreateR1<double>(bv);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> mod,
        ParseAndReturnVerifiedModule(MakeFloatMergeHlo(kN, kM, "", 0, "f64")));
    ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(mod), {&a, &b}));
    auto parts = result.DecomposeTuple();
    ASSERT_EQ(parts.size(), 2);
    VerifyHostStableMerge<double>(av, bv, parts[0].data<double>(),
                                  parts[1].data<int32_t>());
  }
}

TEST_F(MergeSortedTest, NonMinorDimensionTranspose) {
  const std::string hlo = R"hlo(
HloModule merge_sorted_non_minor

%compare {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  ROOT lt = pred[] compare(p0, p1), direction=LT, type=TOTALORDER
}

%xla.merge_sorted.impl {
  a = f32[3,4] parameter(0)
  b = f32[5,4] parameter(1)
  cat = f32[8,4] concatenate(a, b), dimensions={0}
  idx = s32[8,4] iota(), iota_dimension=0
  ROOT sorted = (f32[8,4], s32[8,4]) sort(cat, idx), dimensions={0}, is_stable=true, to_apply=%compare
}

ENTRY main {
  a = f32[3,4] parameter(0)
  b = f32[5,4] parameter(1)
  ROOT call = (f32[8,4], s32[8,4]) call(a, b), to_apply=%xla.merge_sorted.impl, is_composite=true,
    frontend_attributes={composite.attributes="{dimension = 0 : i64}",composite.name="xla.merge_sorted",composite.version="0"}
}
)hlo";
  Literal a = LiteralUtil::CreateR2<float>({{1.0f, 10.0f, -5.0f, 0.0f},
                                            {3.0f, 10.0f, 0.0f, 0.0f},
                                            {7.0f, 20.0f, 5.0f, 1.0f}});
  Literal b = LiteralUtil::CreateR2<float>({{0.0f, 5.0f, -6.0f, -1.0f},
                                            {3.0f, 10.0f, 0.0f, 0.0f},
                                            {4.0f, 15.0f, 1.0f, 0.0f},
                                            {7.0f, 25.0f, 5.0f, 2.0f},
                                            {9.0f, 30.0f, 6.0f, 3.0f}});
  RunAndVerifyMerge(hlo, {&a, &b});
}

TEST_F(MergeSortedTest, SelfMergeSameBuffer) {
  const std::string hlo = R"hlo(
HloModule merge_sorted_self

%compare {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  ROOT lt = pred[] compare(p0, p1), direction=LT, type=TOTALORDER
}

%xla.merge_sorted.impl {
  a = f32[1500] parameter(0)
  b = f32[1500] parameter(1)
  cat = f32[3000] concatenate(a, b), dimensions={0}
  idx = s32[3000] iota(), iota_dimension=0
  ROOT sorted = (f32[3000], s32[3000]) sort(cat, idx), dimensions={0}, is_stable=true, to_apply=%compare
}

ENTRY main {
  a = f32[1500] parameter(0)
  ROOT call = (f32[3000], s32[3000]) call(a, a), to_apply=%xla.merge_sorted.impl, is_composite=true,
    frontend_attributes={composite.attributes="{dimension = 0 : i64}",composite.name="xla.merge_sorted",composite.version="0"}
}
)hlo";
  std::vector<float> av(1500);
  for (int i = 0; i < 1500; ++i) {
    av[i] = static_cast<float>(i / 3);
  }
  Literal a = LiteralUtil::CreateR1<float>(av);
  RunAndVerifyMerge(hlo, {&a});
}

TEST_F(MergeSortedTest, AsymmetricOneElementMultiTile) {
  // Regression test for min(n, m) == 1 across multiple tiles (global_steps=1).
  for (auto [n, m] : std::vector<std::pair<int64_t, int64_t>>{
           {1, 1024}, {1024, 1}, {1, 5000}, {5000, 1}}) {
    std::vector<float> av(n), bv(m);
    if (n == 1) {
      av[0] = 500.0f;
      for (int64_t i = 0; i < m; ++i) {
        bv[i] = static_cast<float>(i);
      }
    } else {
      for (int64_t i = 0; i < n; ++i) {
        av[i] = static_cast<float>(i);
      }
      bv[0] = 500.0f;
    }
    Literal a = LiteralUtil::CreateR1<float>(av);
    Literal b = LiteralUtil::CreateR1<float>(bv);
    RunAndVerifyMerge(MakeFloatMergeHlo(n, m), {&a, &b});
  }
}

TEST_F(MergeSortedTest, WhileLoopCommandBufferExecution) {
  const std::string hlo = R"hlo(
HloModule merge_sorted_while

%compare {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  ROOT lt = pred[] compare(p0, p1), direction=LT, type=TOTALORDER
}

%xla.merge_sorted.impl {
  a = f32[2048] parameter(0)
  b = f32[2048] parameter(1)
  cat = f32[4096] concatenate(a, b), dimensions={0}
  idx = s32[4096] iota(), iota_dimension=0
  ROOT sorted = (f32[4096], s32[4096]) sort(cat, idx), dimensions={0}, is_stable=true, to_apply=%compare
}

%cond {
  state = (s32[], f32[2048], f32[2048], f32[4096], s32[4096]) parameter(0)
  i = s32[] get-tuple-element(state), index=0
  limit = s32[] constant(8)
  ROOT lt = pred[] compare(i, limit), direction=LT
}

%body {
  state = (s32[], f32[2048], f32[2048], f32[4096], s32[4096]) parameter(0)
  i = s32[] get-tuple-element(state), index=0
  a = f32[2048] get-tuple-element(state), index=1
  b = f32[2048] get-tuple-element(state), index=2
  merged = (f32[4096], s32[4096]) call(a, b), to_apply=%xla.merge_sorted.impl, is_composite=true,
    frontend_attributes={composite.attributes="{dimension = 0 : i64}",composite.name="xla.merge_sorted",composite.version="0"}
  mk = f32[4096] get-tuple-element(merged), index=0
  mi = s32[4096] get-tuple-element(merged), index=1
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  // Keep inputs sorted across iterations by shifting by +1.0.
  one_f = f32[] constant(1.0)
  one_b = f32[2048] broadcast(one_f), dimensions={}
  next_a = f32[2048] add(a, one_b)
  ROOT next_state = (s32[], f32[2048], f32[2048], f32[4096], s32[4096]) tuple(next_i, next_a, b, mk, mi)
}

ENTRY main {
  a = f32[2048] parameter(0)
  b = f32[2048] parameter(1)
  zero = s32[] constant(0)
  init_k = f32[4096] broadcast(f32[] constant(0.0)), dimensions={}
  init_i = s32[4096] broadcast(s32[] constant(0)), dimensions={}
  init = (s32[], f32[2048], f32[2048], f32[4096], s32[4096]) tuple(zero, a, b, init_k, init_i)
  loop = (s32[], f32[2048], f32[2048], f32[4096], s32[4096]) while(init), condition=%cond, body=%body
  out_k = f32[4096] get-tuple-element(loop), index=3
  out_i = s32[4096] get-tuple-element(loop), index=4
  ROOT res = (f32[4096], s32[4096]) tuple(out_k, out_i)
}
)hlo";
  HloModuleConfig config;
  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.clear_xla_gpu_enable_command_buffer();
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::WHILE);
  debug_options.set_xla_gpu_graph_min_graph_size(1);
  config.set_debug_options(debug_options);

  std::vector<float> av(2048), bv(2048);
  for (int i = 0; i < 2048; ++i) {
    av[i] = static_cast<float>(i * 2);
    bv[i] = static_cast<float>(i * 2 + 1);
  }
  Literal a = LiteralUtil::CreateR1<float>(av);
  Literal b = LiteralUtil::CreateR1<float>(bv);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo, config));
  EXPECT_TRUE(RunAndCompare(std::move(module), {&a, &b}, std::nullopt));
}

TEST_F(MergeSortedTest, UnsortedInputsAreMemorySafe) {
  std::mt19937 rng(999);
  std::uniform_real_distribution<float> dist(-1000.0f, 1000.0f);
  std::vector<float> av(4096), bv(4096);
  for (float& x : av) {
    x = dist(rng);
  }
  for (float& x : bv) {
    x = dist(rng);
  }
  // Force overlapping endpoints (b[0] < a[n-1] and b[m-1] >= a[0]) so the
  // kernel takes the CTA Merge Path branch rather than the disjoint fast path.
  av.front() = -500.0f;
  av.back() = 500.0f;
  bv.front() = -400.0f;
  bv.back() = 400.0f;

  Literal a = LiteralUtil::CreateR1<float>(av);
  Literal b = LiteralUtil::CreateR1<float>(bv);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> mod,
      ParseAndReturnVerifiedModule(MakeFloatMergeHlo(4096, 4096)));
  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(mod), {&a, &b}));
  auto parts = result.DecomposeTuple();
  ASSERT_EQ(parts.size(), 2);
  EXPECT_EQ(parts[0].element_count(), 8192);
  auto perm = parts[1].data<int32_t>();
  ASSERT_EQ(perm.size(), 8192);
  for (int32_t idx : perm) {
    EXPECT_GE(idx, 0);
    EXPECT_LT(idx, 8192);
  }
}

TEST_F(MergeSortedTest, LowersToCustomCallWithoutFallbackSort) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> mod,
      ParseAndReturnVerifiedModule(MakeFloatMergeHlo(2048, 2048)));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> exec,
      test_runner().CreateExecutable(std::move(mod), /*run_hlo_passes=*/true));
  ASSERT_OK_AND_ASSIGN(const HloModule* compiled,
                       test_runner().HloModuleFromWrapped(exec.get()));
  bool saw_merge_custom_call = false;
  bool saw_sort = false;
  for (const HloComputation* comp : compiled->computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      if (inst->opcode() == HloOpcode::kCustomCall &&
          inst->custom_call_target() == "__gpu$MergeSorted") {
        saw_merge_custom_call = true;
      }
      if (inst->opcode() == HloOpcode::kSort) {
        saw_sort = true;
      }
    }
  }
  EXPECT_TRUE(saw_merge_custom_call);
  EXPECT_FALSE(saw_sort);
}

TEST_F(MergeSortedTest, FlagDisabledFallsBackToCompositeSort) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> mod,
                       ParseAndReturnVerifiedModule(MakeFloatMergeHlo(64, 64)));
  mod->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_merge_sorted_emitter(false);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> exec,
      test_runner().CreateExecutable(std::move(mod), /*run_hlo_passes=*/true));
  ASSERT_OK_AND_ASSIGN(const HloModule* compiled,
                       test_runner().HloModuleFromWrapped(exec.get()));
  bool saw_merge_custom_call = false;
  for (const HloComputation* comp : compiled->computations()) {
    for (const HloInstruction* inst : comp->instructions()) {
      if (inst->opcode() == HloOpcode::kCustomCall &&
          inst->custom_call_target() == "__gpu$MergeSorted") {
        saw_merge_custom_call = true;
      }
    }
  }
  EXPECT_FALSE(saw_merge_custom_call);
}

}  // namespace
}  // namespace xla::gpu
