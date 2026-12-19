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

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <gtest/gtest.h>

namespace xla::cpu {

#if defined(__x86_64__) || defined(_M_X64)
using XlaBF16ABIType = float;
#else
using XlaBF16ABIType = uint16_t;
#endif

XlaBF16ABIType BuiltinTruncDfBf2(double);

namespace {

uint16_t CallTruncDfBf2(double d) {
  XlaBF16ABIType raw = BuiltinTruncDfBf2(d);
  uint16_t bits = 0;
  std::memcpy(&bits, &raw, sizeof(bits));
  return bits;
}

// Independent single-rounding reference via round-to-odd double -> float,
// followed by round-to-nearest-even float -> bfloat16.
uint16_t ReferenceDoubleToBf16Bits(double d) {
  if (std::isnan(d)) {
    uint64_t dbits = 0;
    std::memcpy(&dbits, &d, sizeof(dbits));
    return static_cast<uint16_t>(((dbits >> 48) & 0x8000) | 0x7fc0);
  }
  float f = static_cast<float>(d);
  double back = static_cast<double>(f);
  uint32_t fbits = 0;
  std::memcpy(&fbits, &f, sizeof(fbits));
  if ((fbits & 1u) == 0u) {
    if (std::fabs(back) < std::fabs(d)) {
      fbits += 1u;
    } else if (std::fabs(back) > std::fabs(d)) {
      fbits -= 1u;
    }
  }
  // Round-to-nearest-even float -> bfloat16.
  uint32_t rounding_bias = ((fbits >> 16) & 1u) + 0x7fffu;
  return static_cast<uint16_t>((fbits + rounding_bias) >> 16);
}

TEST(BuiltinBf16Test, MidpointsAvoidDoubleRounding) {
  const double inf = std::numeric_limits<double>::infinity();
  // Normal midpoints (even & odd), subnormal midpoint, and overflow midpoint.
  const double midpoints[] = {
      0x1.01p0,    // 1 + 2^-8 (even bf16 neighbor 0x3f80)
      0x1.03p0,    // 1 + 3*2^-8 (odd bf16 neighbor 0x3f81)
      0x1p-134,    // subnormal halfway between 0 and 2^-133
      0x1.ffp127,  // overflow midpoint between max bf16 and inf
  };
  const uint16_t expected_below[] = {0x3f80, 0x3f81, 0x0000, 0x7f7f};
  const uint16_t expected_at[] = {0x3f80, 0x3f82, 0x0000, 0x7f80};
  const uint16_t expected_above[] = {0x3f81, 0x3f82, 0x0001, 0x7f80};

  for (int i = 0; i < 4; ++i) {
    const double m = midpoints[i];
    const double below = std::nextafter(m, 0.0);
    const double above = std::nextafter(m, inf);
    EXPECT_EQ(CallTruncDfBf2(below), expected_below[i]) << "i=" << i;
    EXPECT_EQ(CallTruncDfBf2(m), expected_at[i]) << "i=" << i;
    EXPECT_EQ(CallTruncDfBf2(above), expected_above[i]) << "i=" << i;
    EXPECT_EQ(CallTruncDfBf2(-below), expected_below[i] | 0x8000) << "i=" << i;
    EXPECT_EQ(CallTruncDfBf2(-m), expected_at[i] | 0x8000) << "i=" << i;
    EXPECT_EQ(CallTruncDfBf2(-above), expected_above[i] | 0x8000) << "i=" << i;
  }
}

TEST(BuiltinBf16Test, SpecialValues) {
  EXPECT_EQ(CallTruncDfBf2(0.0), 0x0000);
  EXPECT_EQ(CallTruncDfBf2(-0.0), 0x8000);
  EXPECT_EQ(CallTruncDfBf2(std::numeric_limits<double>::infinity()), 0x7f80);
  EXPECT_EQ(CallTruncDfBf2(-std::numeric_limits<double>::infinity()), 0xff80);

  // Quiet NaN with only the lowest payload bit set must remain NaN, not Inf.
  uint64_t lsb_nan_bits = 0x7ff0000000000001ULL;
  double lsb_nan;
  std::memcpy(&lsb_nan, &lsb_nan_bits, sizeof(lsb_nan));
  uint16_t res = CallTruncDfBf2(lsb_nan);
  EXPECT_EQ(res & 0x7f80, 0x7f80);
  EXPECT_NE(res & 0x007f, 0);
  EXPECT_EQ(res & 0x8000, 0);

  uint64_t neg_lsb_nan_bits = 0xfff0000000000001ULL;
  double neg_lsb_nan;
  std::memcpy(&neg_lsb_nan, &neg_lsb_nan_bits, sizeof(neg_lsb_nan));
  uint16_t neg_res = CallTruncDfBf2(neg_lsb_nan);
  EXPECT_EQ(neg_res & 0x7f80, 0x7f80);
  EXPECT_NE(neg_res & 0x007f, 0);
  EXPECT_EQ(neg_res & 0x8000, 0x8000);
}

TEST(BuiltinBf16Test, MatchesRoundToOddReferenceSweep) {
  // Sweep across exponents from -136 to 129 near bf16 midpoints, including
  // odd-f32 offsets (exp - 24).
  for (int exp = -136; exp <= 129; ++exp) {
    for (int mant = 0; mant < 128; mant += 17) {
      double base = std::ldexp(1.0 + mant / 128.0, exp);
      double step = std::ldexp(1.0, exp - 8);
      double odd_f32 = std::ldexp(1.0, exp - 24);
      double tiny = std::ldexp(1.0, exp - 40);
      for (double delta : {-step, -tiny, 0.0, tiny, odd_f32 + tiny, step}) {
        double v = base + delta;
        EXPECT_EQ(CallTruncDfBf2(v), ReferenceDoubleToBf16Bits(v)) << "v=" << v;
        EXPECT_EQ(CallTruncDfBf2(-v), ReferenceDoubleToBf16Bits(-v))
            << "v=" << -v;
      }
    }
  }
}

}  // namespace
}  // namespace xla::cpu
