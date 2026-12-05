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

// End-to-end tests for F16 conversions and arithmetic on x86-64 without F16C.
//
// The test target runs with XLA_FLAGS=--xla_cpu_max_isa=SSE4_2. The PjRt CPU
// client derives its target machine from these flags, so every kernel is
// compiled without F16C, and LLVM lowers `fpext half` and `fptrunc ... to half`
// to the __extendhfsf2, __truncsfhf2 and __truncdfhf2 libcalls, which the JIT
// must resolve.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/literal.h"
#include "xla/shape_util.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/tsl/platform/test.h"
#include "xla/types.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using ::testing::Contains;
using ::testing::Not;

constexpr int64_t kNumF16BitPatterns = int64_t{1} << 16;
constexpr int64_t kNumF8BitPatterns = int64_t{1} << 8;

// IEEE binary16 fields.
constexpr int kF16MantissaBits = 10;
constexpr uint16_t kF16MantissaMask = (1 << kF16MantissaBits) - 1;
constexpr int kF16MaxBiasedExponent = 0x1f;
constexpr int kF16ExponentBias = 15;
constexpr uint16_t kF16SignMask = 0x8000;

// Returns the exact value of the F16 with bit pattern `bits`, decoded from the
// IEEE binary16 fields independently of any F16 conversion code.
double DecodeF16Bits(uint16_t bits) {
  const int mantissa = bits & kF16MantissaMask;
  const int biased_exponent =
      (bits >> kF16MantissaBits) & kF16MaxBiasedExponent;
  double magnitude;
  if (biased_exponent == kF16MaxBiasedExponent) {
    magnitude = mantissa == 0 ? std::numeric_limits<double>::infinity()
                              : std::numeric_limits<double>::quiet_NaN();
  } else if (biased_exponent == 0) {
    // Zero or subnormal: mantissa * 2^(1 - bias - mantissa_bits).
    magnitude = std::ldexp(mantissa, 1 - kF16ExponentBias - kF16MantissaBits);
  } else {
    // Normal: (2^mantissa_bits + mantissa) *
    //         2^(biased_exponent - bias - mantissa_bits).
    magnitude =
        std::ldexp((1 << kF16MantissaBits) + mantissa,
                   biased_exponent - kF16ExponentBias - kF16MantissaBits);
  }
  return (bits & kF16SignMask) != 0 ? -magnitude : magnitude;
}

// Expects `actual` and `expected` to have the same bits element-wise, except
// that a NaN in `expected` only requires a NaN in `actual` (NaN payloads are
// not part of the conversion semantics).
template <typename T, typename Bits>
void ExpectBitwiseEqualOrBothNan(absl::Span<const T> actual,
                                 absl::Span<const T> expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < actual.size(); ++i) {
    if (std::isnan(static_cast<float>(expected[i]))) {
      EXPECT_TRUE(std::isnan(static_cast<float>(actual[i]))) << "index " << i;
      continue;
    }
    EXPECT_EQ(absl::bit_cast<Bits>(actual[i]),
              absl::bit_cast<Bits>(expected[i]))
        << "index " << i << ": actual " << static_cast<float>(actual[i])
        << ", expected " << static_cast<float>(expected[i]);
  }
}

class CpuF16ConvertWithoutF16cTest : public HloTestBase {};

// Guards the other tests: they only exercise the libcalls if the flags cap the
// target machine below F16C.
TEST_F(CpuF16ConvertWithoutF16cTest, TargetMachineFromFlagsHasNoF16c) {
  DebugOptions debug_options = GetDebugOptionsFromFlags();
  ASSERT_EQ(debug_options.xla_cpu_max_isa(), "SSE4_2");

  TargetMachineOptions target_machine_options(debug_options);
  EXPECT_THAT(target_machine_options.enabled_features(), Contains("sse4.2"));
  EXPECT_THAT(target_machine_options.enabled_features(), Not(Contains("f16c")));
}

// `fpext half` lowers to __extendhfsf2.
TEST_F(CpuF16ConvertWithoutF16cTest, F16ToF32AllBitPatterns) {
  Literal input(ShapeUtil::MakeShape(F16, {kNumF16BitPatterns}));
  absl::Span<half> input_values = input.data<half>();
  std::vector<float> expected(kNumF16BitPatterns);
  for (int64_t i = 0; i < kNumF16BitPatterns; ++i) {
    const auto bits = static_cast<uint16_t>(i);
    input_values[i] = absl::bit_cast<half>(bits);
    expected[i] = static_cast<float>(DecodeF16Bits(bits));
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(absl::Substitute(
                           R"(
    HloModule f16_to_f32

    ENTRY main {
      p = f16[$0] parameter(0)
      ROOT c = f32[$0] convert(p)
    })",
                           kNumF16BitPatterns)));

  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&input}));

  ExpectBitwiseEqualOrBothNan<float, uint32_t>(result.data<float>(), expected);
}

// LLVM's x86 backend splits `fpext half to double` into F16 -> F32 -> F64, so
// it lowers to __extendhfsf2 as well.
TEST_F(CpuF16ConvertWithoutF16cTest, F16ToF64AllBitPatterns) {
  Literal input(ShapeUtil::MakeShape(F16, {kNumF16BitPatterns}));
  absl::Span<half> input_values = input.data<half>();
  std::vector<double> expected(kNumF16BitPatterns);
  for (int64_t i = 0; i < kNumF16BitPatterns; ++i) {
    const auto bits = static_cast<uint16_t>(i);
    input_values[i] = absl::bit_cast<half>(bits);
    expected[i] = DecodeF16Bits(bits);
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(absl::Substitute(
                           R"(
    HloModule f16_to_f64

    ENTRY main {
      p = f16[$0] parameter(0)
      ROOT c = f64[$0] convert(p)
    })",
                           kNumF16BitPatterns)));

  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&input}));

  ExpectBitwiseEqualOrBothNan<double, uint64_t>(result.data<double>(),
                                                expected);
}

// `fptrunc float to half` lowers to __truncsfhf2.
TEST_F(CpuF16ConvertWithoutF16cTest, F32ToF16RoundsToNearestEven) {
  std::vector<float> input_values;
  std::vector<uint16_t> expected_bits;
  // Every F16 value converts back to its own bit pattern.
  for (int64_t i = 0; i < kNumF16BitPatterns; ++i) {
    const auto bits = static_cast<uint16_t>(i);
    input_values.push_back(static_cast<float>(DecodeF16Bits(bits)));
    expected_bits.push_back(bits);
  }
  // Values that round, overflow, or underflow, with their F16 bit patterns.
  constexpr std::pair<float, uint16_t> kRoundingCases[] = {
      {1.00048828125f, 0x3c00},  // 1 + 2^-11 ties to 1.
      {1.00146484375f, 0x3c02},  // 1 + 3 * 2^-11 ties to 1 + 2^-9.
      {65519.99f, 0x7bff},       // Rounds to 65504, the largest F16.
      {65520.0f, 0x7c00},        // Rounds to +infinity.
      {-1.0e10f, 0xfc00},        // Overflows to -infinity.
      {0x1p-25f, 0x0000},        // 2^-25 ties to +0.
      {0x1.8p-25f, 0x0001},      // 1.5 * 2^-25 rounds to 2^-24.
      {-1.0e-30f, 0x8000},       // Underflows to -0.
      {1.0e-40f, 0x0000},        // F32 subnormal, underflows to +0.
      {0.1f, 0x2e66},            // 0.0999755859375.
      {-3.14159265f, 0xc248},    // -3.140625.
  };
  for (const auto& [value, bits] : kRoundingCases) {
    input_values.push_back(value);
    expected_bits.push_back(bits);
  }
  const int64_t num_values = static_cast<int64_t>(input_values.size());
  Literal input(ShapeUtil::MakeShape(F32, {num_values}));
  absl::Span<float> input_data = input.data<float>();
  std::vector<half> expected(num_values);
  for (int64_t i = 0; i < num_values; ++i) {
    input_data[i] = input_values[i];
    expected[i] = absl::bit_cast<half>(expected_bits[i]);
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(absl::Substitute(
                           R"(
    HloModule f32_to_f16

    ENTRY main {
      p = f32[$0] parameter(0)
      ROOT c = f16[$0] convert(p)
    })",
                           num_values)));

  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&input}));

  ExpectBitwiseEqualOrBothNan<half, uint16_t>(result.data<half>(), expected);
}

// `fptrunc double to half` lowers to __truncdfhf2. XLA's __truncdfhf2 rounds
// to F32 first while compiler-rt's rounds once, so every input here is exact in
// F32 and both round once. Inputs where the two differ, such as
// 1 + 2^-11 + 2^-40 (0x3c00 via F32, 0x3c01 rounded once), are not tested.
TEST_F(CpuF16ConvertWithoutF16cTest, F64ToF16RoundsToNearestEven) {
  std::vector<double> input_values;
  std::vector<uint16_t> expected_bits;
  // Every F16 value converts back to its own bit pattern.
  for (int64_t i = 0; i < kNumF16BitPatterns; ++i) {
    const auto bits = static_cast<uint16_t>(i);
    input_values.push_back(DecodeF16Bits(bits));
    expected_bits.push_back(bits);
  }
  // Values that round, overflow, or underflow, with their F16 bit patterns.
  constexpr std::pair<double, uint16_t> kRoundingCases[] = {
      {1.00048828125, 0x3c00},  // 1 + 2^-11 ties to 1.
      {1.00146484375, 0x3c02},  // 1 + 3 * 2^-11 ties to 1 + 2^-9.
      {65512.0, 0x7bff},        // Rounds to 65504, the largest F16.
      {65520.0, 0x7c00},        // Rounds to +infinity.
      {-0x1p20, 0xfc00},        // Overflows to -infinity.
      {0x1p-25, 0x0000},        // 2^-25 ties to +0.
      {0x1.8p-25, 0x0001},      // 1.5 * 2^-25 rounds to 2^-24.
      {-0x1p-30, 0x8000},       // Underflows to -0.
  };
  for (const auto& [value, bits] : kRoundingCases) {
    input_values.push_back(value);
    expected_bits.push_back(bits);
  }
  const int64_t num_values = static_cast<int64_t>(input_values.size());
  Literal input(ShapeUtil::MakeShape(F64, {num_values}));
  absl::Span<double> input_data = input.data<double>();
  std::vector<half> expected(num_values);
  for (int64_t i = 0; i < num_values; ++i) {
    input_data[i] = input_values[i];
    expected[i] = absl::bit_cast<half>(expected_bits[i]);
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(absl::Substitute(
                           R"(
    HloModule f64_to_f16

    ENTRY main {
      p = f64[$0] parameter(0)
      ROOT c = f16[$0] convert(p)
    })",
                           num_values)));

  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&input}));

  ExpectBitwiseEqualOrBothNan<half, uint16_t>(result.data<half>(), expected);
}

// Without F16C, LLVM promotes F16 arithmetic to F32 through __extendhfsf2 and
// __truncsfhf2.
TEST_F(CpuF16ConvertWithoutF16cTest, F16AddAllBitPatterns) {
  // An odd multiplier permutes the 16-bit patterns, so `rhs` also takes every
  // F16 bit pattern, each paired with a different `lhs`.
  constexpr uint32_t kRhsBitPatternMultiplier = 0x9e37;
  Literal lhs(ShapeUtil::MakeShape(F16, {kNumF16BitPatterns}));
  Literal rhs(ShapeUtil::MakeShape(F16, {kNumF16BitPatterns}));
  absl::Span<half> lhs_values = lhs.data<half>();
  absl::Span<half> rhs_values = rhs.data<half>();
  std::vector<half> expected(kNumF16BitPatterns);
  for (int64_t i = 0; i < kNumF16BitPatterns; ++i) {
    const auto lhs_bits = static_cast<uint16_t>(i);
    const auto rhs_bits = static_cast<uint16_t>(i * kRhsBitPatternMultiplier);
    lhs_values[i] = absl::bit_cast<half>(lhs_bits);
    rhs_values[i] = absl::bit_cast<half>(rhs_bits);
    // The F64 sum of two F16 values is exact, so rounding it to F32 gives the
    // F32 sum. Rounding that to F16 gives the correctly rounded F16 sum,
    // because F32 has at least 2 * 11 + 2 significand bits.
    expected[i] = static_cast<half>(
        static_cast<float>(DecodeF16Bits(lhs_bits) + DecodeF16Bits(rhs_bits)));
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(absl::Substitute(
                           R"(
    HloModule f16_add

    ENTRY main {
      lhs = f16[$0] parameter(0)
      rhs = f16[$0] parameter(1)
      ROOT add = f16[$0] add(lhs, rhs)
    })",
                           kNumF16BitPatterns)));

  ASSERT_OK_AND_ASSIGN(Literal result,
                       Execute(std::move(module), {&lhs, &rhs}));

  ExpectBitwiseEqualOrBothNan<half, uint16_t>(result.data<half>(), expected);
}

// The F16 -> F8 -> F32 quantization chain keeps its F8 rounding and runs
// without F16C as well.
TEST_F(CpuF16ConvertWithoutF16cTest, F16ToF8e4m3fnToF32AllBitPatterns) {
  Literal input(ShapeUtil::MakeShape(F16, {kNumF16BitPatterns}));
  absl::Span<half> input_values = input.data<half>();
  std::vector<float> expected(kNumF16BitPatterns);
  for (int64_t i = 0; i < kNumF16BitPatterns; ++i) {
    input_values[i] = absl::bit_cast<half>(static_cast<uint16_t>(i));
    expected[i] = static_cast<float>(
        static_cast<float8_e4m3fn>(static_cast<float>(input_values[i])));
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(absl::Substitute(
                           R"(
    HloModule f16_to_f8e4m3fn_to_f32

    ENTRY main {
      p = f16[$0] parameter(0)
      f8 = f8e4m3fn[$0] convert(p)
      ROOT c = f32[$0] convert(f8)
    })",
                           kNumF16BitPatterns)));

  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&input}));

  ExpectBitwiseEqualOrBothNan<float, uint32_t>(result.data<float>(), expected);
}

// The CPU pipeline runs F8 data movement in F16 (FloatNormalization) and, with
// excess precision allowed, feeds the F16 value straight into the widening
// convert, which becomes `fpext half` and lowers to __extendhfsf2.
TEST_F(CpuF16ConvertWithoutF16cTest, F8e4m3fnReverseThenF32AllBitPatterns) {
  Literal input(ShapeUtil::MakeShape(F8E4M3FN, {kNumF8BitPatterns}));
  absl::Span<float8_e4m3fn> input_values = input.data<float8_e4m3fn>();
  for (int64_t i = 0; i < kNumF8BitPatterns; ++i) {
    input_values[i] = absl::bit_cast<float8_e4m3fn>(static_cast<uint8_t>(i));
  }
  std::vector<float> expected(kNumF8BitPatterns);
  for (int64_t i = 0; i < kNumF8BitPatterns; ++i) {
    expected[i] = static_cast<float>(input_values[kNumF8BitPatterns - 1 - i]);
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(absl::Substitute(
                           R"(
    HloModule f8e4m3fn_reverse_to_f32

    ENTRY main {
      p = f8e4m3fn[$0] parameter(0)
      r = f8e4m3fn[$0] reverse(p), dimensions={0}
      ROOT c = f32[$0] convert(r)
    })",
                           kNumF8BitPatterns)));

  ASSERT_OK_AND_ASSIGN(Literal result, Execute(std::move(module), {&input}));

  ExpectBitwiseEqualOrBothNan<float, uint32_t>(result.data<float>(), expected);
}

}  // namespace
}  // namespace xla::cpu
