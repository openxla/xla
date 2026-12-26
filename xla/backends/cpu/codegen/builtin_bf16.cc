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

#include <cstdint>
#include <cstring>

namespace xla::cpu {

#if defined(__x86_64__) || defined(_M_X64)
using XlaBF16ABIType = float;
#else
using XlaBF16ABIType = uint16_t;
#endif

XlaBF16ABIType BuiltinTruncDfBf2(double d) {
  // Round the binary64 significand directly to binary16-exponent bfloat16
  // (round-to-nearest-even). Narrowing through float first can turn a value
  // beside a bfloat16 midpoint into an exact tie, causing double rounding.
  uint64_t bits;
  std::memcpy(&bits, &d, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000);
  const int exponent = static_cast<int>((bits >> 52) & 0x7ff) - 1023;
  const uint64_t fraction = bits & ((uint64_t{1} << 52) - 1);

  uint16_t magnitude = 0;
  if (exponent == 1024) {
    // Preserve infinity and quiet NaN (setting the quiet bit so NaNs with only
    // low payload bits set do not collapse to infinity).
    magnitude = fraction == 0
                    ? 0x7f80
                    : static_cast<uint16_t>(0x7fc0 | (fraction >> 45));
  } else if (exponent > 127) {
    magnitude = 0x7f80;
  } else if (exponent >= -126) {
    constexpr int kShift = 52 - 7;
    constexpr uint64_t kHalf = uint64_t{1} << (kShift - 1);
    const uint64_t biased =
        (static_cast<uint64_t>(exponent + 127) << 52) | fraction;
    magnitude = static_cast<uint16_t>(
        (biased + kHalf - 1 + ((biased >> kShift) & 1)) >> kShift);
  } else if (exponent >= -134) {
    const uint64_t significand = (uint64_t{1} << 52) | fraction;
    // Subnormal bfloat16 values are integer multiples of 2^-133.
    const int shift = 45 + (-126 - exponent);
    const uint64_t halfway = uint64_t{1} << (shift - 1);
    magnitude = static_cast<uint16_t>(
        (significand + halfway - 1 + ((significand >> shift) & 1)) >> shift);
  }

  const uint16_t bf16 = sign | magnitude;
  XlaBF16ABIType result = 0;
  std::memcpy(&result, &bf16, sizeof(bf16));
  return result;
}

}  // namespace xla::cpu
