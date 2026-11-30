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

#include "xla/backends/cpu/codegen/builtin_symbols.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tsl/platform/denormal.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/literal.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

template <typename Float>
using FloatBits = std::conditional_t<sizeof(Float) == 4, uint32_t, uint64_t>;

template <typename Float>
bool IsNanBits(Float value) {
  using Bits = FloatBits<Float>;
  constexpr Bits kSignMask = Bits{1} << (sizeof(Float) * 8 - 1);
  constexpr Bits kMagnitudeMask = static_cast<Bits>(~kSignMask);
  const Bits inf_bits =
      absl::bit_cast<Bits>(std::numeric_limits<Float>::infinity());
  return (absl::bit_cast<Bits>(value) & kMagnitudeMask) > inf_bits;
}

template <typename Float>
Float FlushSubnormalForReference(Float value, bool daz) {
  if (!daz) {
    return value;
  }
  using Bits = FloatBits<Float>;
  constexpr Bits kSignMask = Bits{1} << (sizeof(Float) * 8 - 1);
  constexpr Bits kMagnitudeMask = static_cast<Bits>(~kSignMask);
  constexpr Bits kMinNormalBits = Bits{1}
                                  << (std::numeric_limits<Float>::digits - 1);
  const Bits bits = absl::bit_cast<Bits>(value);
  const Bits magnitude = bits & kMagnitudeMask;
  if (magnitude != 0 && magnitude < kMinNormalBits) {
    return absl::bit_cast<Float>(bits & kSignMask);
  }
  return value;
}

template <typename Float>
void ExpectSameBitsOrNan(Float actual, Float expected,
                         absl::string_view label) {
  if (IsNanBits(expected)) {
    EXPECT_TRUE(IsNanBits(actual)) << label;
    return;
  }
  EXPECT_EQ(absl::bit_cast<FloatBits<Float>>(actual),
            absl::bit_cast<FloatBits<Float>>(expected))
      << label << " actual=" << actual << " expected=" << expected;
}

template <typename Float>
uint64_t UlpDistance(Float a, Float b) {
  using Bits = FloatBits<Float>;
  const Bits a_bits = absl::bit_cast<Bits>(a);
  const Bits b_bits = absl::bit_cast<Bits>(b);
  if (a_bits == b_bits) {
    return 0;
  }
  constexpr Bits kSignMask = Bits{1} << (sizeof(Float) * 8 - 1);
  if ((a_bits & kSignMask) != (b_bits & kSignMask)) {
    return std::numeric_limits<uint64_t>::max();
  }
  return a_bits > b_bits ? static_cast<uint64_t>(a_bits - b_bits)
                         : static_cast<uint64_t>(b_bits - a_bits);
}

template <typename Fn>
Fn LookupSymbol(absl::string_view name) {
  void* sym = FindBuiltinSymbol(name);
  EXPECT_NE(sym, nullptr) << name;
  return reinterpret_cast<Fn>(sym);
}

template <typename Float>
std::vector<Float> TestFloatValues(Float mid_subnormal) {
  using Bits = FloatBits<Float>;
  constexpr Bits kMinNormalBits = Bits{1}
                                  << (std::numeric_limits<Float>::digits - 1);
  const Float tiny = std::numeric_limits<Float>::denorm_min();
  const Float max_sub = absl::bit_cast<Float>(kMinNormalBits - 1);
  const Float min_norm = std::numeric_limits<Float>::min();
  const Float max_norm = std::numeric_limits<Float>::max();
  const Float inf = std::numeric_limits<Float>::infinity();
  const Float qnan = std::numeric_limits<Float>::quiet_NaN();
  const Float snan = std::numeric_limits<Float>::signaling_NaN();
  return {Float{0.0},     -Float{0.0}, tiny,        -tiny,      mid_subnormal,
          -mid_subnormal, max_sub,     -max_sub,    min_norm,   -min_norm,
          Float{0.3},     Float{0.5},  -Float{0.5}, Float{1.0}, -Float{2.0},
          -Float{3.0},    max_norm,    -max_norm,   inf,        -inf,
          qnan,           snan};
}

bool SupportsHardwareDaz() {
  tsl::port::ScopedRestoreFlushDenormalState restore;
  return tsl::port::SetDenormalState({true, true}) &&
         tsl::port::GetDenormalState().denormals_are_zero() &&
         tsl::port::SetDenormalState({false, false}) &&
         !tsl::port::GetDenormalState().denormals_are_zero();
}

template <typename Float>
absl::StatusOr<std::shared_ptr<Literal>> RunHlo(
    PjRtClient& client, absl::string_view hlo_text, bool xla_cpu_ftz,
    absl::Span<const std::vector<Float>> inputs, bool scalar_inputs = false) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                        ParseAndReturnUnverifiedModule(hlo_text));
  XlaComputation computation(module->ToProto());
  CompileOptions options;
  options.executable_build_options.mutable_debug_options()->set_xla_cpu_ftz(
      xla_cpu_ftz);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtLoadedExecutable> executable,
                        client.CompileAndLoad(computation, options));

  PjRtDevice* device = client.addressable_devices()[0];
  ABSL_ASSIGN_OR_RETURN(PjRtMemorySpace * memory_space,
                        device->default_memory_space());
  const PrimitiveType ptype = std::is_same_v<Float, float> ? F32 : F64;

  std::vector<std::unique_ptr<PjRtBuffer>> owned_buffers;
  std::vector<PjRtBuffer*> arg_ptrs;
  owned_buffers.reserve(inputs.size());
  arg_ptrs.reserve(inputs.size());
  for (const std::vector<Float>& input : inputs) {
    std::vector<int64_t> dims;
    if (!scalar_inputs) {
      dims.push_back(static_cast<int64_t>(input.size()));
    }
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<PjRtBuffer> buffer,
        client.BufferFromHostBuffer(
            input.data(), ptype, dims, /*byte_strides=*/std::nullopt,
            PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall, nullptr,
            memory_space, /*device_layout=*/nullptr));
    arg_ptrs.push_back(buffer.get());
    owned_buffers.push_back(std::move(buffer));
  }
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> result,
      executable->Execute({arg_ptrs}, {}));
  return result[0][0]->ToLiteral().Await();
}

TEST(BuiltinSymbolsTest, FindBuiltinSymbol) {
  EXPECT_EQ(FindBuiltinSymbol("expf"),
            reinterpret_cast<void*>(static_cast<float (*)(float)>(expf)));
  EXPECT_EQ(FindBuiltinSymbol("exp"),
            reinterpret_cast<void*>(static_cast<double (*)(double)>(exp)));
  EXPECT_EQ(
      FindBuiltinSymbol("fmodf"),
      reinterpret_cast<void*>(static_cast<float (*)(float, float)>(fmodf)));
  EXPECT_EQ(
      FindBuiltinSymbol("fmod"),
      reinterpret_cast<void*>(static_cast<double (*)(double, double)>(fmod)));
  EXPECT_NE(FindBuiltinSymbol("memcpy"), nullptr);
  EXPECT_NE(FindBuiltinSymbol("__truncsfbf2"), nullptr);
  EXPECT_EQ(FindBuiltinSymbol("_expf"), nullptr);
  EXPECT_EQ(FindBuiltinSymbol("not_a_builtin"), nullptr);
}

template <typename Float, typename LongExp>
void VerifyAllDazSafeSymbolsForType(
    Float mid_sub,
    absl::Span<const std::pair<absl::string_view, Float (*)(Float)>> unary_ops,
    absl::Span<const std::pair<absl::string_view, Float (*)(Float, Float)>>
        binary_ops,
    absl::Span<const std::pair<absl::string_view, Float (*)(Float, int)>>
        int_scale_ops,
    std::pair<absl::string_view, Float (*)(Float, LongExp)> long_scale_op,
    std::pair<absl::string_view, Float (*)(Float, int*)> frexp_op,
    std::pair<absl::string_view, int (*)(Float)> ilogb_op,
    std::pair<absl::string_view, Float (*)(Float, Float, int*)> remquo_op) {
  const std::vector<Float> values = TestFloatValues<Float>(mid_sub);
  const int kScaleExps[] = {-200, -1, 0, 1, 25, 60, 200};
  const tsl::port::DenormalState kStates[] = {
      {true, true}, {false, true}, {true, false}, {false, false}};

  int tested_states = 0;
  for (const tsl::port::DenormalState& state : kStates) {
    tsl::port::ScopedRestoreFlushDenormalState restore;
    if (!tsl::port::SetDenormalState(state)) {
      continue;
    }
    ++tested_states;
    const bool daz = state.denormals_are_zero();

    for (const auto& [name, ref] : unary_ops) {
      auto fn = LookupSymbol<Float (*)(Float)>(name);
      ASSERT_NE(fn, nullptr);
      for (Float x : values) {
        const Float actual = fn(x);
        ASSERT_EQ(tsl::port::GetDenormalState(), state) << name;
        const Float expected = ref(FlushSubnormalForReference(x, daz));
        ExpectSameBitsOrNan(actual, expected, name);
      }
    }

    for (const auto& [name, ref] : binary_ops) {
      auto fn = LookupSymbol<Float (*)(Float, Float)>(name);
      ASSERT_NE(fn, nullptr);
      for (Float x : values) {
        for (Float y : values) {
          const Float actual = fn(x, y);
          ASSERT_EQ(tsl::port::GetDenormalState(), state) << name;
          const Float expected = ref(FlushSubnormalForReference(x, daz),
                                     FlushSubnormalForReference(y, daz));
          ExpectSameBitsOrNan(actual, expected, name);
        }
      }
    }

    for (const auto& [name, ref] : int_scale_ops) {
      auto fn = LookupSymbol<Float (*)(Float, int)>(name);
      ASSERT_NE(fn, nullptr);
      for (Float x : values) {
        for (int n : kScaleExps) {
          const Float actual = fn(x, n);
          ASSERT_EQ(tsl::port::GetDenormalState(), state) << name;
          const Float expected = ref(FlushSubnormalForReference(x, daz), n);
          ExpectSameBitsOrNan(actual, expected, name);
        }
      }
    }

    {
      auto fn = LookupSymbol<Float (*)(Float, LongExp)>(long_scale_op.first);
      ASSERT_NE(fn, nullptr);
      for (Float x : values) {
        for (int n : kScaleExps) {
          const LongExp ln = static_cast<LongExp>(n);
          const Float actual = fn(x, ln);
          ASSERT_EQ(tsl::port::GetDenormalState(), state)
              << long_scale_op.first;
          const Float expected =
              long_scale_op.second(FlushSubnormalForReference(x, daz), ln);
          ExpectSameBitsOrNan(actual, expected, long_scale_op.first);
        }
      }
    }

    {
      auto fn = LookupSymbol<Float (*)(Float, int*)>(frexp_op.first);
      ASSERT_NE(fn, nullptr);
      for (Float x : values) {
        int actual_exp = -999;
        int expected_exp = -999;
        const Float actual = fn(x, &actual_exp);
        ASSERT_EQ(tsl::port::GetDenormalState(), state) << frexp_op.first;
        const Float expected =
            frexp_op.second(FlushSubnormalForReference(x, daz), &expected_exp);
        ExpectSameBitsOrNan(actual, expected, frexp_op.first);
        if (!IsNanBits(expected) && !std::isinf(expected)) {
          EXPECT_EQ(actual_exp, expected_exp) << frexp_op.first;
        }
      }
    }

    {
      auto fn = LookupSymbol<int (*)(Float)>(ilogb_op.first);
      ASSERT_NE(fn, nullptr);
      for (Float x : values) {
        const int actual = fn(x);
        ASSERT_EQ(tsl::port::GetDenormalState(), state) << ilogb_op.first;
        const int expected =
            ilogb_op.second(FlushSubnormalForReference(x, daz));
        EXPECT_EQ(actual, expected) << ilogb_op.first;
      }
    }

    {
      auto fn = LookupSymbol<Float (*)(Float, Float, int*)>(remquo_op.first);
      ASSERT_NE(fn, nullptr);
      for (Float x : values) {
        for (Float y : values) {
          int actual_quo = -999;
          int expected_quo = -999;
          const Float actual = fn(x, y, &actual_quo);
          ASSERT_EQ(tsl::port::GetDenormalState(), state) << remquo_op.first;
          const Float expected = remquo_op.second(
              FlushSubnormalForReference(x, daz),
              FlushSubnormalForReference(y, daz), &expected_quo);
          ExpectSameBitsOrNan(actual, expected, remquo_op.first);
          if (!IsNanBits(expected)) {
            EXPECT_EQ(actual_quo, expected_quo) << remquo_op.first;
          }
        }
      }
    }
  }
  if (tested_states == 0) {
    GTEST_SKIP() << "Platform does not support toggling denormal state.";
  }
}

template <typename Exp>
Exp SecondArgType(float (*)(float, Exp));
using ScalblnExp = decltype(SecondArgType(scalblnf));

TEST(BuiltinSymbolsTest, DazSafeLibmSymbolsFloat32AllModes) {
  using Unary = std::pair<absl::string_view, float (*)(float)>;
  using Binary = std::pair<absl::string_view, float (*)(float, float)>;
  using IntScale = std::pair<absl::string_view, float (*)(float, int)>;
  const Unary kUnary[] = {
      {"asinhf", asinhf},   {"atanf", atanf},   {"cbrtf", cbrtf},
      {"ceilf", ceilf},     {"expm1f", expm1f}, {"floorf", floorf},
      {"lgammaf", lgammaf}, {"logf", logf},     {"log10f", log10f},
      {"log2f", log2f},     {"logbf", logbf},   {"tanhf", tanhf},
  };
  const Binary kBinary[] = {{"powf", powf}, {"remainderf", remainderf}};
  const IntScale kIntScale[] = {{"ldexpf", ldexpf}, {"scalbnf", scalbnf}};
  VerifyAllDazSafeSymbolsForType<float, ScalblnExp>(
      1e-40f, kUnary, kBinary, kIntScale, {"scalblnf", scalblnf},
      {"frexpf", frexpf}, {"ilogbf", ilogbf}, {"remquof", remquof});
}

TEST(BuiltinSymbolsTest, DazSafeLibmSymbolsFloat64AllModes) {
  using UnaryFn = double (*)(double);
  using BinaryFn = double (*)(double, double);
  using IntScaleFn = double (*)(double, int);
  using LongScaleFn = double (*)(double, ScalblnExp);
  using FrexpFn = double (*)(double, int*);
  using IlogbFn = int (*)(double);
  using RemquoFn = double (*)(double, double, int*);
  const std::pair<absl::string_view, UnaryFn> kUnary[] = {
      {"asinh", static_cast<UnaryFn>(asinh)},
      {"atan", static_cast<UnaryFn>(atan)},
      {"cbrt", static_cast<UnaryFn>(cbrt)},
      {"ceil", static_cast<UnaryFn>(ceil)},
      {"expm1", static_cast<UnaryFn>(expm1)},
      {"floor", static_cast<UnaryFn>(floor)},
      {"lgamma", static_cast<UnaryFn>(lgamma)},
      {"log", static_cast<UnaryFn>(log)},
      {"log10", static_cast<UnaryFn>(log10)},
      {"log2", static_cast<UnaryFn>(log2)},
      {"logb", static_cast<UnaryFn>(logb)},
      {"tanh", static_cast<UnaryFn>(tanh)},
  };
  const std::pair<absl::string_view, BinaryFn> kBinary[] = {
      {"pow", static_cast<BinaryFn>(pow)},
      {"remainder", static_cast<BinaryFn>(remainder)},
  };
  const std::pair<absl::string_view, IntScaleFn> kIntScale[] = {
      {"ldexp", static_cast<IntScaleFn>(ldexp)},
      {"scalbn", static_cast<IntScaleFn>(scalbn)},
  };
  VerifyAllDazSafeSymbolsForType<double, ScalblnExp>(
      1e-310, kUnary, kBinary, kIntScale,
      {"scalbln", static_cast<LongScaleFn>(scalbln)},
      {"frexp", static_cast<FrexpFn>(frexp)},
      {"ilogb", static_cast<IlogbFn>(ilogb)},
      {"remquo", static_cast<RemquoFn>(remquo)});
}

TEST(BuiltinSymbolsTest, DazKnownSubnormalCornerCasesAndDazOffPreservation) {
  if (!SupportsHardwareDaz()) {
    GTEST_SKIP() << "Platform does not support hardware DAZ control.";
  }
  const float tiny_f = std::numeric_limits<float>::denorm_min();
  const float sub_f = 1e-40f;
  const float max_sub_f = absl::bit_cast<float>(uint32_t{0x007fffff});
  const float min_norm_f = std::numeric_limits<float>::min();
  const float inf_f = std::numeric_limits<float>::infinity();
  const float qnan_f = std::numeric_limits<float>::quiet_NaN();
  const float snan_f = std::numeric_limits<float>::signaling_NaN();

  const double tiny_d = std::numeric_limits<double>::denorm_min();
  const double sub_d = 1e-310;
  const double inf_d = std::numeric_limits<double>::infinity();

  auto pow_f = LookupSymbol<float (*)(float, float)>("powf");
  auto pow_d = LookupSymbol<double (*)(double, double)>("pow");
  auto cbrt_f = LookupSymbol<float (*)(float)>("cbrtf");
  auto cbrt_d = LookupSymbol<double (*)(double)>("cbrt");
  auto log_f = LookupSymbol<float (*)(float)>("logf");
  auto log2_f = LookupSymbol<float (*)(float)>("log2f");
  auto log2_d = LookupSymbol<double (*)(double)>("log2");
  auto log10_f = LookupSymbol<float (*)(float)>("log10f");
  auto logb_f = LookupSymbol<float (*)(float)>("logbf");
  auto logb_d = LookupSymbol<double (*)(double)>("logb");
  auto lgamma_f = LookupSymbol<float (*)(float)>("lgammaf");
  auto lgamma_d = LookupSymbol<double (*)(double)>("lgamma");
  auto ceil_f = LookupSymbol<float (*)(float)>("ceilf");
  auto floor_f = LookupSymbol<float (*)(float)>("floorf");
  auto asinh_f = LookupSymbol<float (*)(float)>("asinhf");
  auto atan_f = LookupSymbol<float (*)(float)>("atanf");
  auto expm1_f = LookupSymbol<float (*)(float)>("expm1f");
  auto tanh_f = LookupSymbol<float (*)(float)>("tanhf");
  auto frexp_f = LookupSymbol<float (*)(float, int*)>("frexpf");
  auto frexp_d = LookupSymbol<double (*)(double, int*)>("frexp");
  auto ilogb_f = LookupSymbol<int (*)(float)>("ilogbf");
  auto ilogb_d = LookupSymbol<int (*)(double)>("ilogb");
  auto rem_f = LookupSymbol<float (*)(float, float)>("remainderf");
  auto ldexp_f = LookupSymbol<float (*)(float, int)>("ldexpf");

  {
    tsl::port::ScopedRestoreFlushDenormalState restore;
    ASSERT_TRUE(tsl::port::SetDenormalState({true, true}));
    ExpectSameBitsOrNan(pow_f(sub_f, 0.5f), 0.0f, "powf(1e-40, 0.5)");
    ExpectSameBitsOrNan(pow_f(sub_f, -0.5f), inf_f, "powf(1e-40, -0.5)");
    ExpectSameBitsOrNan(pow_f(-sub_f, 0.5f), 0.0f, "powf(-1e-40, 0.5)");
    ExpectSameBitsOrNan(pow_f(-sub_f, 3.0f), -0.0f, "powf(-1e-40, 3)");
    ExpectSameBitsOrNan(pow_f(-sub_f, -3.0f), -inf_f, "powf(-1e-40, -3)");
    ExpectSameBitsOrNan(pow_f(sub_f, 0.3f), 0.0f, "powf(1e-40, 0.3)");
    ExpectSameBitsOrNan(pow_f(-2.0f, sub_f), 1.0f, "powf(-2, 1e-40)");
    ExpectSameBitsOrNan(pow_f(0.0f, sub_f), 1.0f, "powf(0, 1e-40)");
    ExpectSameBitsOrNan(pow_f(inf_f, sub_f), 1.0f, "powf(inf, 1e-40)");
    ExpectSameBitsOrNan(pow_f(qnan_f, sub_f), 1.0f, "powf(qNaN, 1e-40)");
    EXPECT_TRUE(IsNanBits(pow_f(snan_f, sub_f)));
    ExpectSameBitsOrNan(pow_d(sub_d, 0.5), 0.0, "pow(1e-310, 0.5)");
    ExpectSameBitsOrNan(pow_d(sub_d, -0.5), inf_d, "pow(1e-310, -0.5)");
    ExpectSameBitsOrNan(pow_d(sub_d, 0.3), 0.0, "pow(1e-310, 0.3)");

    ExpectSameBitsOrNan(cbrt_f(tiny_f), 0.0f, "cbrtf(+tiny)");
    ExpectSameBitsOrNan(cbrt_f(-tiny_f), -0.0f, "cbrtf(-tiny)");
    ExpectSameBitsOrNan(cbrt_d(tiny_d), 0.0, "cbrt(+tiny)");
    ExpectSameBitsOrNan(cbrt_d(-tiny_d), -0.0, "cbrt(-tiny)");
    ExpectSameBitsOrNan(log_f(tiny_f), -inf_f, "logf(+tiny)");
    ExpectSameBitsOrNan(log2_f(tiny_f), -inf_f, "log2f(+tiny)");
    ExpectSameBitsOrNan(log2_d(tiny_d), -inf_d, "log2(+tiny)");
    ExpectSameBitsOrNan(log10_f(tiny_f), -inf_f, "log10f(+tiny)");
    ExpectSameBitsOrNan(logb_f(tiny_f), -inf_f, "logbf(+tiny)");
    ExpectSameBitsOrNan(logb_d(tiny_d), -inf_d, "logb(+tiny)");
    ExpectSameBitsOrNan(lgamma_f(tiny_f), inf_f, "lgammaf(+tiny)");
    ExpectSameBitsOrNan(lgamma_d(tiny_d), inf_d, "lgamma(+tiny)");
    ExpectSameBitsOrNan(ceil_f(tiny_f), 0.0f, "ceilf(+tiny)");
    ExpectSameBitsOrNan(floor_f(-tiny_f), -0.0f, "floorf(-tiny)");
    ExpectSameBitsOrNan(asinh_f(-tiny_f), -0.0f, "asinhf(-tiny)");
    ExpectSameBitsOrNan(atan_f(-tiny_f), -0.0f, "atanf(-tiny)");
    ExpectSameBitsOrNan(expm1_f(-tiny_f), -0.0f, "expm1f(-tiny)");
    ExpectSameBitsOrNan(tanh_f(-tiny_f), -0.0f, "tanhf(-tiny)");
    ExpectSameBitsOrNan(rem_f(max_sub_f, min_norm_f), 0.0f, "remainderf(+sub)");
    ExpectSameBitsOrNan(rem_f(-max_sub_f, min_norm_f), -0.0f,
                        "remainderf(-sub)");
    ExpectSameBitsOrNan(ldexp_f(-sub_f, 200), -0.0f, "ldexpf(-1e-40, 200)");

    int exp_out = -1;
    ExpectSameBitsOrNan(frexp_f(-sub_f, &exp_out), -0.0f, "frexpf(-1e-40)");
    EXPECT_EQ(exp_out, 0);
    exp_out = -1;
    ExpectSameBitsOrNan(frexp_d(sub_d, &exp_out), 0.0, "frexp(1e-310)");
    EXPECT_EQ(exp_out, 0);
    EXPECT_EQ(ilogb_f(sub_f), FP_ILOGB0);
    EXPECT_EQ(ilogb_d(sub_d), FP_ILOGB0);
  }

  {
    tsl::port::ScopedRestoreFlushDenormalState restore;
    ASSERT_TRUE(tsl::port::SetDenormalState({false, false}));
    EXPECT_NEAR(pow_f(sub_f, 0.5f), 1e-20f, 1e-25f);
    EXPECT_NEAR(pow_d(sub_d, 0.5), 1e-155, 1e-165);
    EXPECT_GT(cbrt_f(tiny_f), 1e-16f);
    EXPECT_GT(cbrt_d(tiny_d), 1e-109);
    EXPECT_EQ(log2_f(tiny_f), -149.0f);
    EXPECT_EQ(log2_d(tiny_d), -1074.0);
    ExpectSameBitsOrNan(asinh_f(-tiny_f), -tiny_f, "asinhf(-tiny) daz=0");
    EXPECT_EQ(ilogb_f(tiny_f), -149);
    EXPECT_EQ(ilogb_d(tiny_d), -1074);
    int exp_out = 0;
    EXPECT_EQ(frexp_f(tiny_f, &exp_out), 0.5f);
    EXPECT_EQ(exp_out, -148);
  }
}

TEST(BuiltinSymbolsTest, EndToEndPjRtCpuPowerAndIssue52420) {
  if (!SupportsHardwareDaz()) {
    GTEST_SKIP() << "Platform does not support hardware DAZ control.";
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));

  // Scalar pow(x, 0.5) and pow(x, 0.3) from b/582340145.
  constexpr absl::string_view kScalarPow = R"hlo(
HloModule scalar_pow
ENTRY main {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT r = f32[] power(x, y)
})hlo";
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> scalar_ftz,
      RunHlo<float>(*client, kScalarPow, /*xla_cpu_ftz=*/true,
                    {{1e-40f}, {0.5f}}, /*scalar_inputs=*/true));
  ExpectSameBitsOrNan(scalar_ftz->Get<float>({}), 0.0f, "scalar pow ftz=true");

  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> scalar_no_ftz,
      RunHlo<float>(*client, kScalarPow, /*xla_cpu_ftz=*/false,
                    {{1e-40f}, {0.5f}}, /*scalar_inputs=*/true));
  float ref_scalar = 0.0f;
  {
    tsl::port::ScopedDontFlushDenormal no_ftz;
    ref_scalar = powf(1e-40f, 0.5f);
  }
  EXPECT_LE(UlpDistance(scalar_no_ftz->Get<float>({}), ref_scalar), 2u);

  // Vector f32 power across subnormal bases and exponents.
  constexpr absl::string_view kVecPowF32 = R"hlo(
HloModule vec_pow_f32
ENTRY main {
  x = f32[8] parameter(0)
  y = f32[8] parameter(1)
  ROOT r = f32[8] power(x, y)
})hlo";
  const float inf_f = std::numeric_limits<float>::infinity();
  const std::vector<float> lhs_f32 = {1e-40f, 1e-40f, -1e-40f, 1e-40f,
                                      -2.0f,  0.0f,   inf_f,   -1e-40f};
  const std::vector<float> rhs_f32 = {0.5f,   -0.5f,  0.5f,   0.3f,
                                      1e-40f, 1e-40f, 1e-40f, -3.0f};
  const std::vector<float> expected_ftz_f32 = {0.0f, inf_f, 0.0f, 0.0f,
                                               1.0f, 1.0f,  1.0f, -inf_f};
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> vec_ftz,
                       RunHlo<float>(*client, kVecPowF32, /*xla_cpu_ftz=*/true,
                                     {lhs_f32, rhs_f32}));
  for (int64_t i = 0; i < 8; ++i) {
    ExpectSameBitsOrNan(vec_ftz->Get<float>({i}), expected_ftz_f32[i],
                        "vec_pow_f32 ftz=true");
  }

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> vec_no_ftz,
                       RunHlo<float>(*client, kVecPowF32, /*xla_cpu_ftz=*/false,
                                     {lhs_f32, rhs_f32}));
  {
    tsl::port::ScopedDontFlushDenormal no_ftz;
    for (int64_t i = 0; i < 8; ++i) {
      const float ref = powf(lhs_f32[i], rhs_f32[i]);
      const float got = vec_no_ftz->Get<float>({i});
      if (IsNanBits(ref)) {
        EXPECT_TRUE(IsNanBits(got)) << "i=" << i;
      } else {
        EXPECT_LE(UlpDistance(got, ref), 2u)
            << "i=" << i << " got=" << got << " ref=" << ref;
      }
    }
  }

  // Vector f64 power.
  constexpr absl::string_view kVecPowF64 = R"hlo(
HloModule vec_pow_f64
ENTRY main {
  x = f64[4] parameter(0)
  y = f64[4] parameter(1)
  ROOT r = f64[4] power(x, y)
})hlo";
  const double inf_d = std::numeric_limits<double>::infinity();
  const std::vector<double> lhs_f64 = {1e-310, 1e-310, 1e-310, -2.0};
  const std::vector<double> rhs_f64 = {0.5, -0.5, 0.3, 1e-310};
  const std::vector<double> expected_ftz_f64 = {0.0, inf_d, 0.0, 1.0};
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> f64_ftz,
                       RunHlo<double>(*client, kVecPowF64, /*xla_cpu_ftz=*/true,
                                      {lhs_f64, rhs_f64}));
  for (int64_t i = 0; i < 4; ++i) {
    ExpectSameBitsOrNan(f64_ftz->Get<double>({i}), expected_ftz_f64[i],
                        "vec_pow_f64 ftz=true");
  }
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> f64_no_ftz,
      RunHlo<double>(*client, kVecPowF64, /*xla_cpu_ftz=*/false,
                     {lhs_f64, rhs_f64}));
  {
    tsl::port::ScopedDontFlushDenormal no_ftz;
    for (int64_t i = 0; i < 3; ++i) {
      EXPECT_LE(UlpDistance(f64_no_ftz->Get<double>({i}),
                            std::pow(lhs_f64[i], rhs_f64[i])),
                2u);
    }
    EXPECT_TRUE(IsNanBits(f64_no_ftz->Get<double>({3})));
  }

  // Scalar and vector atan2/asin cases from b/582340145 (must remain flushed
  // on scalar via BuiltinAtan2f under both ftz modes and never produce NaN).
  constexpr absl::string_view kScalarAtan2 = R"hlo(
HloModule scalar_atan2
ENTRY main {
  y = f32[] parameter(0)
  x = f32[] parameter(1)
  ROOT r = f32[] atan2(y, x)
})hlo";
  for (bool ftz : {true, false}) {
    ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Literal> a1,
        RunHlo<float>(*client, kScalarAtan2, ftz, {{1e-40f}, {1.0f}},
                      /*scalar_inputs=*/true));
    ExpectSameBitsOrNan(a1->Get<float>({}), 0.0f, "scalar atan2(1e-40, 1)");
    ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<Literal> a0,
        RunHlo<float>(*client, kScalarAtan2, ftz, {{1e-40f}, {0.0f}},
                      /*scalar_inputs=*/true));
    ExpectSameBitsOrNan(a0->Get<float>({}), 0.0f, "scalar atan2(1e-40, 0)");
  }

  constexpr absl::string_view kVecAtan2 = R"hlo(
HloModule vec_atan2
ENTRY main {
  y = f32[8] parameter(0)
  x = f32[8] parameter(1)
  ROOT r = f32[8] atan2(y, x)
})hlo";
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> va1,
                       RunHlo<float>(*client, kVecAtan2, /*xla_cpu_ftz=*/true,
                                     {std::vector<float>(8, 1e-40f),
                                      std::vector<float>(8, 1.0f)}));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> va0,
                       RunHlo<float>(*client, kVecAtan2, /*xla_cpu_ftz=*/true,
                                     {std::vector<float>(8, 1e-40f),
                                      std::vector<float>(8, 0.0f)}));
  constexpr absl::string_view kVecAsin = R"hlo(
HloModule vec_asin
ENTRY main {
  x = f32[8] parameter(0)
  ROOT r = f32[8] asin(x)
})hlo";
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<Literal> vasin,
                       RunHlo<float>(*client, kVecAsin, /*xla_cpu_ftz=*/true,
                                     {std::vector<float>(8, 1e-40f)}));
  for (int64_t i = 0; i < 8; ++i) {
    EXPECT_FALSE(IsNanBits(va1->Get<float>({i})));
    EXPECT_FALSE(IsNanBits(va0->Get<float>({i})));
    EXPECT_FALSE(IsNanBits(vasin->Get<float>({i})));
  }
}

TEST(BuiltinSymbolsTest, EndToEndPjRtCpuCbrtLog2AsinhSubnormals) {
  if (!SupportsHardwareDaz()) {
    GTEST_SKIP() << "Platform does not support hardware DAZ control.";
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));

  const float tiny_f = std::numeric_limits<float>::denorm_min();
  const double tiny_d = std::numeric_limits<double>::denorm_min();
  const std::vector<float> subs_f = {tiny_f, -tiny_f, 1e-40f, -1e-40f};
  const std::vector<double> subs_d = {tiny_d, -tiny_d, 1e-310, -1e-310};
  const std::vector<float> zeros_f = {0.0f, -0.0f, 0.0f, -0.0f};
  const std::vector<double> zeros_d = {0.0, -0.0, 0.0, -0.0};

  // kCbrt f32 and f64.
  constexpr absl::string_view kCbrtF32 = R"hlo(
HloModule cbrt_f32
ENTRY main {
  x = f32[4] parameter(0)
  ROOT r = f32[4] cbrt(x)
})hlo";
  constexpr absl::string_view kCbrtF64 = R"hlo(
HloModule cbrt_f64
ENTRY main {
  x = f64[4] parameter(0)
  ROOT r = f64[4] cbrt(x)
})hlo";
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> cbrt_f_ftz,
      RunHlo<float>(*client, kCbrtF32, /*xla_cpu_ftz=*/true, {subs_f}));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> cbrt_d_ftz,
      RunHlo<double>(*client, kCbrtF64, /*xla_cpu_ftz=*/true, {subs_d}));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> cbrt_f_no_ftz,
      RunHlo<float>(*client, kCbrtF32, /*xla_cpu_ftz=*/false, {subs_f}));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> cbrt_d_no_ftz,
      RunHlo<double>(*client, kCbrtF64, /*xla_cpu_ftz=*/false, {subs_d}));
  {
    tsl::port::ScopedDontFlushDenormal no_ftz;
    for (int64_t i = 0; i < 4; ++i) {
      ExpectSameBitsOrNan(cbrt_f_ftz->Get<float>({i}), zeros_f[i], "cbrt_f32");
      ExpectSameBitsOrNan(cbrt_d_ftz->Get<double>({i}), zeros_d[i], "cbrt_f64");
      EXPECT_LE(UlpDistance(cbrt_f_no_ftz->Get<float>({i}), cbrtf(subs_f[i])),
                2u);
      EXPECT_LE(
          UlpDistance(cbrt_d_no_ftz->Get<double>({i}), std::cbrt(subs_d[i])),
          2u);
    }
  }

  // kLog2 f32 and f64.
  constexpr absl::string_view kLog2F32 = R"hlo(
HloModule log2_f32
ENTRY main {
  x = f32[2] parameter(0)
  ROOT r = f32[2] log2(x)
})hlo";
  constexpr absl::string_view kLog2F64 = R"hlo(
HloModule log2_f64
ENTRY main {
  x = f64[2] parameter(0)
  ROOT r = f64[2] log2(x)
})hlo";
  const std::vector<float> pos_f = {tiny_f, 1e-40f};
  const std::vector<double> pos_d = {tiny_d, 1e-310};
  const float neg_inf_f = -std::numeric_limits<float>::infinity();
  const double neg_inf_d = -std::numeric_limits<double>::infinity();
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> log2_f_ftz,
      RunHlo<float>(*client, kLog2F32, /*xla_cpu_ftz=*/true, {pos_f}));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> log2_d_ftz,
      RunHlo<double>(*client, kLog2F64, /*xla_cpu_ftz=*/true, {pos_d}));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> log2_f_no_ftz,
      RunHlo<float>(*client, kLog2F32, /*xla_cpu_ftz=*/false, {pos_f}));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> log2_d_no_ftz,
      RunHlo<double>(*client, kLog2F64, /*xla_cpu_ftz=*/false, {pos_d}));
  {
    tsl::port::ScopedDontFlushDenormal no_ftz;
    for (int64_t i = 0; i < 2; ++i) {
      ExpectSameBitsOrNan(log2_f_ftz->Get<float>({i}), neg_inf_f, "log2_f32");
      ExpectSameBitsOrNan(log2_d_ftz->Get<double>({i}), neg_inf_d, "log2_f64");
      EXPECT_LE(UlpDistance(log2_f_no_ftz->Get<float>({i}), log2f(pos_f[i])),
                2u);
      EXPECT_LE(
          UlpDistance(log2_d_no_ftz->Get<double>({i}), std::log2(pos_d[i])),
          2u);
    }
  }

  // kAsinh f32 and f64.
  constexpr absl::string_view kAsinhF32 = R"hlo(
HloModule asinh_f32
ENTRY main {
  x = f32[4] parameter(0)
  ROOT r = f32[4] asinh(x)
})hlo";
  constexpr absl::string_view kAsinhF64 = R"hlo(
HloModule asinh_f64
ENTRY main {
  x = f64[4] parameter(0)
  ROOT r = f64[4] asinh(x)
})hlo";
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> asinh_f_ftz,
      RunHlo<float>(*client, kAsinhF32, /*xla_cpu_ftz=*/true, {subs_f}));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> asinh_d_ftz,
      RunHlo<double>(*client, kAsinhF64, /*xla_cpu_ftz=*/true, {subs_d}));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> asinh_f_no_ftz,
      RunHlo<float>(*client, kAsinhF32, /*xla_cpu_ftz=*/false, {subs_f}));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<Literal> asinh_d_no_ftz,
      RunHlo<double>(*client, kAsinhF64, /*xla_cpu_ftz=*/false, {subs_d}));
  for (int64_t i = 0; i < 4; ++i) {
    ExpectSameBitsOrNan(asinh_f_ftz->Get<float>({i}), zeros_f[i], "asinh_f32");
    ExpectSameBitsOrNan(asinh_d_ftz->Get<double>({i}), zeros_d[i], "asinh_f64");
    ExpectSameBitsOrNan(asinh_f_no_ftz->Get<float>({i}), subs_f[i],
                        "asinh_f32 daz=0");
    ExpectSameBitsOrNan(asinh_d_no_ftz->Get<double>({i}), subs_d[i],
                        "asinh_f64 daz=0");
  }
}

}  // namespace
}  // namespace xla::cpu
