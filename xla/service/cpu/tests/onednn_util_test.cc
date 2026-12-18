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

#include "xla/service/cpu/onednn_util.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <initializer_list>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_common.hpp"
#include "tsl/platform/cpu_info.h"
#include "xla/service/cpu/onednn_memory_util.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;
using ::tsl::port::CPUFeature;

struct IsaRoutingCase {
  std::string name;
  absl::flat_hash_set<CPUFeature> features;
  bool expect_f32;
  bool expect_bf16;
  bool expect_f16;
  bool expect_f8e5m2;
  bool expect_f8e4m3fn;
  bool expect_f8e4m3;
};

class OnednnUtilIsaRoutingTest
    : public ::testing::TestWithParam<IsaRoutingCase> {};

TEST_P(OnednnUtilIsaRoutingTest, RoutesPrimitiveTypesByFullIsaTier) {
  const IsaRoutingCase& test_case = GetParam();
  auto has_feature = [&](CPUFeature f) {
    return test_case.features.contains(f);
  };

  EXPECT_EQ(IsSupportedType(F32, has_feature), test_case.expect_f32);
  EXPECT_EQ(IsSupportedType(BF16, has_feature), test_case.expect_bf16);
  EXPECT_EQ(IsSupportedType(F16, has_feature), test_case.expect_f16);
  EXPECT_EQ(IsSupportedType(F8E5M2, has_feature), test_case.expect_f8e5m2);
  EXPECT_EQ(IsSupportedType(F8E4M3FN, has_feature), test_case.expect_f8e4m3fn);
  EXPECT_EQ(IsSupportedType(F8E4M3, has_feature), test_case.expect_f8e4m3);
  EXPECT_FALSE(IsSupportedType(F64, has_feature));
  EXPECT_FALSE(IsSupportedType(S8, has_feature));
}

std::vector<IsaRoutingCase> GetIsaRoutingCases() {
  const absl::flat_hash_set<CPUFeature> kAvx512Core = {
      CPUFeature::AVX2,     CPUFeature::AVX512F,  CPUFeature::AVX512BW,
      CPUFeature::AVX512VL, CPUFeature::AVX512DQ,
  };
  const absl::flat_hash_set<CPUFeature> kAvx512CoreBf16 = {
      CPUFeature::AVX2,        CPUFeature::AVX512F,  CPUFeature::AVX512BW,
      CPUFeature::AVX512VL,    CPUFeature::AVX512DQ, CPUFeature::AVX512_VNNI,
      CPUFeature::AVX512_BF16,
  };
  const absl::flat_hash_set<CPUFeature> kAvx512CoreFp16 = {
      CPUFeature::AVX2,        CPUFeature::AVX512F,  CPUFeature::AVX512BW,
      CPUFeature::AVX512VL,    CPUFeature::AVX512DQ, CPUFeature::AVX512_VNNI,
      CPUFeature::AVX512_BF16, CPUFeature::AVX_VNNI, CPUFeature::AVX512_FP16,
  };
  const absl::flat_hash_set<CPUFeature> kAvx2Vnni2 = {
      CPUFeature::AVX2,
      CPUFeature::AVX_VNNI,
      CPUFeature::AVX_VNNI_INT8,
      CPUFeature::AVX_NE_CONVERT,
  };

  auto with = [](absl::flat_hash_set<CPUFeature> base,
                 std::initializer_list<CPUFeature> extra) {
    base.insert(extra.begin(), extra.end());
    return base;
  };
  auto without = [](absl::flat_hash_set<CPUFeature> base, CPUFeature drop) {
    base.erase(drop);
    return base;
  };

  return {
      {"BaselineSseOrAvx2",
       {CPUFeature::SSE4_2, CPUFeature::AVX, CPUFeature::AVX2},
       /*expect_f32=*/true,
       /*expect_bf16=*/false,
       /*expect_f16=*/false,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"KnightsLandingAvx512FOnly",
       {CPUFeature::AVX512F, CPUFeature::AVX512CD, CPUFeature::AVX512ER,
        CPUFeature::AVX512PF},
       /*expect_f32=*/true,
       /*expect_bf16=*/false,
       /*expect_f16=*/false,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"SkylakeXAvx512CoreNoBf16", kAvx512Core,
       /*expect_f32=*/true,
       /*expect_bf16=*/false,
       /*expect_f16=*/false,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"IceLakeAvx512VnniNoBf16", with(kAvx512Core, {CPUFeature::AVX512_VNNI}),
       /*expect_f32=*/true,
       /*expect_bf16=*/false,
       /*expect_f16=*/false,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"Aarch64Bf16DisabledForNow",
       {CPUFeature::AARCH64_NEON, CPUFeature::AARCH64_SVE,
        CPUFeature::AARCH64_BF16},
       /*expect_f32=*/true,
       /*expect_bf16=*/false,
       /*expect_f16=*/false,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"PartialAvxNeConvertMissingVnniInt8",
       without(kAvx2Vnni2, CPUFeature::AVX_VNNI_INT8),
       /*expect_f32=*/true,
       /*expect_bf16=*/false,
       /*expect_f16=*/false,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"PartialAvxNeConvertMissingAvx2", without(kAvx2Vnni2, CPUFeature::AVX2),
       /*expect_f32=*/true,
       /*expect_bf16=*/false,
       /*expect_f16=*/false,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"PartialAmxBf16WithoutAvx512CoreBf16",
       {CPUFeature::AMX_TILE, CPUFeature::AMX_BF16},
       /*expect_f32=*/true,
       /*expect_bf16=*/false,
       /*expect_f16=*/false,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"CooperLakeAndZen4Avx512Bf16", kAvx512CoreBf16,
       /*expect_f32=*/true,
       /*expect_bf16=*/true,
       /*expect_f16=*/false,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"SierraForestArrowLakeAvx2Vnni2", kAvx2Vnni2,
       /*expect_f32=*/true,
       /*expect_bf16=*/true,
       /*expect_f16=*/true,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"SapphireRapids",
       with(kAvx512CoreFp16,
            {CPUFeature::AMX_TILE, CPUFeature::AMX_INT8, CPUFeature::AMX_BF16}),
       /*expect_f32=*/true,
       /*expect_bf16=*/true,
       /*expect_f16=*/true,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"PartialAvx512BwAmxFp16WithoutAvx512Fp16",
       with(without(kAvx512CoreFp16, CPUFeature::AVX512_FP16),
            {CPUFeature::AMX_TILE, CPUFeature::AMX_INT8, CPUFeature::AMX_BF16,
             CPUFeature::AMX_FP16}),
       /*expect_f32=*/true,
       /*expect_bf16=*/true,
       /*expect_f16=*/false,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"PartialAvx512Fp16MissingVl",
       without(kAvx512CoreFp16, CPUFeature::AVX512VL),
       /*expect_f32=*/true,
       /*expect_bf16=*/false,
       /*expect_f16=*/false,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"PartialAvx512Fp16MissingAvx2",
       without(kAvx512CoreFp16, CPUFeature::AVX2),
       /*expect_f32=*/true,
       /*expect_bf16=*/true,
       /*expect_f16=*/false,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"PartialAmxFp16MissingAmxTile",
       with(kAvx512CoreFp16,
            {CPUFeature::AMX_INT8, CPUFeature::AMX_BF16, CPUFeature::AMX_FP16}),
       /*expect_f32=*/true,
       /*expect_bf16=*/true,
       /*expect_f16=*/true,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
      {"GraniteRapidsAmxFp16",
       with(kAvx512CoreFp16, {CPUFeature::AMX_TILE, CPUFeature::AMX_INT8,
                              CPUFeature::AMX_BF16, CPUFeature::AMX_FP16}),
       /*expect_f32=*/true,
       /*expect_bf16=*/true,
       /*expect_f16=*/true,
       /*expect_f8e5m2=*/true,
       /*expect_f8e4m3fn=*/true,
       /*expect_f8e4m3=*/false},
      {"DiamondRapidsAmxFp8",
       with(kAvx512CoreFp16,
            {CPUFeature::AMX_TILE, CPUFeature::AMX_INT8, CPUFeature::AMX_BF16,
             CPUFeature::AMX_FP16, CPUFeature::AMX_FP8}),
       /*expect_f32=*/true,
       /*expect_bf16=*/true,
       /*expect_f16=*/true,
       /*expect_f8e5m2=*/true,
       /*expect_f8e4m3fn=*/true,
       /*expect_f8e4m3=*/false},
      {"PartialAmxFp8MissingAmxTile",
       with(kAvx512CoreFp16, {CPUFeature::AMX_INT8, CPUFeature::AMX_BF16,
                              CPUFeature::AMX_FP16, CPUFeature::AMX_FP8}),
       /*expect_f32=*/true,
       /*expect_bf16=*/true,
       /*expect_f16=*/true,
       /*expect_f8e5m2=*/false,
       /*expect_f8e4m3fn=*/false,
       /*expect_f8e4m3=*/false},
  };
}

INSTANTIATE_TEST_SUITE_P(
    OnednnUtilIsaRoutingSuite, OnednnUtilIsaRoutingTest,
    ::testing::ValuesIn(GetIsaRoutingCases()),
    [](const ::testing::TestParamInfo<IsaRoutingCase>& info) {
      return info.param.name;
    });

TEST(OnednnUtilAmxIsaTest, BitmaskDistinguishesAmxAndNonAmxIsas) {
  // Non-AMX x86 ISAs.
  EXPECT_FALSE(IsAmxSupportedIsa(dnnl::cpu_isa::isa_default));
  EXPECT_FALSE(IsAmxSupportedIsa(dnnl::cpu_isa::sse41));
  EXPECT_FALSE(IsAmxSupportedIsa(dnnl::cpu_isa::avx2));
  EXPECT_FALSE(IsAmxSupportedIsa(dnnl::cpu_isa::avx2_vnni_2));
  EXPECT_FALSE(IsAmxSupportedIsa(dnnl::cpu_isa::avx512_core));
  EXPECT_FALSE(IsAmxSupportedIsa(dnnl::cpu_isa::avx512_core_bf16));
  EXPECT_FALSE(IsAmxSupportedIsa(dnnl::cpu_isa::avx512_core_fp16));
  // avx10_2_512 (0x201ff, introduced in oneDNN v3.9) > avx512_core_amx (0xfef)
  // numerically without AMX.
  EXPECT_FALSE(IsAmxSupportedIsa(static_cast<dnnl::cpu_isa>(0x201ffu)));
  // avx10_2_ace (0xa03ff, introduced in oneDNN v3.14) without AMX.
  EXPECT_FALSE(IsAmxSupportedIsa(static_cast<dnnl::cpu_isa>(0xa03ffu)));

  // AMX x86 ISAs.
  EXPECT_TRUE(IsAmxSupportedIsa(dnnl::cpu_isa::avx512_core_amx));
  EXPECT_TRUE(IsAmxSupportedIsa(dnnl::cpu_isa::avx512_core_amx_fp16));
  // avx10_2_512_amx_2 (0x22fff, introduced in oneDNN v3.9).
  EXPECT_TRUE(IsAmxSupportedIsa(static_cast<dnnl::cpu_isa>(0x22fffu)));

  // AArch64 ISA values (asimd=0x1, sve_128=0x3, sve_256=0x7, sve_384=0xf,
  // sve_512=0x27).
  for (unsigned aarch64_isa : {0x1u, 0x3u, 0x7u, 0xfu, 0x27u}) {
    EXPECT_FALSE(IsAmxSupportedIsa(static_cast<dnnl::cpu_isa>(aarch64_isa)));
  }
}

struct EffectiveIsaCase {
  std::string name;
  dnnl::cpu_isa isa;
  bool expect_f32;
  bool expect_bf16;
  bool expect_f16;
  bool expect_fp8;
};

class OnednnUtilEffectiveIsaTest
    : public ::testing::TestWithParam<EffectiveIsaCase> {};

TEST_P(OnednnUtilEffectiveIsaTest, GatesTypesByEffectiveCpuIsa) {
  const EffectiveIsaCase& test_case = GetParam();
  EXPECT_EQ(IsSupportedTypeForIsa(F32, test_case.isa), test_case.expect_f32);
  EXPECT_EQ(IsSupportedTypeForIsa(BF16, test_case.isa), test_case.expect_bf16);
  EXPECT_EQ(IsSupportedTypeForIsa(F16, test_case.isa), test_case.expect_f16);
  EXPECT_EQ(IsSupportedTypeForIsa(F8E5M2, test_case.isa), test_case.expect_fp8);
  EXPECT_EQ(IsSupportedTypeForIsa(F8E4M3FN, test_case.isa),
            test_case.expect_fp8);
  EXPECT_FALSE(IsSupportedTypeForIsa(F8E4M3, test_case.isa));
  EXPECT_FALSE(IsSupportedTypeForIsa(F64, test_case.isa));
  EXPECT_FALSE(IsSupportedTypeForIsa(S8, test_case.isa));
}

std::vector<EffectiveIsaCase> GetEffectiveIsaCases() {
  return {
      {"IsaDefault", dnnl::cpu_isa::isa_default, true, false, false, false},
      {"Sse41", dnnl::cpu_isa::sse41, true, false, false, false},
      {"Avx", dnnl::cpu_isa::avx, true, false, false, false},
      {"Avx2", dnnl::cpu_isa::avx2, true, false, false, false},
      {"Avx2Vnni", dnnl::cpu_isa::avx2_vnni, true, false, false, false},
      {"Avx2Vnni2", dnnl::cpu_isa::avx2_vnni_2, true, true, true, false},
      {"Avx512Core", dnnl::cpu_isa::avx512_core, true, false, false, false},
      {"Avx512CoreVnni", dnnl::cpu_isa::avx512_core_vnni, true, false, false,
       false},
      {"Avx512CoreBf16", dnnl::cpu_isa::avx512_core_bf16, true, true, false,
       false},
      {"Avx512CoreFp16", dnnl::cpu_isa::avx512_core_fp16, true, true, true,
       false},
      // DNNL_MAX_CPU_ISA=AVX512_CORE_AMX (0xfef) disables FP8 brgemm_matmul.
      {"Avx512CoreAmx", dnnl::cpu_isa::avx512_core_amx, true, true, true,
       false},
      {"Avx512CoreAmxFp16", dnnl::cpu_isa::avx512_core_amx_fp16, true, true,
       true, true},
      // avx10_2_512 (0x201ff, introduced in oneDNN v3.9) lacks AMX.
      {"Avx10_2_512", static_cast<dnnl::cpu_isa>(0x201ffu), true, true, true,
       false},
      // avx10_2_512_amx_2 (0x22fff, introduced in oneDNN v3.9) omits bit 0x1000
      // from avx512_core_amx_fp16 (0x1fef) but supports FP8.
      {"Avx10_2_512Amx2", static_cast<dnnl::cpu_isa>(0x22fffu), true, true,
       true, true},
      // avx10_2_ace (0xa03ff, introduced in oneDNN v3.14) lacks AMX.
      {"Avx10_2Ace", static_cast<dnnl::cpu_isa>(0xa03ffu), true, true, true,
       false},
      // AArch64 ISA values (asimd=0x1, sve_128=0x3, sve_256=0x7, sve_384=0xf,
      // sve_512=0x27) disable all low-precision types.
      {"Aarch64Asimd", static_cast<dnnl::cpu_isa>(0x1u), true, false, false,
       false},
      {"Aarch64Sve128", static_cast<dnnl::cpu_isa>(0x3u), true, false, false,
       false},
      {"Aarch64Sve256", static_cast<dnnl::cpu_isa>(0x7u), true, false, false,
       false},
      {"Aarch64Sve384", static_cast<dnnl::cpu_isa>(0xfu), true, false, false,
       false},
      {"Aarch64Sve512", static_cast<dnnl::cpu_isa>(0x27u), true, false, false,
       false},
  };
}

INSTANTIATE_TEST_SUITE_P(
    OnednnUtilEffectiveIsaSuite, OnednnUtilEffectiveIsaTest,
    ::testing::ValuesIn(GetEffectiveIsaCases()),
    [](const ::testing::TestParamInfo<EffectiveIsaCase>& info) {
      return info.param.name;
    });

TEST(OnednnUtilHostOracleTest, SupportedTypesDispatchNonReferenceMatmul) {
  EXPECT_TRUE(IsSupportedType(F32));
  EXPECT_FALSE(IsSupportedType(F8E4M3));

  const bool has_amx_tile = HasAMXTile();
  RecordProperty("HasAMXTile", has_amx_tile ? "true" : "false");
  if (has_amx_tile) {
    EXPECT_TRUE(IsSupportedType(BF16));
    EXPECT_TRUE(IsSupportedType(F16));
  } else {
    EXPECT_FALSE(IsSupportedType(F8E5M2));
    EXPECT_FALSE(IsSupportedType(F8E4M3FN));
  }

  dnnl::engine cpu_engine(dnnl::engine::kind::cpu, 0);
  auto check_dtype = [&](PrimitiveType dtype, dnnl::memory::data_type dt,
                         const char* name) {
    if (!IsSupportedType(dtype)) {
      RecordProperty(name, "unsupported");
      return;
    }
    dnnl::memory::desc src_md({16, 16}, dt, dnnl::memory::format_tag::ab);
    dnnl::memory::desc wei_md({16, 16}, dt, dnnl::memory::format_tag::any);
    dnnl::memory::desc dst_md({16, 16}, dt, dnnl::memory::format_tag::ab);
    dnnl::matmul::primitive_desc pd(cpu_engine, src_md, wei_md, dst_md);
    RecordProperty(name, pd.impl_info_str());
    EXPECT_THAT(pd.impl_info_str(), Not(HasSubstr("ref")))
        << "Expected non-reference oneDNN matmul for " << name;
  };

  check_dtype(BF16, ToOneDnnDataType(BF16), "BF16");
  check_dtype(F16, ToOneDnnDataType(F16), "F16");
  check_dtype(F8E5M2, dnnl::memory::data_type::f8_e5m2, "F8E5M2");
  check_dtype(F8E4M3FN, dnnl::memory::data_type::f8_e4m3, "F8E4M3FN");
}

}  // namespace
}  // namespace xla::cpu
