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

#include "xla/backends/cpu/libraries/onednn/onednn_util.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_common.hpp"
#include "xla/backends/cpu/libraries/onednn/onednn_memory_util.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

struct Bf16DotIsaCase {
  std::string name;
  dnnl::cpu_isa isa;
  bool expect_supported;
};

class OnednnUtilBf16DotIsaTest
    : public ::testing::TestWithParam<Bf16DotIsaCase> {};

TEST_P(OnednnUtilBf16DotIsaTest, GatesBf16DotsByEffectiveCpuIsa) {
  const Bf16DotIsaCase& test_case = GetParam();
  EXPECT_EQ(IsBf16DotSupportedForIsa(test_case.isa),
            test_case.expect_supported);
}

std::vector<Bf16DotIsaCase> GetBf16DotIsaCases() {
  return {
      {"IsaDefault", dnnl::cpu_isa::isa_default, false},
      {"Sse41", dnnl::cpu_isa::sse41, false},
      {"Avx", dnnl::cpu_isa::avx, false},
      {"Avx2", dnnl::cpu_isa::avx2, false},
      {"Avx2Vnni", dnnl::cpu_isa::avx2_vnni, false},
      {"Avx2Vnni2", dnnl::cpu_isa::avx2_vnni_2, true},
      // Skylake-X / Cascade Lake and Ice Lake lack native BF16 brgemm_matmul
      // under oneDNN's threadpool runtime and would fall back to ref:any.
      {"Avx512Core", dnnl::cpu_isa::avx512_core, false},
      {"Avx512CoreVnni", dnnl::cpu_isa::avx512_core_vnni, false},
      {"Avx512CoreBf16", dnnl::cpu_isa::avx512_core_bf16, true},
      {"Avx512CoreFp16", dnnl::cpu_isa::avx512_core_fp16, true},
      {"Avx512CoreAmx", dnnl::cpu_isa::avx512_core_amx, true},
      {"Avx512CoreAmxFp16", dnnl::cpu_isa::avx512_core_amx_fp16, true},
      // Future AVX10 ISAs (introduced in oneDNN v3.9 and v3.14).
      {"Avx10_2_512", static_cast<dnnl::cpu_isa>(0x201ffu), true},
      {"Avx10_2_512Amx2", static_cast<dnnl::cpu_isa>(0x22fffu), true},
      {"Avx10_2Ace", static_cast<dnnl::cpu_isa>(0xa03ffu), true},
      // AArch64 ISA encodings (asimd=0x1, sve_128=0x3, sve_256=0x7,
      // sve_384=0xf, sve_512=0x27) do not match x86 BF16 dot masks.
      {"Aarch64Asimd", static_cast<dnnl::cpu_isa>(0x1u), false},
      {"Aarch64Sve128", static_cast<dnnl::cpu_isa>(0x3u), false},
      {"Aarch64Sve256", static_cast<dnnl::cpu_isa>(0x7u), false},
      {"Aarch64Sve384", static_cast<dnnl::cpu_isa>(0xfu), false},
      {"Aarch64Sve512", static_cast<dnnl::cpu_isa>(0x27u), false},
  };
}

INSTANTIATE_TEST_SUITE_P(
    OnednnUtilBf16DotIsaSuite, OnednnUtilBf16DotIsaTest,
    ::testing::ValuesIn(GetBf16DotIsaCases()),
    [](const ::testing::TestParamInfo<Bf16DotIsaCase>& info) {
      return info.param.name;
    });

TEST(OnednnUtilHostOracleTest, SupportedBf16DotDispatchesNonReferenceMatmul) {
  EXPECT_TRUE(IsSupportedDotType(F32));
  EXPECT_FALSE(IsSupportedDotType(F64));
  EXPECT_FALSE(IsSupportedDotType(S8));
  EXPECT_EQ(IsSupportedDotType(BF16),
            IsSupportedType(BF16) &&
                IsBf16DotSupportedForIsa(dnnl::get_effective_cpu_isa()));

  if (!IsSupportedDotType(BF16)) {
    RecordProperty("BF16", "unsupported");
    return;
  }

  dnnl::engine cpu_engine(dnnl::engine::kind::cpu, 0);
  const dnnl::memory::data_type dt = ToOneDnnDataType(BF16);
  dnnl::memory::desc src_md({16, 16}, dt, dnnl::memory::format_tag::ab);
  dnnl::memory::desc wei_md({16, 16}, dt, dnnl::memory::format_tag::any);
  dnnl::memory::desc dst_md({16, 16}, dt, dnnl::memory::format_tag::ab);
  dnnl::matmul::primitive_desc pd(cpu_engine, src_md, wei_md, dst_md);
  RecordProperty("BF16", pd.impl_info_str());
  EXPECT_THAT(pd.impl_info_str(), Not(HasSubstr("ref")))
      << "Expected non-reference oneDNN matmul for BF16";
}

}  // namespace
}  // namespace xla::cpu
