/* Copyright 2023 The OpenXLA Authors.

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

#ifndef XLA_SERVICE_CPU_ONEDNN_UTIL_H_
#define XLA_SERVICE_CPU_ONEDNN_UTIL_H_

#define EIGEN_USE_THREADS

#include <memory>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "oneapi/dnnl/dnnl.hpp"
#include "oneapi/dnnl/dnnl_common.hpp"
#include "oneapi/dnnl/dnnl_threadpool_iface.hpp"
#include "tsl/platform/cpu_info.h"
#include "unsupported/Eigen/CXX11/Tensor"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/cpu/backend_config.pb.h"
#include "xla/service/cpu/onednn_config.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace cpu {

constexpr bool HasCpuIsaMask(dnnl::cpu_isa isa, unsigned mask) {
  return (static_cast<unsigned>(isa) & mask) == mask;
}

constexpr bool IsAmxSupportedIsa(dnnl::cpu_isa isa) {
  // Use a bitmask check because avx10_2_512 (0x201ff) > avx512_core_amx (0xfef)
  // without AMX, while avx10_2_512_amx_2 (0x22fff) includes the 0xfef mask;
  // AArch64 ISA bits (0x0-0x27) safely evaluate to false.
  return HasCpuIsaMask(isa,
                       static_cast<unsigned>(dnnl::cpu_isa::avx512_core_amx));
}

constexpr bool IsSupportedTypeForIsa(xla::PrimitiveType dtype,
                                     dnnl::cpu_isa isa) {
  constexpr unsigned kAvx2Vnni2 =
      static_cast<unsigned>(dnnl::cpu_isa::avx2_vnni_2);
  constexpr unsigned kAvx512CoreBf16 =
      static_cast<unsigned>(dnnl::cpu_isa::avx512_core_bf16);
  constexpr unsigned kAvx512CoreFp16 =
      static_cast<unsigned>(dnnl::cpu_isa::avx512_core_fp16);
  constexpr unsigned kAvx512CoreAmxFp16 =
      static_cast<unsigned>(dnnl::cpu_isa::avx512_core_amx_fp16);
  // Numeric constant for dnnl_cpu_isa_avx10_2_512_amx_2 (introduced in oneDNN
  // v3.9; not available in versions older than v3.9). 0x22fff omits bit 0x1000
  // from avx512_core_amx_fp16 (0x1fef), so check both masks explicitly.
  constexpr unsigned kAvx10_2_512Amx2 = 0x22fffu;

  switch (dtype) {
    case F32:
      return true;
    case BF16:
      return HasCpuIsaMask(isa, kAvx512CoreBf16) ||
             HasCpuIsaMask(isa, kAvx2Vnni2);
    case F16:
      return HasCpuIsaMask(isa, kAvx512CoreFp16) ||
             HasCpuIsaMask(isa, kAvx2Vnni2);
    case F8E5M2:
    case F8E4M3FN:
      return HasCpuIsaMask(isa, kAvx512CoreAmxFp16) ||
             HasCpuIsaMask(isa, kAvx10_2_512Amx2);
    default:
      return false;
  }
}

inline bool HasAMXTile() {
  // Query oneDNN's effective CPU ISA instead of TestCPUFeature(AMX_TILE),
  // which only checks CPUID and misses OS XCR0/XCOMP state
  // (ARCH_REQ_XCOMP_PERM), AMX_INT8/AMX_BF16 + avx512_core_fp16 prerequisites,
  // and DNNL_MAX_CPU_ISA.
  return IsAmxSupportedIsa(dnnl::get_effective_cpu_isa());
}

inline bool IsSupportedType(
    xla::PrimitiveType dtype,
    absl::FunctionRef<bool(tsl::port::CPUFeature)> test_cpu_feature) {
  using tsl::port::CPUFeature;
  const bool is_avx512_core = test_cpu_feature(CPUFeature::AVX512F) &&
                              test_cpu_feature(CPUFeature::AVX512BW) &&
                              test_cpu_feature(CPUFeature::AVX512VL) &&
                              test_cpu_feature(CPUFeature::AVX512DQ);
  const bool is_avx512_core_bf16 = is_avx512_core &&
                                   test_cpu_feature(CPUFeature::AVX512_VNNI) &&
                                   test_cpu_feature(CPUFeature::AVX512_BF16);
  const bool is_avx512_core_fp16 = is_avx512_core_bf16 &&
                                   test_cpu_feature(CPUFeature::AVX2) &&
                                   test_cpu_feature(CPUFeature::AVX_VNNI) &&
                                   test_cpu_feature(CPUFeature::AVX512_FP16);
  const bool is_avx2_vnni_2 = test_cpu_feature(CPUFeature::AVX2) &&
                              test_cpu_feature(CPUFeature::AVX_VNNI) &&
                              test_cpu_feature(CPUFeature::AVX_VNNI_INT8) &&
                              test_cpu_feature(CPUFeature::AVX_NE_CONVERT);
  const bool is_amx_fp16 = is_avx512_core_fp16 &&
                           test_cpu_feature(CPUFeature::AMX_TILE) &&
                           test_cpu_feature(CPUFeature::AMX_INT8) &&
                           test_cpu_feature(CPUFeature::AMX_BF16) &&
                           test_cpu_feature(CPUFeature::AMX_FP16);
  const bool is_amx_fp8 = is_amx_fp16 && test_cpu_feature(CPUFeature::AMX_FP8);

  // TODO(intel-tf): Enable more types.
  switch (dtype) {
    case F32:
      return true;
    case BF16:
      return is_avx512_core_bf16 || is_avx2_vnni_2;
    case F16:
      return is_avx512_core_fp16 || is_avx2_vnni_2;
    case F8E5M2:
    case F8E4M3FN:
      if (is_amx_fp8) {
        return true;
      }
      if (is_amx_fp16) {
        LOG_FIRST_N(INFO, 1) << "XLA:CPU FP8 dispatched via oneDNN AMX-FP16 "
                                "emulation path (no native AMX-FP8 on host).";
        return true;
      }
      return false;
    default:
      return false;
  }
}

inline bool IsSupportedType(xla::PrimitiveType dtype) {
  if (!IsSupportedTypeForIsa(dtype, dnnl::get_effective_cpu_isa())) {
    return false;
  }
  return IsSupportedType(dtype, tsl::port::TestCPUFeature);
}

struct FusedOperandsRef {
  const std::vector<void*>& bufs;
  std::vector<std::pair<int, dnnl::memory>>& postop_args;
};

typedef BackendConfig::BackendConfigOneofCase BackendConfigOneofCase;

// These template functions must have explicit specialization at the definition
// site.
template <BackendConfigOneofCase config>
dnnl::memory::desc GetSrcWeightMemDesc(HloInstruction*, const Shape&);

template <BackendConfigOneofCase config, typename TransformationType = void>
struct PrimitiveTrait;

template <BackendConfigOneofCase config>
std::unique_ptr<typename PrimitiveTrait<config>::primitive_desc>
CreateOneDnnPrimDesc(HloInstruction*);

template <BackendConfigOneofCase config>
typename PrimitiveTrait<config>::pointer_type GetKernelConfig(
    absl::StatusOr<BackendConfig>*);

dnnl::post_ops PopulateOneDnnPostOps(
    const dnnl::engine& cpu_engine,
    const std::vector<dnnl::memory::desc>& fused_mds,
    const OneDnnFusionConfig* fusion_config,
    FusedOperandsRef* fused_operands_ref = nullptr,
    dnnl::memory::desc* bias_md = nullptr);

}  // namespace cpu
}  // namespace xla

#endif  // XLA_SERVICE_CPU_ONEDNN_UTIL_H_
