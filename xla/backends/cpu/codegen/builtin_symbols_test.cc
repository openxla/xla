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

#include <gtest/gtest.h>

#include <cmath>

#include "xla/backends/cpu/codegen/builtin_fp16.h"
#include "xla/backends/cpu/runtime/msan_emulated_tls.h"

namespace xla::cpu {
namespace {

TEST(BuiltinSymbolsTest, FindBuiltinSymbol) {
  EXPECT_EQ(FindBuiltinSymbol("expf"),
            reinterpret_cast<void*>(static_cast<float (*)(float)>(expf)));
  EXPECT_EQ(FindBuiltinSymbol("exp"),
            reinterpret_cast<void*>(static_cast<double (*)(double)>(exp)));
  EXPECT_NE(FindBuiltinSymbol("memcpy"), nullptr);
  EXPECT_NE(FindBuiltinSymbol("__truncsfbf2"), nullptr);
  EXPECT_EQ(FindBuiltinSymbol(kMsanEmutlsGetAddressBridgeSymbolName),
            reinterpret_cast<void*>(__xla_cpu_runtime_emutls_get_address));
  EXPECT_EQ(FindBuiltinSymbol("_expf"), nullptr);
  EXPECT_EQ(FindBuiltinSymbol("not_a_builtin"), nullptr);
}

#if !defined(__APPLE__) &&   \
    (defined(__powerpc__) || \
     (defined(__x86_64__) && (defined(__clang__) || !defined(_WIN32))))
// LLVM lowers F16 conversions to these libcalls on PowerPC, and on x86-64
// without F16C (MSVC and MinGW GCC builds do not map them). They must resolve
// to XLA's strong conversions: another runtime in the link can replace the
// weak __gnu_f2h_ieee and __gnu_h2f_ieee.
TEST(BuiltinSymbolsTest, F16LibcallsMapToStrongBuiltinFp16) {
  EXPECT_EQ(FindBuiltinSymbol("__truncsfhf2"),
            reinterpret_cast<void*>(__xla_cpu_runtime_f32_to_f16));
  EXPECT_EQ(FindBuiltinSymbol("__extendhfsf2"),
            reinterpret_cast<void*>(__xla_cpu_runtime_f16_to_f32));
}
#endif  // F16 libcalls mapped to the strong conversions

}  // namespace
}  // namespace xla::cpu
