/* Copyright 2025 The OpenXLA Authors. All Rights Reserved.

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

#include "xla/util/embedded_constant_buffers.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Support/TargetSelect.h"
#include "xla/service/cpu/test_target_triple_helper.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace {

class EmbeddedConstantBuffersTest : public ::testing::Test {
 protected:
  EmbeddedConstantBuffersTest() {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
#if TF_LLVM_RISCV_AVAILABLE
    LLVMInitializeRISCVTargetInfo();
    LLVMInitializeRISCVTarget();
    LLVMInitializeRISCVTargetMC();
    LLVMInitializeRISCVAsmPrinter();
#endif
  }
};

TEST_F(EmbeddedConstantBuffersTest, CreateEmbeddedConstantBuffers) {
  std::vector<uint8_t> data1 = {1, 2, 3};
  std::vector<uint8_t> data2 = {4, 5, 6};

  ConstantToEmbed constant_to_embed1;
  constant_to_embed1.symbol_prefix = "symbol1";
  constant_to_embed1.SerializeIntoBuffer(data1);

  ConstantToEmbed constant_to_embed2;
  constant_to_embed2.symbol_prefix = "symbol2";
  constant_to_embed2.SerializeIntoBuffer(data2);

  std::vector<ConstantToEmbed> constants_to_embed = {constant_to_embed1,
                                                     constant_to_embed2};

  TF_ASSERT_OK_AND_ASSIGN(
      EmbeddedConstantBuffers embedded_constant_buffers,
      CreateEmbeddedConstantBuffers(kTargetTripleForHost,
                                    absl::MakeSpan(constants_to_embed)));

  ASSERT_EQ(embedded_constant_buffers.variable_decls.size(), 2);
  EXPECT_EQ(embedded_constant_buffers.variable_decls[0].variable_name,
            "symbol1_constant_buffer_contents");
  EXPECT_EQ(embedded_constant_buffers.variable_decls[1].variable_name,
            "symbol2_constant_buffer_contents");

  EXPECT_FALSE(embedded_constant_buffers.object_file_data.empty());
}

TEST_F(EmbeddedConstantBuffersTest, SerializeEmptyBuffer) {
  ConstantToEmbed constant;
  constant.symbol_prefix = "empty";
  constant.SerializeIntoBuffer({});
  EXPECT_GT(constant.data().size(), 0);

  TF_ASSERT_OK_AND_ASSIGN(
      EmbeddedConstantBuffers embedded_constant_buffers,
      CreateEmbeddedConstantBuffers(kTargetTripleForHost,
                                    absl::MakeSpan(&constant, 1)));
  EXPECT_FALSE(embedded_constant_buffers.object_file_data.empty());
}

TEST_F(EmbeddedConstantBuffersTest, DoesNotPadBufferToPowerOfTwo) {
  ConstantToEmbed constant;
  constant.symbol_prefix = "non_power_of_two";
  constant.SerializeIntoBuffer(std::vector<uint8_t>(2000, 0xab));
  // With the 64-byte size header, the serialized buffer is 2064 bytes. Verify
  // that the constant is emitted as an exact-sized array rather than an LLVM
  // fixed vector rounded up to the next power of two (4096 bytes).
  ASSERT_EQ(constant.data().size(), 2064);

  TF_ASSERT_OK_AND_ASSIGN(
      EmbeddedConstantBuffers embedded_constant_buffers,
      CreateEmbeddedConstantBuffers(kTargetTripleForHost,
                                    absl::MakeSpan(&constant, 1)));
  EXPECT_GT(embedded_constant_buffers.object_file_data.size(), 2064);
  EXPECT_LT(embedded_constant_buffers.object_file_data.size(), 4096);
}

#if TF_LLVM_RISCV_AVAILABLE
uint32_t ReadRiscvElf64Flags(absl::string_view elf_data) {
  llvm::ELF::Elf64_Ehdr ehdr;
  if (elf_data.size() < sizeof(ehdr)) {
    ADD_FAILURE() << "Expected at least " << sizeof(ehdr)
                  << " bytes for ELF64 header, got " << elf_data.size();
    return 0;
  }
  std::memcpy(&ehdr, elf_data.data(), sizeof(ehdr));
  EXPECT_EQ(ehdr.e_machine, llvm::ELF::EM_RISCV);
  return static_cast<uint32_t>(ehdr.e_flags);
}

TEST_F(EmbeddedConstantBuffersTest, Riscv64TargetFeaturesAndAbiFlags) {
  ConstantToEmbed constant;
  constant.symbol_prefix = "riscv_constant";
  constant.SerializeIntoBuffer({1, 2, 3, 4});

  struct TestCase {
    std::optional<absl::string_view> target_features;
    std::optional<absl::string_view> target_abi;
    uint32_t expected_float_abi;
    bool expect_rvc;
  };
  const TestCase kCases[] = {
      {std::nullopt, std::nullopt, llvm::ELF::EF_RISCV_FLOAT_ABI_DOUBLE, true},
      {"+m,+a,+f", "lp64f", llvm::ELF::EF_RISCV_FLOAT_ABI_SINGLE, false},
      {"+m,+a", "lp64", llvm::ELF::EF_RISCV_FLOAT_ABI_SOFT, false},
      {"+m,+a,+f,+d,+c", "lp64", llvm::ELF::EF_RISCV_FLOAT_ABI_SOFT, true},
  };
  for (const TestCase& tc : kCases) {
    TF_ASSERT_OK_AND_ASSIGN(
        EmbeddedConstantBuffers buffers,
        CreateEmbeddedConstantBuffers("riscv64-unknown-linux-gnu",
                                      absl::MakeSpan(&constant, 1),
                                      tc.target_features, tc.target_abi));
    const uint32_t flags = ReadRiscvElf64Flags(buffers.object_file_data);
    EXPECT_EQ(flags & llvm::ELF::EF_RISCV_FLOAT_ABI, tc.expected_float_abi);
    EXPECT_EQ((flags & llvm::ELF::EF_RISCV_RVC) != 0, tc.expect_rvc);
  }
}

TEST_F(EmbeddedConstantBuffersTest, Riscv64InvalidTargetAbiReturnsError) {
  ConstantToEmbed constant;
  constant.symbol_prefix = "riscv_constant";
  constant.SerializeIntoBuffer({1, 2, 3, 4});

  EXPECT_FALSE(CreateEmbeddedConstantBuffers("riscv64-unknown-linux-gnu",
                                             absl::MakeSpan(&constant, 1),
                                             "+m,+a,+f,+d,+c", "invalid-abi")
                   .ok());
}
#endif  // TF_LLVM_RISCV_AVAILABLE

}  // namespace
}  // namespace xla
