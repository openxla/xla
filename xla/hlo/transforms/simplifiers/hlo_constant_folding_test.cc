/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/hlo/transforms/simplifiers/hlo_constant_folding.h"

#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "tsl/platform/statusor.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/transforms/simplifiers/flatten_call_graph.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/permutation_util.h"
#include "xla/primitive_util.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {

struct HloConstantFoldingTestPeer {
  static int64_t LoadSlowOpCounter() {
    return HloConstantFolding::slow_op_counter_.load(std::memory_order_relaxed);
  }
  static void StoreSlowOpCounter(int64_t value) {
    HloConstantFolding::slow_op_counter_.store(value,
                                               std::memory_order_relaxed);
  }
};

namespace {

using ::absl_testing::IsOkAndHolds;

namespace op = xla::testing::opcode_matchers;
namespace m = xla::match;
using HloConstantFoldingTest = HloHardwareIndependentTestBase;

TEST_F(HloConstantFoldingTest, ConvertF32ToS64) {
  HloComputation::Builder builder(TestName());
  HloInstruction* input = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(42.0f)));
  builder.AddInstruction(
      HloInstruction::CreateConvert(ShapeUtil::MakeShape(S64, {}), input));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Convert().WithOperand(0, m::Op().Is(input))));

  HloConstantFolding const_folder;
  TF_ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(module.get()));
  EXPECT_TRUE(result);

  EXPECT_THAT(computation->root_instruction(), GmockMatch(m::Constant()));
  EXPECT_EQ(
      computation->root_instruction()->literal().GetFirstElement<int64_t>(),
      42);
}

TEST_F(HloConstantFoldingTest, ConvertS64ToF32) {
  HloComputation::Builder builder(TestName());
  HloInstruction* input = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int64_t>(42)));
  builder.AddInstruction(
      HloInstruction::CreateConvert(ShapeUtil::MakeShape(F32, {}), input));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Convert().WithOperand(0, m::Op().Is(input))));

  HloConstantFolding const_folder;
  TF_ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(module.get()));
  EXPECT_TRUE(result);

  EXPECT_THAT(computation->root_instruction(), GmockMatch(m::Constant()));
  EXPECT_EQ(computation->root_instruction()->literal().GetFirstElement<float>(),
            42.0f);
}

TEST_F(HloConstantFoldingTest, ConvertF32ArrayToS64Array) {
  HloComputation::Builder builder(TestName());
  HloInstruction* input = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR1<float>({42.0f, 19.0f})));
  builder.AddInstruction(
      HloInstruction::CreateConvert(ShapeUtil::MakeShape(S64, {2}), input));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_THAT(computation->root_instruction(),
              GmockMatch(m::Convert().WithOperand(0, m::Op().Is(input))));

  HloConstantFolding const_folder;
  TF_ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(module.get()));
  EXPECT_TRUE(result);

  EXPECT_THAT(computation->root_instruction(), GmockMatch(m::Constant()));
  EXPECT_EQ(computation->root_instruction()->literal().Get<int64_t>({0}), 42);
  EXPECT_EQ(computation->root_instruction()->literal().Get<int64_t>({1}), 19);
}

TEST_F(HloConstantFoldingTest, Concatenate) {
  const struct TestConfig {
    int concat_dimension;
    std::vector<int64_t> dimensions;
    std::vector<int64_t> concat_sizes;
  } test_configs[] = {
      {1, {11, 0, 7, 5, 9}, {2, 5, 7, 11}},
      {3, {1, 4, 17, 0, 8}, {1, 3, 9, 12}},
  };

  for (auto& test_config : test_configs) {
    HloComputation::Builder builder(TestName());
    std::vector<int64_t> dimensions(test_config.dimensions.begin(),
                                    test_config.dimensions.end());
    int64_t concat_size = 0;
    std::vector<HloInstruction*> operands;
    for (auto csize : test_config.concat_sizes) {
      dimensions[test_config.concat_dimension] = csize;
      concat_size += csize;
      auto literal = LiteralUtil::CreateFromDimensions(F32, dimensions);
      HloInstruction* insn = builder.AddInstruction(
          HloInstruction::CreateConstant(std::move(literal)));
      operands.push_back(insn);
    }
    dimensions[test_config.concat_dimension] = concat_size;
    Shape shape = ShapeUtil::MakeShape(F32, dimensions);
    builder.AddInstruction(HloInstruction::CreateConcatenate(
        shape, operands, test_config.concat_dimension));
    auto module = CreateNewVerifiedModule();
    auto computation = module->AddEntryComputation(builder.Build());

    HloConstantFolding const_folder;
    TF_ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(module.get()));
    EXPECT_TRUE(result);

    HloInstruction* root = computation->root_instruction();
    EXPECT_THAT(root, GmockMatch(m::Constant()));
    EXPECT_TRUE(ShapeUtil::Equal(root->shape(), shape));
  }
}

TEST_F(HloConstantFoldingTest, Slice) {
  HloComputation::Builder builder(TestName());
  const int64_t dimensions[] = {11, 8, 7, 5, 9};
  const int64_t slice_start[] = {4, 2, 3, 1, 5};
  const int64_t slice_limits[] = {10, 8, 6, 5, 9};
  const int64_t slice_strides[] = {1, 1, 1, 1, 1};
  TF_ASSERT_OK_AND_ASSIGN(auto literal,
                          LiteralUtil::CreateRandomLiteral<F32>(
                              ShapeUtil::MakeShape(F32, dimensions), 0.0, 1.0));
  HloInstruction* literal_instruction = builder.AddInstruction(
      HloInstruction::CreateConstant(std::move(literal)));
  Shape shape = ShapeUtil::MakeShape(F32, {6, 6, 3, 4, 4});
  builder.AddInstruction(HloInstruction::CreateSlice(
      shape, literal_instruction, slice_start, slice_limits, slice_strides));
  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  HloConstantFolding const_folder;
  TF_ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(module.get()));
  EXPECT_TRUE(result);

  HloInstruction* root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Constant()));
  EXPECT_TRUE(ShapeUtil::Equal(root->shape(), shape));
}

TEST_F(HloConstantFoldingTest, TransposeConstantFold) {
  HloComputation::Builder builder(TestName());
  const int64_t dimensions[] = {11, 8, 7, 5, 9};
  TF_ASSERT_OK_AND_ASSIGN(auto literal,
                          LiteralUtil::CreateRandomLiteral<F32>(
                              ShapeUtil::MakeShape(F32, dimensions), 0.0, 1.0));
  auto literal_clone = literal.Clone();
  HloInstruction* literal_instruction = builder.AddInstruction(
      HloInstruction::CreateConstant(std::move(literal)));
  Shape shape = ShapeUtil::MakeShape(F32, {8, 7, 11, 9, 5});
  const int64_t permutation[] = {1, 2, 0, 4, 3};
  builder.AddInstruction(
      HloInstruction::CreateTranspose(shape, literal_instruction, permutation));
  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  HloConstantFolding const_folder;
  TF_ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(module.get()));
  EXPECT_TRUE(result);

  HloInstruction* root = computation->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Constant()));
  EXPECT_TRUE(ShapeUtil::Compatible(root->shape(), shape));

  using NativeT = typename primitive_util::PrimitiveTypeToNative<F32>::type;
  bool matched = true;
  root->literal().EachCell<NativeT>(
      [&](absl::Span<const int64_t> indices, NativeT value) {
        std::vector<int64_t> rindexes = PermuteInverse(indices, permutation);
        matched = matched && (value == literal_clone.Get<NativeT>(rindexes));
      });
  EXPECT_TRUE(matched);
}

const char* const kConstantFoldReduce = R"(
  HloModule ConstantFoldReduce

  add {
    a = s32[] parameter(0)
    b = s32[] parameter(1)
    ROOT add = s32[] add(a, b)
  }

  ENTRY r {
    x = s32[3] constant({1, 2, 3})
    init = s32[] constant(0)
    ROOT reduce = s32[] reduce(x, init), dimensions={0}, to_apply=add
  })";

TEST_F(HloConstantFoldingTest, ConstantFoldReduce) {
  TF_ASSERT_OK_AND_ASSIGN(auto m,
                          ParseAndReturnVerifiedModule(kConstantFoldReduce));
  HloConstantFolding const_folder;
  TF_ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(m.get()));
  EXPECT_TRUE(result);

  EXPECT_EQ(6, m->entry_computation()
                   ->root_instruction()
                   ->literal()
                   .GetFirstElement<int32_t>());
}

constexpr absl::string_view kConstantFoldReduceWithMetadata = R"(
  HloModule ConstantFoldReduce

  add {
    a = s32[] parameter(0)
    b = s32[] parameter(1)
    ROOT add = s32[] add(a, b)
  }

  ENTRY r {
    x = s32[3] constant({1, 2, 3}), metadata={op_name="constant"}
    init = s32[] constant(0), metadata={op_name="zero_constant"}
    ROOT reduce = s32[] reduce(x, init), metadata={op_name="reduce"}, dimensions={0}, to_apply=add
  })";

TEST_F(HloConstantFoldingTest, ConstantFoldReduceCheckMetadata) {
  TF_ASSERT_OK_AND_ASSIGN(
      auto m, ParseAndReturnVerifiedModule(kConstantFoldReduceWithMetadata));
  HloConstantFolding const_folder;
  TF_ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(m.get()));
  EXPECT_TRUE(result);
  OpMetadata reduce_metadata;
  reduce_metadata.set_op_name("reduce");
  EXPECT_THAT(m->entry_computation()->root_instruction(),
              AllOf(op::Constant(), op::Metadata(reduce_metadata)));
}

TEST_F(HloConstantFoldingTest, ConstantFoldReduceNoLayout) {
  TF_ASSERT_OK_AND_ASSIGN(auto m,
                          ParseAndReturnVerifiedModule(kConstantFoldReduce));
  HloInstruction* add = (*m->computations().begin())->root_instruction();
  LayoutUtil::ClearLayout(add->mutable_shape());

  HloConstantFolding const_folder;
  TF_ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(m.get()));
  EXPECT_TRUE(result);

  EXPECT_EQ(6, m->entry_computation()
                   ->root_instruction()
                   ->literal()
                   .GetFirstElement<int32_t>());
}

const char* const kConstantFoldLargePad = R"(
  HloModule ConstantFoldLargePad

  ENTRY r {
    a = f32[1,1,1] constant({{{7}}})
    b = f32[] constant(42)
    ROOT pad = f32[2048,2048,128] pad(a, b), padding=1024_1023x1024_1023x64_63
  })";

TEST_F(HloConstantFoldingTest, DoesNotFoldLargePad) {
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kConstantFoldLargePad));
  HloConstantFolding const_folder;
  TF_ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(module.get()));
  EXPECT_FALSE(result);

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Pad(m::Constant(), m::Constant())));
}

// The evaluator cannot evaluate an elementwise operation whose operands have
// different element types, so such an operation must be left unfolded.
TEST_F(HloConstantFoldingTest, DoesNotFoldMixedPrecisionElementwise) {
  const char* const kModule = R"(
  HloModule m

  ENTRY r {
    a = f16[4] constant({1, 2, 3, 4})
    b = f32[4] constant({1, 2, 3, 4})
    ROOT add = f32[4] add(a, b)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModule));
  HloConstantFolding const_folder;
  ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(module.get()));
  EXPECT_FALSE(result);

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Add(m::Constant(), m::Constant())));
}

TEST_F(HloConstantFoldingTest, ConstantFoldShuffleRotate) {
  const char* const kModuleStr = R"(
    HloModule fold_shuffle

    ENTRY r {
      vec = f32[5]{0} constant({1.0, 2.0, 3.0, 4.0, 5.0})
      ROOT const = f32[5]{0} shuffle(vec), dimensions={0}, mode=rotate,
        shifts={2}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding const_folder;
  EXPECT_THAT(const_folder.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Constant()));
  EXPECT_EQ(module->entry_computation()->root_instruction()->literal(),
            LiteralUtil::CreateR1<float>({3.0f, 4.0f, 5.0f, 1.0f, 2.0f}));
}

TEST_F(HloConstantFoldingTest, ConstantFoldShuffleRotateWithoutFloatArith) {
  const char* const kModuleStr = R"(
    HloModule fold_shuffle_no_float_arith

    ENTRY r {
      vec = f32[5]{0} constant({1.0, 2.0, 3.0, 4.0, 5.0})
      ROOT const = f32[5]{0} shuffle(vec), dimensions={0}, mode=rotate,
        shifts={2}
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding::Options options;
  options.fold_float_arithmetic = false;
  HloConstantFolding const_folder(options);
  EXPECT_THAT(const_folder.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Constant()));
  EXPECT_EQ(module->entry_computation()->root_instruction()->literal(),
            LiteralUtil::CreateR1<float>({3.0f, 4.0f, 5.0f, 1.0f, 2.0f}));
}

TEST_F(HloConstantFoldingTest, DoesNotFoldPadBroadcast) {
  const char* const kConstantFoldPadBroadcast = R"(
  HloModule ConstantFoldLargePad

  ENTRY r {
    a = f32[] constant(239)
    broadcast_a = f32[4] broadcast(a), dimensions={}
    b = f32[] constant(42)
    ROOT pad = f32[8] pad(f32[4] broadcast_a, f32[] b), padding=4_0
  })";
  TF_ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(kConstantFoldPadBroadcast));
  HloConstantFolding const_folder;
  TF_ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(module.get()));
  EXPECT_FALSE(result);

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Pad(m::Broadcast(), m::Constant())));
}

TEST_F(HloConstantFoldingTest, DoesNotFoldSlicesWithLargeOperand) {
  const char* const kModuleStr = R"(
  HloModule test

  ENTRY r {
    a = f32[] constant(42)
    broadcast = f32[1000000000]{0} broadcast(a), dimensions={}
    slice1 = f32[10000]{0} slice(broadcast), slice={[0:10000]}
    slice2 = f32[10000]{0} slice(broadcast), slice={[10000:20000]}
    ROOT add = f32[10000]{0} add(slice1, slice2)
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding const_folder;
  TF_ASSERT_OK_AND_ASSIGN(bool result, const_folder.Run(module.get()));
  EXPECT_FALSE(result);

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Add(m::Slice(), m::Slice())));
}

TEST_F(HloConstantFoldingTest, DontFoldSubcomputationContainingAfterAll) {
  const char* const kModuleStr = R"(
  HloModule test

  Fn {
    tok = token[] after-all()
    ROOT root = f32[10] iota(), iota_dimension=0
  }

  ENTRY entry {
    ROOT call = f32[10] call(), to_apply=Fn
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(HloConstantFoldingTest,
       DontFoldSubcomputationTransitivelyContainingRng) {
  const char* const kModuleStr = R"(
  HloModule test

  InnerFn {
    c0 = f32[] constant(0)
    c1 = f32[] constant(1)
    ROOT rng = f32[10] rng(c0, c1), distribution=rng_uniform
  }

  Fn {
    ROOT fusion = f32[10] fusion(), kind=kLoop, calls=InnerFn
  }

  ENTRY entry {
    ROOT call = f32[10] call(), to_apply=Fn
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(HloConstantFoldingTest, ConstantFoldCopyOp) {
  // Replace %copy.3 with %constant.2
  const char* const kModuleStr = R"(
  HloModule m
  ENTRY main {
    %p0 = f32[] parameter(0)
    %constant.2 = f32[] constant(0)
    ROOT %copy.3 = f32[] copy(f32[] %constant.2)
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Constant()));
}

TEST_F(HloConstantFoldingTest, DontFoldCopyOp_NonSafelyRemovableOp) {
  // copy.3 is not SafelyRemovable (has control-predecessors)
  // Skip ConstantFolding
  const char* const kModuleStr = R"(
  HloModule m
  ENTRY main {
    %p0 = f32[] parameter(0)
    %copy.1 = f32[] copy(f32[] %p0)
    %constant.2 = f32[] constant(0)
    ROOT %copy.3 = f32[] copy(f32[] %constant.2), control-predecessors={%copy.1}
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(HloConstantFoldingTest, FoldOpsWhereOneOperandIsBroadcast) {
  const char* const kModuleStr = R"(
  HloModule test

  ENTRY entry {
    not_folded1 = f32[4] broadcast(f32[] constant(1))
    not_folded2 = add(f32[4] broadcast(f32[] constant(2)),
                      f32[4] broadcast(f32[] constant(3)))
    folded1 = add(f32[4] broadcast(f32[] constant(5)),
                  f32[4] constant({0,1,2,3}))
    folded2 = add(f32[4] constant({0,1,2,3}),
                  f32[4] broadcast(f32[] constant(5)))
    ROOT root = tuple(not_folded1, not_folded2, folded1, folded2)
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Broadcast(m::Constant()),
                                  m::Add(m::Broadcast(m::Constant()),
                                         m::Broadcast(m::Constant())),
                                  m::Constant(),
                                  m::Constant()  //
                                  )));
}

TEST_F(HloConstantFoldingTest, AgressiveFoldOpsWhereBothOperandAreBroadcast) {
  const char* const kModuleStr = R"(
  HloModule test

  ENTRY entry {
    not_folded1 = f32[4] broadcast(f32[] constant(1))
    folded1 = add(f32[4] broadcast(f32[] constant(2)),
                      f32[4] broadcast(f32[] constant(3)))
    folded2 = add(f32[4] broadcast(f32[] constant(5)),
                  f32[4] constant({0,1,2,3}))
    folded3 = add(f32[4] constant({0,1,2,3}),
                  f32[4] broadcast(f32[] constant(5)))
    ROOT root = tuple(not_folded1, folded1, folded2, folded3)
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding(HloConstantFolding::Level::kAggressive);
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Broadcast(m::Constant()),
                                  m::Constant(),  //
                                  m::Constant(),  //
                                  m::Constant()   //
                                  )));
}

TEST_F(HloConstantFoldingTest, FoldOpsWhereOneOperandIsIota) {
  const char* const kModuleStr = R"(
  HloModule test

  ENTRY entry {
    iota = f32[4] iota(), iota_dimension=0
    not_folded1 = add(f32[4] iota,
                      f32[4] iota)
    folded1 = add(f32[4] iota,
                  f32[4] constant({0,1,2,3}))
    folded2 = add(f32[4] constant({0,1,2,3}),
                  f32[4] iota)
    ROOT root = tuple(iota, not_folded1, folded1, folded2)
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Iota(),                     //
                                  m::Add(m::Iota(), m::Iota()),  //
                                  m::Constant(),                 //
                                  m::Constant())));
}

TEST_F(HloConstantFoldingTest, FoldInt4Ops) {
  const char* const kModuleStr = R"(
  HloModule test

  ENTRY entry {
    c0 = s4[2]{0:E(4)} constant({1, 2})
    c1 = s4[2]{0:E(4)} constant({3, 4})
    add1 = s4[2]{0:E(4)} add(c0, c1)
    c2 = s4[]{:E(4)} constant(5)
    add2 = s4[2]{0:E(4)} add(c0, s4[2]{0:E(4)} broadcast(c2))
    ROOT root = tuple(add1, add2)
  })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  auto is_4_bit = [](const HloInstruction* instr) {
    return instr->shape().layout().element_size_in_bits() == 4;
  };
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Constant().WithPredicate(is_4_bit),
                                  m::Constant().WithPredicate(is_4_bit))));
}

TEST_F(HloConstantFoldingTest, BigReduceWindow) {
  constexpr absl::string_view kModuleStr = R"(
    HloModule test

    add_bf16 {
      lhs = bf16[] parameter(0)
      rhs = bf16[] parameter(1)
      ROOT add = bf16[] add(lhs, rhs)
    }

    ENTRY accumulated_all_reduce {
      x = bf16[160,10,10,512]{3,2,1,0} broadcast(bf16[] constant(1.0))
      init = bf16[] constant(0)
      ROOT reduce-window = reduce-window(x, init), window={size=1x2x2x1 stride=1x2x2x1}, to_apply=add_bf16
    }
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
}

TEST_F(HloConstantFoldingTest, TimingConsumingTest) {
  constexpr absl::string_view mod_str = R"(
    HloModule jit_f, entry_computation_layout={()->f32[]}
    region_0.4 {
      Arg_0.5 = f32[] parameter(0)
      Arg_1.6 = f32[] parameter(1)
      ROOT add.7 = f32[] add(Arg_0.5, Arg_1.6)
    }

    ENTRY main.9 {
      constant.1 = f32[] constant(1)
      broadcast.2 = f32[32,999,40,512]{3,2,1,0} broadcast(constant.1), dimensions={}
      constant.3 = f32[] constant(0)
      ROOT reduce.8 = f32[] reduce(broadcast.2, constant.3), dimensions={0,1,2,3}, to_apply=region_0.4
    }
   )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(mod_str));
  HloConstantFolding const_fold;
  TF_ASSERT_OK_AND_ASSIGN(bool result, RunHloPass(&const_fold, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(HloConstantFoldingTest, FoldWhile) {
  constexpr absl::string_view mod_str = R"(
    HloModule test
    condition_fn
    {
      parameter = (s32[], s32[10]) parameter(0)
      index = s32[] get-tuple-element(parameter), index=0
      ROOT compare.1 = pred[] compare(index, s32[] constant(5)), direction=LT
    }

    body_fn
    {
      parameter = (s32[], s32[10]) parameter(0)
      index = s32[] get-tuple-element(parameter), index=0
      value = s32[10] get-tuple-element(parameter), index=1
      incremented = s32[] add(index, s32[] constant(1))
      ROOT result = (s32[], s32[10]) tuple(incremented, value)
    }

    ENTRY main.9 {
      constant.1 = s32[] constant(0)
      broadcast.1 = s32[10] broadcast(s32[] constant(1))
      tuple_arg = (s32[], s32[10]) tuple(constant.1, broadcast.1)
      ROOT while = (s32[], s32[10]) while(tuple_arg), condition=condition_fn, body=body_fn
    }
   )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(mod_str));
  HloConstantFolding const_fold(HloConstantFolding::Level::kAggressive);
  TF_ASSERT_OK_AND_ASSIGN(bool result, RunHloPass(&const_fold, module.get()));
  EXPECT_TRUE(result);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Constant()));
}

TEST_F(HloConstantFoldingTest, FoldCall) {
  const char* const kModuleStr = R"(
    HloModule test

    Fn {
      param0 = f32[] parameter(0)
      param1 = f32[] parameter(1)
      ROOT add = f32[] add(param0, param1)
    }

    ENTRY entry {
      constant.0 = f32[] constant(1)
      constant.1 = f32[] constant(2)
      ROOT call = f32[] call(constant.0, constant.1), to_apply=Fn
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Constant()));
}

TEST_F(HloConstantFoldingTest, FoldCallToFft) {
  const char* const kModuleStr = R"(
    HloModule test

    Fn {
      param0 = c64[8] parameter(0)
      ROOT fft = c64[8] fft(param0), fft_type=FFT, fft_length={32}
    }

    ENTRY entry {
      constant.0 = c64[8] constant({(0,0), (0,0), (0,0), (0,0), (0,0), (0,0), (0,0), (0,0)})
      ROOT call = c64[8] call(constant.0), to_apply=Fn
    })";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(HloConstantFoldingTest, InterproceduralSingleCallsite) {
  const char* const kModuleStr = R"(
    HloModule test

    Fn {
      param0 = f32[8] parameter(0)
      param1 = f32[8] parameter(1)
      iota = f32[8] iota(), iota_dimension=0
      add.0 = f32[8] add(param0, iota)
      ROOT add.1 = f32[8] add(add.0, param1)
    }

    ENTRY entry {
      entry.param = f32[8] parameter(0)
      constant.0 = f32[8] constant({1, -1, 1, -1, 1, -1, 1, -1})
      ROOT call = f32[8] call(constant.0, entry.param), to_apply=Fn
    })";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  HloComputation* fn = module->GetComputationWithName("Fn");
  EXPECT_THAT(fn->root_instruction(),
              GmockMatch(m::Add(m::Constant(), m::Parameter(1))));
}

TEST_F(HloConstantFoldingTest, InterproceduralMultipleCallsites) {
  const char* const kModuleStr = R"(
    HloModule test

    Fn {
      param0 = f32[8] parameter(0)
      param1 = f32[8] parameter(1)
      iota = f32[8] iota(), iota_dimension=0
      add.0 = f32[8] add(param0, iota)
      ROOT add.1 = f32[8] add(add.0, param1)
    }

    ENTRY entry {
      entry.param0 = f32[8] parameter(0)
      entry.param1 = f32[8] parameter(1)
      constant.0 = f32[8] constant({1, -1, 1, -1, 1, -1, 1, -1})
      call.0 = f32[8] call(constant.0, entry.param0), to_apply=Fn
      call.1 = f32[8] call(constant.0, entry.param1), to_apply=Fn
      ROOT add = f32[8] add(call.0, call.1)
    })";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  HloComputation* fn = module->GetComputationWithName("Fn");
  EXPECT_THAT(fn->root_instruction(),
              GmockMatch(m::Add(m::Constant(), m::Parameter(1))));
}

TEST_F(HloConstantFoldingTest,
       InterproceduralMultipleCallsitesDifferentConstants) {
  const char* const kModuleStr = R"(
    HloModule test

    Fn {
      param0 = f32[8] parameter(0)
      param1 = f32[8] parameter(1)
      iota = f32[8] iota(), iota_dimension=0
      add.0 = f32[8] add(param0, iota)
      ROOT add.1 = f32[8] add(add.0, param1)
    }

    ENTRY entry {
      entry.param0 = f32[8] parameter(0)
      entry.param1 = f32[8] parameter(1)
      constant.0 = f32[8] constant({1, -1, 1, -1, 1, -1, 1, -1})
      constant.1 = f32[8] constant({2, -2, 2, -2, 2, -2, 2, -2})
      call.0 = f32[8] call(constant.0, entry.param0), to_apply=Fn
      call.1 = f32[8] call(constant.1, entry.param1), to_apply=Fn
      ROOT add = f32[8] add(call.0, call.1)
    })";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
}

TEST_F(HloConstantFoldingTest, InterproceduralMultipleCallsitesSomeConstants) {
  const char* const kModuleStr = R"(
    HloModule test

    Fn {
      param0 = f32[] parameter(0)
      param1 = f32[] parameter(1)
      param2 = f32[] parameter(2)
      param3 = f32[] parameter(3)
      mul = f32[] multiply(param0, param1)
      sub = f32[] subtract(mul, param2)
      ROOT add = f32[] add(sub, param3)
    }

    ENTRY entry {
      entry.param = f32[] parameter(0)
      constant.0 = f32[] constant(1)
      constant.1 = f32[] constant(2)
      call.0 = f32[] call(constant.0, constant.1, entry.param, constant.1), to_apply=Fn
      call.1 = f32[] call(constant.0, entry.param, constant.0, constant.1), to_apply=Fn
      ROOT add = f32[] add(call.0, call.1)
    })";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  HloComputation* fn = module->GetComputationWithName("Fn");
  EXPECT_THAT(
      fn->root_instruction(),
      GmockMatch(m::Add(m::Subtract(m::ConstantScalar(2), m::Parameter(2)),
                        m::ConstantScalar(2))));
}

TEST_F(HloConstantFoldingTest,
       InterproceduralMultipleCallsitesSomeDifferentConstants) {
  const char* const kModuleStr = R"(
    HloModule test

    Fn {
      param0 = f32[8] parameter(0)
      param1 = f32[8] parameter(1)
      param2 = f32[8] parameter(2)
      iota = f32[8] iota(), iota_dimension=0
      add.0 = f32[8] add(param0, iota)
      add.1 = f32[8] add(add.0, param1)
      ROOT sub = f32[8] subtract(add.1, param2)
    }

    ENTRY entry {
      entry.param0 = f32[8] parameter(0)
      entry.param1 = f32[8] parameter(1)
      constant.0 = f32[8] constant({1, -1, 1, -1, 1, -1, 1, -1})
      constant.1 = f32[8] constant({2, -2, 2, -2, 2, -2, 2, -2})
      call.0 = f32[8] call(constant.0, entry.param0, constant.0), to_apply=Fn
      call.1 = f32[8] call(constant.1, entry.param1, constant.0), to_apply=Fn
      ROOT add = f32[8] add(call.0, call.1)
    })";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  HloComputation* fn = module->GetComputationWithName("Fn");
  EXPECT_THAT(fn->root_instruction(),
              GmockMatch(m::Subtract(m::Add(m::Constant(), m::Parameter(1)),
                                     m::Constant())));
}

TEST_F(HloConstantFoldingTest, InterproceduralDeadParameter) {
  const char* const kModuleStr = R"(
    HloModule test

    Fn {
      param0 = f32[8] parameter(0)
      param1 = f32[8] parameter(1)
      iota = f32[8] iota(), iota_dimension=0
      ROOT add.1 = f32[8] add(iota, param1)
    }

    ENTRY entry {
      entry.param = f32[8] parameter(0)
      constant.0 = f32[8] constant({1, -1, 1, -1, 1, -1, 1, -1})
      ROOT call = f32[8] call(constant.0, entry.param), to_apply=Fn
    })";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(HloConstantFoldingTest,
       InterproceduralMultipleCallsitesDeterministicResults) {
  const char* const kModuleStr = R"(
    HloModule test

    Fn {
      param0 = f32[8] parameter(0)
      param1 = f32[8] parameter(1)
      param2 = f32[8] parameter(2)
      ROOT add.1 = f32[8] add(param0, param1)
    }

    ENTRY entry {
      entry.param0 = f32[8] parameter(0)
      entry.param1 = f32[8] parameter(1)
      entry.param2 = f32[8] parameter(2)
      constant.0.0 = f32[8] constant({1, -1, 1, -1, 1, -1, 1, -1})
      constant.0.1 = f32[8] constant({1, -1, 1, -1, 1, -1, 1, -1})
      constant.0.2 = f32[8] constant({1, -1, 1, -1, 1, -1, 1, -1})
      constant.1 = f32[8] constant({1, -1, 1, -1, 1, -1, 1, -2})
      constant.2 = f32[8] constant({1, -1, 1, -1, 1, -1, 1, -3})
      constant.3 = f32[8] constant({1, -1, 1, -1, 1, -1, 1, -4})
      call.0 = f32[8] call(constant.0.0, constant.1, entry.param0), to_apply=Fn
      call.1 = f32[8] call(constant.0.1, constant.2, entry.param1), to_apply=Fn
      call.3 = f32[8] call(constant.0.2, constant.3, entry.param2), to_apply=Fn
      add = f32[8] add(call.0, call.1)
      ROOT add.2 = f32[8] add(add, call.3)
    })";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  TF_ASSERT_OK_AND_ASSIGN(bool result,
                          RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  HloComputation* fn = module->GetComputationWithName("Fn");
  std::string constant_name;
  for (HloInstruction* inst : fn->instructions()) {
    if (inst->opcode() == HloOpcode::kConstant) {
      constant_name = inst->name();
      break;
    }
  }
  EXPECT_GT(constant_name.size(), 0);
  // Run the pass repeatedly and check the result is deterministic.
  for (int i = 0; i < 10; ++i) {
    TF_ASSERT_OK_AND_ASSIGN(auto module,
                            ParseAndReturnVerifiedModule(kModuleStr));
    HloConstantFolding constant_folding;
    TF_ASSERT_OK_AND_ASSIGN(bool result,
                            RunHloPass(&constant_folding, module.get()));
    EXPECT_TRUE(result);
    HloComputation* fn = module->GetComputationWithName("Fn");
    std::string new_constant_name;
    for (HloInstruction* inst : fn->instructions()) {
      if (inst->opcode() == HloOpcode::kConstant) {
        new_constant_name = inst->name();
        break;
      }
    }
    EXPECT_EQ(constant_name, new_constant_name);
  }
}

TEST_F(HloConstantFoldingTest, DontFoldGetRngSeed) {
  const char* const kModuleStr = R"(
    HloModule test
    ENTRY entry {
      ROOT call = u64[] custom-call(), custom_call_target="GetRngSeed"
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(HloConstantFoldingTest, DontFoldOptimizationBarrier) {
  const char* const kModuleStr = R"(
    HloModule test
    ENTRY entry {
      c = u32[2]{0} constant({1, 2})
      ROOT ob = u32[2]{0} opt-barrier(c)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

// Folding a call whose body contains an optimization barrier would delete
// the barrier.
TEST_F(HloConstantFoldingTest, DontFoldCallContainingOptimizationBarrier) {
  const char* const kModuleStr = R"(
    HloModule test

    body {
      p = u32[2]{0} parameter(0)
      ROOT ob = u32[2]{0} opt-barrier(p)
    }

    ENTRY entry {
      c = u32[2]{0} constant({1, 2})
      ROOT call = u32[2]{0} call(c), to_apply=body
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

// Sub-byte types are stored unpacked in literals, so width-changing bitcasts
// of packed types must not fold: the raw byte copy would produce a constant
// that differs from the backend result.
TEST_F(HloConstantFoldingTest, DontFoldSubByteWidthChangingBitcasts) {
  const char* const kModuleStr = R"(
    HloModule test
    ENTRY entry {
      c32 = s32[4]{0} constant({305419896, -1, 0, 559038737})
      bc = s4[4,8]{1,0:E(4)} bitcast-convert(c32)
      c4 = s4[16]{0:E(4)} constant({0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1})
      b = s8[8]{0} bitcast(c4)
      ROOT t = (s4[4,8]{1,0:E(4)}, s8[8]{0}) tuple(bc, b)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

// The evaluator returns default layouts for reshape/concatenate results;
// folding must restore the full layout of the folded instruction, tiles
// included, so post-layout pipelines can run the pass.
TEST_F(HloConstantFoldingTest, FoldedConstantKeepsTiledLayout) {
  const char* const kModuleStr = R"(
    HloModule test
    ENTRY entry {
      c0 = u32[1]{0:T(128)} constant({1})
      c1 = u32[1]{0:T(128)} constant({2})
      cc = u32[2]{0:T(128)} concatenate(c0, c1), dimensions={0}
      p0 = u32[2]{0:T(128)} parameter(0)
      ROOT t = (u32[2]{0:T(128)}, u32[2]{0:T(128)}) tuple(cc, p0)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  HloConstantFolding constant_folding;
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Tuple(op::Constant(), op::Parameter(0)));
  EXPECT_TRUE(
      ShapeUtil::Equal(root->operand(0)->shape(), root->operand(1)->shape()));
  EXPECT_EQ(root->operand(0)->literal().Get<uint32_t>({0}), 1);
  EXPECT_EQ(root->operand(0)->literal().Get<uint32_t>({1}), 2);
}

// Options used by pipelines that fold late, after layout assignment.
HloConstantFolding::Options LateFoldingOptions() {
  HloConstantFolding::Options options;
  options.fold_float_arithmetic = false;
  options.is_layout_sensitive = true;
  return options;
}

// A per-layer PRNG key derivation (tuple shaped unstack fusion of a constant,
// xor of the halves) as exposed by post-layout passes. In layout sensitive
// mode the fusion folds through get-tuple-element rewrites, never through a
// tuple shaped constant.
TEST_F(HloConstantFoldingTest, LateOptionsFoldUnstackFusionViaGteRewrite) {
  const char* const kModuleStr = R"(
    HloModule test

    unstack_comp {
      p = u32[2]{0} parameter(0)
      sl_hi = u32[1]{0} slice(p), slice={[1:2]}
      sl_lo = u32[1]{0} slice(p), slice={[0:1]}
      ROOT t = (u32[1]{0}, u32[1]{0}) tuple(sl_hi, sl_lo)
    }

    ENTRY entry {
      key = u32[2]{0} constant({305419896, 43981})
      f = (u32[1]{0}, u32[1]{0}) fusion(key), kind=kLoop, calls=unstack_comp
      g0 = u32[1]{0} get-tuple-element(f), index=0
      g1 = u32[1]{0} get-tuple-element(f), index=1
      r0 = u32[] reshape(g0)
      r1 = u32[] reshape(g1)
      x = u32[] xor(r0, r1)
      p0 = u32[] parameter(0)
      ROOT out = u32[] add(x, p0)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding(LateFoldingOptions());
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Add(op::Constant(), op::Parameter(0)));
  // 0x12345678 ^ 0x0000ABCD == 0x1234FDB5.
  EXPECT_EQ(root->operand(0)->literal().Get<uint32_t>({}), 0x1234FDB5u);
  for (const HloComputation* computation : module->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      EXPECT_NE(instruction->opcode(), HloOpcode::kFusion);
      if (instruction->opcode() == HloOpcode::kConstant) {
        EXPECT_FALSE(instruction->shape().IsTuple());
      }
    }
  }
}

// Port of the production pattern with post-layout decorations: tiled
// layouts, pinning frontend attributes, and bitcasts instead of reshapes.
TEST_F(HloConstantFoldingTest, LateOptionsFoldProdDecoratedPattern) {
  const char* const kModuleStr = R"(
    HloModule test

    unstack_comp {
      p = u32[2]{0:T(128)} parameter(0)
      sl_hi = u32[1]{0:T(128)} slice(p), slice={[1:2]}
      sl_lo = u32[1]{0:T(128)} slice(p), slice={[0:1]}
      ROOT t = (u32[1]{0:T(128)}, u32[1]{0:T(128)}) tuple(sl_hi, sl_lo)
    }

    ENTRY entry {
      key = u32[2]{0:T(128)} constant({305419896, 43981}), frontend_attributes={xla_pinned_vmem="true"}
      f = (u32[1]{0:T(128)}, u32[1]{0:T(128)}) fusion(key), kind=kLoop, calls=unstack_comp
      g0 = u32[1]{0:T(128)} get-tuple-element(f), index=0
      g1 = u32[1]{0:T(128)} get-tuple-element(f), index=1
      b0 = u32[]{:T(128)} bitcast(g0)
      b1 = u32[]{:T(128)} bitcast(g1)
      x = u32[]{:T(128)} xor(b0, b1)
      p0 = u32[]{:T(128)} parameter(0)
      ROOT out = u32[]{:T(128)} add(x, p0)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  HloConstantFolding constant_folding(LateFoldingOptions());
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Add(op::Constant(), op::Parameter(0)));
  EXPECT_EQ(root->operand(0)->literal().Get<uint32_t>({}), 0x1234FDB5u);
  // The folded constant keeps the tiled scalar layout.
  EXPECT_EQ(root->operand(0)->shape().layout().tiles().size(), 1);
}

TEST_F(HloConstantFoldingTest, LateOptionsDontFoldFloatArithmetic) {
  const char* const kModuleStr = R"(
    HloModule test
    ENTRY entry {
      c0 = f32[4]{0} constant({1, 2, 3, 4})
      c1 = f32[4]{0} constant({5, 6, 7, 8})
      a = f32[4]{0} add(c0, c1)
      p0 = f32[4]{0} parameter(0)
      ROOT out = f32[4]{0} add(a, p0)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding(LateFoldingOptions());
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(HloConstantFoldingTest, LateOptionsFoldFloatDataMovement) {
  const char* const kModuleStr = R"(
    HloModule test
    ENTRY entry {
      c = f32[4]{0} constant({1, 2, 3, 4})
      s = f32[2]{0} slice(c), slice={[2:4]}
      p0 = f32[2]{0} parameter(0)
      ROOT out = f32[2]{0} add(s, p0)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding(LateFoldingOptions());
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Add(op::Constant(), op::Parameter(0)));
  EXPECT_EQ(root->operand(0)->literal().Get<float>({0}), 3.0f);
  EXPECT_EQ(root->operand(0)->literal().Get<float>({1}), 4.0f);
}

// Integer to integer converts fold; converts with a float operand must not.
TEST_F(HloConstantFoldingTest, LateOptionsFoldIntButNotFloatOperandConvert) {
  const char* const kModuleStr = R"(
    HloModule test
    ENTRY entry {
      cf = f32[2]{0} constant({1.5, 2.5})
      ci = s32[2]{0} constant({7, -3})
      from_float = s32[2]{0} convert(cf)
      narrowed = s8[2]{0} convert(ci)
      widened = s32[2]{0} convert(narrowed)
      p0 = s32[2]{0} parameter(0)
      a = s32[2]{0} add(from_float, p0)
      ROOT out = s32[2]{0} add(a, widened)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding(LateFoldingOptions());
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              op::Add(op::Add(op::Convert(op::Constant()), op::Parameter(0)),
                      op::Constant()));
  EXPECT_EQ(root->operand(1)->literal().Get<int32_t>({0}), 7);
  EXPECT_EQ(root->operand(1)->literal().Get<int32_t>({1}), -3);
}

TEST_F(HloConstantFoldingTest, LateOptionsDontFoldFusionWithFloatArithmetic) {
  const char* const kModuleStr = R"(
    HloModule test

    fused_comp {
      p = f32[2]{0} parameter(0)
      m = f32[2]{0} multiply(p, p)
      ROOT cv = s32[2]{0} convert(m)
    }

    ENTRY entry {
      c = f32[2]{0} constant({1.5, 2.5})
      f = s32[2]{0} fusion(c), kind=kLoop, calls=fused_comp
      p0 = s32[2]{0} parameter(0)
      ROOT out = s32[2]{0} add(f, p0)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding(LateFoldingOptions());
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

// Pad, select, and dynamic-slice move bytes without arithmetic, so they fold
// for float types too.
TEST_F(HloConstantFoldingTest, LateOptionsFoldFloatPadSelectAndDynamicSlice) {
  const char* const kModuleStr = R"(
    HloModule test
    ENTRY entry {
      c = f32[4]{0} constant({1, 2, 3, 4})
      z = f32[] constant(0)
      pd = f32[6]{0} pad(c, z), padding=1_1
      pr = pred[4]{0} constant({1, 0, 1, 0})
      c2 = f32[4]{0} constant({5, 6, 7, 8})
      sel = f32[4]{0} select(pr, c, c2)
      i = s32[] constant(1)
      ds = f32[2]{0} dynamic-slice(c2, i), dynamic_slice_sizes={2}
      p0 = f32[6]{0} parameter(0)
      p1 = f32[4]{0} parameter(1)
      p2 = f32[2]{0} parameter(2)
      a0 = f32[6]{0} add(pd, p0)
      a1 = f32[4]{0} add(sel, p1)
      a2 = f32[2]{0} add(ds, p2)
      ROOT t = (f32[6]{0}, f32[4]{0}, f32[2]{0}) tuple(a0, a1, a2)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding(LateFoldingOptions());
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, op::Tuple(op::Add(op::Constant(), op::Parameter(0)),
                              op::Add(op::Constant(), op::Parameter(1)),
                              op::Add(op::Constant(), op::Parameter(2))));
  const Literal& pad_literal = root->operand(0)->operand(0)->literal();
  EXPECT_EQ(pad_literal.Get<float>({0}), 0.0f);
  EXPECT_EQ(pad_literal.Get<float>({1}), 1.0f);
  const Literal& select_literal = root->operand(1)->operand(0)->literal();
  EXPECT_EQ(select_literal.Get<float>({0}), 1.0f);
  EXPECT_EQ(select_literal.Get<float>({1}), 6.0f);
  const Literal& slice_literal = root->operand(2)->operand(0)->literal();
  EXPECT_EQ(slice_literal.Get<float>({0}), 6.0f);
  EXPECT_EQ(slice_literal.Get<float>({1}), 7.0f);
}

// The can_fold_shape filter skips instructions whose shapes it rejects.
TEST_F(HloConstantFoldingTest, LateOptionsRespectCanFoldShapeFilter) {
  const char* const kModuleStr = R"(
    HloModule test
    ENTRY entry {
      c0 = u32[4]{0} constant({1, 2, 3, 4})
      c1 = u32[4]{0} constant({5, 6, 7, 8})
      x = u32[4]{0} xor(c0, c1)
      ca = u32[] constant(6)
      cb = u32[] constant(3)
      xs = u32[] xor(ca, cb)
      b = u32[4]{0} broadcast(xs), dimensions={}
      ROOT out = u32[4]{0} add(x, b)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding::Options options = LateFoldingOptions();
  options.can_fold_shape = [](const Shape& shape) {
    return shape.dimensions().empty();  // Only allow scalar folds.
  };
  HloConstantFolding constant_folding(options);
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  // The vector xor is filtered out; the scalar xor folds.
  EXPECT_THAT(root, op::Add(op::Xor(op::Constant(), op::Constant()),
                            op::Broadcast(op::Constant())));
}

// A producer with a tuple shape and a non get-tuple-element user cannot be
// folded in layout sensitive mode; materializing a tuple shaped constant is
// not an option there.
TEST_F(HloConstantFoldingTest, LateOptionsDontFoldTupleWithNonGteUser) {
  const char* const kModuleStr = R"(
    HloModule test

    unstack_comp {
      p = u32[2]{0} parameter(0)
      sl_hi = u32[1]{0} slice(p), slice={[1:2]}
      sl_lo = u32[1]{0} slice(p), slice={[0:1]}
      ROOT t = (u32[1]{0}, u32[1]{0}) tuple(sl_hi, sl_lo)
    }

    ENTRY entry {
      key = u32[2]{0} constant({305419896, 43981})
      f = (u32[1]{0}, u32[1]{0}) fusion(key), kind=kLoop, calls=unstack_comp
      ROOT cc = u32[1]{0} custom-call(f), custom_call_target="Consume"
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding(LateFoldingOptions());
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::CustomCall(op::Fusion()));
}

// A get-tuple-element of a nested tuple is itself tuple shaped and cannot be
// rewritten to a constant.
TEST_F(HloConstantFoldingTest, LateOptionsDontFoldNestedTupleGte) {
  const char* const kModuleStr = R"(
    HloModule test

    nested_comp {
      p = u32[2]{0} parameter(0)
      a = u32[2]{0} add(p, p)
      inner = (u32[2]{0}, u32[2]{0}) tuple(p, a)
      ROOT outer = ((u32[2]{0}, u32[2]{0}), u32[2]{0}) tuple(inner, a)
    }

    ENTRY entry {
      c = u32[2]{0} constant({1, 2})
      f = ((u32[2]{0}, u32[2]{0}), u32[2]{0}) fusion(c), kind=kLoop, calls=nested_comp
      g0 = (u32[2]{0}, u32[2]{0}) get-tuple-element(f), index=0
      g1 = u32[2]{0} get-tuple-element(f), index=1
      g00 = u32[2]{0} get-tuple-element(g0), index=0
      ROOT r = u32[2]{0} add(g00, g1)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding(LateFoldingOptions());
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

// The evaluator produces tuple leaves in default layouts; the rewritten leaf
// constants must match the replaced get-tuple-element's layout.
TEST_F(HloConstantFoldingTest, LateOptionsRelayoutTupleLeavesToGteLayout) {
  const char* const kModuleStr = R"(
    HloModule test

    add2 {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      p2 = s32[] parameter(2)
      p3 = s32[] parameter(3)
      a0 = s32[] add(p0, p2)
      a1 = s32[] add(p1, p3)
      ROOT t = (s32[], s32[]) tuple(a0, a1)
    }

    ENTRY entry {
      c0 = s32[2,2,2]{2,1,0} constant({{{1, 2}, {3, 4}}, {{5, 6}, {7, 8}}})
      c1 = s32[2,2,2]{2,1,0} constant({{{10, 20}, {30, 40}}, {{50, 60}, {70, 80}}})
      z = s32[] constant(0)
      r = (s32[2,2]{0,1}, s32[2,2]{0,1}) reduce(c0, c1, z, z), dimensions={0}, to_apply=add2
      g0 = s32[2,2]{0,1} get-tuple-element(r), index=0
      g1 = s32[2,2]{0,1} get-tuple-element(r), index=1
      p0 = s32[2,2]{0,1} parameter(0)
      a = s32[2,2]{0,1} add(g0, p0)
      ROOT out = s32[2,2]{0,1} add(a, g1)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kModuleStr));
  HloConstantFolding constant_folding(LateFoldingOptions());
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_TRUE(result);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      root, op::Add(op::Add(op::Constant(), op::Parameter(0)), op::Constant()));
  const HloInstruction* leaf0 = root->operand(0)->operand(0);
  const HloInstruction* leaf1 = root->operand(1);
  for (const HloInstruction* leaf : {leaf0, leaf1}) {
    EXPECT_TRUE(LayoutUtil::Equal(leaf->shape().layout(),
                                  LayoutUtil::MakeLayout({0, 1})));
  }
  EXPECT_EQ(leaf0->literal().Get<int32_t>({0, 0}), 6);
  EXPECT_EQ(leaf0->literal().Get<int32_t>({1, 1}), 12);
  EXPECT_EQ(leaf1->literal().Get<int32_t>({0, 0}), 60);
  EXPECT_EQ(leaf1->literal().Get<int32_t>({1, 1}), 120);
}

// Rewriting a get-tuple-element that carries a control dependency to a
// constant would drop the ordering edge.
TEST_F(HloConstantFoldingTest, LateOptionsDontFoldGteWithControlDependency) {
  const char* const kModuleStr = R"(
    HloModule test

    unstack_comp {
      p = u32[2]{0} parameter(0)
      sl_hi = u32[1]{0} slice(p), slice={[1:2]}
      sl_lo = u32[1]{0} slice(p), slice={[0:1]}
      ROOT t = (u32[1]{0}, u32[1]{0}) tuple(sl_hi, sl_lo)
    }

    ENTRY entry {
      p0 = u32[1]{0} parameter(0)
      key = u32[2]{0} constant({305419896, 43981})
      gate = u32[1]{0} add(p0, p0)
      f = (u32[1]{0}, u32[1]{0}) fusion(key), kind=kLoop, calls=unstack_comp
      g0 = u32[1]{0} get-tuple-element(f), index=0
      g1 = u32[1]{0} get-tuple-element(f), index=1, control-predecessors={gate}
      x = u32[1]{0} xor(g0, g1)
      ROOT out = u32[1]{0} add(x, gate)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloConstantFolding constant_folding(LateFoldingOptions());
  ASSERT_OK_AND_ASSIGN(bool result,
                       RunHloPass(&constant_folding, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(HloConstantFoldingTest, ComputationCalledTwiceOnDifferentConstants) {
  const std::string hlo_string = R"(
    HloModule test

    // CHECK-LABEL: %subcomp (
    // CHECK: constant({15, 15})

    // CHECK-LABEL: %subcomp.clone (
    // CHECK: constant({25, 25})
    subcomp {
      p0 = s32[2] parameter(0)
      p1 = s32[2] parameter(1)
      c = s32[2] constant({5, 5})
      add0 = s32[2] add(p0, c)
      ROOT add1 = s32[2] add(p1, add0)
    }

    // CHECK-LABEL: ENTRY %entry (
    // CHECK: %call1 = s32[2]{0} call(%c10, %p0.1), to_apply=%subcomp
    // CHECK: %call2 = s32[2]{0} call(%c20, %p1.1), to_apply=%subcomp.clone
    ENTRY entry {
      p0.1 = s32[2] parameter(0)
      p1.1 = s32[2] parameter(1)
      c10 = s32[2] constant({10, 10})
      c20 = s32[2] constant({20, 20})
      call1 = s32[2] call(c10, p0.1), to_apply=subcomp
      call2 = s32[2] call(c20, p1.1), to_apply=subcomp
      ROOT out = s32[2] add(call1, call2)
    })";

  {
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    HloConstantFolding constant_folding;
    EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
  }

  {
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    FlattenCallGraph flatten;
    EXPECT_THAT(flatten.Run(module.get()), IsOkAndHolds(true));

    HloConstantFolding constant_folding;
    EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
    EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string),
                IsOkAndHolds(true));
  }
}

TEST_F(HloConstantFoldingTest, ComputationCalledThriceOnTwoDifferentConstants) {
  const std::string hlo_string = R"(
    HloModule test

    // CHECK-LABEL: %subcomp (
    // CHECK: constant({15, 15})

    // CHECK-LABEL: %subcomp.clone (
    // CHECK: constant({25, 25})

    // CHECK-LABEL: %subcomp.clone.1 (
    // CHECK: constant({25, 25})
    subcomp {
      p0 = s32[2] parameter(0)
      p1 = s32[2] parameter(1)
      c = s32[2] constant({5, 5})
      add0 = s32[2] add(p0, c)
      ROOT add1 = s32[2] add(p1, add0)
    }

    // CHECK-LABEL: ENTRY %entry (
    // CHECK: %call1 = s32[2]{0} call(%c10, %p0.1), to_apply=%subcomp
    // CHECK: %call2 = s32[2]{0} call(%c20, %p0.1), to_apply=%subcomp.clone
    // CHECK: %call3 = s32[2]{0} call(%c20, %p0.1), to_apply=%subcomp.clone.1
    ENTRY entry {
      p0.1 = s32[2] parameter(0)
      c10 = s32[2] constant({10, 10})
      c20 = s32[2] constant({20, 20})
      call1 = s32[2] call(c10, p0.1), to_apply=subcomp
      call2 = s32[2] call(c20, p0.1), to_apply=subcomp
      call3 = s32[2] call(c20, p0.1), to_apply=subcomp
      add1 = s32[2] add(call1, call2)
      ROOT out = s32[2] add(add1, call3)
    })";

  {
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    HloConstantFolding constant_folding;
    EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
  }

  {
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    FlattenCallGraph flatten;
    EXPECT_THAT(flatten.Run(module.get()), IsOkAndHolds(true));

    HloConstantFolding constant_folding;
    EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
    EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string),
                IsOkAndHolds(true));
  }
}

TEST_F(HloConstantFoldingTest,
       ComputationCalledTwiceOnDifferentConstantsSingleArgument) {
  const std::string hlo_string = R"(
    HloModule test

    // CHECK-LABEL: %subcomp (
    // CHECK: constant({5, 5})
    subcomp {
      p0 = s32[2] parameter(0)
      c = s32[2] constant({5, 5})
      add0 = s32[2] add(p0, c)
      ROOT add1 = s32[2] add(add0, add0)
    }

    // CHECK-LABEL: ENTRY %entry (
    // CHECK: ROOT {{.*}} = s32[2]{0} constant({80, 80})
    ENTRY entry {
      c10 = s32[2] constant({10, 10})
      c20 = s32[2] constant({20, 20})
      call1 = s32[2] call(c10), to_apply=subcomp
      call2 = s32[2] call(c20), to_apply=subcomp
      ROOT out = s32[2] add(call1, call2)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloConstantFolding constant_folding;
  EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(HloConstantFoldingTest,
       ComputationCalledTwiceOnConstantAndOnNonConstant) {
  const std::string hlo_string = R"(
    HloModule test

    // CHECK-LABEL: %subcomp (
    // CHECK: constant({15, 15})

    // CHECK-LABEL: %subcomp.clone (
    // CHECK: constant({5, 5})
    subcomp {
      p0 = s32[2] parameter(0)
      p1 = s32[2] parameter(1)
      c = s32[2] constant({5, 5})
      add0 = s32[2] add(p0, c)
      ROOT add1 = s32[2] add(p1, add0)
    }

    // CHECK-LABEL: ENTRY %entry (
    // CHECK: %call1 = s32[2]{0} call(%c10, %p0.1), to_apply=%subcomp
    // CHECK: %call2 = s32[2]{0} call(%p0.1, %p1.1), to_apply=%subcomp.clone
    // CHECK: ROOT %out = s32[2]{0} add(%call1, %call2)
    ENTRY entry {
      p0.1 = s32[2] parameter(0)
      p1.1 = s32[2] parameter(1)
      c10 = s32[2] constant({10, 10})
      call1 = s32[2] call(c10, p0.1), to_apply=subcomp
      call2 = s32[2] call(p0.1, p1.1), to_apply=subcomp
      ROOT out = s32[2] add(call1, call2)
    })";

  {
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    HloConstantFolding constant_folding;
    EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
  }
  {
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
    FlattenCallGraph flatten;
    EXPECT_THAT(flatten.Run(module.get()), IsOkAndHolds(true));

    HloConstantFolding constant_folding;
    EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
    EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string),
                IsOkAndHolds(true));
  }
}

TEST_F(HloConstantFoldingTest,
       ComputationCalledTwiceOnConstantAndOnNonConstantSingleArgument) {
  const std::string hlo_string = R"(
    HloModule test

    // CHECK-LABEL: %subcomp (
    // CHECK: constant({5, 5})
    subcomp {
      p0 = s32[2] parameter(0)
      c = s32[2] constant({5, 5})
      add0 = s32[2] add(p0, c)
      ROOT add1 = s32[2] add(add0, add0)
    }

    // CHECK-LABEL: ENTRY %entry (
    // CHECK: %constant = s32[2]{0} constant({30, 30})
    // CHECK: %call2 = s32[2]{0} call(%p0.1), to_apply=%subcomp
    // CHECK: ROOT %out = s32[2]{0} add(%constant, %call2)
    ENTRY entry {
      p0.1 = s32[2] parameter(0)
      c10 = s32[2] constant({10, 10})
      call1 = s32[2] call(c10), to_apply=subcomp
      call2 = s32[2] call(p0.1), to_apply=subcomp
      ROOT out = s32[2] add(call1, call2)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloConstantFolding constant_folding;
  EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(HloConstantFoldingTest, ComputationCalledTwiceOnSameConstants) {
  const std::string hlo_string = R"(
    HloModule test

    // CHECK-LABEL: %subcomp (
    // CHECK: constant({15, 15})
    subcomp {
      p0 = s32[2] parameter(0)
      p1 = s32[2] parameter(1)
      c = s32[2] constant({5, 5})
      add0 = s32[2] add(p0, c)
      ROOT add1 = s32[2] add(p1, add0)
    }

    // CHECK-LABEL: ENTRY %entry (
    // CHECK: %call1 = s32[2]{0} call(%c10, %p0.1), to_apply=%subcomp
    // CHECK: %call2 = s32[2]{0} call(%c10, %p1.1), to_apply=%subcomp
    // CHECK: ROOT %out = s32[2]{0} add(%call1, %call2)
    ENTRY entry {
      p0.1 = s32[2] parameter(0)
      p1.1 = s32[2] parameter(1)
      c10 = s32[2] constant({10, 10})
      call1 = s32[2] call(c10, p0.1), to_apply=subcomp
      call2 = s32[2] call(c10, p1.1), to_apply=subcomp
      ROOT out = s32[2] add(call1, call2)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloConstantFolding constant_folding;
  EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(HloConstantFoldingTest,
       ComputationCalledTwiceOnSameConstantsSingleArgument) {
  const std::string hlo_string = R"(
    HloModule test

    // CHECK-LABEL: %subcomp (
    // CHECK: constant({5, 5})
    subcomp {
      p0 = s32[2] parameter(0)
      c = s32[2] constant({5, 5})
      add0 = s32[2] add(p0, c)
      ROOT add1 = s32[2] add(add0, add0)
    }

    // CHECK-LABEL: ENTRY %entry (
    // CHECK: ROOT {{.*}} = s32[2]{0} constant({60, 60})
    ENTRY entry {
      p0.1 = s32[2] parameter(0)
      c10 = s32[2] constant({10, 10})
      call1 = s32[2] call(c10), to_apply=subcomp
      call2 = s32[2] call(c10), to_apply=subcomp
      ROOT out = s32[2] add(call1, call2)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloConstantFolding constant_folding;
  EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(HloConstantFoldingTest, ComputationCalledOnceOnConstants) {
  const std::string hlo_string = R"(
    HloModule test

    // CHECK-LABEL: %subcomp (
    // CHECK: constant({15, 15})
    subcomp {
      p0 = s32[2] parameter(0)
      p1 = s32[2] parameter(1)
      c = s32[2] constant({5, 5})
      add0 = s32[2] add(p0, c)
      ROOT add1 = s32[2] add(p1, add0)
    }

    // CHECK-LABEL: ENTRY %entry (
    // CHECK: %call1 = s32[2]{0} call(%c10, %p0.1), to_apply=%subcomp
    // CHECK: ROOT %out = s32[2]{0} negate(%call1)
    ENTRY entry {
      p0.1 = s32[2] parameter(0)
      p1.1 = s32[2] parameter(1)
      c10 = s32[2] constant({10, 10})
      call1 = s32[2] call(c10, p0.1), to_apply=subcomp
      ROOT out = s32[2] negate(call1)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloConstantFolding constant_folding;
  EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(HloConstantFoldingTest, NestedCallOnConstant) {
  const std::string hlo_string = R"(
    HloModule test

    // CHECK-LABEL: %bar (
    // CHECK-NEXT:    %p0.bar = s32[2]{0} parameter(0)
    // CHECK-NEXT:    %constant.1 = s32[2]{0} constant({10, 10})
    // CHECK-NEXT:    %p1.bar = s32[2]{0} parameter(1)
    // CHECK-NEXT:    ROOT %out.bar = s32[2]{0} add(%constant.1, %p1.bar)
    bar {
      p0.bar = s32[2] parameter(0)
      p1.bar = s32[2] parameter(1)
      negate.bar = s32[2] negate(p0.bar)
      ROOT out.bar = s32[2] add(negate.bar, p1.bar)
    }

    // CHECK-LABEL: %foo (
    // CHECK-NEXT:    %p0.foo = s32[2]{0} parameter(0)
    // CHECK-NEXT:    %constant = s32[2]{0} constant({-10, -10})
    // CHECK-NEXT:    %p1.foo = s32[2]{0} parameter(1)
    // CHECK-NEXT:    %call.bar = s32[2]{0} call(%constant, %p1.foo), to_apply=%bar
    // CHECK-NEXT:    ROOT %out.foo = s32[2]{0} negate(%call.bar)
    foo {
      p0.foo = s32[2] parameter(0)
      p1.foo = s32[2] parameter(1)
      negate.foo = s32[2] negate(p0.foo)
      call.bar = s32[2] call(negate.foo, p1.foo), to_apply=bar
      ROOT out.foo = s32[2] negate(call.bar)
    }

    // CHECK-LABEL: ENTRY %entry (
    // CHECK-NEXT:    %c10 = s32[2]{0} constant({10, 10})
    // CHECK-NEXT:    %p0 = s32[2]{0} parameter(0)
    // CHECK-NEXT:    %call.foo = s32[2]{0} call(%c10, %p0), to_apply=%foo
    // CHECK-NEXT:    ROOT %out = s32[2]{0} negate(%call.foo)
    ENTRY entry {
      p0 = s32[2] parameter(0)
      c10 = s32[2] constant({10, 10})
      call.foo = s32[2] call(c10, p0), to_apply=foo
      ROOT out = s32[2] negate(call.foo)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloConstantFolding constant_folding;
  EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(HloConstantFoldingTest, NestedCallAndFooCalledTwice) {
  const std::string hlo_string = R"(
    HloModule test

    // CHECK-LABEL: %bar (
    // CHECK-NEXT:    %p0.bar = s32[2]{0} parameter(0)
    // CHECK-NEXT:    %negate.bar = s32[2]{0} negate(%p0.bar)
    // CHECK-NEXT:    ROOT %out.bar = s32[2]{0} add(%negate.bar, %negate.bar)
    bar {
      p0.bar = s32[2] parameter(0)
      negate.bar = s32[2] negate(p0.bar)
      ROOT out.bar = s32[2] add(negate.bar, negate.bar)
    }

    // CHECK-LABEL: %foo (
    // CHECK-NEXT:    %p0.foo = s32[2]{0} parameter(0)
    // CHECK-NEXT:    %constant.2 = s32[2]{0} constant({20, 20})
    // CHECK-NEXT:    %p1.foo = s32[2]{0} parameter(1)
    // CHECK-NEXT:    ROOT %out.foo = s32[2]{0} add(%constant.2, %p1.foo)
    foo {
      p0.foo = s32[2] parameter(0)
      p1.foo = s32[2] parameter(1)
      negate.foo = s32[2] negate(p0.foo)
      call.bar = s32[2] call(negate.foo), to_apply=bar
      ROOT out.foo = s32[2] add(call.bar, p1.foo)
    }

    // CHECK-LABEL: ENTRY %entry (
    // CHECK-NEXT:    %c10 = s32[2]{0} constant({10, 10})
    // CHECK-NEXT:    %p0 = s32[2]{0} parameter(0)
    // CHECK-NEXT:    %call.0 = s32[2]{0} call(%c10, %p0), to_apply=%foo
    // CHECK-NEXT:    %constant = s32[2]{0} constant({30, 30})
    // CHECK-NEXT:    ROOT %out = s32[2]{0} add(%call.0, %constant)
    ENTRY entry {
      p0 = s32[2] parameter(0)
      c10 = s32[2] constant({10, 10})
      call.0 = s32[2] call(c10, p0), to_apply=foo
      call.1 = s32[2] call(c10, c10), to_apply=foo
      ROOT out = s32[2] add(call.0, call.1)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloConstantFolding constant_folding;
  EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(HloConstantFoldingTest, NestedCallWhereOriginalCallerIsFolded) {
  const std::string hlo_string = R"(
    HloModule test

    // CHECK-LABEL: %bar (
    // CHECK: %constant.1 = s32[2]{0} constant({3, 3})
    bar {
      p0.bar = s32[2] parameter(0)
      c1 = s32[2] constant({1, 1})
      c2 = s32[2] constant({2, 2})
      c3 = s32[2] add(c1, c2)
      ROOT out.bar = s32[2] add(p0.bar, c3)
    }

    foo {
      p0.foo = s32[2] parameter(0)
      p1.foo = s32[2] parameter(1)
      call.bar = s32[2] call(p0.foo), to_apply=bar
      ROOT out.foo = s32[2] add(call.bar, p1.foo)
    }

    ENTRY entry {
      p0 = s32[2] parameter(0)
      p1 = s32[2] parameter(1)
      c10 = s32[2] constant({10, 10})
      call.0 = s32[2] call(c10, p0), to_apply=foo
      call.1 = s32[2] call(p1, p0), to_apply=foo
      ROOT out = s32[2] add(call.0, call.1)
    })";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloConstantFolding constant_folding;
  EXPECT_THAT(constant_folding.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

int64_t CountCallTargets(const HloModule& module,
                         absl::string_view callee_prefix) {
  int64_t count = 0;
  for (const HloComputation* comp : module.computations()) {
    if (comp->name() == callee_prefix ||
        comp->name().starts_with(std::string(callee_prefix) + ".clone")) {
      ++count;
    }
  }
  return count;
}

TEST_F(
    HloConstantFoldingTest,
    SpecializeAndSinkDistinguishDecorationsSubByteDynamicAndFloatBitPatterns) {
  // Layout decorations (tiles, memory_space, dynamic_shape_metadata_prefix)
  // must stay distinct and be preserved on the sunk constant.
  {
    auto module = CreateNewVerifiedModule();
    Shape base = ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 2}, {1, 0});
    HloComputation::Builder sub_b("sub");
    HloInstruction* p0 =
        sub_b.AddInstruction(HloInstruction::CreateParameter(0, base, "p0"));
    HloInstruction* p1 =
        sub_b.AddInstruction(HloInstruction::CreateParameter(1, base, "p1"));
    sub_b.AddInstruction(
        HloInstruction::CreateBinary(base, HloOpcode::kAdd, p0, p1));
    HloComputation* sub = module->AddEmbeddedComputation(sub_b.Build());

    Shape tiled = base;
    tiled.mutable_layout()->mutable_tiles()->push_back(Tile({2, 2}));
    Shape mspace = base;
    mspace.mutable_layout()->set_memory_space(1);
    Shape prefix = base;
    prefix.mutable_layout()->set_dynamic_shape_metadata_prefix_bytes(8);

    Literal lit = LiteralUtil::CreateR2<int32_t>({{1, 2}, {3, 4}});
    HloComputation::Builder entry_b("entry");
    HloInstruction* x =
        entry_b.AddInstruction(HloInstruction::CreateParameter(0, base, "x"));
    auto* c_base = entry_b.AddInstruction(
        std::make_unique<HloConstantInstruction>(lit.Clone(), base));
    auto* c_tiled = entry_b.AddInstruction(
        std::make_unique<HloConstantInstruction>(lit.Clone(), tiled));
    auto* c_mspace = entry_b.AddInstruction(
        std::make_unique<HloConstantInstruction>(lit.Clone(), mspace));
    auto* c_prefix = entry_b.AddInstruction(
        std::make_unique<HloConstantInstruction>(lit.Clone(), prefix));
    HloInstruction* call0 = entry_b.AddInstruction(
        HloInstruction::CreateCall(base, {c_base, x}, sub));
    HloInstruction* call1 = entry_b.AddInstruction(
        HloInstruction::CreateCall(base, {c_tiled, x}, sub));
    HloInstruction* call2 = entry_b.AddInstruction(
        HloInstruction::CreateCall(base, {c_mspace, x}, sub));
    HloInstruction* call3 = entry_b.AddInstruction(
        HloInstruction::CreateCall(base, {c_prefix, x}, sub));
    HloInstruction* s01 = entry_b.AddInstruction(
        HloInstruction::CreateBinary(base, HloOpcode::kAdd, call0, call1));
    HloInstruction* s23 = entry_b.AddInstruction(
        HloInstruction::CreateBinary(base, HloOpcode::kAdd, call2, call3));
    entry_b.AddInstruction(
        HloInstruction::CreateBinary(base, HloOpcode::kAdd, s01, s23));
    module->AddEntryComputation(entry_b.Build());

    HloConstantFolding pass;
    EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
    EXPECT_EQ(CountCallTargets(*module, "sub"), 4);
    EXPECT_EQ(call1->to_apply()
                  ->root_instruction()
                  ->operand(0)
                  ->shape()
                  .layout()
                  .tiles()
                  .size(),
              1);
    EXPECT_EQ(call2->to_apply()
                  ->root_instruction()
                  ->operand(0)
                  ->shape()
                  .layout()
                  .memory_space(),
              1);
    EXPECT_EQ(call3->to_apply()
                  ->root_instruction()
                  ->operand(0)
                  ->shape()
                  .layout()
                  .dynamic_shape_metadata_prefix_bytes(),
              8);
    EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
  }

  // Unlayouted constants with {1,0} vs {0,1} literals, sub-byte S4 constants
  // with different upper bits, bounded-dynamic constants with different dynamic
  // sizes or padding, and zero-byte constants all obey strict bitwise hash/eq.
  {
    auto module = CreateNewVerifiedModule();
    Shape s4 = ShapeUtil::MakeShape(S4, {2});
    Shape dyn = ShapeUtil::MakeShape(S32, {4}, {true});
    Shape empty = ShapeUtil::MakeShape(S32, {0});
    HloComputation::Builder sub_b("sub");
    auto* ps =
        sub_b.AddInstruction(HloInstruction::CreateParameter(0, s4, "ps"));
    auto* pd =
        sub_b.AddInstruction(HloInstruction::CreateParameter(1, dyn, "pd"));
    auto* pe =
        sub_b.AddInstruction(HloInstruction::CreateParameter(2, empty, "pe"));
    auto* px =
        sub_b.AddInstruction(HloInstruction::CreateParameter(3, s4, "px"));
    sub_b.AddInstruction(HloInstruction::CreateTuple(
        {sub_b.AddInstruction(
             HloInstruction::CreateBinary(s4, HloOpcode::kAdd, ps, px)),
         pd, pe}));
    HloComputation* sub = module->AddEmbeddedComputation(sub_b.Build());

    Literal s4_a(s4);
    Literal s4_b(s4);
    std::memset(s4_a.untyped_data(), 0x03, 2);
    std::memset(s4_b.untyped_data(), 0x03, 2);
    static_cast<uint8_t*>(s4_b.untyped_data())[0] = 0x13;

    Literal dyn_2 = LiteralUtil::CreateR1<int32_t>({1, 2, 0, 0});
    dyn_2 = dyn_2.ToBoundedDynamic(dyn);
    dyn_2.SetDynamicSize(0, 2);
    Literal dyn_3 = LiteralUtil::CreateR1<int32_t>({1, 2, 0, 0});
    dyn_3 = dyn_3.ToBoundedDynamic(dyn);
    dyn_3.SetDynamicSize(0, 3);
    Literal dyn_2_same = dyn_2.Clone();

    HloComputation::Builder entry_b("entry");
    auto* x =
        entry_b.AddInstruction(HloInstruction::CreateParameter(0, s4, "x"));
    auto* cs_a0 =
        entry_b.AddInstruction(HloInstruction::CreateConstant(s4_a.Clone()));
    auto* cs_a1 =
        entry_b.AddInstruction(HloInstruction::CreateConstant(s4_a.Clone()));
    auto* cs_b =
        entry_b.AddInstruction(HloInstruction::CreateConstant(s4_b.Clone()));
    auto* cd_2 = entry_b.AddInstruction(
        HloInstruction::CreateConstant(std::move(dyn_2)));
    auto* cd_2s = entry_b.AddInstruction(
        HloInstruction::CreateConstant(std::move(dyn_2_same)));
    auto* cd_3 = entry_b.AddInstruction(
        HloInstruction::CreateConstant(std::move(dyn_3)));
    auto* ce0 = entry_b.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR1<int32_t>({})));
    auto* ce1 = entry_b.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR1<int32_t>({})));
    Shape ret = sub->root_instruction()->shape();
    auto* c0 = entry_b.AddInstruction(
        HloInstruction::CreateCall(ret, {cs_a0, cd_2, ce0, x}, sub));
    auto* c1 = entry_b.AddInstruction(
        HloInstruction::CreateCall(ret, {cs_a1, cd_2s, ce1, x}, sub));
    auto* c2 = entry_b.AddInstruction(
        HloInstruction::CreateCall(ret, {cs_b, cd_2s, ce1, x}, sub));
    auto* c3 = entry_b.AddInstruction(
        HloInstruction::CreateCall(ret, {cs_a1, cd_3, ce1, x}, sub));
    entry_b.AddInstruction(HloInstruction::CreateTuple({c0, c1, c2, c3}));
    module->AddEntryComputation(entry_b.Build());

    HloConstantFolding pass;
    EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
    EXPECT_EQ(c0->to_apply(), c1->to_apply());
    EXPECT_NE(c0->to_apply(), c2->to_apply());
    EXPECT_NE(c0->to_apply(), c3->to_apply());
    EXPECT_EQ(CountCallTargets(*module, "sub"), 3);
  }

  // Signed zeros (-0.0 vs +0.0) and distinct NaN payloads stay bitwise
  // distinct.
  {
    auto module = CreateNewVerifiedModule();
    Shape f32 = ShapeUtil::MakeShape(F32, {});
    HloComputation::Builder sub_b("sub");
    auto* p0 =
        sub_b.AddInstruction(HloInstruction::CreateParameter(0, f32, "p0"));
    auto* p1 =
        sub_b.AddInstruction(HloInstruction::CreateParameter(1, f32, "p1"));
    sub_b.AddInstruction(HloInstruction::CreateTuple({p0, p1}));
    HloComputation* sub = module->AddEmbeddedComputation(sub_b.Build());

    HloComputation::Builder entry_b("entry");
    auto* x =
        entry_b.AddInstruction(HloInstruction::CreateParameter(0, f32, "x"));
    auto make_f32 = [&](uint32_t bits) {
      return entry_b.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR0<float>(std::bit_cast<float>(bits))));
    };
    Shape ret = sub->root_instruction()->shape();
    auto* c_pz = entry_b.AddInstruction(
        HloInstruction::CreateCall(ret, {make_f32(0x00000000u), x}, sub));
    auto* c_nz = entry_b.AddInstruction(
        HloInstruction::CreateCall(ret, {make_f32(0x80000000u), x}, sub));
    auto* c_n1 = entry_b.AddInstruction(
        HloInstruction::CreateCall(ret, {make_f32(0x7fc00001u), x}, sub));
    auto* c_n2 = entry_b.AddInstruction(
        HloInstruction::CreateCall(ret, {make_f32(0x7fc00002u), x}, sub));
    entry_b.AddInstruction(
        HloInstruction::CreateTuple({c_pz, c_nz, c_n1, c_n2}));
    module->AddEntryComputation(entry_b.Build());

    EXPECT_THAT(HloConstantFolding().Run(module.get()), IsOkAndHolds(true));
    auto sunk_bits = [](const HloInstruction* call) {
      return std::bit_cast<uint32_t>(call->to_apply()
                                         ->root_instruction()
                                         ->operand(0)
                                         ->literal()
                                         .GetFirstElement<float>());
    };
    EXPECT_EQ(sunk_bits(c_pz), 0x00000000u);
    EXPECT_EQ(sunk_bits(c_nz), 0x80000000u);
    EXPECT_EQ(sunk_bits(c_n1), 0x7fc00001u);
    EXPECT_EQ(sunk_bits(c_n2), 0x7fc00002u);
  }
}

TEST_F(HloConstantFoldingTest,
       PostLayoutAndCanFoldShapeOptionsGuardSpecializationAndSinking) {
  // Post-layout rejects tuple constants and layout/tile/memory-space mismatches
  // without cloning, while still specializing matching array constants.
  const absl::string_view kTupleAndLayoutHlo = R"(
    HloModule post_layout
    sub {
      p_tup = (s32[2]{0}) parameter(0)
      p_mm = s32[2,2]{1,0} parameter(1)
      p_x = s32[2,2]{1,0} parameter(2)
      gte = s32[2]{0} get-tuple-element(p_tup), index=0
      mm = s32[2,2]{1,0} add(p_mm, p_x)
      ROOT out = (s32[2]{0}, s32[2,2]{1,0}) tuple(gte, mm)
    }
    ENTRY main {
      x = s32[2,2]{1,0} parameter(0)
      t0 = (s32[2]{0}) constant(({1, 2}))
      t1 = (s32[2]{0}) constant(({3, 4}))
      m0 = s32[2,2]{0,1} constant({{1, 2}, {3, 4}})
      m1 = s32[2,2]{0,1} constant({{5, 6}, {7, 8}})
      c0 = (s32[2]{0}, s32[2,2]{1,0}) call(t0, m0, x), to_apply=sub
      c1 = (s32[2]{0}, s32[2,2]{1,0}) call(t1, m1, x), to_apply=sub
      ROOT r = ((s32[2]{0}, s32[2,2]{1,0}), (s32[2]{0}, s32[2,2]{1,0})) tuple(c0, c1)
    })";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kTupleAndLayoutHlo));
  // Override call operand memory space on a second callee too.
  HloConstantFolding::Options post_layout;
  post_layout.is_layout_sensitive = true;
  EXPECT_THAT(HloConstantFolding(post_layout).Run(module.get()),
              IsOkAndHolds(false));
  EXPECT_EQ(CountCallTargets(*module, "sub"), 1);

  // Also reject memory_space mismatch in layout-sensitive mode.
  const absl::string_view kMemSpaceHlo = R"(
    HloModule post_layout_mspace
    sub {
      p0 = s32[2]{0:S(1)} parameter(0)
      p1 = s32[2]{0} parameter(1)
      ROOT r = (s32[2]{0:S(1)}, s32[2]{0}) tuple(p0, p1)
    }
    ENTRY main {
      x = s32[2]{0} parameter(0)
      c0 = s32[2]{0} constant({1, 2})
      c1 = s32[2]{0} constant({3, 4})
      a = (s32[2]{0:S(1)}, s32[2]{0}) call(c0, x), to_apply=sub
      b = (s32[2]{0:S(1)}, s32[2]{0}) call(c1, x), to_apply=sub
      ROOT r = ((s32[2]{0:S(1)}, s32[2]{0}), (s32[2]{0:S(1)}, s32[2]{0})) tuple(a, b)
    })";
  ASSERT_OK_AND_ASSIGN(auto ms_module,
                       ParseAndReturnVerifiedModule(kMemSpaceHlo));
  EXPECT_THAT(HloConstantFolding(post_layout).Run(ms_module.get()),
              IsOkAndHolds(false));
  EXPECT_EQ(CountCallTargets(*ms_module, "sub"), 1);

  // can_fold_shape rejects disallowed non-scalar shapes with 0 clones and
  // changed=false, while still specializing allowed scalar parameters.
  const absl::string_view kFilterHlo = R"(
    HloModule shape_filter
    sub {
      p_arr = s32[4]{0} parameter(0)
      p_x = s32[4]{0} parameter(1)
      ROOT r = s32[4]{0} add(p_arr, p_x)
    }
    ENTRY main {
      x = s32[4]{0} parameter(0)
      c0 = s32[4]{0} constant({1, 2, 3, 4})
      c1 = s32[4]{0} constant({5, 6, 7, 8})
      a = s32[4]{0} call(c0, x), to_apply=sub
      b = s32[4]{0} call(c1, x), to_apply=sub
      ROOT r = s32[4]{0} add(a, b)
    })";
  ASSERT_OK_AND_ASSIGN(auto filter_module,
                       ParseAndReturnVerifiedModule(kFilterHlo));
  HloConstantFolding::Options scalar_only;
  scalar_only.can_fold_shape = [](const Shape& s) {
    return ShapeUtil::IsEffectiveScalar(s);
  };
  EXPECT_THAT(HloConstantFolding(scalar_only).Run(filter_module.get()),
              IsOkAndHolds(false));
  EXPECT_EQ(CountCallTargets(*filter_module, "sub"), 1);
}

TEST_F(HloConstantFoldingTest,
       ExcludedExecutionThreadCallersAreNotSpecializedOrSunk) {
  const absl::string_view kHlo = R"(
    HloModule excluded_threads
    callee {
      p0 = s32[] parameter(0)
      p1 = s32[] parameter(1)
      c1 = s32[] constant(2)
      c2 = s32[] constant(3)
      sum = s32[] add(c1, c2)
      p01 = s32[] add(p0, p1)
      ROOT out = s32[] add(p01, sum)
    }
    worker {
      x = s32[] parameter(0)
      k10 = s32[] constant(10)
      k20 = s32[] constant(20)
      a = s32[] call(k10, x), to_apply=callee
      b = s32[] call(k20, x), to_apply=callee
      ROOT out = s32[] add(a, b)
    }, execution_thread="aux"
    ENTRY main {
      x = s32[] parameter(0)
      start = ((s32[]), s32[], s32[]) async-start(x), async_execution_thread="aux", calls=worker
      ROOT done = s32[] async-done(start)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloComputation* callee = module->GetComputationWithName("callee");
  callee->SetExecutionThread(HloInstruction::kMainExecutionThread);
  EXPECT_THAT(HloConstantFolding().Run(module.get(),
                                       {HloInstruction::kMainExecutionThread}),
              IsOkAndHolds(true));
  EXPECT_EQ(CountCallTargets(*module, "callee"), 1);
  EXPECT_EQ(callee->parameter_instruction(0)->user_count(), 1);
  // Local constant folding inside the included callee still ran (2 + 3 -> 5).
  EXPECT_THAT(callee->root_instruction(),
              GmockMatch(m::Add(m::Add(m::Parameter(0), m::Parameter(1)),
                                m::ConstantScalar(5))));
}

TEST_F(HloConstantFoldingTest,
       DeadParamAndUnfoldableAllConstantCallsAvoidZeroEffectClones) {
  // Varying constants on a dead parameter: 0 clones and changed=false.
  const absl::string_view kDeadParamHlo = R"(
    HloModule dead_param
    sub {
      dead = s32[2] parameter(0)
      live = s32[2] parameter(1)
      ROOT r = s32[2] negate(live)
    }
    ENTRY main {
      x = s32[2] parameter(0)
      c0 = s32[2] constant({1, 2})
      c1 = s32[2] constant({3, 4})
      a = s32[2] call(c0, x), to_apply=sub
      b = s32[2] call(c1, x), to_apply=sub
      ROOT r = s32[2] add(a, b)
    })";
  ASSERT_OK_AND_ASSIGN(auto dead_mod,
                       ParseAndReturnVerifiedModule(kDeadParamHlo));
  EXPECT_THAT(HloConstantFolding().Run(dead_mod.get()), IsOkAndHolds(false));
  EXPECT_EQ(CountCallTargets(*dead_mod, "sub"), 1);

  // Disjoint unfoldable all-constant calls: 0 clones and changed=false.
  const absl::string_view kUnfoldableDisjointHlo = R"(
    HloModule unfoldable_disjoint
    sub {
      p0 = s32[2] parameter(0)
      p1 = s32[2] parameter(1)
      b1 = s32[2] opt-barrier(p1)
      ROOT r = s32[2] add(p0, b1)
    }
    ENTRY main {
      c0 = s32[2] constant({1, 1})
      c1 = s32[2] constant({2, 2})
      c2 = s32[2] constant({3, 3})
      c3 = s32[2] constant({4, 4})
      a = s32[2] call(c0, c1), to_apply=sub
      b = s32[2] call(c2, c3), to_apply=sub
      ROOT r = s32[2] add(a, b)
    })";
  ASSERT_OK_AND_ASSIGN(auto disj_mod,
                       ParseAndReturnVerifiedModule(kUnfoldableDisjointHlo));
  EXPECT_THAT(HloConstantFolding().Run(disj_mod.get()), IsOkAndHolds(false));
  EXPECT_EQ(CountCallTargets(*disj_mod, "sub"), 1);

  // Shared live arg across unfoldable all-constant calls: sinks shared arg with
  // 0 clones on run 1 and returns false (idempotent) on run 2.
  const absl::string_view kUnfoldableSharedHlo = R"(
    HloModule unfoldable_shared
    sub {
      p0 = s32[2] parameter(0)
      p1 = s32[2] parameter(1)
      b1 = s32[2] opt-barrier(p1)
      ROOT r = s32[2] add(p0, b1)
    }
    ENTRY main {
      c0 = s32[2] constant({10, 10})
      c1 = s32[2] constant({2, 2})
      c2 = s32[2] constant({3, 3})
      a = s32[2] call(c0, c1), to_apply=sub
      b = s32[2] call(c0, c2), to_apply=sub
      ROOT r = s32[2] add(a, b)
    })";
  ASSERT_OK_AND_ASSIGN(auto shared_mod,
                       ParseAndReturnVerifiedModule(kUnfoldableSharedHlo));
  HloConstantFolding pass;
  EXPECT_THAT(pass.Run(shared_mod.get()), IsOkAndHolds(true));
  EXPECT_EQ(CountCallTargets(*shared_mod, "sub"), 1);
  EXPECT_EQ(shared_mod->GetComputationWithName("sub")
                ->parameter_instruction(0)
                ->user_count(),
            0);
  EXPECT_THAT(pass.Run(shared_mod.get()), IsOkAndHolds(false));
}

TEST_F(HloConstantFoldingTest,
       SkipsFoldedDeadCalleesButFoldsCrossThreadAsyncFusionAndUncalledComps) {
  const absl::string_view kHlo = R"(
    HloModule dead_and_live_callees
    dead_leaf {
      p = s32[] parameter(0)
      c1 = s32[] constant(1)
      c2 = s32[] constant(2)
      s = s32[] add(c1, c2)
      ROOT r = s32[] add(p, s)
    }
    dead_mid {
      p = s32[] parameter(0)
      c3 = s32[] constant(3)
      c4 = s32[] constant(4)
      t = s32[] add(c3, c4)
      pt = s32[] add(p, t)
      ROOT r = s32[] call(pt), to_apply=dead_leaf
    }
    uncalled_embedded {
      c5 = s32[] constant(5)
      c6 = s32[] constant(6)
      ROOT r = s32[] add(c5, c6)
    }
    fusion_callee {
      p = s32[] parameter(0)
      c7 = s32[] constant(7)
      c8 = s32[] constant(8)
      s = s32[] add(c7, c8)
      ROOT r = s32[] add(p, s)
    }
    fused_body {
      p = s32[] parameter(0)
      ROOT r = s32[] call(p), to_apply=fusion_callee
    }
    async_callee {
      p = s32[] parameter(0)
      c9 = s32[] constant(9)
      c10 = s32[] constant(10)
      s = s32[] add(c9, c10)
      ROOT r = s32[] add(p, s)
    }, execution_thread="sc"
    ENTRY main {
      x = s32[] parameter(0)
      k10 = s32[] constant(10)
      folded = s32[] call(k10), to_apply=dead_mid
      fused = s32[] fusion(x), kind=kLoop, calls=fused_body
      start = ((s32[]), s32[], s32[]) async-start(x), async_execution_thread="sc", calls=async_callee
      done = s32[] async-done(start)
      ff = s32[] add(folded, fused)
      ROOT r = s32[] add(ff, done)
    })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  // Cross-thread async callee run under {"sc"} must still fold (b/557750450).
  EXPECT_THAT(HloConstantFolding().Run(module.get(), {"sc"}),
              IsOkAndHolds(true));
  EXPECT_THAT(
      module->GetComputationWithName("async_callee")->root_instruction(),
      GmockMatch(m::Add(m::Parameter(0), m::ConstantScalar(19))));

  // Main-thread run folds ENTRY call, skips dead_mid and transitive dead_leaf,
  // and still folds fusion_callee and uncalled_embedded.
  EXPECT_THAT(HloConstantFolding().Run(module.get(),
                                       {HloInstruction::kMainExecutionThread}),
              IsOkAndHolds(true));
  EXPECT_EQ(
      module->GetComputationWithName("dead_mid")->root_instruction()->opcode(),
      HloOpcode::kCall);
  EXPECT_THAT(
      module->GetComputationWithName("dead_leaf")->root_instruction(),
      GmockMatch(m::Add(m::Parameter(0),
                        m::Add(m::ConstantScalar(1), m::ConstantScalar(2)))));
  EXPECT_THAT(
      module->GetComputationWithName("fusion_callee")->root_instruction(),
      GmockMatch(m::Add(m::Parameter(0), m::ConstantScalar(15))));
  EXPECT_THAT(
      module->GetComputationWithName("uncalled_embedded")->root_instruction(),
      GmockMatch(m::ConstantScalar(11)));
}

TEST_F(HloConstantFoldingTest,
       UnlayoutedDifferingLiteralLayoutsAndDroppedLiteralsAreSafe) {
  // Unlayouted constants whose backing literals use {1,0} vs {0,1} stay
  // distinct even when raw bytes coincide.
  {
    HloModule module("unlayouted_literals", HloModuleConfig());
    Shape unlayouted = ShapeUtil::MakeShape(S32, {2, 2});
    LayoutUtil::ClearLayout(&unlayouted);
    HloComputation::Builder sub_b("sub");
    auto* p0 = sub_b.AddInstruction(
        HloInstruction::CreateParameter(0, unlayouted, "p0"));
    auto* p1 = sub_b.AddInstruction(
        HloInstruction::CreateParameter(1, unlayouted, "p1"));
    sub_b.AddInstruction(HloInstruction::CreateTuple({p0, p1}));
    HloComputation* sub = module.AddEmbeddedComputation(sub_b.Build());

    Literal row = LiteralUtil::CreateR2WithLayout<int32_t>(
        {{1, 2}, {3, 4}}, LayoutUtil::MakeLayout({1, 0}));
    Literal col_same_bytes = LiteralUtil::CreateR2WithLayout<int32_t>(
        {{1, 3}, {2, 4}}, LayoutUtil::MakeLayout({0, 1}));
    Literal col_same_values = LiteralUtil::CreateR2WithLayout<int32_t>(
        {{1, 2}, {3, 4}}, LayoutUtil::MakeLayout({0, 1}));
    ASSERT_EQ(std::memcmp(row.untyped_data(), col_same_bytes.untyped_data(),
                          static_cast<size_t>(row.size_bytes())),
              0);

    HloComputation::Builder entry_b("entry");
    auto* x = entry_b.AddInstruction(
        HloInstruction::CreateParameter(0, unlayouted, "x"));
    auto* c_row =
        entry_b.AddInstruction(HloInstruction::CreateConstant(std::move(row)));
    auto* c_col_b = entry_b.AddInstruction(
        HloInstruction::CreateConstant(std::move(col_same_bytes)));
    auto* c_col_v = entry_b.AddInstruction(
        HloInstruction::CreateConstant(std::move(col_same_values)));
    Shape ret = sub->root_instruction()->shape();
    auto* a = entry_b.AddInstruction(
        HloInstruction::CreateCall(ret, {c_row, x}, sub));
    auto* b = entry_b.AddInstruction(
        HloInstruction::CreateCall(ret, {c_col_b, x}, sub));
    auto* v = entry_b.AddInstruction(
        HloInstruction::CreateCall(ret, {c_col_v, x}, sub));
    entry_b.AddInstruction(HloInstruction::CreateTuple({a, b, v}));
    module.AddEntryComputation(entry_b.Build());

    EXPECT_THAT(HloConstantFolding().Run(&module), IsOkAndHolds(true));
    EXPECT_NE(a->to_apply(), b->to_apply());
    EXPECT_NE(a->to_apply(), v->to_apply());
    EXPECT_NE(b->to_apply(), v->to_apply());
  }

  // Dropped-literal constants (!HasLiteral()) do not crash in SpecializeCalls,
  // PropagateIdenticalConstantArguments, SummarizeConstantOperands, or nested
  // IsFoldable checks.
  {
    HloModule module("dropped_literal", HloModuleConfig());
    Shape s = ShapeUtil::MakeShape(S32, {4});
    HloComputation::Builder sub_b("sub");
    auto* p0 =
        sub_b.AddInstruction(HloInstruction::CreateParameter(0, s, "p0"));
    auto* p1 =
        sub_b.AddInstruction(HloInstruction::CreateParameter(1, s, "p1"));
    auto* inner_dropped =
        sub_b.AddInstruction(std::make_unique<HloConstantInstruction>(s));
    ASSERT_FALSE(Cast<HloConstantInstruction>(inner_dropped)->HasLiteral());
    auto* sum = sub_b.AddInstruction(
        HloInstruction::CreateBinary(s, HloOpcode::kAdd, p0, p1));
    sub_b.AddInstruction(
        HloInstruction::CreateBinary(s, HloOpcode::kAdd, sum, inner_dropped));
    HloComputation* sub = module.AddEmbeddedComputation(sub_b.Build());

    HloComputation::Builder entry_b("entry");
    auto* x =
        entry_b.AddInstruction(HloInstruction::CreateParameter(0, s, "x"));
    auto* d0 =
        entry_b.AddInstruction(std::make_unique<HloConstantInstruction>(s));
    auto* d1 =
        entry_b.AddInstruction(std::make_unique<HloConstantInstruction>(s));
    auto* live = entry_b.AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::CreateR1<int32_t>({1, 2, 3, 4})));
    auto* direct = entry_b.AddInstruction(
        HloInstruction::CreateBinary(s, HloOpcode::kAdd, d0, live));
    auto* c0 =
        entry_b.AddInstruction(HloInstruction::CreateCall(s, {d0, x}, sub));
    auto* c1 =
        entry_b.AddInstruction(HloInstruction::CreateCall(s, {d1, x}, sub));
    auto* c_all = entry_b.AddInstruction(
        HloInstruction::CreateCall(s, {live, live}, sub));
    entry_b.AddInstruction(
        HloInstruction::CreateTuple({direct, c0, c1, c_all}));
    module.AddEntryComputation(entry_b.Build());

    EXPECT_THAT(HloConstantFolding().Run(&module), IsOkAndHolds(false));
    EXPECT_EQ(CountCallTargets(module, "sub"), 1);
  }
}

TEST_F(HloConstantFoldingTest,
       IsFoldableGuardsOverflowUnboundedDynamicAndLargeTuples) {
  // Multi-operand 2^62 + 2^62 signed int64_t overflow and [2^31, 2^31] multi-
  // dimensional product exceeding the 45M cap are rejected without overflow.
  {
    HloModule module("overflow_operands", HloModuleConfig());
    Shape s8 = ShapeUtil::MakeShape(S8, {});
    Shape huge = ShapeUtil::MakeShape(S8, {int64_t{1} << 62});
    Shape wrap = ShapeUtil::MakeShape(S8, {int64_t{1} << 31, int64_t{1} << 31});
    HloComputation::Builder pick_b("pick");
    pick_b.AddInstruction(HloInstruction::CreateParameter(0, huge, "h0"));
    pick_b.AddInstruction(HloInstruction::CreateParameter(1, huge, "h1"));
    pick_b.AddInstruction(HloInstruction::CreateParameter(2, wrap, "w"));
    pick_b.AddInstruction(HloInstruction::CreateParameter(3, s8, "s"));
    pick_b.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int8_t>(7)));
    HloComputation* pick = module.AddEmbeddedComputation(pick_b.Build());

    HloComputation::Builder entry_b("entry");
    auto* c = entry_b.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int8_t>(3)));
    auto* bh0 =
        entry_b.AddInstruction(HloInstruction::CreateBroadcast(huge, c, {}));
    auto* bh1 =
        entry_b.AddInstruction(HloInstruction::CreateBroadcast(huge, c, {}));
    auto* bw =
        entry_b.AddInstruction(HloInstruction::CreateBroadcast(wrap, c, {}));
    entry_b.AddInstruction(
        HloInstruction::CreateCall(s8, {bh0, bh1, bw, c}, pick));
    module.AddEntryComputation(entry_b.Build());

    EXPECT_THAT(HloConstantFolding().Run(&module), IsOkAndHolds(false));
  }

  // Unbounded dynamic shape is rejected; zero-sized [50000000, 0] still folds.
  {
    HloModule module("unbounded_and_zero", HloModuleConfig());
    Shape unb = ShapeUtil::MakeShape(S8, {Shape::kUnboundedSize}, {true});
    Shape s8 = ShapeUtil::MakeShape(S8, {});
    HloComputation::Builder entry_b("entry");
    auto* c = entry_b.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int8_t>(1)));
    auto* bu =
        entry_b.AddInstruction(HloInstruction::CreateBroadcast(unb, c, {}));
    auto* bc =
        entry_b.AddInstruction(HloInstruction::CreateBroadcast(unb, c, {}));
    HloComputation::Builder sub_b("sub");
    sub_b.AddInstruction(HloInstruction::CreateParameter(0, unb, "u"));
    auto* ps =
        sub_b.AddInstruction(HloInstruction::CreateParameter(1, s8, "s"));
    sub_b.AddInstruction(
        HloInstruction::CreateUnary(s8, HloOpcode::kNegate, ps));
    HloComputation* sub = module.AddEmbeddedComputation(sub_b.Build());
    auto* unb_call =
        entry_b.AddInstruction(HloInstruction::CreateCall(s8, {bu, c}, sub));

    Shape zero_big = ShapeUtil::MakeShape(S8, {50000000, 0});
    auto* cz = entry_b.AddInstruction(
        HloInstruction::CreateConstant(Literal(zero_big)));
    auto* neg_z = entry_b.AddInstruction(
        HloInstruction::CreateUnary(zero_big, HloOpcode::kNegate, cz));
    entry_b.AddInstruction(HloInstruction::CreateTuple({unb_call, bc, neg_z}));
    module.AddEntryComputation(entry_b.Build());

    EXPECT_THAT(HloConstantFolding().Run(&module), IsOkAndHolds(true));
    EXPECT_EQ(
        module.entry_computation()->root_instruction()->operand(0)->opcode(),
        HloOpcode::kCall);
    EXPECT_EQ(
        module.entry_computation()->root_instruction()->operand(2)->opcode(),
        HloOpcode::kConstant);
  }

  // >45M tuple output and >45M tuple operand are rejected at Level::kDefault.
  {
    const absl::string_view kBigTupleHlo = R"(
      HloModule big_tuple
      make_big_tuple {
        p = s8[] parameter(0)
        b0 = s8[30000000] broadcast(p), dimensions={}
        b1 = s8[30000000] broadcast(p), dimensions={}
        ROOT t = (s8[30000000], s8[30000000]) tuple(b0, b1)
      }
      take_big_tuple {
        t = (s8[30000000], s8[30000000], s8[]) parameter(0)
        ROOT s = s8[] get-tuple-element(t), index=2
      }
      ENTRY main {
        c = s8[] constant(5)
        b0 = s8[30000000] broadcast(c), dimensions={}
        b1 = s8[30000000] broadcast(c), dimensions={}
        tin = (s8[30000000], s8[30000000], s8[]) tuple(b0, b1, c)
        out_tup = (s8[30000000], s8[30000000]) call(c), to_apply=make_big_tuple
        out_s = s8[] call(tin), to_apply=take_big_tuple
        ROOT r = ((s8[30000000], s8[30000000]), s8[]) tuple(out_tup, out_s)
      })";
    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(kBigTupleHlo));
    EXPECT_THAT(HloConstantFolding().Run(module.get()), IsOkAndHolds(false));
  }

  // Separate 45M output and operand budgets still allow a 40M unary fold.
  {
    auto module = CreateNewVerifiedModule();
    Shape in_s = ShapeUtil::MakeShape(S8, {40 * 1000 * 1000});
    Shape out_s = ShapeUtil::MakeShape(S8, {4, 10 * 1000 * 1000});
    Literal lit(in_s);
    std::memset(lit.untyped_data(), 7, static_cast<size_t>(lit.size_bytes()));
    HloComputation::Builder entry_b("entry");
    auto* c =
        entry_b.AddInstruction(HloInstruction::CreateConstant(std::move(lit)));
    entry_b.AddInstruction(HloInstruction::CreateReshape(out_s, c));
    module->AddEntryComputation(entry_b.Build());

    EXPECT_THAT(HloConstantFolding().Run(module.get()), IsOkAndHolds(true));
    EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
              HloOpcode::kConstant);
  }
}

TEST_F(HloConstantFoldingTest,
       SlowOpCounterClampsExtremeValuesWithoutOverflowOrRaces) {
  const int64_t saved = HloConstantFoldingTestPeer::LoadSlowOpCounter();
  struct Restore {
    int64_t value;
    ~Restore() { HloConstantFoldingTestPeer::StoreSlowOpCounter(value); }
  } restore{saved};

  const absl::string_view kHlo = R"(
    HloModule slow_counter
    ENTRY main {
      c4 = s32[] constant(4)
      c5 = s32[] constant(5)
      ROOT r = s32[] add(c4, c5)
    })";
  for (int64_t val :
       {int64_t{63}, int64_t{64}, std::numeric_limits<int64_t>::max(),
        int64_t{-5}, std::numeric_limits<int64_t>::min()}) {
    HloConstantFoldingTestPeer::StoreSlowOpCounter(val);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    EXPECT_THAT(HloConstantFolding().Run(module.get()), IsOkAndHolds(true));
    // At val == 63, an unclamped shift yielded a negative timeout that fired
    // immediately and incremented the counter to 64.
    EXPECT_EQ(HloConstantFoldingTestPeer::LoadSlowOpCounter(), val);
  }

  HloConstantFoldingTestPeer::StoreSlowOpCounter(16);
  {
    std::vector<std::unique_ptr<tsl::Thread>> threads;
    threads.reserve(4);
    for (int t = 0; t < 4; ++t) {
      threads.emplace_back(tsl::Env::Default()->StartThread(
          tsl::ThreadOptions(), "fold_worker", [&]() {
            auto module = ParseAndReturnVerifiedModule(kHlo).value();
            EXPECT_THAT(HloConstantFolding().Run(module.get()),
                        IsOkAndHolds(true));
          }));
    }
  }
  EXPECT_EQ(HloConstantFoldingTestPeer::LoadSlowOpCounter(), 16);
}

TEST_F(HloConstantFoldingTest,
       SpecializeCallsSharedConstantAndSharedLiteralAvoidRedundantComparisons) {
  constexpr int kNumCallers = 128;
  constexpr int64_t kNumElems = 1 << 18;
  Shape arr = ShapeUtil::MakeShape(S32, {kNumElems});
  auto shared_lit = std::make_shared<Literal>(arr);
  auto* data = static_cast<int32_t*>(shared_lit->untyped_data());
  for (int64_t i = 0; i < kNumElems; ++i) {
    data[i] = static_cast<int32_t>(i);
  }
  auto other_lit = std::make_shared<Literal>(shared_lit->Clone());
  static_cast<int32_t*>(other_lit->untyped_data())[kNumElems - 1] = -1;

  auto run_case = [&](int mode) {
    auto module = CreateNewVerifiedModule();
    HloComputation::Builder sub_b("sub");
    auto* p0 =
        sub_b.AddInstruction(HloInstruction::CreateParameter(0, arr, "p0"));
    auto* p1 =
        sub_b.AddInstruction(HloInstruction::CreateParameter(1, arr, "p1"));
    sub_b.AddInstruction(
        HloInstruction::CreateBinary(arr, HloOpcode::kAdd, p0, p1));
    HloComputation* sub = module->AddEmbeddedComputation(sub_b.Build());

    HloComputation::Builder entry_b("entry");
    auto* x =
        entry_b.AddInstruction(HloInstruction::CreateParameter(0, arr, "x"));
    HloInstruction* c_shared0 =
        mode != 1
            ? entry_b.AddInstruction(
                  std::make_unique<HloConstantInstruction>(shared_lit, arr))
            : nullptr;
    HloInstruction* c_shared1 =
        mode == 2
            ? entry_b.AddInstruction(
                  std::make_unique<HloConstantInstruction>(other_lit, arr))
            : nullptr;
    std::vector<HloInstruction*> calls;
    calls.reserve(kNumCallers);
    for (int i = 0; i < kNumCallers; ++i) {
      HloInstruction* arg =
          mode == 0 ? c_shared0
                    : (mode == 1 ? entry_b.AddInstruction(
                                       std::make_unique<HloConstantInstruction>(
                                           shared_lit, arr))
                                 : ((i & 1) == 0 ? c_shared0 : c_shared1));
      calls.push_back(entry_b.AddInstruction(
          HloInstruction::CreateCall(arr, {arg, x}, sub)));
    }
    entry_b.AddInstruction(HloInstruction::CreateTuple(calls));
    module->AddEntryComputation(entry_b.Build());

    const absl::Time t0 = absl::Now();
    HloConstantFolding pass;
    EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
    for (int r = 0; r < 3; ++r) {
      EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
    }
    const absl::Duration elapsed = absl::Now() - t0;
    EXPECT_EQ(CountCallTargets(*module, "sub"), mode == 2 ? 2 : 1);
    EXPECT_LT(elapsed, absl::Seconds(5));
  };

  // mode 0: 128 callers share one HloConstantInstruction*;
  // mode 1: 128 distinct HloConstantInstruction* share one Literal;
  // mode 2: 128 callers alternate between two distinct constants.
  run_case(0);
  run_case(1);
  run_case(2);
}

}  // namespace
}  // namespace xla
