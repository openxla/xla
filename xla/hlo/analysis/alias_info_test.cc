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

#include "xla/hlo/analysis/alias_info.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "xla/hlo/analysis/hlo_operand_index.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::UnorderedElementsAre;

class GetInPlaceInputOutputPairsTest : public HloHardwareIndependentTestBase {
 protected:
  AliasInfo alias_info_;
};

// Verifies that by default, a call-start/async-start operation does not alias
// its operands with its outputs.
TEST_F(GetInPlaceInputOutputPairsTest, AsyncStartDefaultAliasing) {
  const char* const kHlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((f32[2,3]), f32[2,3], s32[]) call-start(p0),
    to_apply=async_computation
  ROOT done = f32[2,3] call-done(start)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* start = FindInstruction(module.get(), "start");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(start);
  EXPECT_THAT(pairs, IsEmpty());
}

// Verifies that by default, a call-start/async-start operation aliases its
// operand with the corresponding output defined in output_to_operand_aliasing.
TEST_F(GetInPlaceInputOutputPairsTest, AsyncStartForwardedOperand) {
  const char* const kHlo = R"(
HloModule test

async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((f32[2,3]), f32[2,3], s32[]) call-start(p0),
    to_apply=async_computation,
    output_to_operand_aliasing={{1}: (0, {})}
  ROOT done = f32[2,3] call-done(start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* start = FindInstruction(module.get(), "start");
  const HloInstruction* done = FindInstruction(module.get(), "done");
  AliasInfo alias_info;
  auto pairs_start = alias_info.GetInPlaceInputOutputPairs(start);
  EXPECT_THAT(pairs_start, ElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                               HloOperandIndex{0, {}}, {1}}));
  auto pairs_done = alias_info.GetInPlaceInputOutputPairs(done);
  EXPECT_THAT(pairs_done, ElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                              HloOperandIndex{0, {0, 0}}, {}}));
}

// Tests that the alias info is computed correctly when the output-to-operand
// aliasing is late-bound.
TEST_F(GetInPlaceInputOutputPairsTest, AsyncStart_LateBinding) {
  const char* const kHlo = R"(
HloModule test
async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}
ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((), (), s32[]) call-start(),
    to_apply=async_computation,
    output_to_operand_aliasing={{1}: (0, {})}
  update = ((f32[2,3]), f32[2,3]) async-update(start, p0)
  ROOT done = f32[2,3] call-done(update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* start = FindInstruction(module.get(), "start");
  AliasInfo alias_info;
  auto pairs_start = alias_info.GetInPlaceInputOutputPairs(start);
  EXPECT_TRUE(pairs_start.empty());
  const HloInstruction* update = FindInstruction(module.get(), "update");
  auto pairs_update = alias_info.GetInPlaceInputOutputPairs(update);
  EXPECT_THAT(pairs_update, ElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                                HloOperandIndex{1, {}}, {1}}));
  const HloInstruction* done = FindInstruction(module.get(), "done");
  auto pairs_done = alias_info.GetInPlaceInputOutputPairs(done);
  EXPECT_THAT(pairs_done, ElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                              HloOperandIndex{0, {0, 0}}, {}}));
}

// Tests that GetInPlaceInputOutputPairs on an async-update instruction whose
// async chain start crosses a computation boundary (e.g., via a while loop
// parameter where async_chain_start() returns nullptr) returns empty pairs
// safely without CHECK-failing.
TEST_F(GetInPlaceInputOutputPairsTest, AsyncUpdate_LoopCrossing) {
  const char* const kHlo = R"(
HloModule test

while_body {
  state = ((f32[2,3]), f32[2,3], s32[]) parameter(0)
  ROOT update = ((f32[2,3]), f32[2,3], s32[]) custom-call-update(state)
}

while_condition {
  state = ((f32[2,3]), f32[2,3], s32[]) parameter(0)
  ROOT predicate = pred[] constant(true)
}

ENTRY main {
  p0 = f32[2,3] constant(0)
  start = ((f32[2,3]), f32[2,3], s32[]) custom-call-start(p0),
    custom_call_target="baz"
  ROOT while_op = ((f32[2,3]), f32[2,3], s32[]) while(start), condition=while_condition, body=while_body
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* update = FindInstruction(module.get(), "update");
  AliasInfo alias_info;
  auto pairs_update = alias_info.GetInPlaceInputOutputPairs(update);
  EXPECT_THAT(pairs_update, IsEmpty());
}

// Tests that the alias info is computed correctly when the async up context is
// aliased.
TEST_F(GetInPlaceInputOutputPairsTest, AsyncContextAliasing) {
  const char* const kHlo = R"(
HloModule test
async_computation {
  p0 = f32[2,3] parameter(0)
  ROOT abs = f32[2,3] abs(p0)
}
ENTRY main {
  p0 = f32[2,3] parameter(0)
  start = ((), (), s32[]) call-start(),
    to_apply=async_computation
  update = ((f32[2,3]), f32[2,3], s32[]) async-update(start, p0),
    output_to_operand_aliasing={{2}: (0, {2})}
  ROOT done = f32[2,3] call-done(update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* start = FindInstruction(module.get(), "start");
  AliasInfo alias_info;
  auto pairs_start = alias_info.GetInPlaceInputOutputPairs(start);
  EXPECT_TRUE(pairs_start.empty());
  const HloInstruction* update = FindInstruction(module.get(), "update");
  auto pairs_update = alias_info.GetInPlaceInputOutputPairs(update);
  EXPECT_THAT(pairs_update, ElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                                HloOperandIndex{0, {2}}, {2}}));
}

// Verifies that a dynamic-update-slice instruction can compute in-place
// with its first operand (the array being updated).
TEST_F(GetInPlaceInputOutputPairsTest, DUS) {
  const char* kHlo = R"(
HloModule test

ENTRY test {
  p0 = f32[10] parameter(0)
  p1 = f32[5] parameter(1)
  p2 = s32[] parameter(2)
  ROOT dus = f32[10] dynamic-update-slice(p0, p1, p2)
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* dus = module->entry_computation()->root_instruction();

  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(dus);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  expected_pairs.push_back({HloOperandIndex{0, {}}, {}});
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

// Verifies that a fusion containing a dynamic-update-slice as root can
// compute in-place with the corresponding parameter.
TEST_F(GetInPlaceInputOutputPairsTest, DUSFusion) {
  const char* kHlo = R"(
HloModule test

fused_computation {
  p0 = f32[10] parameter(0)
  p1 = f32[5] parameter(1)
  p2 = s32[] parameter(2)
  ROOT dus = f32[10] dynamic-update-slice(p0, p1, p2)
}

ENTRY test {
  p0 = f32[10] parameter(0)
  p1 = f32[5] parameter(1)
  p2 = s32[] parameter(2)
  ROOT fusion = f32[10] fusion(p0, p1, p2), kind=kLoop,
      calls=fused_computation
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();

  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(fusion);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  expected_pairs.push_back({HloOperandIndex{0, {}}, {}});
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

// Verifies that GetInPlaceInputOutputPairs respects output_to_operand_aliasing
// annotations on async-start instructions.
TEST_F(GetInPlaceInputOutputPairsTest, AsyncStartWithOutputOperandAliasing) {
  const char* kHlo = R"(
HloModule module

%async_computation {
  %param_0.2 = (f32[8,4,1],
      (f32[8,4,1], u32[]{:S(2)}, u32[]{:S(2)})) parameter(0)
  %get-tuple-element = f32[8,4,1] get-tuple-element(%param_0.2), index=0
  ROOT %all-to-all0.0 = f32[8,4,1] all-to-all(%get-tuple-element),
      channel_id=1, replica_groups={{0,1,2,3,4,5,6,7}},
      dimensions={0}
}

ENTRY %Comp_spmd {
  %param = f32[8,4,1] parameter(0)
  %copy = f32[8,4,1] copy(%param)
  %custom-call = (f32[8,4,1], u32[]{:S(2)}, u32[]{:S(2)}) custom-call(),
      custom_call_target="BarrierStart"
  %tuple = (f32[8,4,1], (f32[8,4,1], u32[]{:S(2)}, u32[]{:S(2)}))
      tuple(%copy, %custom-call)
  %all-to-all-start.1 = (
        (                   // BEGIN OF 0
          (                 // BEGIN OF 0, 0
            f32[8,4,1],     // 0, 0, 0
            (               // BEGIN OF 0, 0, 1
              f32[8,4,1],    // 0, 0, 1, 0
              u32[]{:S(2)},  // 0, 0, 1, 1
              u32[]{:S(2)}   // 0, 0, 1, 2
            )               // END OF 0, 0, 1
          )                 // END OF 0, 0
        ),                  // END OF 0
        f32[8,4,1],   // 1
        u32[]{:S(2)}, // 2
        u32[]{:S(2)}  // 3
      )
      async-start(%tuple),
      output_to_operand_aliasing={
        {0,0,1,0}: (0, {1,0}),
        {0,0,1,1}: (0, {1,1}),
        {0,0,1,2}: (0, {1,2})
      },
      calls=%async_computation
  %all-to-all-done = f32[8,4,1] async-done(%all-to-all-start.1)
  ROOT %copy.1 = f32[8,4,1] copy(%all-to-all-done)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* async_start = module->entry_computation()
                                    ->root_instruction()
                                    ->mutable_operand(0)
                                    ->mutable_operand(0);

  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(async_start);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  expected_pairs.push_back(
      {HloOperandIndex{0, {1, 0}}, {0, 0, 1, 0}});  // annotated
  expected_pairs.push_back(
      {HloOperandIndex{0, {1, 1}}, {0, 0, 1, 1}});  // annotated
  expected_pairs.push_back(
      {HloOperandIndex{0, {1, 2}}, {0, 0, 1, 2}});  // annotated
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

// Verifies that a fusion with output_to_operand_aliasing annotation returns
// both discovered in-place pairs (from DUS) and annotated ones.
TEST_F(GetInPlaceInputOutputPairsTest, DUSFusionWithOutputOperandAliasing) {
  const char* kHlo = R"(
HloModule test

fused_computation {
  p0 = f32[10] parameter(0)
  p1 = f32[5] parameter(1)
  p2 = s32[] parameter(2)
  dus = f32[10] dynamic-update-slice(p0, p1, p2)
  ROOT tuple = (f32[5], f32[10]) tuple(p1, dus)
}

ENTRY test {
  p0 = f32[10] parameter(0)
  p1 = f32[5] parameter(1)
  p2 = s32[] parameter(2)
  ROOT fusion = (f32[5], f32[10]) fusion(p0, p1, p2), kind=kLoop,
      output_to_operand_aliasing={{0}: (1, {})}, calls=fused_computation
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();

  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(fusion);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  expected_pairs.push_back({HloOperandIndex{0, {}}, {1}});  // discovered
  expected_pairs.push_back({HloOperandIndex{1, {}}, {0}});  // annotated
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

// Verifies that a fusion that does not contain DUS and has no aliasing
// annotations returns empty in-place pairs.
TEST_F(GetInPlaceInputOutputPairsTest, NonDUSFusion) {
  const char* kHlo = R"(
HloModule test

fused_computation {
  p0 = f32[10] parameter(0)
  p1 = f32[10] parameter(1)
  ROOT add = f32[10] add(p0, p1)
}

ENTRY test {
  p0 = f32[10] parameter(0)
  p1 = f32[10] parameter(1)
  ROOT fusion = f32[10] fusion(p0, p1), kind=kLoop, calls=fused_computation
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();

  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(fusion);
  EXPECT_THAT(in_place_pairs, IsEmpty());
}

// Verifies that a fusion with no DUS but with aliasing annotations returns
// the annotated pairs.
TEST_F(GetInPlaceInputOutputPairsTest, NonDUSFusionWithOutputOperandAliasing) {
  const char* kHlo = R"(
HloModule test

fused_computation {
  p0 = f32[10] parameter(0)
  p1 = f32[10] parameter(1)
  ROOT add = f32[10] add(p0, p1)
}

ENTRY test {
  p0 = f32[10] parameter(0)
  p1 = f32[10] parameter(1)
  ROOT fusion = f32[10] fusion(p0, p1), kind=kLoop,
      output_to_operand_aliasing={{}: (0, {})}, calls=fused_computation
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(fusion);

  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  expected_pairs.push_back({HloOperandIndex{0, {}}, {}});
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

// Verifies that in-place computation works through nested fusions when the
// inner fusion contains a dynamic-update-slice.
TEST_F(GetInPlaceInputOutputPairsTest, NestedDUSFusion) {
  const char* kHlo = R"(
HloModule test

fused_computation1 {
  p0 = f32[10] parameter(0)
  p1 = f32[5] parameter(1)
  p2 = s32[] parameter(2)
  ROOT dus = f32[10] dynamic-update-slice(p0, p1, p2)
}

fused_computation2 {
  p0 = f32[10] parameter(0)
  p1 = f32[5] parameter(1)
  p2 = s32[] parameter(2)
  ROOT fusion = f32[10] fusion(p0, p1, p2), kind=kLoop,
      calls=fused_computation1
}

ENTRY test {
  p0 = f32[10] parameter(0)
  p1 = f32[5] parameter(1)
  p2 = s32[] parameter(2)
  ROOT fusion = f32[10] fusion(p0, p1, p2), kind=kLoop,
      calls=fused_computation2
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();

  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(fusion);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  expected_pairs.push_back({HloOperandIndex{0, {}}, {}});
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

TEST_F(GetInPlaceInputOutputPairsTest, NestedFusionBodyAliasingThroughBitcast) {
  const char* kHlo = R"(
HloModule test

inner_fusion {
  p0 = f32[4] parameter(0)
  update = f32[2] parameter(1)
  c0 = s32[] constant(0)
  ROOT dus = f32[4] dynamic-update-slice(p0, update, c0)
}

outer_fusion {
  p0 = f32[4] parameter(0)
  update = f32[2] parameter(1)
  nested = f32[4] fusion(p0, update), kind=kLoop, calls=inner_fusion
  ROOT bitcast = f32[2,2] bitcast(nested)
}

ENTRY test {
  p0 = f32[4] parameter(0)
  update = f32[2] parameter(1)
  ROOT fusion = f32[2,2] fusion(p0, update), kind=kLoop,
      calls=outer_fusion
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();

  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(fusion);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  expected_pairs.push_back({HloOperandIndex{0, {}}, {}});
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

TEST_F(GetInPlaceInputOutputPairsTest,
       NestedFusionAnnotationNotInheritedThroughBitcast) {
  const char* kHlo = R"(
HloModule test

copy_fusion {
  p0 = f32[4] parameter(0)
  ROOT copy = f32[4] copy(p0)
}

outer_fusion {
  p0 = f32[4] parameter(0)
  nested = f32[4] fusion(p0), kind=kLoop,
      output_to_operand_aliasing={{}: (0, {})}, calls=copy_fusion
  ROOT bitcast = f32[2,2] bitcast(nested)
}

ENTRY test {
  p0 = f32[4] parameter(0)
  ROOT fusion = f32[2,2] fusion(p0), kind=kLoop, calls=outer_fusion
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();

  EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(fusion), IsEmpty());
}

// Verifies in-place behavior for nested multi-output fusions containing DUS.
TEST_F(GetInPlaceInputOutputPairsTest, NestedMultiOutputDUSFusion) {
  const char* kHlo = R"(
HloModule test

fused_computation1 {
  p0 = s32[] parameter(0)
  p1 = (f32[5],f32[10]) parameter(1)
  gte0 = f32[5] get-tuple-element(p1), index=0
  gte1 = f32[10] get-tuple-element(p1), index=1
  dus = f32[10] dynamic-update-slice(gte1, gte0, p0)
  negate = f32[5] negate(gte0)
  ROOT tuple = (f32[5],f32[10]) tuple(negate, dus)
}

fused_computation2 {
  p0 = f32[5] parameter(0)
  p1 = (f32[10],s32[]) parameter(1)
  gte0 = f32[10] get-tuple-element(p1), index=0
  gte1 = s32[] get-tuple-element(p1), index=1
  in_tuple = (f32[5],f32[10]) tuple(p0, gte0)
  inner_fusion = (f32[5],f32[10]) fusion(gte1, in_tuple), kind=kLoop,
      calls=fused_computation1
  fusion_gte0 = f32[5] get-tuple-element(inner_fusion), index=0
  fusion_gte1 = f32[10] get-tuple-element(inner_fusion), index=1
  negate = f32[5] negate(p0)
  ROOT tuple = (f32[5],f32[5],f32[10])
      tuple(negate, fusion_gte0, fusion_gte1)
}

ENTRY test {
  p0 = f32[5] parameter(0)
  p1 = (f32[10],s32[]) parameter(1)
  ROOT fusion = (f32[5],f32[5],f32[10]) fusion(p0, p1), kind=kLoop,
      calls=fused_computation2
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  HloInstruction* inner_fusion = FindInstruction(module.get(), "inner_fusion");

  auto inner_in_place_pairs =
      alias_info_.GetInPlaceInputOutputPairs(inner_fusion);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> inner_expected_pairs;
  inner_expected_pairs.push_back({HloOperandIndex{1, {1}}, {1}});
  EXPECT_EQ(inner_in_place_pairs, inner_expected_pairs);

  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(fusion);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  expected_pairs.push_back({HloOperandIndex{1, {0}}, {2}});
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

// Verifies in-place behavior when there is aliasing within a nested loop
// fusion.
TEST_F(GetInPlaceInputOutputPairsTest, NestedLoopWithAliasingInDUSFusion) {
  const char* kHlo = R"(
HloModule test

copy_fusion {
  input = s8[8,256,1,256] parameter(0)
  ROOT copy.3 = s8[8,256,1,256] copy(input)
}

fused_computation.0 {
  p0 = (s8[8,256,1,256],s8[1,256,1,256]) parameter(0)
  gte0 = s8[8,256,1,256] get-tuple-element(p0), index=0
  gte1 = s8[1,256,1,256] get-tuple-element(p0), index=1
  fusion = s8[8,256,1,256] fusion(gte0), kind=kLoop,
      output_to_operand_aliasing={{}: (0, {})}, calls=copy_fusion
  p1 = s8[1,256,1,256] parameter(1)
  added = s8[1,256,1,256] add(gte1, p1)
  p2 = s32[] parameter(2)
  c0 = s32[] constant(0)
  ROOT dynamic-update-slice.0 = s8[8,256,1,256]
      dynamic-update-slice(fusion, added, p2, c0, c0, c0)
}

ENTRY test {
  p0 = (s8[8,256,1,256],s8[1,256,1,256]) parameter(0)
  p1 = s8[1,256,1,256] parameter(1)
  p2 = s32[] parameter(2)
  ROOT fusion = s8[8,256,1,256] fusion(p0, p1, p2), kind=kLoop,
      calls=fused_computation.0
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();

  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(fusion);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  expected_pairs.push_back({HloOperandIndex{0, {0}}, {}});
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

// Verifies in-place behavior for a DUS fusion that also involves collective
// operations like all-reduce.
TEST_F(GetInPlaceInputOutputPairsTest, DUSLoopFusionWithCollective) {
  const char* kHlo = R"(
HloModule LoopFusionAllReduce

fused_computation.1 {
  p0 = bf16[2,8192,6144]{2,1,0:T(8,128)(2,1)} parameter(0)
  ROOT slice = bf16[2,2048,6144]{2,1,0:T(8,128)(2,1)} slice(p0),
      slice={[0:2], [6144:8192], [0:6144]}
}

fused_computation.2 {
  p0 = bf16[2,8192]{1,0:T(2,128)(2,1)} parameter(0)
  ROOT slice = bf16[2,2048]{1,0:T(2,128)(2,1)} slice(p0),
      slice={[0:2], [6144:8192]}
}

sum {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

fused_computation {
  p0 = bf16[1,2,8192,6144]{3,2,1,0:T(8,128)(2,1)} parameter(0)
  p1 = bf16[1,2,2048,6144]{3,2,1,0:T(8,128)(2,1)} parameter(1)
  p2 = bf16[2,8192,6144]{2,1,0:T(8,128)(2,1)} parameter(2)
  p3 = bf16[2,8192]{1,0:T(2,128)(2,1)} parameter(3)
  fusion.1 = bf16[2,2048,6144]{2,1,0:T(8,128)(2,1)} fusion(p2),
      kind=kLoop, calls=fused_computation.1
  bitcast = bf16[1,2,2048,6144]{3,2,1,0:T(8,128)(2,1)} bitcast(fusion.1)
  fusion.2 = bf16[2,2048]{1,0:T(2,128)(2,1)} fusion(p3), kind=kLoop,
      calls=fused_computation.2
  broadcast = bf16[1,2,2048,6144]{3,2,1,0:T(8,128)(2,1)}
      broadcast(fusion.2),
      dimensions={1,2}
  multiply = bf16[1,2,2048,6144]{3,2,1,0:T(8,128)(2,1)S(1)}
      multiply(bitcast, broadcast)
  all-reduce = bf16[1,2,2048,6144]{3,2,1,0:T(8,128)(2,1)} all-reduce(p1),
      replica_groups={{0,1,2,3,4,5,6,7}}, to_apply=sum
  c0 = u32[] constant(0)
  c1 = u32[] constant(4096)
  dynamic-update-slice = bf16[1,2,8192,6144]{3,2,1,0:T(8,128)(2,1)}
      dynamic-update-slice(p0, all-reduce, c0, c0, c1, c0)
  ROOT tuple = (bf16[1,2,2048,6144]{3,2,1,0:T(8,128)(2,1)S(1)},
      bf16[1,2,8192,6144]{3,2,1,0:T(8,128)(2,1)})
      tuple(multiply, dynamic-update-slice)
}

ENTRY entry {
  p0 = bf16[2,8192,6144]{2,1,0:T(8,128)(2,1)} parameter(0)
  p1 = bf16[2,8192]{1,0:T(2,128)(2,1)} parameter(1)
  p2 = bf16[1,2,2048,6144]{3,2,1,0:T(8,128)(2,1)} parameter(2)
  p3 = bf16[1,2,8192,6144]{3,2,1,0:T(8,128)(2,1)} parameter(3)
  ROOT fusion = (bf16[1,2,2048,6144]{3,2,1,0:T(8,128)(2,1)S(1)},
      bf16[1,2,8192,6144]{3,2,1,0:T(8,128)(2,1)})
      fusion(p3, p2, p0, p1), kind=kLoop, calls=fused_computation
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(fusion);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  expected_pairs.push_back({HloOperandIndex{0, {}}, {1}});
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

// Verifies in-place behavior for a DUS output fusion involving collectives.
TEST_F(GetInPlaceInputOutputPairsTest, DUSOutputFusionWithCollective) {
  const char* kHlo = R"(
HloModule OutputFusionAllReduce

fused_computation.0 {
  p0 = bf16[4096,9216]{1,0:T(8,128)(2,1)} parameter(0)
  ROOT slice = bf16[1024,9216]{1,0:T(8,128)(2,1)} slice(p0),
      slice={[3072:4096], [0:9216]}
}

fused_computation.1 {
  p0 = s8[9216,6144]{1,0:T(8,128)(4,1)S(1)} parameter(0)
  ROOT bitcast = s8[9216,6144]{1,0:T(8,128)(4,1)} bitcast(p0)
}

add {
  x = bf16[] parameter(0)
  y = bf16[] parameter(1)
  ROOT add = bf16[] add(x, y)
}

fused_computation {
  p0 = bf16[4096,6144]{1,0:T(8,128)(2,1)} parameter(0)
  p1 = bf16[1024,6144]{1,0:T(8,128)(2,1)S(1)} parameter(1)
  p2 = bf16[4096,9216]{1,0:T(8,128)(2,1)} parameter(2)
  p3 = s8[9216,6144]{1,0:T(8,128)(4,1)S(1)} parameter(3)
  fusion1 = bf16[1024,9216]{1,0:T(8,128)(2,1)} fusion(p2), kind=kLoop,
      calls=fused_computation.0
  fusion2 = s8[9216,6144]{1,0:T(8,128)(4,1)} fusion(p3), kind=kLoop,
      calls=fused_computation.1
  convolution = bf16[1024,6144]{1,0:T(8,128)(2,1)S(1)}
      convolution(fusion1, fusion2), dim_labels=bf_io->bf
  all-reduce = bf16[1024,6144]{1,0:T(8,128)(2,1)} all-reduce(p1),
      replica_groups={{0,1,2,3,4,5,6,7}}, to_apply=add
  c1 = u32[] constant(2048)
  c0 = u32[] constant(0)
  dynamic-update-slice = bf16[4096,6144]{1,0:T(8,128)(2,1)}
      dynamic-update-slice(p0, all-reduce, c1, c0)
  ROOT tuple = (bf16[1024,6144]{1,0:T(8,128)(2,1)S(1)},
      bf16[4096,6144]{1,0:T(8,128)(2,1)})
      tuple(convolution, dynamic-update-slice)
}

ENTRY entry {
  p0 = bf16[4096,9216]{1,0:T(8,128)(2,1)} parameter(0)
  p1 = s8[9216,6144]{1,0:T(8,128)(4,1)S(1)} parameter(1)
  p2 = bf16[1024,6144]{1,0:T(8,128)(2,1)S(1)} parameter(2)
  p3 = bf16[4096,6144]{1,0:T(8,128)(2,1)} parameter(3)
  ROOT fusion = (bf16[1024,6144]{1,0:T(8,128)(2,1)S(1)},
      bf16[4096,6144]{1,0:T(8,128)(2,1)})
      fusion(p3, p2, p0, p1), kind=kOutput, calls=fused_computation
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(fusion);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  expected_pairs.push_back({HloOperandIndex{0, {}}, {1}});
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

// Verifies that DUS can share buffer through a bitcast in a fusion.
TEST_F(GetInPlaceInputOutputPairsTest, DUSLoopFusionWithBitcast) {
  const char* kHlo = R"(
HloModule DUSLoopFusionWithBitcast

fused_dynamic_update_slice {
  param_1.133 = bf16[32,1,4096,18432]{2,3,1,0} parameter(1)
  bitcast.8539.1 = bf16[32,1,18432,4096]{3,2,1,0} bitcast(param_1.133)
  param_0.168 = bf16[1,4096,18432]{1,0,2} parameter(0)
  bitcast.8543.1 = bf16[1,1,18432,4096]{3,2,1,0} bitcast(param_0.168)
  param_2.98 = s32[] parameter(2)
  constant_2153_8 = s32[] constant(0)
  compare.753.6 = pred[] compare(param_2.98, constant_2153_8), direction=LT
  constant_2154_12 = s32[] constant(96)
  add.950.6 = s32[] add(param_2.98, constant_2154_12)
  select.883.5 = s32[] select(compare.753.6, add.950.6, param_2.98)
  ROOT dynamic-update-slice.178.1 = bf16[32,1,18432,4096]{3,2,1,0}
      dynamic-update-slice(bitcast.8539.1, bitcast.8543.1, select.883.5,
          constant_2153_8, constant_2153_8, /*index=5*/constant_2153_8)
}

ENTRY entry {
  p0 = bf16[1,4096,18432]{1,0,2} parameter(0)
  p1 = bf16[32,1,4096,18432]{2,3,1,0} parameter(1)
  p2 = s32[] parameter(2)
  ROOT fusion1 = bf16[32,1,18432,4096]{3,2,1,0} fusion(p0, p1, p2),
      kind=kLoop, calls=fused_dynamic_update_slice
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  auto in_place_pairs = alias_info_.GetInPlaceInputOutputPairs(fusion);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  // p1 should be aliased with fusion1
  expected_pairs.push_back({HloOperandIndex{1, {}}, {}});
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

// Verifies in-place behavior for ragged-all-to-all instruction.
TEST_F(GetInPlaceInputOutputPairsTest, RaggedAllToAll) {
  const char* kHlo = R"(
HloModule RaggedAllToAll, is_scheduled=true

ENTRY AllToAll {
  input = f32[24,56,119] parameter(0)
  copy-start = (f32[24,56,119], f32[24,56,119], u32[]) copy-start(input)
  c0 = f32[] constant(0)
  output = f32[24,56,119] broadcast(c0), dimensions={}
  input_offsets = s32[8] parameter(1)
  send_sizes = s32[8] parameter(2)
  output_offsets = s32[8] parameter(3)
  recv_sizes = s32[8] parameter(4)
  copy-done = f32[24,56,119] copy-done(copy-start)
  ROOT ra2a = f32[24,56,119] ragged-all-to-all(copy-done, output,
      input_offsets, send_sizes, output_offsets, recv_sizes),
      replica_groups={{0,1,2,3,4,5,6,7}}
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* ragged_all_to_all =
      module->entry_computation()->root_instruction();

  auto in_place_pairs =
      alias_info_.GetInPlaceInputOutputPairs(ragged_all_to_all);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  expected_pairs.push_back({HloOperandIndex{1, {}}, {}});
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

// Verifies that collective-permute-start expects no aliasing (empty in-place
// pairs).
TEST_F(GetInPlaceInputOutputPairsTest, CombinedCollectivePermute) {
  const char* kHlo = R"(
HloModule test_cp
ENTRY test {
  p0 = f32[2,128]{1,0} parameter(0)
  p1 = f32[2,128]{1,0} parameter(1)
  p2 = f32[2,128]{1,0} parameter(2)
  p3 = f32[2,128]{1,0} parameter(3)
  collective-permute-start.0 = ((f32[2,128]{1,0}, f32[2,128]{1,0},
      f32[2,128]{1,0}, f32[2,128]{1,0}), (f32[2,128]{1,0},
      f32[2,128]{1,0}, f32[2,128]{1,0}, f32[2,128]{1,0}))
      collective-permute-start(p0, p1, p2, p3), channel_id=0,
      source_target_pairs={{0,2},{2,4},{1,3},{3,5}},
      backend_config={
          "operation_queue_id":"0",
          "wait_on_operation_queues":[],
          "collective_backend_config":{
              "is_sync":false,
              "is_pipelined":false,
              "backend":"DEFAULT"
          },
          "force_earliest_schedule":false,"reification_cost":[],
          "device_type":"DEVICE_TYPE_INVALID"}
  ROOT collective-permute-done.0 = (f32[2,128]{1,0}, f32[2,128]{1,0},
      f32[2,128]{1,0}, f32[2,128]{1,0})
      collective-permute-done(collective-permute-start.0)
}
  )";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* collective_permute_start =
      module->entry_computation()->root_instruction()->operand(0);

  auto in_place_pairs =
      alias_info_.GetInPlaceInputOutputPairs(collective_permute_start);
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  // We expect no aliasing for input and output buffers
  // therefore empty inplace pairs.
  EXPECT_EQ(in_place_pairs, expected_pairs);
}

// Verifies that all-reduce-start with default backend expects aliasing.
TEST_F(GetInPlaceInputOutputPairsTest, AllReduceStartDefault) {
  const char* const kHlo = R"(
HloModule test

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  ars = f32[2,3] all-reduce-start(p0), replica_groups={}, to_apply=add
  ROOT ard = f32[2,3] all-reduce-done(ars)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* ars = FindInstruction(module.get(), "ars");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(ars);

  EXPECT_THAT(pairs, ElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                         HloOperandIndex{0, {}}, {}}));
}

// Verifies in-place behavior for multi-operand all-reduce-start.
TEST_F(GetInPlaceInputOutputPairsTest, AllReduceStartMultiOperand) {
  const char* const kHlo = R"(
HloModule test

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY main {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ars = (f32[2,3], f32[2,3]) all-reduce-start(p0, p1),
      replica_groups={}, to_apply=add
  ROOT ard = (f32[2,3], f32[2,3]) all-reduce-done(ars)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* ars = FindInstruction(module.get(), "ars");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(ars);

  EXPECT_THAT(
      pairs,
      ElementsAre(
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {}}, {0}},
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{1, {}}, {1}}));
}

TEST_F(GetInPlaceInputOutputPairsTest, ScatterDefaultAliasing) {
  const char* const kHlo = R"(
HloModule test

update_computation {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

ENTRY main {
  p0 = f32[10] parameter(0)
  p1 = s32[] parameter(1)
  p2 = f32[] parameter(2)
  ROOT scatter = f32[10] scatter(p0, p1, p2),
      update_window_dims={},
      inserted_window_dims={0},
      scatter_dims_to_operand_dims={0},
      index_vector_dim=0,
      to_apply=update_computation
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* scatter = FindInstruction(module.get(), "scatter");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(scatter);

  EXPECT_THAT(pairs, ElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                         HloOperandIndex{0, {}}, {}}));
}

TEST_F(GetInPlaceInputOutputPairsTest, CollectivePermuteStartInplaceTuple) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = (f32[128,32], f32[128,32]) parameter(0)
  p1 = (f32[128,128], f32[128,128]) parameter(1)
  p2 = ((s32[], s32[]), (s32[], s32[])) parameter(2)
  p3 = ((s32[], s32[]), (s32[], s32[])) parameter(3)
  cps = ((f32[128,32], f32[128,32]), (f32[128,128], f32[128,128]))
      collective-permute-start(p0, p1, p2, p3), source_target_pairs={{0,1}},
      slice_sizes={{128,32}, {128,32}}
  ROOT cpd = (f32[128,128], f32[128,128])
      collective-permute-done(cps)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* cps = FindInstruction(module.get(), "cps");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(cps);

  EXPECT_THAT(pairs, ElementsAre(
                         std::pair<HloOperandIndex, ShapeIndex>{
                             HloOperandIndex{1, {}}, {1}},
                         std::pair<HloOperandIndex, ShapeIndex>{
                             HloOperandIndex{1, {0}}, {1, 0}},
                         std::pair<HloOperandIndex, ShapeIndex>{
                             HloOperandIndex{1, {1}}, {1, 1}}));
}

// Verifies in-place behavior for collective-permute-start with non-tuple
// output.
TEST_F(GetInPlaceInputOutputPairsTest, CollectivePermuteStartInplaceNonTuple) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = f32[128,32] parameter(0)
  p1 = f32[128,128] parameter(1)
  p2 = (s32[], s32[]) parameter(2)
  p3 = (s32[], s32[]) parameter(3)
  cps = (f32[128,32], f32[128,128]) collective-permute-start(p0, p1, p2, p3),
      source_target_pairs={{0,1}}, slice_sizes={{128,32}}
  ROOT cpd = f32[128,128] collective-permute-done(cps)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* cps = FindInstruction(module.get(), "cps");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(cps);

  EXPECT_THAT(pairs, ElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                         HloOperandIndex{1, {}}, {1}}));
}

// Verifies that collective-permute-start expects no aliasing.
TEST_F(GetInPlaceInputOutputPairsTest, CollectivePermuteStartNotInplace) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = f32[128,32] parameter(0)
  p1 = f32[128,128] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  cps = ((f32[128,32], f32[128,128], s32[], s32[]),
      (f32[128,32], f32[128,128], s32[], s32[]))
      collective-permute-start(p0, p1, p2, p3), source_target_pairs={{0,1}}
  ROOT cpd = (f32[128,32], f32[128,128], s32[], s32[])
      collective-permute-done(cps)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* cps = FindInstruction(module.get(), "cps");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(cps);

  EXPECT_TRUE(pairs.empty());
}

// Verifies in-place behavior for custom-call with output_to_operand_aliasing.
TEST_F(GetInPlaceInputOutputPairsTest, CustomCallAliasing) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = (f32[2,3], f32[2,3]) parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT cc = (f32[2,3]) custom-call(p0, p1), custom_call_target="foo",
      output_to_operand_aliasing={{0}: (0, {1})}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* cc = FindInstruction(module.get(), "cc");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(cc);

  EXPECT_THAT(pairs, ElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                         HloOperandIndex{0, {1}}, {0}}));
}

// Verifies that tuple level output_to_operand_aliasing on custom calls expands
// to non overridden leaf array pairs and omits the parent tuple pair.
TEST_F(GetInPlaceInputOutputPairsTest, CustomCallTupleAliasingExpandsToLeaves) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = (f32[2,3], f32[4]) parameter(0)
  p1 = f32[2,3] parameter(1)
  t = ((f32[2,3], f32[4]), (f32[2,3], f32[4])) tuple(p0, p0)
  ROOT cc = (f32[2,3], f32[4]) custom-call(t, p1), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {1}), {0}: (1, {})}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* cc = FindInstruction(module.get(), "cc");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(cc);

  EXPECT_THAT(pairs, UnorderedElementsAre(
                         std::pair<HloOperandIndex, ShapeIndex>{
                             HloOperandIndex{0, {1, 1}}, {1}},
                         std::pair<HloOperandIndex, ShapeIndex>{
                             HloOperandIndex{1, {}}, {0}}));
}

TEST_F(GetInPlaceInputOutputPairsTest, CallTupleAliasingPreservesRawEntries) {
  const char* const kHlo = R"(
HloModule test

callee {
  p0 = (f32[2,3], f32[4]) parameter(0)
  p1 = f32[2,3] parameter(1)
  g1 = f32[4] get-tuple-element(p0), index=1
  ROOT out = (f32[2,3], f32[4]) tuple(p1, g1)
}

ENTRY main {
  p0 = (f32[2,3], f32[4]) parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT c = (f32[2,3], f32[4]) call(p0, p1), to_apply=callee
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* c = FindInstruction(module.get(), "c");
  Cast<HloCallInstruction>(c)->set_output_to_operand_aliasing(
      {{ShapeIndex{}, {0, ShapeIndex{}}}, {ShapeIndex{0}, {1, ShapeIndex{}}}});

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(c);

  EXPECT_THAT(
      pairs,
      UnorderedElementsAre(
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {}}, {}},
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{1, {}}, {0}}));
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallNestedSubtupleOverrideAvoidsDuplicateLeaves) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = (f32[4], (f32[8], f32[16])) parameter(0)
  p1 = (f32[8], f32[16]) parameter(1)
  ROOT cc = (f32[4], (f32[8], f32[16])) custom-call(p0, p1),
      custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {1}: (1, {})}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* cc = FindInstruction(module.get(), "cc");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(cc);

  EXPECT_THAT(pairs, UnorderedElementsAre(
                         std::pair<HloOperandIndex, ShapeIndex>{
                             HloOperandIndex{0, {0}}, {0}},
                         std::pair<HloOperandIndex, ShapeIndex>{
                             HloOperandIndex{1, {0}}, {1, 0}},
                         std::pair<HloOperandIndex, ShapeIndex>{
                             HloOperandIndex{1, {1}}, {1, 1}}));
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallTupleAliasingSkipsNonLeafOperandSubshape) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = ((f32[4], f32[4]), f32[8]) parameter(0)
  ROOT cc = (f32[4], f32[8]) custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {})}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kHlo));
  const HloInstruction* cc = FindInstruction(module.get(), "cc");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(cc);

  EXPECT_THAT(pairs,
              UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                  HloOperandIndex{0, {1}}, {1}}));
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallTupleAliasingHandlesEmptyTupleAndDuplicates) {
  {
    const char* const kHlo = R"(
HloModule test_empty

ENTRY main {
  p0 = ((), f32[4]) parameter(0)
  ROOT cc = ((), f32[4]) custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                    HloOperandIndex{0, {1}}, {1}}));
  }
  {
    const char* const kHlo = R"(
HloModule test_pure_empty

ENTRY main {
  p0 = () parameter(0)
  ROOT cc = () custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc), IsEmpty());
  }
  {
    const char* const kHlo = R"(
HloModule test_dup

ENTRY main {
  p0 = (f32[4], f32[8]) parameter(0)
  ROOT cc = (f32[4], f32[8]) custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {}: (0, {})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{0, {0}}, {0}},
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{0, {1}}, {1}}));
  }
  {
    const char* const kHlo = R"(
HloModule test_dup_output_different_operand

ENTRY main {
  p0 = (f32[4], f32[8]) parameter(0)
  p1 = (f32[4], f32[8]) parameter(1)
  ROOT cc = (f32[4], f32[8]) custom-call(p0, p1), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {}: (1, {})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{0, {0}}, {0}},
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{0, {1}}, {1}},
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{1, {0}}, {0}},
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{1, {1}}, {1}}));
  }
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallTupleAliasingSkipsOperandSideOverrides) {
  {
    const char* const kHlo = R"(
HloModule test_leaf_operand_override

ENTRY main {
  p0 = (f32[4], f32[4]) parameter(0)
  ROOT cc = (f32[4], f32[4]) custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {0}: (0, {1})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                    HloOperandIndex{0, {1}}, {0}}));
  }
  {
    const char* const kHlo = R"(
HloModule test_subtuple_operand_override

ENTRY main {
  p0 = ((f32[4], f32[8]), (f32[4], f32[8])) parameter(0)
  ROOT cc = ((f32[4], f32[8]), (f32[4], f32[8])) custom-call(p0),
      custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {0}: (0, {1})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{0, {1, 0}}, {0, 0}},
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{0, {1, 1}}, {0, 1}}));
  }
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallAliasingIgnoresInvalidEntriesInUnverifiedHlo) {
  {
    const char* const kHlo = R"(
HloModule test_invalid_with_tuple

ENTRY main {
  p0 = (f32[4], f32[8]) parameter(0)
  ROOT cc = (f32[4], f32[8]) custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{0}: (5, {}), {9}: (0, {}), {}: (0, {})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{0, {0}}, {0}},
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{0, {1}}, {1}}));
  }
  {
    const char* const kHlo = R"(
HloModule test_invalid_fast_path

ENTRY main {
  p0 = (f32[4], f32[8]) parameter(0)
  ROOT cc = (f32[4], f32[8]) custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{0}: (5, {}), {1}: (0, {9}), {0}: (0, {0})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                    HloOperandIndex{0, {0}}, {0}}));
  }
}

TEST_F(GetInPlaceInputOutputPairsTest, CustomCallManyLeafAliasesFastPath) {
  constexpr int64_t kNumAliases = 1000;
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  const Shape elem_shape = ShapeUtil::MakeShape(F32, {4});
  std::vector<HloInstruction*> operands;
  std::vector<Shape> output_shapes;
  std::vector<std::pair<ShapeIndex, std::pair<int64_t, ShapeIndex>>> aliasing;
  operands.reserve(kNumAliases);
  output_shapes.reserve(kNumAliases);
  aliasing.reserve(kNumAliases);
  for (int64_t i = 0; i < kNumAliases; ++i) {
    operands.push_back(builder.AddInstruction(
        HloInstruction::CreateParameter(i, elem_shape, "p")));
    output_shapes.push_back(elem_shape);
    aliasing.push_back({ShapeIndex{i}, {i, ShapeIndex{}}});
  }
  HloInstruction* cc = builder.AddInstruction(HloInstruction::CreateCustomCall(
      ShapeUtil::MakeTupleShape(output_shapes), operands, "foo"));
  Cast<HloCustomCallInstruction>(cc)->set_output_to_operand_aliasing(
      std::move(aliasing));
  module->AddEntryComputation(builder.Build());

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(cc);
  ASSERT_EQ(pairs.size(), kNumAliases);
  for (int64_t i = 0; i < kNumAliases; ++i) {
    EXPECT_EQ(pairs[i], (std::pair<HloOperandIndex, ShapeIndex>{
                            HloOperandIndex{i, {}}, {i}}));
  }
}

TEST_F(GetInPlaceInputOutputPairsTest,
       FusedCustomCallLargeTupleAliasLinearTime) {
  constexpr int64_t kNumLeaves = 1000;
  auto module = CreateNewVerifiedModule();
  const Shape leaf_shape = ShapeUtil::MakeShape(F32, {4});
  const Shape tuple_shape =
      ShapeUtil::MakeTupleShape(std::vector<Shape>(kNumLeaves, leaf_shape));

  HloComputation::Builder inner_builder("inner_fused");
  HloInstruction* ip0 = inner_builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "ip0"));
  HloInstruction* icc = inner_builder.AddInstruction(
      HloInstruction::CreateCustomCall(tuple_shape, {ip0}, "foo"));
  Cast<HloCustomCallInstruction>(icc)->set_output_to_operand_aliasing(
      {{ShapeIndex{}, {0, ShapeIndex{}}}});
  HloComputation* inner_comp =
      module->AddEmbeddedComputation(inner_builder.Build());

  HloComputation::Builder outer_builder("outer_fused");
  HloInstruction* op0 = outer_builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "op0"));
  HloInstruction* inner_fusion =
      outer_builder.AddInstruction(HloInstruction::CreateFusion(
          tuple_shape, HloInstruction::FusionKind::kCustom, {op0}, inner_comp));
  HloInstruction* occ = outer_builder.AddInstruction(
      HloInstruction::CreateCustomCall(tuple_shape, {inner_fusion}, "bar"));
  Cast<HloCustomCallInstruction>(occ)->set_output_to_operand_aliasing(
      {{ShapeIndex{}, {0, ShapeIndex{}}}});
  HloComputation* outer_comp =
      module->AddEmbeddedComputation(outer_builder.Build());

  HloComputation::Builder entry_builder(TestName());
  HloInstruction* p0 = entry_builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "p0"));
  HloInstruction* fusion =
      entry_builder.AddInstruction(HloInstruction::CreateFusion(
          tuple_shape, HloInstruction::FusionKind::kCustom, {p0}, outer_comp));
  module->AddEntryComputation(entry_builder.Build());

  auto inner_pairs = alias_info_.GetInPlaceInputOutputPairs(inner_fusion);
  ASSERT_EQ(inner_pairs.size(), kNumLeaves);
  for (int64_t i = 0; i < kNumLeaves; ++i) {
    EXPECT_EQ(inner_pairs[i], (std::pair<HloOperandIndex, ShapeIndex>{
                                  HloOperandIndex{0, {i}}, {i}}));
  }

  auto outer_pairs = alias_info_.GetInPlaceInputOutputPairs(fusion);
  ASSERT_EQ(outer_pairs.size(), kNumLeaves);
  for (int64_t i = 0; i < kNumLeaves; ++i) {
    EXPECT_EQ(outer_pairs[i], (std::pair<HloOperandIndex, ShapeIndex>{
                                  HloOperandIndex{0, {i}}, {i}}));
  }
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallSiblingTupleOutputsShareOperandRegardlessOfOrder) {
  auto expected = UnorderedElementsAre(
      std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {0}}, {0, 0}},
      std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {1}}, {0, 1}},
      std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {0}}, {1, 0}},
      std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {1}}, {1, 1}});
  for (const char* kHlo : {
           R"(
HloModule two_tuple_outputs_forward

ENTRY main {
  p0 = (f32[4], f32[8]) parameter(0)
  ROOT cc = ((f32[4], f32[8]), (f32[4], f32[8])) custom-call(p0),
      custom_call_target="foo",
      output_to_operand_aliasing={{0}: (0, {}), {1}: (0, {})}
}
)",
           R"(
HloModule two_tuple_outputs_reverse

ENTRY main {
  p0 = (f32[4], f32[8]) parameter(0)
  ROOT cc = ((f32[4], f32[8]), (f32[4], f32[8])) custom-call(p0),
      custom_call_target="foo",
      output_to_operand_aliasing={{1}: (0, {}), {0}: (0, {})}
}
)"}) {
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc), expected);
  }
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallDisjointSiblingDoesNotSuppressTupleLeaf) {
  const char* const kHlo = R"(
HloModule sibling_output_tuple_leaf

ENTRY main {
  p0 = (f32[4], f32[8]) parameter(0)
  ROOT cc = ((f32[4], f32[8]), f32[4]) custom-call(p0),
      custom_call_target="foo",
      output_to_operand_aliasing={{0}: (0, {}), {1}: (0, {0})}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* cc = FindInstruction(module.get(), "cc");
  EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
              UnorderedElementsAre(
                  std::pair<HloOperandIndex, ShapeIndex>{
                      HloOperandIndex{0, {0}}, {0, 0}},
                  std::pair<HloOperandIndex, ShapeIndex>{
                      HloOperandIndex{0, {1}}, {0, 1}},
                  std::pair<HloOperandIndex, ShapeIndex>{
                      HloOperandIndex{0, {0}}, {1}}));
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallThreeLevelNestedOverrideKeepsUnclaimedLeaves) {
  auto expected = UnorderedElementsAre(
      std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{1, {0}},
                                             {0, 0, 0}},
      std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{1, {1}},
                                             {0, 0, 1}},
      std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {1, 1}},
                                             {0, 1}},
      std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {1, 0, 0}},
                                             {1, 0, 0}},
      std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {1, 0, 1}},
                                             {1, 0, 1}});
  for (const char* kHlo : {
           R"(
HloModule three_level_forward

ENTRY main {
  p0 = (((f32[4], f32[8]), f32[16]), ((f32[4], f32[8]), f32[16])) parameter(0)
  p1 = (f32[4], f32[8]) parameter(1)
  ROOT cc = (((f32[4], f32[8]), f32[16]), ((f32[4], f32[8]), f32[16]))
      custom-call(p0, p1), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {0}: (0, {1}), {0, 0}: (1, {})}
}
)",
           R"(
HloModule three_level_reverse

ENTRY main {
  p0 = (((f32[4], f32[8]), f32[16]), ((f32[4], f32[8]), f32[16])) parameter(0)
  p1 = (f32[4], f32[8]) parameter(1)
  ROOT cc = (((f32[4], f32[8]), f32[16]), ((f32[4], f32[8]), f32[16]))
      custom-call(p0, p1), custom_call_target="foo",
      output_to_operand_aliasing={{0, 0}: (1, {}), {0}: (0, {1}), {}: (0, {})}
}
)"}) {
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc), expected);
  }
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallTupleExpansionSkipsIncompatibleLeafKinds) {
  {
    const char* const kHlo = R"(
HloModule opaque_array_mismatch

ENTRY main {
  p0 = (opaque[], f32[4], opaque[]) parameter(0)
  ROOT cc = (f32[4], f32[4], opaque[]) custom-call(p0),
      custom_call_target="foo",
      frontend_attributes={xla_skip_custom_call_alias_shape_check="1"},
      output_to_operand_aliasing={{}: (0, {})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                    HloOperandIndex{0, {1}}, {1}}));
  }
  {
    const char* const kHlo = R"(
HloModule buffer_array_opaque_mismatch

ENTRY main {
  p0 = (b(f32[4]), opaque[], b(f32[8])) parameter(0)
  ROOT cc = (f32[4], b(f32[4]), b(f32[8])) custom-call(p0),
      custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                    HloOperandIndex{0, {2}}, {2}}));
  }
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallDuplicateOutputIndexFastPathMatchesSlowPathAndFuses) {
  const char* const kHlo = R"(
HloModule dup_output_fast_vs_slow

fused_comp {
  fp0 = f32[4] parameter(0)
  fp1 = f32[4] parameter(1)
  ROOT cc_fast = (f32[4]) custom-call(fp0, fp1), custom_call_target="foo",
      output_to_operand_aliasing={{0}: (0, {}), {0}: (1, {}), {0}: (0, {})}
}

nested_inner {
  np0 = f32[4] parameter(0)
  np1 = f32[4] parameter(1)
  ROOT ncc = f32[4] custom-call(np0, np1), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {}: (1, {})}
}

nested_outer {
  op0 = f32[4] parameter(0)
  op1 = f32[4] parameter(1)
  inner = f32[4] fusion(op0, op1), kind=kCustom, calls=nested_inner
  ROOT occ = f32[4] custom-call(inner), custom_call_target="bar",
      output_to_operand_aliasing={{}: (0, {})}
}

callee {
  cp0 = f32[4] parameter(0)
  cp1 = f32[4] parameter(1)
  ROOT add = f32[4] add(cp0, cp1)
}

fused_call_comp {
  fcp0 = f32[4] parameter(0)
  fcp1 = f32[4] parameter(1)
  ROOT c = f32[4] call(fcp0, fcp1), to_apply=callee
}

ENTRY main {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  p2 = (f32[8], f32[16]) parameter(2)
  f = (f32[4]) fusion(p0, p1), kind=kCustom, calls=fused_comp
  nf = f32[4] fusion(p0, p1), kind=kCustom, calls=nested_outer
  fc = f32[4] fusion(p0, p1), kind=kCustom, calls=fused_call_comp
  cc_slow = (f32[4], (f32[8], f32[16])) custom-call(p0, p1, p2),
      custom_call_target="foo",
      output_to_operand_aliasing={{0}: (0, {}), {0}: (1, {}), {0}: (0, {}),
                                  {1}: (2, {})}
  ROOT r = tuple(f, nf, fc, cc_slow)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  auto* inner_call =
      Cast<HloCallInstruction>(FindInstruction(module.get(), "c"));
  inner_call->set_output_to_operand_aliasing(
      {{ShapeIndex{}, {0, ShapeIndex{}}}, {ShapeIndex{}, {1, ShapeIndex{}}}});

  const HloInstruction* cc_fast = FindInstruction(module.get(), "cc_fast");
  const HloInstruction* f = FindInstruction(module.get(), "f");
  const HloInstruction* nf = FindInstruction(module.get(), "nf");
  const HloInstruction* fc = FindInstruction(module.get(), "fc");
  const HloInstruction* cc_slow = FindInstruction(module.get(), "cc_slow");

  EXPECT_THAT(
      alias_info_.GetInPlaceInputOutputPairs(cc_fast),
      UnorderedElementsAre(
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {}}, {0}},
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{1, {}}, {0}}));
  EXPECT_THAT(
      alias_info_.GetInPlaceInputOutputPairs(f),
      UnorderedElementsAre(
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {}}, {0}},
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{1, {}}, {0}}));
  EXPECT_THAT(
      alias_info_.GetInPlaceInputOutputPairs(nf),
      UnorderedElementsAre(
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {}}, {}},
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{1, {}}, {}}));
  EXPECT_THAT(
      alias_info_.GetInPlaceInputOutputPairs(fc),
      UnorderedElementsAre(
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {}}, {}},
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{1, {}}, {}}));
  EXPECT_THAT(
      alias_info_.GetInPlaceInputOutputPairs(cc_slow),
      UnorderedElementsAre(
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{0, {}}, {0}},
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{1, {}}, {0}},
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{2, {0}},
                                                 {1, 0}},
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{2, {1}},
                                                 {1, 1}}));
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallDuplicateOutputIndexLargeFastPath) {
  constexpr int64_t kNumLeaves = 12;
  auto module = CreateNewVerifiedModule();
  HloComputation::Builder builder(TestName());
  const Shape elem_shape = ShapeUtil::MakeShape(F32, {4});
  std::vector<HloInstruction*> operands;
  std::vector<Shape> output_shapes;
  std::vector<std::pair<ShapeIndex, std::pair<int64_t, ShapeIndex>>> aliasing;
  for (int64_t i = 0; i < kNumLeaves; ++i) {
    operands.push_back(builder.AddInstruction(
        HloInstruction::CreateParameter(i, elem_shape, "p")));
    output_shapes.push_back(elem_shape);
    aliasing.push_back({ShapeIndex{i}, {i, ShapeIndex{}}});
  }
  // Exact duplicate entry must be deduplicated, while a distinct operand
  // aliasing output index {0} must be preserved.
  aliasing.push_back({ShapeIndex{0}, {0, ShapeIndex{}}});
  aliasing.push_back({ShapeIndex{0}, {1, ShapeIndex{}}});
  HloInstruction* cc = builder.AddInstruction(HloInstruction::CreateCustomCall(
      ShapeUtil::MakeTupleShape(output_shapes), operands, "foo"));
  Cast<HloCustomCallInstruction>(cc)->set_output_to_operand_aliasing(
      std::move(aliasing));
  module->AddEntryComputation(builder.Build());

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(cc);
  ASSERT_EQ(pairs.size(), kNumLeaves + 1);
  for (int64_t i = 0; i < kNumLeaves; ++i) {
    EXPECT_EQ(pairs[i], (std::pair<HloOperandIndex, ShapeIndex>{
                            HloOperandIndex{i, {}}, {i}}));
  }
  EXPECT_EQ(pairs.back(), (std::pair<HloOperandIndex, ShapeIndex>{
                              HloOperandIndex{1, {}}, {0}}));
}

TEST_F(GetInPlaceInputOutputPairsTest,
       FusedCustomCallDedupExceedsLinearThreshold) {
  // Exercises record_param's transition from linear scan to seen_for_leaf
  // (leaf_pair_count >= 8) and hash set deduplication across direct operands,
  // tuple indirection, and a nested fusion.
  const char* const kHlo = R"(
HloModule fused_dedup_exceeds_linear_threshold

nested_comp {
  np0 = f32[4] parameter(0)
  np1 = f32[4] parameter(1)
  np2 = f32[4] parameter(2)
  np3 = f32[4] parameter(3)
  ROOT ncc = f32[4] custom-call(np0, np1, np2, np3), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {}: (1, {}), {}: (2, {}),
                                  {}: (3, {})}
}

fused_comp {
  op0 = f32[4] parameter(0)
  op1 = f32[4] parameter(1)
  op2 = f32[4] parameter(2)
  op3 = f32[4] parameter(3)
  op4 = f32[4] parameter(4)
  op5 = f32[4] parameter(5)
  op6 = f32[4] parameter(6)
  op7 = f32[4] parameter(7)
  op8 = f32[4] parameter(8)
  op9 = f32[4] parameter(9)
  op10 = f32[4] parameter(10)
  tup = (f32[4], f32[4]) tuple(op1, op2)
  gte1 = f32[4] get-tuple-element(tup), index=0
  inner = f32[4] fusion(op0, op8, op9, op10), kind=kCustom, calls=nested_comp
  ROOT occ = (f32[4], f32[4], f32[4], f32[4], f32[4],
              f32[4], f32[4], f32[4], f32[4], f32[4])
      custom-call(op0, op0, op1, op2, op3, op4, op5, op6, op7, op0, op8, op8,
                  gte1, inner, op9),
      custom_call_target="bar",
      output_to_operand_aliasing={
        {0}: (0, {}), {0}: (1, {}), {0}: (2, {}), {0}: (3, {}), {0}: (4, {}),
        {0}: (5, {}), {0}: (6, {}), {0}: (7, {}), {0}: (8, {}), {0}: (9, {}),
        {0}: (10, {}), {0}: (11, {}), {0}: (12, {}), {0}: (13, {}),
        {0}: (14, {}),
        {1}: (2, {}), {2}: (3, {}), {3}: (4, {}), {4}: (5, {}), {5}: (6, {}),
        {6}: (7, {}), {7}: (8, {}), {8}: (10, {}), {9}: (14, {})
      }
}

ENTRY main {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  p2 = f32[4] parameter(2)
  p3 = f32[4] parameter(3)
  p4 = f32[4] parameter(4)
  p5 = f32[4] parameter(5)
  p6 = f32[4] parameter(6)
  p7 = f32[4] parameter(7)
  p8 = f32[4] parameter(8)
  p9 = f32[4] parameter(9)
  p10 = f32[4] parameter(10)
  ROOT f = (f32[4], f32[4], f32[4], f32[4], f32[4],
            f32[4], f32[4], f32[4], f32[4], f32[4])
      fusion(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10),
      kind=kCustom, calls=fused_comp
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* f = FindInstruction(module.get(), "f");

  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs;
  for (int64_t i = 0; i <= 10; ++i) {
    expected_pairs.push_back({HloOperandIndex{i, {}}, {0}});
  }
  for (int64_t k = 1; k < 10; ++k) {
    expected_pairs.push_back({HloOperandIndex{k, {}}, {k}});
  }
  EXPECT_EQ(alias_info_.GetInPlaceInputOutputPairs(f), expected_pairs);
}

TEST_F(GetInPlaceInputOutputPairsTest, MustAliasCustomCallTupleSubshapes) {
  const char* const kHlo = R"(
HloModule test_must_alias_tuple

ENTRY main {
  p0 = ((f32[4], f32[8]), (f32[4], f32[8])) parameter(0)
  p1 = (f32[4], f32[8]) parameter(1)
  cc_whole = ((f32[4], f32[8]), (f32[4], f32[8])) custom-call(p0),
      custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {})}
  cc_override = ((f32[4], f32[8]), (f32[4], f32[8])) custom-call(p0, p1),
      custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {1}: (1, {})}
  cc_op_override = ((f32[4], f32[8]), (f32[4], f32[8])) custom-call(p0),
      custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {0}: (0, {1})}
  ROOT r = tuple(cc_whole, cc_override, cc_op_override)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* p0 = FindInstruction(module.get(), "p0");
  const HloInstruction* p1 = FindInstruction(module.get(), "p1");
  const HloInstruction* cc_whole = FindInstruction(module.get(), "cc_whole");
  const HloInstruction* cc_override =
      FindInstruction(module.get(), "cc_override");
  const HloInstruction* cc_op_override =
      FindInstruction(module.get(), "cc_op_override");

  EXPECT_TRUE(alias_info_.MustAlias(p0, {}, cc_whole, {}));
  EXPECT_TRUE(alias_info_.MustAlias(p0, {0}, cc_whole, {0}));
  EXPECT_TRUE(alias_info_.MustAlias(p0, {0, 0}, cc_whole, {0, 0}));

  // Subtuple {0} is intact, while root {} has overridden child {1}.
  EXPECT_FALSE(alias_info_.MustAlias(p0, {}, cc_override, {}));
  EXPECT_TRUE(alias_info_.MustAlias(p0, {0}, cc_override, {0}));
  EXPECT_FALSE(alias_info_.MustAlias(p0, {1}, cc_override, {1}));
  EXPECT_TRUE(alias_info_.MustAlias(p1, {}, cc_override, {1}));

  // Subtuple {0} is intact via {0}: (0, {1}); root {} and {1} are not.
  EXPECT_FALSE(alias_info_.MustAlias(p0, {}, cc_op_override, {}));
  EXPECT_TRUE(alias_info_.MustAlias(p0, {1}, cc_op_override, {0}));
  EXPECT_FALSE(alias_info_.MustAlias(p0, {1}, cc_op_override, {1}));
}

TEST_F(GetInPlaceInputOutputPairsTest,
       MustAliasCustomCallTupleExcludesOverriddenClaimedAndMismatchedSubtrees) {
  // 1. Subtuple whose leaves are all explicitly overridden to another operand.
  {
    const char* const kHlo = R"(
HloModule all_leaves_overridden

ENTRY main {
  p0 = ((f32[4], f32[8]), f32[16]) parameter(0)
  p1 = (f32[4], f32[8]) parameter(1)
  ROOT cc = ((f32[4], f32[8]), f32[16]) custom-call(p0, p1),
      custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {0, 0}: (1, {0}), {0, 1}: (1, {1})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* p0 = FindInstruction(module.get(), "p0");
    const HloInstruction* p1 = FindInstruction(module.get(), "p1");
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_FALSE(alias_info_.MustAlias(p0, {}, cc, {}));
    EXPECT_FALSE(alias_info_.MustAlias(p0, {0}, cc, {0}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {1}, cc, {1}));
    EXPECT_TRUE(alias_info_.MustAlias(p1, {0}, cc, {0, 0}));
    EXPECT_TRUE(alias_info_.MustAlias(p1, {1}, cc, {0, 1}));
  }
  // 2. Operand subtuple whose leaves are all claimed at leaf granularity.
  {
    const char* const kHlo = R"(
HloModule all_operand_subtuple_leaves_claimed

ENTRY main {
  p0 = ((f32[4], f32[8]), (f32[4], f32[8])) parameter(0)
  ROOT cc = ((f32[4], f32[8]), (f32[4], f32[8])) custom-call(p0),
      custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {0, 0}: (0, {1, 0}), {0, 1}: (0, {1, 1})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* p0 = FindInstruction(module.get(), "p0");
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_FALSE(alias_info_.MustAlias(p0, {}, cc, {}));
    EXPECT_FALSE(alias_info_.MustAlias(p0, {0}, cc, {0}));
    EXPECT_FALSE(alias_info_.MustAlias(p0, {1}, cc, {1}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {1, 0}, cc, {0, 0}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {1, 1}, cc, {0, 1}));
  }
  // 3. Root tuple whose children are all overridden to other operands.
  {
    const char* const kHlo = R"(
HloModule root_completely_overridden

ENTRY main {
  p0 = (f32[4], f32[8]) parameter(0)
  p1 = f32[4] parameter(1)
  p2 = f32[8] parameter(2)
  ROOT cc = (f32[4], f32[8]) custom-call(p0, p1, p2),
      custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {0}: (1, {}), {1}: (2, {})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* p0 = FindInstruction(module.get(), "p0");
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_FALSE(alias_info_.MustAlias(p0, {}, cc, {}));
  }
  // 4. Mismatched tuple arity (top level and nested) under shape check skip.
  {
    const char* const kHlo = R"(
HloModule mismatched_tuple_arity

ENTRY main {
  p0 = (f32[4], f32[8], f32[16]) parameter(0)
  p1 = ((f32[4], f32[8], f32[16]), f32[4]) parameter(1)
  cc_top = (f32[4], f32[8]) custom-call(p0), custom_call_target="foo",
      frontend_attributes={xla_skip_custom_call_alias_shape_check="1"},
      output_to_operand_aliasing={{}: (0, {})}
  cc_nested = ((f32[4], f32[8]), f32[4]) custom-call(p1),
      custom_call_target="foo",
      frontend_attributes={xla_skip_custom_call_alias_shape_check="1"},
      output_to_operand_aliasing={{}: (0, {})}
  ROOT r = tuple(cc_top, cc_nested)
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* p0 = FindInstruction(module.get(), "p0");
    const HloInstruction* p1 = FindInstruction(module.get(), "p1");
    const HloInstruction* cc_top = FindInstruction(module.get(), "cc_top");
    const HloInstruction* cc_nested =
        FindInstruction(module.get(), "cc_nested");
    EXPECT_FALSE(alias_info_.MustAlias(p0, {}, cc_top, {}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {0}, cc_top, {0}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {1}, cc_top, {1}));
    EXPECT_FALSE(alias_info_.MustAlias(p1, {}, cc_nested, {}));
    EXPECT_FALSE(alias_info_.MustAlias(p1, {0}, cc_nested, {0}));
    EXPECT_TRUE(alias_info_.MustAlias(p1, {1}, cc_nested, {1}));
  }
  // 5. Empty tuple operand claimed by a descendant override.
  {
    const char* const kHlo = R"(
HloModule empty_tuple_operand_claimed

ENTRY main {
  p0 = ((), ()) parameter(0)
  ROOT cc = ((), ()) custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {0}: (0, {1})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* p0 = FindInstruction(module.get(), "p0");
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_TRUE(alias_info_.MustAlias(p0, {1}, cc, {0}));
    EXPECT_FALSE(alias_info_.MustAlias(p0, {1}, cc, {1}));
    EXPECT_FALSE(alias_info_.MustAlias(p0, {}, cc, {}));
  }
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallKindMismatchedDescendantClaimsOperandSubtree) {
  // Descendant leaf claims an entire operand subtuple under shape check skip.
  {
    const char* const kHlo = R"(
HloModule kind_mismatch_descendant_claim

ENTRY main {
  p0 = (f32[4], (f32[4], f32[8])) parameter(0)
  ROOT cc = (f32[4], (f32[4], f32[8])) custom-call(p0),
      custom_call_target="foo",
      frontend_attributes={xla_skip_custom_call_alias_shape_check="1"},
      output_to_operand_aliasing={{}: (0, {}), {0}: (0, {1})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* p0 = FindInstruction(module.get(), "p0");
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                    HloOperandIndex{0, {1}}, {0}}));
    EXPECT_FALSE(alias_info_.MustAlias(p0, {}, cc, {}));
    EXPECT_FALSE(alias_info_.MustAlias(p0, {1}, cc, {1}));
    EXPECT_FALSE(alias_info_.MustAlias(p0, {1, 0}, cc, {1, 0}));
  }
  // Descendant claims an ancestor of a parent tuple entry's operand index.
  {
    const char* const kHlo = R"(
HloModule kind_mismatch_ancestor_claim

ENTRY main {
  p0 = ((f32[4], f32[8]), f32[16]) parameter(0)
  ROOT cc = (f32[4], f32[8]) custom-call(p0),
      custom_call_target="foo",
      frontend_attributes={xla_skip_custom_call_alias_shape_check="1"},
      output_to_operand_aliasing={{}: (0, {0}), {0}: (0, {})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                    HloOperandIndex{0, {}}, {0}}));
  }
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallTupleExpansionOmitsOpaqueLeavesInPublicPairs) {
  const char* const kHlo = R"(
HloModule opaque_tuple_leaf

ENTRY main {
  p0 = ((opaque[], f32[4])) parameter(0)
  ROOT cc = ((opaque[], f32[4])) custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {})}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* p0 = FindInstruction(module.get(), "p0");
  const HloInstruction* cc = FindInstruction(module.get(), "cc");
  EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
              UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                  HloOperandIndex{0, {0, 1}}, {0, 1}}));
  EXPECT_TRUE(alias_info_.MustAlias(p0, {}, cc, {}));
  EXPECT_TRUE(alias_info_.MustAlias(p0, {0}, cc, {0}));
  EXPECT_TRUE(alias_info_.MustAlias(p0, {0, 0}, cc, {0, 0}));
  EXPECT_TRUE(alias_info_.MustAlias(p0, {0, 1}, cc, {0, 1}));

  // Explicit opaque[] entries are preserved in both GetInPlaceInputOutputPairs
  // and MustAlias.
  const char* const kExplicitOpaqueHlo = R"(
HloModule explicit_opaque_entry

ENTRY main {
  p0 = (opaque[], f32[4]) parameter(0)
  ROOT cc = (opaque[], f32[4]) custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{0}: (0, {0})}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto explicit_module,
                          ParseAndReturnVerifiedModule(kExplicitOpaqueHlo));
  const HloInstruction* ep0 = FindInstruction(explicit_module.get(), "p0");
  const HloInstruction* ecc = FindInstruction(explicit_module.get(), "cc");
  EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(ecc),
              UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                  HloOperandIndex{0, {0}}, {0}}));
  EXPECT_TRUE(alias_info_.MustAlias(ep0, {0}, ecc, {0}));
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallRedundantSameMappingChildEntriesKeepParentIntact) {
  // 1. Array tuple with redundant child entry: parent remains intact.
  {
    const char* const kHlo = R"(
HloModule redundant_child_array

ENTRY main {
  p0 = (f32[4], f32[8]) parameter(0)
  ROOT cc = (f32[4], f32[8]) custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {1}: (0, {1})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* p0 = FindInstruction(module.get(), "p0");
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{0, {0}}, {0}},
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{0, {1}}, {1}}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {}, cc, {}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {0}, cc, {0}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {1}, cc, {1}));
  }
  // 2. Nested tuple containing opaque[] with redundant child entry.
  {
    const char* const kHlo = R"(
HloModule redundant_child_opaque

ENTRY main {
  p0 = ((opaque[], f32[4]), f32[8]) parameter(0)
  ROOT cc = ((opaque[], f32[4]), f32[8]) custom-call(p0),
      custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {1}: (0, {1})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* p0 = FindInstruction(module.get(), "p0");
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
                UnorderedElementsAre(
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{0, {0, 1}}, {0, 1}},
                    std::pair<HloOperandIndex, ShapeIndex>{
                        HloOperandIndex{0, {1}}, {1}}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {}, cc, {}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {0}, cc, {0}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {1}, cc, {1}));
  }
  // 3. Conflicting multi operand override on child clears parent intactness.
  {
    const char* const kHlo = R"(
HloModule conflicting_child_override

ENTRY main {
  p0 = (f32[4], f32[8]) parameter(0)
  p1 = f32[4] parameter(1)
  ROOT cc = (f32[4], f32[8]) custom-call(p0, p1), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {0}: (0, {0}), {0}: (1, {})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* p0 = FindInstruction(module.get(), "p0");
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_FALSE(alias_info_.MustAlias(p0, {}, cc, {}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {0}, cc, {0}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {1}, cc, {1}));
  }
  // 4. Child tuple entry whose own child is overridden also invalidates root.
  {
    const char* const kHlo = R"(
HloModule broken_child_tuple_override

ENTRY main {
  p0 = ((f32[4], f32[8]), f32[16]) parameter(0)
  p1 = f32[4] parameter(1)
  ROOT cc = ((f32[4], f32[8]), f32[16]) custom-call(p0, p1),
      custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {}), {0}: (0, {0}), {0, 0}: (1, {})}
}
)";
    TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
    const HloInstruction* p0 = FindInstruction(module.get(), "p0");
    const HloInstruction* cc = FindInstruction(module.get(), "cc");
    EXPECT_FALSE(alias_info_.MustAlias(p0, {}, cc, {}));
    EXPECT_FALSE(alias_info_.MustAlias(p0, {0}, cc, {0}));
    EXPECT_TRUE(alias_info_.MustAlias(p0, {1}, cc, {1}));
  }
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallTupleExpansionSkipsMismatchedArrayLeafShapes) {
  const char* const kHlo = R"(
HloModule mismatched_array_leaf_shapes

ENTRY main {
  p0 = (f32[4], f32[8]) parameter(0)
  cc_whole = (f32[4], f32[16]) custom-call(p0), custom_call_target="foo",
      frontend_attributes={xla_skip_custom_call_alias_shape_check="1"},
      output_to_operand_aliasing={{}: (0, {})}
  cc_redundant = (f32[4], f32[16]) custom-call(p0), custom_call_target="foo",
      frontend_attributes={xla_skip_custom_call_alias_shape_check="1"},
      output_to_operand_aliasing={{}: (0, {}), {1}: (0, {1})}
  ROOT r = tuple(cc_whole, cc_redundant)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* p0 = FindInstruction(module.get(), "p0");
  const HloInstruction* cc_whole = FindInstruction(module.get(), "cc_whole");
  const HloInstruction* cc_redundant =
      FindInstruction(module.get(), "cc_redundant");

  EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc_whole),
              UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                  HloOperandIndex{0, {0}}, {0}}));
  EXPECT_FALSE(alias_info_.MustAlias(p0, {}, cc_whole, {}));
  EXPECT_TRUE(alias_info_.MustAlias(p0, {0}, cc_whole, {0}));
  EXPECT_FALSE(alias_info_.MustAlias(p0, {1}, cc_whole, {1}));

  EXPECT_FALSE(alias_info_.MustAlias(p0, {}, cc_redundant, {}));
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallDeepNestedTupleOverridePrunesLinearly) {
  constexpr int64_t kDepth = 64;
  constexpr int64_t kNumLeaves = 1000;
  const Shape leaf_shape = ShapeUtil::MakeShape(F32, {4});
  std::vector<Shape> shapes(kDepth + 1);
  shapes[kDepth] =
      ShapeUtil::MakeTupleShape(std::vector<Shape>(kNumLeaves, leaf_shape));
  for (int64_t d = kDepth - 1; d >= 0; --d) {
    shapes[d] = ShapeUtil::MakeTupleShape({shapes[d + 1]});
  }

  // Distinct operands at every depth: overriding {0^D} prunes all ancestors.
  {
    auto module = CreateNewVerifiedModule();
    HloComputation::Builder builder(TestName());
    std::vector<HloInstruction*> operands;
    std::vector<std::pair<ShapeIndex, std::pair<int64_t, ShapeIndex>>> aliasing;
    operands.reserve(kDepth + 1);
    aliasing.reserve(kDepth + 1);
    ShapeIndex out_idx;
    for (int64_t d = 0; d <= kDepth; ++d) {
      operands.push_back(builder.AddInstruction(
          HloInstruction::CreateParameter(d, shapes[d], "p")));
      aliasing.push_back({out_idx, {d, ShapeIndex{}}});
      out_idx.push_back(0);
    }
    HloInstruction* cc = builder.AddInstruction(
        HloInstruction::CreateCustomCall(shapes[0], operands, "foo"));
    Cast<HloCustomCallInstruction>(cc)->set_output_to_operand_aliasing(
        std::move(aliasing));
    module->AddEntryComputation(builder.Build());

    auto pairs = alias_info_.GetInPlaceInputOutputPairs(cc);
    ASSERT_EQ(pairs.size(), kNumLeaves);
    for (int64_t i = 0; i < kNumLeaves; ++i) {
      ShapeIndex expected_out = out_idx;
      expected_out.back() = i;
      EXPECT_EQ(pairs[i], (std::pair<HloOperandIndex, ShapeIndex>{
                              HloOperandIndex{kDepth, {i}}, expected_out}));
    }
  }
  // Same operand at every depth: intact subtree collapses claimed roots.
  {
    auto module = CreateNewVerifiedModule();
    HloComputation::Builder builder(TestName());
    HloInstruction* p0 = builder.AddInstruction(
        HloInstruction::CreateParameter(0, shapes[0], "p0"));
    std::vector<std::pair<ShapeIndex, std::pair<int64_t, ShapeIndex>>> aliasing;
    aliasing.reserve(kDepth + 1);
    ShapeIndex idx;
    for (int64_t d = 0; d <= kDepth; ++d) {
      aliasing.push_back({idx, {0, idx}});
      idx.push_back(0);
    }
    HloInstruction* cc = builder.AddInstruction(
        HloInstruction::CreateCustomCall(shapes[0], {p0}, "foo"));
    Cast<HloCustomCallInstruction>(cc)->set_output_to_operand_aliasing(
        std::move(aliasing));
    module->AddEntryComputation(builder.Build());

    auto pairs = alias_info_.GetInPlaceInputOutputPairs(cc);
    ASSERT_EQ(pairs.size(), kNumLeaves);
    for (int64_t i = 0; i < kNumLeaves; ++i) {
      ShapeIndex expected_idx = idx;
      expected_idx.back() = i;
      EXPECT_EQ(pairs[i], (std::pair<HloOperandIndex, ShapeIndex>{
                              HloOperandIndex{0, expected_idx}, expected_idx}));
    }
  }
}

// Verifies in-place behavior for set-dimension-size.
TEST_F(GetInPlaceInputOutputPairsTest, SetDimensionSize) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = f32[10, 20] parameter(0)
  p1 = s32[] parameter(1)
  ROOT sds = f32[10,<=20] set-dimension-size(p0, p1), dimensions={1}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* sds = FindInstruction(module.get(), "sds");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(sds);

  EXPECT_THAT(pairs, ElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                         HloOperandIndex{0, {}}, {}}));
}

// Verifies in-place behavior for collective-permute with tuple output.
TEST_F(GetInPlaceInputOutputPairsTest, CollectivePermuteInplaceTuple) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = (f32[128,32], f32[128,32]) parameter(0)
  p1 = (f32[128,128], f32[128,128]) parameter(1)
  p2 = ((s32[], s32[]), (s32[], s32[])) parameter(2)
  p3 = ((s32[], s32[]), (s32[], s32[])) parameter(3)
  ROOT cp = (f32[128,128], f32[128,128])
      collective-permute(p0, p1, p2, p3), source_target_pairs={{0,1}},
      slice_sizes={{128,32}, {128,32}}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* cp = FindInstruction(module.get(), "cp");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(cp);

  EXPECT_THAT(
      pairs,
      ElementsAre(
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{1, {}}, {}},
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{1, {0}}, {0}},
          std::pair<HloOperandIndex, ShapeIndex>{HloOperandIndex{1, {1}},
                                                 {1}}));
}

// Verifies in-place behavior for collective-permute with non-tuple output.
TEST_F(GetInPlaceInputOutputPairsTest, CollectivePermuteInplaceNonTuple) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = f32[128,32] parameter(0)
  p1 = f32[128,128] parameter(1)
  p2 = (s32[], s32[]) parameter(2)
  p3 = (s32[], s32[]) parameter(3)
  ROOT cp = f32[128,128] collective-permute(p0, p1, p2, p3),
      source_target_pairs={{0,1}}, slice_sizes={{128,32}}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* cp = FindInstruction(module.get(), "cp");

  auto pairs = alias_info_.GetInPlaceInputOutputPairs(cp);

  EXPECT_THAT(pairs, ElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                         HloOperandIndex{1, {}}, {}}));
}

class CustomAliasInfo : public AliasInfo {
 public:
  std::optional<std::vector<std::pair<HloOperandIndex, ShapeIndex>>>
  GetNonDefaultInPlaceInputOutputPairs(
      const HloInstruction* user) const override {
    if (user->opcode() == HloOpcode::kAdd) {
      return std::vector<std::pair<HloOperandIndex, ShapeIndex>>{
          {HloOperandIndex{1, {}}, {}}};
    }
    return std::nullopt;
  }
};

// Verifies that a derived AliasInfo can specify non-default pairs.
TEST_F(GetInPlaceInputOutputPairsTest, GetNonDefaultInPlacePairs) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = f32[10] parameter(0)
  p1 = f32[10] parameter(1)
  ROOT add = f32[10] add(p0, p1)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* add = FindInstruction(module.get(), "add");

  CustomAliasInfo custom_alias_info;
  auto pairs = custom_alias_info.GetInPlaceInputOutputPairs(add);

  EXPECT_THAT(pairs, ElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                         HloOperandIndex{1, {}}, {}}));
}

class AliasInfoTest : public HloHardwareIndependentTestBase {};

// Verifies that FollowTupleIndirection correctly identifies the source of a
// tuple element, even if the tuple elements were swapped.
TEST_F(AliasInfoTest, FollowTupleIndirectionBasic) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  tuple = (f32[2,3], f32[2,3]) tuple(p0, p1)
  gte0 = f32[2,3] get-tuple-element(tuple), index=0
  gte1 = f32[2,3] get-tuple-element(tuple), index=1
  ROOT root = (f32[2,3], f32[2,3]) tuple(gte1, gte0)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* root = FindInstruction(module.get(), "root");
  const HloInstruction* tuple = FindInstruction(module.get(), "tuple");

  auto result = FollowTupleIndirection(root, {0});
  EXPECT_EQ(result.first, tuple);
  EXPECT_THAT(result.second, ElementsAre(1));

  result = FollowTupleIndirection(root, {1});
  EXPECT_EQ(result.first, tuple);
  EXPECT_THAT(result.second, ElementsAre(0));
}

// Verifies that FollowTupleIndirection correctly follows a nested tuple
// structure exactly as described in the documentation.
TEST_F(AliasInfoTest, FollowTupleIndirectionAsDescribed) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = (f32[2,3], f32[2,3]) parameter(0)
  p1 = f32[2,3] parameter(1)
  foo = f32[2,3] get-tuple-element(p0), index=0
  ROOT bar = (f32[2,3], f32[2,3]) tuple(p1, foo)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* bar = FindInstruction(module.get(), "bar");
  const HloInstruction* p0 = FindInstruction(module.get(), "p0");

  auto result = FollowTupleIndirection(bar, {1});
  EXPECT_EQ(result.first, p0);
  EXPECT_THAT(result.second, ElementsAre(0));
}

// Verifies the MustAlias functionality for a dynamic-update-slice operation,
// ensuring it aliases with its update base operand but not the update value.
TEST_F(AliasInfoTest, MustAliasTest) {
  const char* const kHlo = R"(
HloModule test

ENTRY main {
  p0 = f32[10,10] parameter(0)
  p1 = f32[2,2] parameter(1)
  i0 = s32[] constant(0)
  i1 = s32[] constant(0)
  ROOT dus = f32[10,10] dynamic-update-slice(p0, p1, i0, i1)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* dus = FindInstruction(module.get(), "dus");
  const HloInstruction* p0 = FindInstruction(module.get(), "p0");
  const HloInstruction* p1 = FindInstruction(module.get(), "p1");

  AliasInfo alias_info;

  EXPECT_TRUE(alias_info.MustAlias(p0, {}, dus, {}));
  EXPECT_FALSE(alias_info.MustAlias(p1, {}, dus, {}));
}

// Verifies that without output_to_operand_aliasing, an AsyncStart wrapping a
// DUS returns empty in-place pairs (treated as out-of-place). This will result
// in a new buffer for the result of the async dus and trigger copy insertion.
// On the other hand, adding the attribute correctly confirms the in-place
// aliasing with Operand 0.
TEST_F(GetInPlaceInputOutputPairsTest, AsyncDUSAliasingBlindness) {
  const char* kHlo = R"(
HloModule test

async_computation {
  p0 = f32[10] parameter(0)
  p1 = f32[5] parameter(1)
  p2 = s32[] parameter(2)
  ROOT dus = f32[10] dynamic-update-slice(p0, p1, p2)
}

ENTRY test {
  p0 = f32[10] parameter(0)
  p1 = f32[5] parameter(1)
  p2 = s32[] parameter(2)
  start_unannotated = ((f32[10], f32[5], s32[]), f32[10], s32[]) async-start(p0, p1, p2),
      calls=async_computation
  done_unannotated = f32[10] async-done(start_unannotated)
  start_annotated = ((f32[10], f32[5], s32[]), f32[10], s32[]) async-start(p0, p1, p2),
      calls=async_computation, output_to_operand_aliasing={{1}: (0, {})}
  done_annotated = f32[10] async-done(start_annotated)
  ROOT tuple = (f32[10], f32[10]) tuple(done_unannotated, done_annotated)
}
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  HloInstruction* unannotated =
      FindInstruction(module.get(), "start_unannotated");
  HloInstruction* annotated = FindInstruction(module.get(), "start_annotated");

  // 1. Without attribute, XLA is blind to inner DUS in-place semantics:
  EXPECT_TRUE(alias_info_.GetInPlaceInputOutputPairs(unannotated).empty());

  // 2. With attribute, XLA recognizes Output {1} aliases Operand 0 in-place:
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> expected_pairs = {
      {HloOperandIndex{0, {}}, {1}}};
  EXPECT_EQ(alias_info_.GetInPlaceInputOutputPairs(annotated), expected_pairs);
}

TEST_F(GetInPlaceInputOutputPairsTest, IsMatchingInPlaceDusReadSlice) {
  const char* const kHlo = R"hlo(
HloModule test

ENTRY main {
  p = f32[8,4]{1,0} parameter(0)
  p_dyn = f32[<=8,4]{1,0} parameter(1)
  c0 = s32[] constant(0)
  c2 = s32[] constant(2)
  c100 = s32[] constant(100)
  s_match = f32[2,4]{1,0} slice(p), slice={[2:4], [0:4]}
  s_mismatch = f32[2,4]{1,0} slice(p), slice={[1:3], [0:4]}
  dus_match = f32[8,4]{1,0} dynamic-update-slice(p, s_match, c2, c0)
  s_dyn = f32[2,4]{1,0} slice(p_dyn), slice={[6:8], [0:4]}
  dus_dyn = f32[<=8,4]{1,0} dynamic-update-slice(p_dyn, s_dyn, c100, c0)
  ROOT out = tuple(dus_match, s_mismatch, dus_dyn)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* p = FindInstruction(module.get(), "p");
  const HloInstruction* p_dyn = FindInstruction(module.get(), "p_dyn");
  const HloInstruction* s_match = FindInstruction(module.get(), "s_match");
  const HloInstruction* s_mismatch =
      FindInstruction(module.get(), "s_mismatch");
  const HloInstruction* dus_match = FindInstruction(module.get(), "dus_match");
  const HloInstruction* s_dyn = FindInstruction(module.get(), "s_dyn");
  const HloInstruction* dus_dyn = FindInstruction(module.get(), "dus_dyn");

  EXPECT_TRUE(IsMatchingInPlaceDusReadSlice(s_match, p, dus_match));
  EXPECT_FALSE(IsMatchingInPlaceDusReadSlice(s_mismatch, p, dus_match));
  EXPECT_FALSE(IsMatchingInPlaceDusReadSlice(s_dyn, p_dyn, dus_dyn));
}

TEST_F(GetInPlaceInputOutputPairsTest,
       CustomCallTupleExpansionOmitsTokenLeavesInPublicPairs) {
  const char* const kHlo = R"(
HloModule token_tuple_leaf

ENTRY main {
  p0 = (token[], f32[4]) parameter(0)
  ROOT cc = (token[], f32[4]) custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{}: (0, {})}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  const HloInstruction* p0 = FindInstruction(module.get(), "p0");
  const HloInstruction* cc = FindInstruction(module.get(), "cc");
  EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(cc),
              UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                  HloOperandIndex{0, {1}}, {1}}));
  EXPECT_TRUE(alias_info_.MustAlias(p0, {}, cc, {}));
  EXPECT_TRUE(alias_info_.MustAlias(p0, {0}, cc, {0}));
  EXPECT_TRUE(alias_info_.MustAlias(p0, {1}, cc, {1}));

  // Explicit token[] entries remain preserved in both
  // GetInPlaceInputOutputPairs and MustAlias.
  const char* const kExplicitTokenHlo = R"(
HloModule explicit_token_entry

ENTRY main {
  p0 = (token[], f32[4]) parameter(0)
  ROOT cc = (token[], f32[4]) custom-call(p0), custom_call_target="foo",
      output_to_operand_aliasing={{0}: (0, {0})}
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto explicit_module,
                          ParseAndReturnVerifiedModule(kExplicitTokenHlo));
  const HloInstruction* ep0 = FindInstruction(explicit_module.get(), "p0");
  const HloInstruction* ecc = FindInstruction(explicit_module.get(), "cc");
  EXPECT_THAT(alias_info_.GetInPlaceInputOutputPairs(ecc),
              UnorderedElementsAre(std::pair<HloOperandIndex, ShapeIndex>{
                  HloOperandIndex{0, {0}}, {0}}));
  EXPECT_TRUE(alias_info_.MustAlias(ep0, {0}, ecc, {0}));
}

}  // namespace
}  // namespace xla
