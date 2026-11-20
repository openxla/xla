/* Copyright 2018 The OpenXLA Authors.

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

#include "xla/hlo/transforms/simplifiers/convolution_group_converter.h"

#include <memory>
#include <string>

#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/types.h"

namespace xla {
namespace {

using ConvolutionGroupConverterTest = HloHardwareIndependentTestBase;
namespace op = testing::opcode_matchers;

TEST_F(ConvolutionGroupConverterTest,
       ConvertFeatureGroupCountEqualToInputFeatureDim) {
  std::string hlo_string = R"(HloModule Convolve1D1Window_0_module

ENTRY %Convolve1D1Window_0.v3 (input: f32[1,2,2], filter: f32[1,1,2]) -> f32[1,2,2] {
  %input = f32[1,2,2]{2,1,0} parameter(0)
  %copy = f32[1,2,2]{2,0,1} copy(f32[1,2,2]{2,1,0} %input)
  %filter = f32[1,1,2]{2,1,0} parameter(1)
  ROOT %convolution = f32[1,2,2]{2,0,1} convolution(f32[1,2,2]{2,0,1} %copy, f32[1,1,2]{2,1,0} %filter), window={size=1}, dim_labels=b0f_0io->b0f, feature_group_count=2
})";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));

  auto computation = module->entry_computation();
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kConvolution);
  auto should_expand = [](HloInstruction* conv) { return true; };
  auto cost_model = [](HloInstruction* conv) { return true; };
  ConvolutionGroupConverter converter(should_expand, cost_model,
                                      /*convert_batch_groups_only=*/false);
  ASSERT_TRUE(converter.Run(module.get()).value());
  root = computation->root_instruction();
  // Make sure the convolution is converted to one with feature_group_count = 1.
  EXPECT_EQ(root->opcode(), HloOpcode::kConvolution);
  EXPECT_EQ(root->feature_group_count(), 1);
  // Verify that the filter operand has been replaced.
  EXPECT_THAT(root->operand(1),
              op::Select(op::Eq(op::Broadcast(op::Constant()),
                                op::Broadcast(op::Constant())),
                         op::Broadcast(op::Reshape(op::Parameter())),
                         op::Broadcast(op::Constant())));
}

TEST_F(ConvolutionGroupConverterTest,
       ConvertFeatureGroupCountDivisorOfInputFeatureDim) {
  std::string hlo_string = R"(HloModule Convolve1D1Window_0_module

ENTRY %Convolve1D1Window_0.v3 (input: f32[1,2,4], filter: f32[1,2,2]) -> f32[1,2,2] {
  %input = f32[1,2,4]{2,1,0} parameter(0)
  %copy = f32[1,2,4]{2,0,1} copy(f32[1,2,4]{2,1,0} %input)
  %filter = f32[1,2,2]{2,1,0} parameter(1)
  ROOT %convolution = f32[1,2,2]{2,0,1} convolution(f32[1,2,4]{2,0,1} %copy, f32[1,2,2]{2,1,0} %filter), window={size=1}, dim_labels=b0f_0io->b0f, feature_group_count=2
})";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));

  auto computation = module->entry_computation();
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kConvolution);
  auto should_expand = [](HloInstruction* conv) { return true; };
  auto cost_model = [](HloInstruction* conv) { return true; };
  ConvolutionGroupConverter converter(should_expand,
                                      cost_model, /*convert_batch_groups_only=*/
                                      false);
  ASSERT_TRUE(converter.Run(module.get()).value());
  root = computation->root_instruction();
  // Make sure the convolution is replaced with a reshape.
  EXPECT_EQ(root->opcode(), HloOpcode::kReshape);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kConvolution);
  EXPECT_EQ(root->operand(0)->feature_group_count(), 1);
  EXPECT_EQ(root->operand(0)->shape().dimensions().size(), 4);
}

TEST_F(ConvolutionGroupConverterTest,
       ConvertBatchGroupCountEqualToInputBatchDim) {
  std::string hlo_string = R"(HloModule Convolve1D1Window_0_module

ENTRY %Convolve1D1Window_0.v3 (input: f32[16,19,19,512]{3,2,1,0}, filter: f32[16,19,19,512]{3,2,1,0}) -> f32[3,3,512,1]{3,2,1,0} {
  %input = f32[16,19,19,512]{3,2,1,0} parameter(0)
  %filter = f32[16,19,19,512]{3,2,1,0} parameter(1)
  ROOT %convolution = f32[3,3,512,1]{3,2,1,0} convolution(f32[16,19,19,512]{3,2,1,0} %input, f32[16,19,19,512]{3,2,1,0} %filter), window={size=19x19 pad=1_1x1_1}, dim_labels=f01b_i01o->01fb, batch_group_count=512
  })";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));

  auto computation = module->entry_computation();
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kConvolution);
  auto should_expand = [](HloInstruction* conv) { return true; };
  auto cost_model = [](HloInstruction* conv) { return false; };
  ConvolutionGroupConverter converter(should_expand,
                                      cost_model, /*convert_batch_groups_only=*/
                                      true);
  ASSERT_TRUE(converter.Run(module.get()).value());
  root = computation->root_instruction();

  // Verify that the convolution is replaced by a convert.
  EXPECT_EQ(root->opcode(), HloOpcode::kConvert);
  // Make sure the convert is being fed by a reduce window.
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kReduceWindow);
}

TEST_F(ConvolutionGroupConverterTest,
       ConvertBatchGroupCountNotEqualToInputBatchDim) {
  std::string hlo_string = R"(HloModule m
  ENTRY main {
  %input = f32[1,1,1,4] parameter(0)
  %filter = f32[1,1,1,2] parameter(1)
  ROOT %convolution = f32[1,1,2,2] convolution(%input,%filter),
      window={size=1x1}, dim_labels=f01b_i01o->01fb, batch_group_count=2
  })";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));

  auto computation = module->entry_computation();
  HloInstruction* root = computation->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kConvolution);
  auto should_expand = [](HloInstruction* conv) { return true; };
  auto cost_model = [](HloInstruction* conv) { return false; };
  ConvolutionGroupConverter converter(should_expand,
                                      cost_model, /*convert_batch_groups_only=*/
                                      true);
  // Make sure that batch group count is rewritten even if
  // batch_group_count == output_feature but not input_batch
  ASSERT_TRUE(converter.Run(module.get()).value());
}

TEST_F(ConvolutionGroupConverterTest, FunctionChangedResetIncorrectly) {
  std::string hlo_string = R"(HloModule FunctionChangedResetIncorrectly

ENTRY %FunctionChangedResetIncorrectly (input: f32[1,2,4], filter: f32[1,2,2], filter2: f32[1,1,2]) -> f32[1,2,2] {
  %input = f32[1,2,4]{2,1,0} parameter(0)
  %filter = f32[1,2,2]{2,1,0} parameter(1)
  %convolution = f32[1,2,2]{2,0,1} convolution(f32[1,2,4]{2,1,0} %input, f32[1,2,2]{2,1,0} %filter), window={size=1}, dim_labels=b0f_0io->b0f, feature_group_count=2
  %filter2 = f32[1,1,2]{2,1,0} parameter(2)
  ROOT %convolution2 = f32[1,2,2]{2,0,1} convolution(f32[1,2,2]{2,0,1} %convolution, f32[1,1,2]{2,1,0} %filter2), window={size=1}, dim_labels=b0f_0io->b0f, feature_group_count=2
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  auto should_expand = [](HloInstruction* conv) { return true; };
  auto cost_model = [](HloInstruction* conv) { return true; };
  // filter_expansion = false is key to trigger the bug.
  ConvolutionGroupConverter converter(should_expand, cost_model,
                                      /*convert_batch_groups_only=*/false,
                                      /*filter_expansion=*/false);
  // The first convolution should be converted, so the pass should return true.
  // The second convolution is depthwise separable and filter_expansion is
  // false, so it should not be converted.
  ASSERT_TRUE(converter.Run(module.get()).value());

  auto computation = module->entry_computation();
  HloInstruction* root = computation->root_instruction();
  // The root (second convolution) should still be a convolution (not
  // converted).
  EXPECT_EQ(root->opcode(), HloOpcode::kConvolution);
  EXPECT_EQ(root->feature_group_count(), 2);

  // The first convolution (operand of root) should have been converted
  // (reshaped).
  HloInstruction* first_conv_replaced = root->mutable_operand(0);
  EXPECT_NE(first_conv_replaced->opcode(), HloOpcode::kConvolution);
}

TEST_F(ConvolutionGroupConverterTest,
       ClearsStaleWindowBoundsOnRewrittenConvolutions) {
  constexpr char kHlo[] = R"hlo(HloModule ConvGroupStaleWindowBounds

ENTRY main {
  %in0 = s8[4,8,64]{2,1,0} parameter(0)
  %f0 = s8[1,1,128]{2,1,0} parameter(1)
  %conv_expand = s32[4,8,128]{2,1,0} convolution(%in0, %f0),
      window={size=1}, dim_labels=0bf_0io->0bf, feature_group_count=64,
      frontend_attributes={kernel_window_bounds="1,1,1",output_window_bounds="2,1,1",buffering_level="2",allow_excess_precision="false"},
      metadata={op_name="scope/conv_expand"},
      backend_config={"device_type":"DEVICE_TYPE_TENSORCORE","window_config":{"kernel_window_bounds":["1","1","1"],"output_window_bounds":["2","1","1"]}}
  %in1 = f32[1,2,4]{2,1,0} parameter(2)
  %f1 = f32[1,2,2]{2,1,0} parameter(3)
  %conv_spatial = f32[1,2,2]{2,1,0} convolution(%in1, %f1),
      window={size=1}, dim_labels=b0f_0io->b0f, feature_group_count=2,
      frontend_attributes={kernel_window_bounds="1,1,1",output_window_bounds="1,1,1",allow_excess_precision="false"},
      backend_config={"device_type":"DEVICE_TYPE_TENSORCORE","window_config":{"output_window_bounds":["1","1","1"]}}
  %conv_spatial2 = f32[1,2,2]{2,1,0} convolution(%in1, %f1),
      window={size=1}, dim_labels=b0f_0io->b0f, feature_group_count=2,
      frontend_attributes={output_window_bounds="1,1,1"},
      backend_config={"window_config":{"output_window_bounds":["1","1","1"]},"windowConfig":{"output_window_bounds":["1","1","1"]}}
  %conv_spatial_camel = f32[1,2,2]{2,1,0} convolution(%in1, %f1),
      window={size=1}, dim_labels=b0f_0io->b0f, feature_group_count=2,
      frontend_attributes={output_window_bounds="1,1,1"},
      backend_config={"device_type":"DEVICE_TYPE_TENSORCORE","windowConfig":{"output_window_bounds":["1","1","1"]}}
  %u_in = f32[1,2,2]{2,1,0} parameter(4)
  %u_f = f32[1,2,2]{2,1,0} parameter(5)
  %untouched = f32[1,2,2]{2,1,0} convolution(%u_in, %u_f),
      window={size=1}, dim_labels=b0f_0io->b0f, feature_group_count=1,
      frontend_attributes={output_window_bounds="1,1,1"},
      backend_config={"window_config":{"output_window_bounds":["1","1","1"]}}
  ROOT %out = (s32[4,8,128]{2,1,0}, f32[1,2,2]{2,1,0}, f32[1,2,2]{2,1,0}, f32[1,2,2]{2,1,0}, f32[1,2,2]{2,1,0})
      tuple(%conv_expand, %conv_spatial, %conv_spatial2, %conv_spatial_camel, %untouched)
})hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  std::unique_ptr<HloModule> dw_module = module->Clone();
  ConvolutionGroupConverter converter(
      /*should_expand=*/[](HloInstruction* /*conv*/) { return true; },
      /*is_cost_viable=*/[](HloInstruction* /*conv*/) { return false; },
      /*convert_batch_groups_only=*/false,
      /*filter_expansion=*/true);
  ASSERT_OK_AND_ASSIGN(bool changed, converter.Run(module.get()));
  ASSERT_TRUE(changed);

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* expanded = root->operand(0);
  EXPECT_EQ(expanded->opcode(), HloOpcode::kConvolution);
  EXPECT_EQ(expanded->feature_group_count(), 1);
  EXPECT_FALSE(expanded->has_frontend_attribute("output_window_bounds"));
  EXPECT_FALSE(expanded->has_frontend_attribute("kernel_window_bounds"));
  EXPECT_EQ(expanded->get_frontend_attribute("buffering_level"), "2");
  EXPECT_EQ(expanded->get_frontend_attribute("allow_excess_precision"),
            "false");
  EXPECT_EQ(expanded->metadata().op_name(), "scope/conv_expand");
  EXPECT_FALSE(expanded->has_backend_config());

  ConvolutionGroupConverter dw_converter(
      /*should_expand=*/[](HloInstruction* /*conv*/) { return true; },
      /*is_cost_viable=*/[](HloInstruction* /*conv*/) { return true; },
      /*convert_batch_groups_only=*/false, /*filter_expansion=*/false);
  ASSERT_OK_AND_ASSIGN(bool dw_changed, dw_converter.Run(dw_module.get()));
  ASSERT_TRUE(dw_changed);
  const HloInstruction* dw_outer =
      dw_module->entry_computation()->root_instruction()->operand(0);
  ASSERT_EQ(dw_outer->opcode(), HloOpcode::kReshape);
  EXPECT_FALSE(dw_outer->has_frontend_attribute("output_window_bounds"));
  EXPECT_FALSE(dw_outer->has_frontend_attribute("kernel_window_bounds"));
  EXPECT_EQ(dw_outer->get_frontend_attribute("buffering_level"), "2");

  const HloInstruction* outer_reshape = root->operand(1);
  ASSERT_EQ(outer_reshape->opcode(), HloOpcode::kReshape);
  const HloInstruction* inner_conv = outer_reshape->operand(0);
  ASSERT_EQ(inner_conv->opcode(), HloOpcode::kConvolution);
  EXPECT_EQ(inner_conv->feature_group_count(), 1);
  for (const HloInstruction* h : {outer_reshape, inner_conv}) {
    EXPECT_FALSE(h->has_frontend_attribute("kernel_window_bounds"));
    EXPECT_FALSE(h->has_frontend_attribute("output_window_bounds"));
    EXPECT_EQ(h->get_frontend_attribute("allow_excess_precision"), "false");
    EXPECT_EQ(h->raw_backend_config_string().find("window_config"),
              std::string::npos);
  }
  EXPECT_FALSE(outer_reshape->has_backend_config());
  EXPECT_EQ(inner_conv->raw_backend_config_string(),
            R"({"device_type":"DEVICE_TYPE_TENSORCORE"})");

  const HloInstruction* outer_reshape2 = root->operand(2);
  ASSERT_EQ(outer_reshape2->opcode(), HloOpcode::kReshape);
  EXPECT_FALSE(outer_reshape2->has_frontend_attribute("output_window_bounds"));
  EXPECT_FALSE(outer_reshape2->operand(0)->has_backend_config());

  const HloInstruction* outer_camel = root->operand(3);
  ASSERT_EQ(outer_camel->opcode(), HloOpcode::kReshape);
  EXPECT_FALSE(outer_camel->has_frontend_attribute("output_window_bounds"));
  EXPECT_EQ(outer_camel->operand(0)->raw_backend_config_string(),
            R"({"device_type":"DEVICE_TYPE_TENSORCORE"})");

  const HloInstruction* untouched = root->operand(4);
  EXPECT_EQ(untouched->get_frontend_attribute("output_window_bounds"), "1,1,1");
  EXPECT_NE(untouched->raw_backend_config_string().find("window_config"),
            std::string::npos);

  constexpr char kBatchGroupHlo[] = R"hlo(HloModule BatchGroupStaleWindowBounds
ENTRY main {
  %in0 = f32[1,1,1,4]{3,2,1,0} parameter(0)
  %f0 = f32[1,1,1,2]{3,2,1,0} parameter(1)
  %bg_spatial = f32[1,1,2,2]{3,2,1,0} convolution(%in0, %f0), window={size=1x1}, dim_labels=f01b_i01o->01fb, batch_group_count=2, frontend_attributes={kernel_window_bounds="1,1,1,1",output_window_bounds="1,1,1,1",allow_excess_precision="false"}, backend_config={"device_type":"DEVICE_TYPE_TENSORCORE","window_config":{"output_window_bounds":["1","1","1","1"]}}
  %in1 = f32[1,1,1,2]{3,2,1,0} parameter(2)
  %bg_reduce = f32[1,1,2,1]{3,2,1,0} convolution(%in1, %f0), window={size=1x1}, dim_labels=f01b_i01o->01fb, batch_group_count=2, frontend_attributes={kernel_window_bounds="1,1,1,1",output_window_bounds="1,1,1,1",allow_excess_precision="false"}
  ROOT %out = (f32[1,1,2,2]{3,2,1,0}, f32[1,1,2,1]{3,2,1,0}) tuple(%bg_spatial, %bg_reduce)
})hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> bg_module,
                       ParseAndReturnVerifiedModule(kBatchGroupHlo));
  ConvolutionGroupConverter bg_converter(
      /*should_expand=*/[](HloInstruction* /*conv*/) { return true; },
      /*is_cost_viable=*/[](HloInstruction* /*conv*/) { return false; },
      /*convert_batch_groups_only=*/true, /*filter_expansion=*/true);
  ASSERT_OK_AND_ASSIGN(bool bg_changed, bg_converter.Run(bg_module.get()));
  ASSERT_TRUE(bg_changed);
  const HloInstruction* bg_root =
      bg_module->entry_computation()->root_instruction();
  for (const HloInstruction* h :
       {bg_root->operand(0), bg_root->operand(0)->operand(0),
        bg_root->operand(1)}) {
    EXPECT_FALSE(h->has_frontend_attribute("kernel_window_bounds"));
    EXPECT_FALSE(h->has_frontend_attribute("output_window_bounds"));
    EXPECT_EQ(h->get_frontend_attribute("allow_excess_precision"), "false");
    EXPECT_EQ(h->raw_backend_config_string().find("window_config"),
              std::string::npos);
  }
}

TEST_F(ConvolutionGroupConverterTest,
       LargeGroupDimensionsWithoutFilterExpansion) {
  std::string hlo_string = R"(HloModule LargeGroupDimensions
ENTRY main {
  %input0 = f32[1,2,4294967296] parameter(0)
  %filter0 = f32[1,2147483648,2] parameter(1)
  %conv0 = f32[1,2,2] convolution(%input0, %filter0),
      window={size=1}, dim_labels=b0f_0io->b0f, feature_group_count=2

  %input1 = f32[1,1,2147483648] parameter(2)
  %filter1 = f32[1,1,2147483648] parameter(3)
  %conv1 = f32[1,1,2147483648] convolution(%input1, %filter1),
      window={size=1}, dim_labels=b0f_0io->b0f, feature_group_count=2147483648

  %input2 = f32[1,1,2] parameter(4)
  %filter2 = f32[1,1,4294967296] parameter(5)
  %conv2 = f32[1,1,4294967296] convolution(%input2, %filter2),
      window={size=1}, dim_labels=b0f_0io->b0f, feature_group_count=2

  ROOT %out = (f32[1,2,2], f32[1,1,2147483648], f32[1,1,4294967296])
      tuple(%conv0, %conv1, %conv2)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  auto should_expand = [](HloInstruction* conv) { return true; };
  auto cost_model = [](HloInstruction* conv) { return true; };
  ConvolutionGroupConverter converter(should_expand, cost_model,
                                      /*convert_batch_groups_only=*/false,
                                      /*filter_expansion=*/false);
  ASSERT_OK_AND_ASSIGN(bool changed, converter.Run(module.get()));
  EXPECT_TRUE(changed);

  HloInstruction* root = module->entry_computation()->root_instruction();
  // %conv0 (group_size = 2^31 > 1) is converted via spatial dimension reshape.
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kReshape);
  EXPECT_EQ(root->operand(0)->operand(0)->opcode(), HloOpcode::kConvolution);
  EXPECT_EQ(root->operand(0)->operand(0)->feature_group_count(), 1);

  // %conv1 (depthwise separable with filter_expansion=false) is unchanged.
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kConvolution);
  EXPECT_EQ(root->operand(1)->feature_group_count(), 2147483648LL);

  // %conv2 (group_size = 1, depthwise_multiplier = 2^31) is converted via
  // reversed-window spatial dimension emulation without filter expansion.
  EXPECT_EQ(root->operand(2)->opcode(), HloOpcode::kReshape);
  const HloInstruction* new_conv2 = root->operand(2)->operand(0);
  EXPECT_EQ(new_conv2->opcode(), HloOpcode::kConvolution);
  EXPECT_EQ(new_conv2->window().dimensions(1).size(), 2147483648LL);
}

}  // namespace
}  // namespace xla
