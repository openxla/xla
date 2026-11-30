/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/hlo/translate/mhlo_to_hlo/mlir_hlo_to_hlo.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "benchmark/benchmark.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/translate/mhlo_to_hlo/layout_util.h"
#include "xla/hlo/translate/register.h"
#include "xla/layout_util.h"
#include "xla/mlir/utils/error_util.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla_data.pb.h"

// This file should contain tests for interfaces that can't be tested at the
// MLIR level.

namespace mlir {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using testing::_;
using testing::AllOf;
using testing::HasSubstr;

TEST(ConvertMlirHloToHloModuleTest, PropagatesDiagnostics) {
  const std::string mlir_source = R"mlir(
func.func @main(%arg0: tensor<?xf32>, %arg1: tensor<1xindex>, %arg2: tensor<1xindex>, %arg3: tensor<1xindex>) -> tensor<?xf32> {
  %0 = shape.const_shape [14, 1] : tensor<2xindex>
  %1 = "stablehlo.real_dynamic_slice"(%arg0, %arg1, %arg2, %arg3) : (tensor<?xf32>, tensor<1xindex>, tensor<1xindex>, tensor<1xindex>) -> tensor<?xf32>
  func.return %1 : tensor<?xf32>
}
)mlir";

  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  mlir::MLIRContext context(registry);
  mlir::OwningOpRef<mlir::ModuleOp> module;
  {
    mlir::BaseScopedDiagnosticHandler handler(&context);
    module = mlir::parseSourceString<mlir::ModuleOp>(mlir_source, &context);
    TF_ASSERT_OK(handler.ConsumeStatus());
  }

  ASSERT_THAT(ConvertMlirHloToHloModule(*module),
              absl_testing::StatusIs(
                  _, AllOf(HasSubstr("Unable to prepare for XLA export"),
                           HasSubstr("real_dynamic_slice"))));
}

TEST(ConvertMlirHloToHloModuleTest, ConvertsDotGeneralPrecisionConfig) {
  const std::string mlir_source = R"mlir(
func.func @main(%arg0: tensor<5x10xbf16>, %arg1: tensor<10x5xbf16>) -> tensor<5x5xbf16> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<5x10xbf16>, tensor<10x5xbf16>) -> tensor<5x5xbf16>
  return %0 : tensor<5x5xbf16>
}
)mlir";

  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  mlir::MLIRContext context(registry);
  mlir::OwningOpRef<mlir::ModuleOp> module;
  {
    mlir::BaseScopedDiagnosticHandler handler(&context);
    module = mlir::parseSourceString<mlir::ModuleOp>(mlir_source, &context);
    TF_ASSERT_OK(handler.ConsumeStatus());
  }

  TF_ASSERT_OK(ConvertMlirHloToHloModule(*module));
}
TEST(ConvertMlirHloToHloModuleTest, ConvertsConvolutionPrecisionConfig) {
  const std::string mlir_source = R"mlir(
func.func @main(%arg0: tensor<3x3x3x3xf32>, %arg1: tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32> {
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {pad = [[1, 1], [1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]} : (tensor<3x3x3x3xf32>, tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32>
  return %0 : tensor<3x3x3x3xf32>
}
)mlir";

  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  mlir::MLIRContext context(registry);
  mlir::OwningOpRef<mlir::ModuleOp> module;
  {
    mlir::BaseScopedDiagnosticHandler handler(&context);
    module = mlir::parseSourceString<mlir::ModuleOp>(mlir_source, &context);
    TF_ASSERT_OK(handler.ConsumeStatus());
  }

  TF_ASSERT_OK(ConvertMlirHloToHloModule(*module));
}
TEST(ConvertMlirHloToHloModuleTest, ConvertsReplicaGroupMeshAxes) {
  const std::string kMlirModule = R"mlir(
    module @main {
      sdy.mesh @mesh = <["a"=2, "b"=2], device_ids=[0, 1, 2, 3]>
      func.func @main(%arg0: tensor<f32>) -> tensor<f32> {
        %0 = "stablehlo.all_reduce"(%arg0) <{
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = #stablehlo.replica_group_mesh_axes<
            mesh = @mesh,
            axes = [#stablehlo.axis_ref<name = "a">, #stablehlo.axis_ref<name = "b">]
          >,
          use_global_device_ids
        }> ({
        ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
          %1 = "stablehlo.add"(%arg1, %arg2) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "stablehlo.return"(%1) : (tensor<f32>) -> ()
        }) : (tensor<f32>) -> tensor<f32>
        return %0 : tensor<f32>
      }
    }
  )mlir";

  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  mlir::MLIRContext context(registry);

  mlir::BaseScopedDiagnosticHandler handler(&context);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(kMlirModule, &context);
  TF_ASSERT_OK(handler.ConsumeStatus());
  ASSERT_TRUE(module);
  auto hlo_module = ConvertMlirHloToHloModule(*module);
  TF_EXPECT_OK(hlo_module.status());
}

TEST(ConvertMlirHloToHloModuleTest, PacksSpmdParametersShardingsForTupleArgs) {
  const std::string kMlirModule = R"mlir(
    module attributes {
      mhlo.spmd_parameters_shardings = [
        "{devices=[1,2]<=[2]}",
        "{{replicated}, {devices=[2,1]<=[2]}}"
      ]
    } {
      func.func @main(
          %arg0: tensor<2x4xf32>,
          %arg1: tuple<tensor<f32>, tensor<2x4xf32>>) -> tensor<2x4xf32> {
        return %arg0 : tensor<2x4xf32>
      }
    }
  )mlir";

  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  mlir::MLIRContext context(registry);

  mlir::BaseScopedDiagnosticHandler handler(&context);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(kMlirModule, &context);
  TF_ASSERT_OK(handler.ConsumeStatus());
  ASSERT_TRUE(module);

  MlirToHloConversionOptions options;
  options.use_tuple_args = true;
  auto hlo_module = ConvertMlirHloToHloModule(*module, options);
  TF_ASSERT_OK(hlo_module.status());
  ASSERT_TRUE((*hlo_module)->has_spmd_parameters_shardings());
  ASSERT_EQ((*hlo_module)->spmd_parameters_shardings().size(), 1);
  EXPECT_EQ((*hlo_module)->spmd_parameters_shardings()[0].ToString(),
            "{{devices=[1,2]<=[2]}, {replicated}, {devices=[2,1]<=[2]}}");
}

TEST(ConvertMlirHloToHloModuleTest, FlattensEntryTupleShardingsForTupleArgs) {
  const std::string kMlirModule = R"mlir(
    module {
      func.func @main(
          %arg0: tensor<2x4xf32> {mhlo.sharding = "{devices=[1,2]<=[2]}"},
          %arg1: tuple<tensor<f32>, tensor<2x4xf32>> {mhlo.sharding = "{{replicated}, {devices=[2,1]<=[2]}}"},
          %arg2: tuple<tensor<f32>, tensor<f32>>,
          %arg3: tuple<tensor<f32>, tensor<2x4xf32>> {mhlo.sharding = "{replicated}"},
          %arg4: tuple<> {mhlo.sharding = "{replicated}"},
          %arg5: tuple<> {mhlo.sharding = "{{replicated}}"}) -> tensor<2x4xf32> {
        return %arg0 : tensor<2x4xf32>
      }
    }
  )mlir";

  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  mlir::MLIRContext context(registry);

  mlir::BaseScopedDiagnosticHandler handler(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(kMlirModule, &context);
  ASSERT_THAT(handler.ConsumeStatus(), absl_testing::IsOk());
  ASSERT_TRUE(module);

  MlirToHloConversionOptions options;
  options.use_tuple_args = true;
  options.shape_representation_fn =
      [](const xla::Shape& shape, bool /*fast_mem*/,
         XlaLayoutPreference /*layout_preference*/)
      -> absl::StatusOr<xla::Shape> {
    xla::Shape result = shape;
    if (result.IsArray() && result.dimensions().size() == 2 &&
        result.dimensions(0) == 1 && result.dimensions(1) == 4) {
      *result.mutable_layout() = xla::LayoutUtil::MakeLayout({0, 1});
    }
    return result;
  };
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> hlo_module,
                       ConvertMlirHloToHloModule(*module, options));

  const xla::HloComputation* entry = hlo_module->entry_computation();
  ASSERT_NE(entry, nullptr);
  ASSERT_EQ(entry->num_parameters(), 1);
  const xla::HloInstruction* param = entry->parameter_instruction(0);
  ASSERT_TRUE(param->has_sharding());
  EXPECT_TRUE(param->sharding().IsTuple());
  EXPECT_EQ(param->sharding().ToString(),
            "{{devices=[1,2]<=[2]}, {replicated}, {devices=[2,1]<=[2]}, "
            "{replicated}, {replicated}, /*index=5*/{replicated}, "
            "{replicated}}");
  for (const xla::HloSharding& element : param->sharding().tuple_elements()) {
    EXPECT_FALSE(element.IsTuple());
  }
  EXPECT_THAT(param->sharding().Validate(param->shape()), absl_testing::IsOk());
  EXPECT_THAT(xla::HloSharding::FromProto(param->sharding().ToProto()),
              absl_testing::IsOk());
  // The tiled subshape of %arg1 should have its layout rewritten to {0, 1},
  // while the replicated subshape of %arg3 should retain default layout {1, 0}.
  EXPECT_EQ(param->shape().tuple_shapes(1).tuple_shapes(1).layout(),
            xla::LayoutUtil::MakeLayout({0, 1}));
  EXPECT_EQ(param->shape().tuple_shapes(3).tuple_shapes(1).layout(),
            xla::LayoutUtil::MakeLayout({1, 0}));
}

TEST(ConvertMlirHloToHloModuleTest, EmptyTupleOnlyEntryArgForTupleArgs) {
  const std::string kMlirModule = R"mlir(
    module {
      func.func @main(
          %arg0: tuple<> {mhlo.sharding = "{replicated}"}) -> tuple<> {
        return %arg0 : tuple<>
      }
    }
  )mlir";

  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  mlir::MLIRContext context(registry);

  mlir::BaseScopedDiagnosticHandler handler(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(kMlirModule, &context);
  ASSERT_THAT(handler.ConsumeStatus(), absl_testing::IsOk());
  ASSERT_TRUE(module);

  MlirToHloConversionOptions options;
  options.use_tuple_args = true;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> hlo_module,
                       ConvertMlirHloToHloModule(*module, options));

  const xla::HloInstruction* param =
      hlo_module->entry_computation()->parameter_instruction(0);
  ASSERT_TRUE(param->has_sharding());
  EXPECT_EQ(param->sharding().ToString(), "{{replicated}}");
  EXPECT_THAT(param->sharding().Validate(param->shape()), absl_testing::IsOk());
}

TEST(RewriteLayoutWithShardedShapeTest, EarlyReturnsForUnknownAndMismatched) {
  bool called = false;
  ShapeRepresentationFn shape_rep_fn =
      [&](const xla::Shape& shape, bool /*fast_mem*/,
          XlaLayoutPreference /*layout_preference*/)
      -> absl::StatusOr<xla::Shape> {
    called = true;
    return shape;
  };

  xla::Shape array_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, {2, 4}, {1, 0});
  EXPECT_THAT(RewriteLayoutWithShardedShape(xla::HloSharding::Unknown(),
                                            /*use_fast_memory=*/false,
                                            /*layout_preference_fn=*/nullptr,
                                            shape_rep_fn, &array_shape),
              absl_testing::IsOk());
  EXPECT_FALSE(called);

  EXPECT_THAT(
      RewriteLayoutWithShardedShape(
          xla::HloSharding::FlatTuple({xla::HloSharding::IotaTile({2, 1})}),
          /*use_fast_memory=*/false,
          /*layout_preference_fn=*/nullptr, shape_rep_fn, &array_shape),
      absl_testing::IsOk());
  EXPECT_FALSE(called);
}

TEST(ConvertMlirHloToHloModuleTest, MemoizesRepeatedNamedShardings) {
  constexpr absl::string_view kShardingA =
      "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}";
  constexpr absl::string_view kShardingB =
      "{mesh['x'=2,'y'=2], [{'y'}, {'x'}]}";
  const std::string kMlirModule = R"mlir(
    module attributes {
      mhlo.spmd_output_sharding = "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}",
      mhlo.spmd_parameters_shardings = [
        "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}",
        "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}",
        "{mesh['x'=2,'y'=2], [{'y'}, {'x'}]}"
      ]
    } {
      func.func private @callee(
          %arg0: tensor<2x2xf32> {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}"})
          -> (tensor<2x2xf32> {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'y'}, {'x'}]}"}) {
        %0 = stablehlo.negate %arg0 {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'y'}, {'x'}]}"} : tensor<2x2xf32>
        return %0 : tensor<2x2xf32>
      }

      func.func @main(
          %arg0: tensor<2x2xf32> {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}"},
          %arg1: tensor<2x2xf32> {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}"},
          %arg2: tensor<2x2xf32> {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'y'}, {'x'}]}"})
          -> (tensor<2x2xf32> {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}"},
              tensor<2x2xf32> {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'y'}, {'x'}]}"}) {
        %c0 = stablehlo.constant {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}"} dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>
        %c1 = stablehlo.constant {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}"} dense<[[5.0, 6.0], [7.0, 8.0]]> : tensor<2x2xf32>
        %add = stablehlo.add %arg0, %c0 {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}"} : tensor<2x2xf32>
        %neg = stablehlo.negate %add {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}"} : tensor<2x2xf32>
        %call0 = func.call @callee(%neg) {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'y'}, {'x'}]}"} : (tensor<2x2xf32>) -> tensor<2x2xf32>
        %call1 = func.call @callee(%c1) {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'y'}, {'x'}]}"} : (tensor<2x2xf32>) -> tensor<2x2xf32>
        %bad0 = stablehlo.subtract %arg1, %arg2 {mhlo.sharding = "invalid_sharding"} : tensor<2x2xf32>
        %bad1 = stablehlo.abs %bad0 {mhlo.sharding = "invalid_sharding"} : tensor<2x2xf32>
        %out0 = stablehlo.add %call0, %bad1 {mhlo.sharding = "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}"} : tensor<2x2xf32>
        return %out0, %call1 : tensor<2x2xf32>, tensor<2x2xf32>
      }
    }
  )mlir";

  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  mlir::MLIRContext context(registry);

  mlir::BaseScopedDiagnosticHandler handler(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(kMlirModule, &context);
  ASSERT_THAT(handler.ConsumeStatus(), IsOk());
  ASSERT_TRUE(module);

  MlirToHloConversionOptions options;
  options.use_tuple_args = true;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> hlo_module,
                       ConvertMlirHloToHloModule(*module, options));

  ASSERT_TRUE(hlo_module->has_spmd_output_sharding());
  EXPECT_EQ(hlo_module->spmd_output_sharding().ToString(), kShardingA);

  ASSERT_TRUE(hlo_module->has_spmd_parameters_shardings());
  ASSERT_EQ(hlo_module->spmd_parameters_shardings().size(), 1);
  EXPECT_EQ(hlo_module->spmd_parameters_shardings()[0].ToString(),
            "{{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}, "
            "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}, "
            "{mesh['x'=2,'y'=2], [{'y'}, {'x'}]}}");

  const xla::HloComputation* entry = hlo_module->entry_computation();
  ASSERT_NE(entry, nullptr);
  ASSERT_EQ(entry->num_parameters(), 1);
  ASSERT_TRUE(entry->parameter_instruction(0)->has_sharding());
  EXPECT_EQ(entry->parameter_instruction(0)->sharding().ToString(),
            "{{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}, "
            "{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}, "
            "{mesh['x'=2,'y'=2], [{'y'}, {'x'}]}}");
  ASSERT_TRUE(entry->root_instruction()->has_sharding());
  EXPECT_EQ(entry->root_instruction()->sharding().ToString(),
            "{{mesh['x'=2,'y'=2], [{'x'}, {'y'}]}, "
            "{mesh['x'=2,'y'=2], [{'y'}, {'x'}]}}");

  int gte_count = 0;
  int constant_count = 0;
  int add_count = 0;
  int negate_count = 0;
  int call_count = 0;
  int subtract_count = 0;
  int abs_count = 0;
  for (const xla::HloInstruction* instr : entry->instructions()) {
    switch (instr->opcode()) {
      case xla::HloOpcode::kGetTupleElement: {
        ++gte_count;
        ASSERT_TRUE(instr->has_sharding());
        const absl::string_view expected =
            instr->tuple_index() == 2 ? kShardingB : kShardingA;
        EXPECT_EQ(instr->sharding().ToString(), expected);
        break;
      }
      case xla::HloOpcode::kConstant: {
        ++constant_count;
        ASSERT_TRUE(instr->has_sharding());
        EXPECT_EQ(instr->sharding().ToString(), kShardingA);
        break;
      }
      case xla::HloOpcode::kAdd: {
        ++add_count;
        ASSERT_TRUE(instr->has_sharding());
        EXPECT_EQ(instr->sharding().ToString(), kShardingA);
        break;
      }
      case xla::HloOpcode::kNegate: {
        ++negate_count;
        ASSERT_TRUE(instr->has_sharding());
        EXPECT_EQ(instr->sharding().ToString(), kShardingA);
        break;
      }
      case xla::HloOpcode::kCall: {
        ++call_count;
        ASSERT_TRUE(instr->has_sharding());
        EXPECT_EQ(instr->sharding().ToString(), kShardingB);
        const xla::HloComputation* callee = instr->to_apply();
        ASSERT_NE(callee, nullptr);
        ASSERT_EQ(callee->num_parameters(), 1);
        ASSERT_TRUE(callee->parameter_instruction(0)->has_sharding());
        EXPECT_EQ(callee->parameter_instruction(0)->sharding().ToString(),
                  kShardingA);
        ASSERT_TRUE(callee->root_instruction()->has_sharding());
        EXPECT_EQ(callee->root_instruction()->sharding().ToString(),
                  kShardingB);
        break;
      }
      case xla::HloOpcode::kSubtract: {
        ++subtract_count;
        EXPECT_FALSE(instr->has_sharding());
        break;
      }
      case xla::HloOpcode::kAbs: {
        ++abs_count;
        EXPECT_FALSE(instr->has_sharding());
        break;
      }
      default: {
        break;
      }
    }
  }
  EXPECT_EQ(gte_count, 3);
  EXPECT_EQ(constant_count, 2);
  EXPECT_EQ(add_count, 2);
  EXPECT_EQ(negate_count, 1);
  EXPECT_EQ(call_count, 2);
  EXPECT_EQ(subtract_count, 1);
  EXPECT_EQ(abs_count, 1);

  MlirToHloConversionOptions non_tuple_options;
  non_tuple_options.use_tuple_args = false;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> non_tuple_hlo_module,
                       ConvertMlirHloToHloModule(*module, non_tuple_options));
  ASSERT_TRUE(non_tuple_hlo_module->has_spmd_parameters_shardings());
  ASSERT_EQ(non_tuple_hlo_module->spmd_parameters_shardings().size(), 3);
  EXPECT_EQ(non_tuple_hlo_module->spmd_parameters_shardings()[0].ToString(),
            kShardingA);
  EXPECT_EQ(non_tuple_hlo_module->spmd_parameters_shardings()[1].ToString(),
            kShardingA);
  EXPECT_EQ(non_tuple_hlo_module->spmd_parameters_shardings()[2].ToString(),
            kShardingB);
}

std::string MakeModuleSourceWithSharedNamedShardings(int num_ops) {
  static constexpr std::array<absl::string_view, 16> kShardings = {
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{'data', 'fsdp'}, {'tensor'}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{'data'}, {'fsdp', 'tensor'}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{'data', 'context'}, {'tensor'}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{'fsdp'}, {'tensor'}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{'tensor'}, {'fsdp'}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{'data'}, {'tensor'}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{'data', 'fsdp'}, {}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{}, {'fsdp', 'tensor'}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], [{'data'}, {}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], [{}, {'tensor'}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{'fsdp', 'context'}, {'tensor'}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{'data':(8)8, 'fsdp'}, {'tensor'}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{'data'}, {'tensor':(2)4, 'context'}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{'data', ?}, {'tensor', ?}]}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], "
      "[{'fsdp'}, {}], replicated={'data', 'tensor'}}",
      "{mesh['data'=64,'fsdp'=16,'tensor'=8,'context'=2], replicated}",
  };
  constexpr int kNumArgs = 64;
  constexpr absl::string_view kTensorType = "tensor<16384x16384xf32>";

  std::string source = "func.func @main(";
  for (int i = 0; i < kNumArgs; ++i) {
    if (i > 0) {
      absl::StrAppend(&source, ", ");
    }
    absl::StrAppend(&source, "%arg", i, ": ", kTensorType,
                    " {mhlo.sharding = \"", kShardings[i % kShardings.size()],
                    "\"}");
  }
  absl::StrAppend(&source, ") -> (");
  for (int i = 0; i < kNumArgs; ++i) {
    if (i > 0) {
      absl::StrAppend(&source, ", ");
    }
    absl::StrAppend(&source, kTensorType, " {mhlo.sharding = \"",
                    kShardings[(i + 3) % kShardings.size()], "\"}");
  }
  absl::StrAppend(&source, ") {\n");
  for (int i = 0; i < num_ops; ++i) {
    std::string operand = i < kNumArgs ? absl::StrCat("%arg", i)
                                       : absl::StrCat("%v", i - kNumArgs);
    absl::StrAppend(&source, "  %v", i, " = stablehlo.negate ", operand,
                    " {mhlo.sharding = \"", kShardings[i % kShardings.size()],
                    "\"} : ", kTensorType, "\n");
  }
  absl::StrAppend(&source, "  func.return ");
  for (int i = 0; i < kNumArgs; ++i) {
    if (i > 0) {
      absl::StrAppend(&source, ", ");
    }
    int val_idx = num_ops - kNumArgs + i;
    absl::StrAppend(&source, "%v", val_idx);
  }
  absl::StrAppend(&source, " : ");
  for (int i = 0; i < kNumArgs; ++i) {
    if (i > 0) {
      absl::StrAppend(&source, ", ");
    }
    absl::StrAppend(&source, kTensorType);
  }
  absl::StrAppend(&source, "\n}\n");
  return source;
}

void BM_ExportWithSharedNamedShardings(benchmark::State& state) {
  const int num_ops = state.range(0);
  const std::string mlir_source =
      MakeModuleSourceWithSharedNamedShardings(num_ops);

  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  mlir::MLIRContext context(registry);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(mlir_source, &context);
  CHECK(module);

  MlirToHloConversionOptions options;
  {
    xla::HloProto warmup_proto;
    CHECK_OK(ConvertMlirHloToHlo(*module, &warmup_proto, options));
    int sharded_negates = 0;
    for (const xla::HloInstructionProto& instr :
         warmup_proto.hlo_module().computations(0).instructions()) {
      if (instr.opcode() == "negate" && instr.has_sharding()) {
        ++sharded_negates;
      }
    }
    CHECK_EQ(sharded_negates, num_ops);
  }

  for (auto s : state) {
    xla::HloProto hlo_proto;
    CHECK_OK(ConvertMlirHloToHlo(*module, &hlo_proto, options));
    benchmark::DoNotOptimize(hlo_proto);
  }
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) * num_ops);
}

BENCHMARK(BM_ExportWithSharedNamedShardings)
    ->Arg(1000)
    ->Arg(4000)
    ->Arg(16000)
    ->Unit(benchmark::kMillisecond);

std::string MakeModuleSourceWithManyFunctionsAndCalls(int num_funcs) {
  std::string source;
  for (int i = 0; i < num_funcs; ++i) {
    absl::StrAppend(&source, "func.func private @fn_", i,
                    "(%arg0: tensor<4xf32>) -> tensor<4xf32> {\n"
                    "  %0 = stablehlo.negate %arg0 : tensor<4xf32>\n"
                    "  func.return %0 : tensor<4xf32>\n"
                    "}\n");
  }
  absl::StrAppend(&source,
                  "func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {\n"
                  "  %v0 = func.call @fn_0(%arg0) : (tensor<4xf32>) -> "
                  "tensor<4xf32>\n");
  for (int i = 1; i < num_funcs; ++i) {
    absl::StrAppend(&source, "  %v", i, " = func.call @fn_", i, "(%v", i - 1,
                    ") : (tensor<4xf32>) -> tensor<4xf32>\n");
  }
  absl::StrAppend(&source, "  func.return %v", num_funcs - 1,
                  " : tensor<4xf32>\n}\n");
  return source;
}

void BM_ExportWithManyFunctionsAndCalls(benchmark::State& state) {
  const int num_funcs = state.range(0);
  const std::string mlir_source =
      MakeModuleSourceWithManyFunctionsAndCalls(num_funcs);

  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  mlir::MLIRContext context(registry);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(mlir_source, &context);
  CHECK(module);

  MlirToHloConversionOptions options;
  {
    xla::HloProto warmup_proto;
    CHECK_OK(ConvertMlirHloToHlo(*module, &warmup_proto, options));
  }

  for (auto s : state) {
    xla::HloProto hlo_proto;
    CHECK_OK(ConvertMlirHloToHlo(*module, &hlo_proto, options));
    benchmark::DoNotOptimize(hlo_proto);
  }
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) * num_funcs);
}

TEST(ConvertMlirHloToHloModuleTest, ConvertsManyFunctionsAndCalls) {
  const std::string mlir_source = MakeModuleSourceWithManyFunctionsAndCalls(32);

  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  mlir::MLIRContext context(registry);
  mlir::BaseScopedDiagnosticHandler handler(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(mlir_source, &context);
  ASSERT_THAT(handler.ConsumeStatus(), IsOk());
  ASSERT_TRUE(module);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> hlo_module,
                       ConvertMlirHloToHloModule(*module));
  const xla::HloComputation* entry = hlo_module->entry_computation();
  ASSERT_NE(entry, nullptr);
  int call_count = 0;
  for (const xla::HloInstruction* instr : entry->instructions()) {
    if (instr->opcode() == xla::HloOpcode::kCall) {
      ++call_count;
    }
  }
  EXPECT_EQ(call_count, 32);
}

BENCHMARK(BM_ExportWithManyFunctionsAndCalls)
    ->Arg(500)
    ->Arg(2000)
    ->Arg(8000)
    ->Unit(benchmark::kMillisecond);

constexpr llvm::StringRef kCcConfigKey = "custom_call_config";
constexpr llvm::StringRef kCcConfigCamelKey = "customCallConfig";
constexpr absl::string_view kSingleTpuCustomCallMlir = R"mlir(
func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  %0 = stablehlo.custom_call @tpu_custom_call(%arg0) {backend_config = "{\"custom_call_config\":{\"body\":\"Ym9keQ==\"}}"} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
})mlir";

// Parses `mlir_source` into a `ModuleOp` with MLIR-to-HLO dialects registered.
mlir::OwningOpRef<mlir::ModuleOp> ParseMlirForTest(
    absl::string_view mlir_source, mlir::MLIRContext& context) {
  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  context.appendDialectRegistry(registry);
  mlir::BaseScopedDiagnosticHandler handler(&context);
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(
          llvm::StringRef(mlir_source.data(), mlir_source.size()), &context);
  EXPECT_THAT(handler.ConsumeStatus(), IsOk());
  return module;
}

// Constructs a `FusedLoc` attaching `xla.debug_locations = attr_value`.
mlir::Location MakeDebugLocationsLoc(mlir::MLIRContext& context,
                                     mlir::Attribute attr_value) {
  mlir::NamedAttribute attr(
      mlir::StringAttr::get(&context, "xla.debug_locations"), attr_value);
  return mlir::FusedLoc::get(&context, {mlir::UnknownLoc::get(&context)},
                             mlir::DictionaryAttr::get(&context, {attr}));
}

// Constructs a `FusedLoc` attaching string `xla.debug_locations`.
mlir::Location MakeDebugLocationsLoc(mlir::MLIRContext& context,
                                     absl::string_view debug_locations) {
  return MakeDebugLocationsLoc(
      context,
      mlir::StringAttr::get(&context, llvm::StringRef(debug_locations.data(),
                                                      debug_locations.size())));
}

// Returns the first `stablehlo.custom_call` op in `module`, or `nullptr`.
mlir::Operation* FindFirstCustomCallOp(mlir::ModuleOp module) {
  mlir::Operation* found = nullptr;
  module.walk([&](mlir::Operation* op) {
    if (found == nullptr &&
        op->getName().getStringRef() == "stablehlo.custom_call") {
      found = op;
    }
  });
  return found;
}

// Parses `json` and returns a copy of its `config_key` object.
llvm::json::Object ExtractConfigObject(absl::string_view json,
                                       llvm::StringRef config_key) {
  llvm::Expected<llvm::json::Value> parsed =
      llvm::json::parse(llvm::StringRef(json.data(), json.size()));
  if (!parsed) {
    ADD_FAILURE() << llvm::toString(parsed.takeError());
    return {};
  }
  const llvm::json::Object* root = parsed->getAsObject();
  const llvm::json::Object* obj =
      root != nullptr ? root->getObject(config_key) : nullptr;
  EXPECT_NE(obj, nullptr);
  return obj != nullptr ? *obj : llvm::json::Object();
}

// Collects entry `kCustomCall` instructions in post-order.
std::vector<const xla::HloCustomCallInstruction*> CollectEntryCustomCalls(
    const xla::HloModule& hlo_module) {
  std::vector<const xla::HloCustomCallInstruction*> calls;
  for (const xla::HloInstruction* inst :
       hlo_module.entry_computation()->MakeInstructionPostOrder()) {
    if (inst->opcode() == xla::HloOpcode::kCustomCall) {
      calls.push_back(xla::Cast<xla::HloCustomCallInstruction>(inst));
    }
  }
  return calls;
}

// Converts a single-`custom_call` `module` and returns its `backend_config`.
absl::StatusOr<std::string> ConvertSingleCustomCall(mlir::ModuleOp module) {
  absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo =
      ConvertMlirHloToHloModule(module);
  if (!hlo.ok()) {
    return hlo.status();
  }
  std::vector<const xla::HloCustomCallInstruction*> calls =
      CollectEntryCustomCalls(**hlo);
  EXPECT_EQ(calls.size(), 1);
  return calls.empty() ? "" : calls[0]->raw_backend_config_string();
}

// Converts a single `tpu_custom_call` op with optional `raw_backend_config`
// and `xla.debug_locations` metadata, returning its emitted `backend_config`.
absl::StatusOr<std::string> ConvertTpuCustomCallWithBackendConfig(
    std::optional<absl::string_view> raw_backend_config,
    absl::string_view debug_locations) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module =
      ParseMlirForTest(kSingleTpuCustomCallMlir, context);
  mlir::Operation* op = module ? FindFirstCustomCallOp(*module) : nullptr;
  CHECK_NE(op, nullptr);
  if (raw_backend_config.has_value()) {
    op->setAttr("backend_config",
                mlir::StringAttr::get(
                    &context, llvm::StringRef(raw_backend_config->data(),
                                              raw_backend_config->size())));
  } else {
    op->removeAttr("backend_config");
  }
  op->setLoc(MakeDebugLocationsLoc(context, debug_locations));
  return ConvertSingleCustomCall(*module);
}

TEST(ConvertMlirHloToHloModuleTest,
     ReinjectsMosaicDebugLocationsAcrossDialectsLocationsAndAliases) {
  constexpr absl::string_view kMlir = R"mlir(
func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  %0 = stablehlo.custom_call @tpu_custom_call(%arg0) {backend_config = "{\"custom_call_config\":{\"body\":\"Ym9keV9h\"},\"sparse_core_config\":{\"tiling\":1}}"} : (tensor<8xf32>) -> tensor<8xf32> loc("pallas_call:"("jit(f)/k"(fused<{xla.debug_locations = "bG9jc19h"}>["a.py":1:1])))
  %1 = "mhlo.custom_call"(%0) {call_target_name = "tpu_custom_call", backend_config = "{\"custom_call_config\":{\"body\":\"Ym9keV9i\"}}", custom_call_schedule = #mhlo<custom_call_schedule LATEST>} : (tensor<8xf32>) -> tensor<8xf32> loc(fused<{xla.debug_locations = "bG9jc19i"}>["b.py":2:1])
  %2 = stablehlo.custom_call @other_target(%1) {backend_config = "opaque_other_config"} : (tensor<8xf32>) -> tensor<8xf32> loc(fused<{xla.debug_locations = "aWdub3JlZA=="}>["c.py":3:1])
  %3 = stablehlo.custom_call @tpu_custom_call(%2) {backend_config = "{\"custom_call_config\":{\"body\":\"Ym9keV9j\"}}"} : (tensor<8xf32>) -> tensor<8xf32> loc(fused<{xla.debug_locations = ""}>["outer.py":4:1, fused<{xla.debug_locations = "bmVzdGVk"}>["inner.py":5:1]])
  %4 = stablehlo.custom_call @tpu_custom_call(%3) {backend_config = "{\"custom_call_config\":{\"body\":\"Ym9keV9k\"}}"} : (tensor<8xf32>) -> tensor<8xf32> loc(callsite(fused<{xla.debug_locations = "Y2FsbGVl"}>["callee.py":6:1] at "caller.py":1:1))
  %5 = stablehlo.custom_call @tpu_custom_call(%4) {backend_config = "{\"custom_call_config\":{\"body\":\"Ym9keV9l\"}}"} : (tensor<8xf32>) -> tensor<8xf32> loc(callsite("callee.py":7:1 at fused<{xla.debug_locations = "Y2FsbGVy"}>["caller.py":1:1]))
  %6 = stablehlo.custom_call @tpu_custom_call(%5) {backend_config = "{\"customCallConfig\":{}}"} : (tensor<8xf32>) -> tensor<8xf32> loc(fused<{xla.debug_locations = "bG9jc19m"}>["f.py":1:1])
  %7 = stablehlo.custom_call @tpu_custom_call(%6) {backend_config = "{\"customCallConfig\":{\"body\":\"Ym9keV9n\",\"debugLocations\":\"ZXhpc3Rpbmc=\"}}"} : (tensor<8xf32>) -> tensor<8xf32> loc(fused<{xla.debug_locations = "b3ZlcndyaXRlX21l"}>["g.py":2:1])
  %8 = stablehlo.custom_call @tpu_custom_call(%7) {backend_config = "{\"customCallConfig\":{\"body\":\"Ym9keV9o\",\"debugLocations\":\"\"}}"} : (tensor<8xf32>) -> tensor<8xf32> loc(fused<{xla.debug_locations = "bG9jc19o"}>["h.py":3:1])
  %9 = stablehlo.custom_call @tpu_custom_call(%8) {backend_config = "{\"custom_call_config\":{\"body\":\"Ym9keV9p\",\"debug_locations\":\"\"}}"} : (tensor<8xf32>) -> tensor<8xf32> loc(fused<{xla.debug_locations = "bG9jc19p"}>["i.py":4:1])
  %10 = stablehlo.custom_call @tpu_custom_call(%9) {backend_config = "{\"custom_call_config\":{\"body\":\"Ym9keV9q\",\"debug_locations\":\"ZXhpc3Rpbmc=\"}}"} : (tensor<8xf32>) -> tensor<8xf32> loc(fused<{xla.debug_locations = "b3ZlcndyaXRlX21l"}>["j.py":5:1])
  return %10 : tensor<8xf32>
})mlir";
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module = ParseMlirForTest(kMlir, context);
  ASSERT_TRUE(module);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> hlo,
                       ConvertMlirHloToHloModule(*module));
  std::vector<const xla::HloCustomCallInstruction*> calls =
      CollectEntryCustomCalls(*hlo);
  ASSERT_EQ(calls.size(), 11);
  auto obj = [&](int idx, llvm::StringRef key) {
    return ExtractConfigObject(calls[idx]->raw_backend_config_string(), key);
  };

  struct ExpectedLocs {
    int idx;
    llvm::StringRef key;
    std::optional<llvm::StringRef> debug_locs;
  };
  const ExpectedLocs kExpected[] = {
      {0, kCcConfigKey, "bG9jc19h"},        {1, kCcConfigKey, "bG9jc19i"},
      {3, kCcConfigKey, "bmVzdGVk"},        {4, kCcConfigKey, "Y2FsbGVl"},
      {5, kCcConfigKey, std::nullopt},      {6, kCcConfigCamelKey, "bG9jc19m"},
      {7, kCcConfigCamelKey, std::nullopt}, {8, kCcConfigCamelKey, "bG9jc19o"},
      {9, kCcConfigKey, "bG9jc19p"},        {10, kCcConfigKey, "ZXhpc3Rpbmc="},
  };
  for (const ExpectedLocs& exp : kExpected) {
    EXPECT_EQ(obj(exp.idx, exp.key).getString("debug_locations"),
              exp.debug_locs);
  }
  EXPECT_EQ(obj(0, kCcConfigKey).getString("body"), "Ym9keV9h");
  EXPECT_EQ(obj(0, "sparse_core_config").getInteger("tiling"), 1);
  EXPECT_EQ(calls[1]->custom_call_schedule(), xla::SCHEDULE_LATEST);
  EXPECT_EQ(obj(1, kCcConfigKey).getString("body"), "Ym9keV9i");
  EXPECT_EQ(calls[2]->raw_backend_config_string(), "opaque_other_config");
  EXPECT_EQ(obj(7, kCcConfigCamelKey).getString("debugLocations"),
            "ZXhpc3Rpbmc=");
  EXPECT_EQ(obj(8, kCcConfigCamelKey).get("debugLocations"), nullptr);
}

TEST(ConvertMlirHloToHloModuleTest,
     ReinjectsMosaicDebugLocationsHandlesSharedNodeFusedLocDag) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module =
      ParseMlirForTest(kSingleTpuCustomCallMlir, context);
  mlir::Operation* op = module ? FindFirstCustomCallOp(*module) : nullptr;
  ASSERT_NE(op, nullptr);

  // Build a 40-level shared-node diamond DAG (2^40 paths without memoization).
  constexpr int kDagDepth = 40;
  mlir::Location plain_leaf = mlir::UnknownLoc::get(&context);
  mlir::Location annotated_leaf =
      MakeDebugLocationsLoc(context, "ZGFnX2xvY3M=");
  mlir::Location dag_without_locs = plain_leaf;
  for (int i = 0; i < kDagDepth; ++i) {
    dag_without_locs = mlir::FusedLoc::get(
        &context, {mlir::NameLoc::get(mlir::StringAttr::get(&context, "l"),
                                      dag_without_locs),
                   mlir::NameLoc::get(mlir::StringAttr::get(&context, "r"),
                                      dag_without_locs)});
  }

  // Confirm `FusedLoc::get` retained all shared diamond levels.
  mlir::Location level = dag_without_locs;
  for (int i = 0; i < kDagDepth; ++i) {
    mlir::FusedLoc fused = llvm::dyn_cast<mlir::FusedLoc>(level);
    ASSERT_TRUE(fused && fused.getLocations().size() == 2);
    mlir::NameLoc l = llvm::dyn_cast<mlir::NameLoc>(fused.getLocations()[0]);
    mlir::NameLoc r = llvm::dyn_cast<mlir::NameLoc>(fused.getLocations()[1]);
    ASSERT_TRUE(l && r && l != r && l.getChildLoc() == r.getChildLoc());
    level = l.getChildLoc();
  }
  ASSERT_EQ(level, plain_leaf);
  mlir::Location dag_with_locs =
      mlir::FusedLoc::get(&context, {dag_without_locs, annotated_leaf});
  mlir::FusedLoc root_with_locs = llvm::dyn_cast<mlir::FusedLoc>(dag_with_locs);
  ASSERT_TRUE(root_with_locs && root_with_locs.getLocations().size() == 3 &&
              root_with_locs.getLocations()[2] == annotated_leaf);

  op->setLoc(dag_with_locs);
  ASSERT_OK_AND_ASSIGN(std::string cfg_with, ConvertSingleCustomCall(*module));
  EXPECT_EQ(
      ExtractConfigObject(cfg_with, kCcConfigKey).getString("debug_locations"),
      "ZGFnX2xvY3M=");
  op->setLoc(dag_without_locs);
  ASSERT_OK_AND_ASSIGN(std::string cfg_without,
                       ConvertSingleCustomCall(*module));
  EXPECT_EQ(
      ExtractConfigObject(cfg_without, kCcConfigKey).get("debug_locations"),
      nullptr);
}

TEST(ConvertMlirHloToHloModuleTest,
     ReinjectsMosaicDebugLocationsWithoutMutatingInputMlir) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module =
      ParseMlirForTest(kSingleTpuCustomCallMlir, context);
  mlir::Operation* op = module ? FindFirstCustomCallOp(*module) : nullptr;
  ASSERT_NE(op, nullptr);
  mlir::StringAttr orig_attr =
      op->getAttrOfType<mlir::StringAttr>("backend_config");
  ASSERT_TRUE(orig_attr);

  for (absl::string_view expected_locs : {"bG9jc18x", "bG9jc18y"}) {
    op->setLoc(MakeDebugLocationsLoc(context, expected_locs));
    ASSERT_OK_AND_ASSIGN(std::string emitted, ConvertSingleCustomCall(*module));
    EXPECT_EQ(op->getAttrOfType<mlir::StringAttr>("backend_config"), orig_attr);
    EXPECT_EQ(
        ExtractConfigObject(emitted, kCcConfigKey).getString("debug_locations"),
        llvm::StringRef(expected_locs.data(), expected_locs.size()));
  }
}

TEST(ConvertMlirHloToHloModuleTest,
     BuildHloFromMlirHloReinjectsAndValidatesMosaicDebugLocations) {
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module =
      ParseMlirForTest(kSingleTpuCustomCallMlir, context);
  mlir::Operation* op = module ? FindFirstCustomCallOp(*module) : nullptr;
  ASSERT_NE(op, nullptr);
  auto build_hlo = [&]() -> absl::StatusOr<xla::XlaComputation> {
    xla::XlaBuilder builder("main");
    xla::XlaOp param =
        xla::Parameter(&builder, /*parameter_number=*/0,
                       xla::ShapeUtil::MakeShape(xla::F32, {8}), "arg0");
    std::vector<xla::XlaOp> returns;
    mlir::ModuleOp module_op = *module;
    absl::Status status =
        BuildHloFromMlirHlo(module_op, builder, {param}, returns);
    return status.ok() ? builder.Build(returns[0]) : status;
  };

  op->setLoc(MakeDebugLocationsLoc(context, "YnVpbGRlcl9sb2Nz"));
  ASSERT_OK_AND_ASSIGN(xla::XlaComputation comp, build_hlo());
  bool found = false;
  for (const xla::HloInstructionProto& instr :
       comp.proto().computations(0).instructions()) {
    if (instr.opcode() == "custom-call") {
      found = true;
      EXPECT_EQ(ExtractConfigObject(instr.backend_config(), kCcConfigKey)
                    .getString("debug_locations"),
                "YnVpbGRlcl9sb2Nz");
    }
  }
  EXPECT_TRUE(found);

  op->setLoc(MakeDebugLocationsLoc(context, "ML\xefR"));
  EXPECT_THAT(build_hlo(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid UTF-8 in xla.debug_locations")));
}

TEST(ConvertMlirHloToHloModuleTest,
     ReinjectsMosaicDebugLocationsHandlesTypedFfiCustomCalls) {
  constexpr absl::string_view kMlir = R"mlir(
func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  %0 = stablehlo.custom_call @tpu_custom_call(%arg0) {api_version = 4 : i32, backend_config = {foo = 1 : i64}} : (tensor<8xf32>) -> tensor<8xf32>
  %1 = stablehlo.custom_call @other_target(%0) {api_version = 4 : i32, backend_config = {bar = 2 : i64}} : (tensor<8xf32>) -> tensor<8xf32> loc(fused<{xla.debug_locations = "aWdub3JlZA=="}>["a.py":1:1])
  return %1 : tensor<8xf32>
})mlir";
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module = ParseMlirForTest(kMlir, context);
  ASSERT_TRUE(module);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> hlo,
                       ConvertMlirHloToHloModule(*module));
  std::vector<const xla::HloCustomCallInstruction*> calls =
      CollectEntryCustomCalls(*hlo);
  ASSERT_EQ(calls.size(), 2);
  EXPECT_EQ(calls[0]->api_version(), xla::API_VERSION_TYPED_FFI);
  EXPECT_EQ(calls[0]->raw_backend_config_string(), "{foo = 1 : i64}");
  EXPECT_EQ(calls[1]->api_version(), xla::API_VERSION_TYPED_FFI);
  EXPECT_EQ(calls[1]->raw_backend_config_string(), "{bar = 2 : i64}");

  mlir::Operation* tpu_op = FindFirstCustomCallOp(*module);
  ASSERT_NE(tpu_op, nullptr);
  tpu_op->setLoc(MakeDebugLocationsLoc(context, "bG9jcw=="));
  EXPECT_THAT(
      ConvertMlirHloToHloModule(*module),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("xla.debug_locations metadata is not supported on "
                         "typed-FFI tpu_custom_call")));
  tpu_op->setLoc(MakeDebugLocationsLoc(
      context, mlir::BoolAttr::get(&context, /*value=*/true)));
  EXPECT_THAT(
      ConvertMlirHloToHloModule(*module),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Expected string attribute for xla.debug_locations")));
}

TEST(ConvertMlirHloToHloModuleTest,
     ReinjectsMosaicDebugLocationsRejectsInvalidInputs) {
  struct ErrorCase {
    std::optional<absl::string_view> json;
    absl::string_view substr;
  };
  const ErrorCase kCases[] = {
      {std::nullopt, "Missing or empty backend_config"},
      {"", "Missing or empty backend_config"},
      {"not_valid_json", "Failed to parse tpu_custom_call backend_config JSON"},
      {"[1, 2, 3]", "Expected JSON object in tpu_custom_call backend_config"},
      {"{}", "Missing custom_call_config object"},
      {R"json({"custom_call_config":123,"customCallConfig":{}})json",
       "Expected JSON object for custom_call_config"},
      {R"json({"customCallConfig":"not_an_object"})json",
       "Expected JSON object for customCallConfig"},
      {R"json({"custom_call_config":{},"customCallConfig":{}})json",
       "Duplicate custom_call_config and customCallConfig"},
      {R"json({"custom_call_config":{"debug_locations":123}})json",
       "Expected JSON string for debug_locations"},
      {R"json({"custom_call_config":{"debugLocations":true}})json",
       "Expected JSON string for debugLocations"},
  };
  for (const ErrorCase& test_case : kCases) {
    SCOPED_TRACE(test_case.substr);
    EXPECT_THAT(
        ConvertTpuCustomCallWithBackendConfig(test_case.json, "bG9jcw=="),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr(test_case.substr)));
  }

  EXPECT_THAT(
      ConvertTpuCustomCallWithBackendConfig(
          R"json({"custom_call_config":{"body":"Ym9keQ=="}})json", "ML\xefR"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Invalid UTF-8 in xla.debug_locations")));

  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> module =
      ParseMlirForTest(kSingleTpuCustomCallMlir, context);
  mlir::Operation* op = module ? FindFirstCustomCallOp(*module) : nullptr;
  ASSERT_NE(op, nullptr);
  op->setLoc(MakeDebugLocationsLoc(
      context, mlir::BoolAttr::get(&context, /*value=*/true)));
  EXPECT_THAT(
      ConvertMlirHloToHloModule(*module),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Expected string attribute for xla.debug_locations")));
}

TEST(ConvertMlirHloToHloModuleTest,
     ReinjectsMosaicDebugLocationsFlushesLargePayload) {
  // Exceed the 4096-byte `llvm::raw_string_ostream` buffer by >3x.
  constexpr size_t kLargeBodyBytes = 10000;
  constexpr size_t kLargeDebugLocsBytes = 5000;
  std::string large_body(kLargeBodyBytes, 'A');
  for (size_t i = 0; i < kLargeBodyBytes; ++i) {
    large_body[i] = static_cast<char>('A' + (i % 26));
  }
  const std::string large_locs =
      absl::StrCat("locs_", large_body.substr(0, kLargeDebugLocsBytes - 5));
  ASSERT_OK_AND_ASSIGN(
      std::string emitted,
      ConvertTpuCustomCallWithBackendConfig(
          absl::StrCat(R"json({"custom_call_config":{"body":")json", large_body,
                       R"json(","debugLocations":""}})json"),
          large_locs));
  EXPECT_GT(emitted.size(), kLargeBodyBytes + kLargeDebugLocsBytes);
  llvm::json::Object cc = ExtractConfigObject(emitted, kCcConfigKey);
  EXPECT_EQ(cc.get("debugLocations"), nullptr);
  EXPECT_EQ(cc.getString("body"), llvm::StringRef(large_body));
  EXPECT_EQ(cc.getString("debug_locations"), llvm::StringRef(large_locs));
}

TEST(ConvertMlirHloToHloModuleTest,
     ReinjectsMosaicDebugLocationsEnforcesJsonNestingDepthLimit) {
  constexpr size_t kMaxDepth = 128;
  constexpr size_t kBaseObjDepth = 2;
  constexpr size_t kAtLimitExtra = kMaxDepth - kBaseObjDepth;
  constexpr size_t kExcessExtra = kAtLimitExtra + 1;
  constexpr size_t kStringBracesCount = 200;
  constexpr char kDebugLocs[] = "bG9jcw==";
  constexpr absl::string_view kPrefix =
      R"json({"custom_call_config":{"body":"Ym9keQ==","nested":)json";
  std::string objs(kPrefix);
  for (size_t i = 0; i < kAtLimitExtra; ++i) {
    absl::StrAppend(&objs, R"json({"a":)json");
  }
  const std::string close_objs =
      absl::StrCat(std::string(kAtLimitExtra, '}'), "}}");

  const std::string kTooDeep[] = {
      absl::StrCat(kPrefix, std::string(kExcessExtra, '['), "1",
                   std::string(kExcessExtra, ']'), "}}"),
      absl::StrCat(objs, R"json({"a":1})json", close_objs),
      absl::StrCat(R"json({"custom_call_config":{"a":["\\",)json",
                   std::string(kAtLimitExtra, '['), "1",
                   std::string(kAtLimitExtra, ']'), "]}}"),
      absl::StrCat("}}}", std::string(kMaxDepth + 1, '{')),
  };
  for (const std::string& too_deep : kTooDeep) {
    EXPECT_THAT(ConvertTpuCustomCallWithBackendConfig(too_deep, kDebugLocs),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("JSON nesting depth exceeds limit")));
  }

  // Exact-cap (128) nesting and >128 `{`/`[` inside escaped strings succeed.
  const std::string braces(kStringBracesCount, '{');
  const std::string brackets(kStringBracesCount, '[');
  struct OkCase {
    std::string json;
    std::string expected_body;
  };
  const OkCase kOkCases[] = {
      {absl::StrCat(kPrefix, std::string(kAtLimitExtra, '['), "1",
                    std::string(kAtLimitExtra, ']'), "}}"),
       "Ym9keQ=="},
      {absl::StrCat(objs, "1", close_objs), "Ym9keQ=="},
      {absl::StrCat(R"json({"custom_call_config":{"body":"\")json", braces,
                    R"json(\"\\)json", brackets,
                    R"json(\\","extra":[1,2]}})json"),
       absl::StrCat("\"", braces, "\"\\", brackets, "\\")},
  };
  for (const OkCase& ok_case : kOkCases) {
    ASSERT_OK_AND_ASSIGN(
        std::string emitted,
        ConvertTpuCustomCallWithBackendConfig(ok_case.json, kDebugLocs));
    llvm::json::Object cc = ExtractConfigObject(emitted, kCcConfigKey);
    EXPECT_EQ(cc.getString("body"), llvm::StringRef(ok_case.expected_body));
    EXPECT_EQ(cc.getString("debug_locations"), kDebugLocs);
  }
}

}  // namespace
}  // namespace mlir
