/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/hlo/translate/mhlo_to_hlo/attribute_exporter.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/translate/mhlo_to_hlo/mlir_hlo_to_hlo.h"
#include "xla/mlir/utils/error_util.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_verifier.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/shardy/utils.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::NotNull;
using ::testing::Optional;
using ::tsl::proto_testing::EqualsProto;

class AttributeExporterTest : public ::testing::Test {
 protected:
  AttributeExporterTest() {
    registry_.insert<mlir::func::FuncDialect, mlir::sdy::SdyDialect,
                     mlir::mhlo::MhloDialect>();
    mlir::stablehlo::registerAllDialects(registry_);
    context_ = std::make_unique<mlir::MLIRContext>(registry_);
    context_->loadDialect<mlir::mhlo::MhloDialect, mlir::sdy::SdyDialect,
                          mlir::stablehlo::StablehloDialect>();
  }

  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> ParseMlirModule(
      absl::string_view mlir_source) {
    mlir::BaseScopedDiagnosticHandler diagnostic_handler(context_.get());
    auto module =
        mlir::parseSourceString<mlir::ModuleOp>(mlir_source, context_.get());
    ABSL_RETURN_IF_ERROR(diagnostic_handler.ConsumeStatus());
    return module;
  }

  mlir::DialectRegistry registry_;
  std::unique_ptr<mlir::MLIRContext> context_;
};

TEST_F(AttributeExporterTest, ExtractShardyArgShardingFromFrontendAttrs) {
  constexpr absl::string_view mlir_source = R"mlir(
    module attributes {mhlo.frontend_attributes = {xla.sdy.meshes =
      "{mesh = #sdy.mesh<[\"x\"=2, \"y\"=2]>}"
    }} {
      func.func @main(
      %arg0: tensor<8x8xf32> {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@mesh, [{\"x\"}, {}]>"}},
      %arg1: tensor<8x8xf32> {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@mesh, [{}, {\"y\"}]>"}}
      ) -> tensor<8x8xf32> {
        %0 = stablehlo.add %arg0, %arg1 : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
        return %0 : tensor<8x8xf32>
      }
    }
  )mlir";
  TF_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          ParseMlirModule(mlir_source));

  mlir::func::FuncOp main = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_THAT(main, NotNull());

  std::optional<mlir::DictionaryAttr> sdy_meshes =
      xla::sdy::tryGetFrontendAttr<mlir::DictionaryAttr>(
          *module, xla::sdy::kMeshesRoundTripAttr);
  ASSERT_TRUE(sdy_meshes.has_value());

  // Check the sharding on the first argument.
  std::optional<OpSharding> sharding =
      ExtractShardyArgShardingFromFrontendAttrs(main, 0, sdy_meshes);

  TF_ASSERT_OK_AND_ASSIGN(
      xla::HloSharding expected_sharding,
      xla::ParseSharding("{devices=[2,1,2]<=[4] last_tile_dim_replicate}"));
  EXPECT_THAT(sharding, Optional(EqualsProto(expected_sharding.ToProto())));

  // Check the sharding on the second argument.
  sharding = ExtractShardyArgShardingFromFrontendAttrs(main, 1, sdy_meshes);

  TF_ASSERT_OK_AND_ASSIGN(
      expected_sharding,
      xla::ParseSharding(
          "{devices=[1,2,2]<=[2,2]T(1,0) last_tile_dim_replicate}"));
  EXPECT_THAT(sharding, Optional(EqualsProto(expected_sharding.ToProto())));
}

TEST_F(AttributeExporterTest,
       ExtractShardyArgShardingFromFrontendAttrsInlinedMesh) {
  constexpr absl::string_view mlir_source = R"mlir(
    module @test {
      func.func @main(
      %arg0: tensor<8x8xf32> {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<mesh<[\"x\"=2, \"y\"=2]>, [{\"x\"}, {}]>"}},
      %arg1: tensor<8x8xf32> {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<mesh<[\"x\"=2, \"y\"=2]>, [{}, {\"y\"}]>"}}
      ) -> tensor<8x8xf32> {
        %0 = stablehlo.add %arg0, %arg1 : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
        return %0 : tensor<8x8xf32>
      }
    }
  )mlir";
  TF_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          ParseMlirModule(mlir_source));

  mlir::func::FuncOp main = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_THAT(main, NotNull());

  std::optional<mlir::DictionaryAttr> sdy_meshes =
      xla::sdy::tryGetFrontendAttr<mlir::DictionaryAttr>(
          *module, xla::sdy::kMeshesRoundTripAttr);

  // Check the sharding on the first argument.
  std::optional<OpSharding> sharding =
      ExtractShardyArgShardingFromFrontendAttrs(main, 0, sdy_meshes);

  TF_ASSERT_OK_AND_ASSIGN(
      xla::HloSharding expected_sharding,
      xla::ParseSharding("{devices=[2,1,2]<=[4] last_tile_dim_replicate}"));
  EXPECT_THAT(sharding, Optional(EqualsProto(expected_sharding.ToProto())));

  // Check the sharding on the second argument.
  sharding = ExtractShardyArgShardingFromFrontendAttrs(main, 1, sdy_meshes);

  TF_ASSERT_OK_AND_ASSIGN(
      expected_sharding,
      xla::ParseSharding(
          "{devices=[1,2,2]<=[2,2]T(1,0) last_tile_dim_replicate}"));
  EXPECT_THAT(sharding, Optional(EqualsProto(expected_sharding.ToProto())));
}

TEST_F(AttributeExporterTest,
       ExtractShardyArgShardingFromFrontendAttrsNoSharding) {
  constexpr absl::string_view mlir_source = R"mlir(
    module @test {
      func.func @main(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
        %0 = stablehlo.add %arg0, %arg0 : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
        return %0 : tensor<8x8xf32>
      }
    }
  )mlir";
  TF_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          ParseMlirModule(mlir_source));

  mlir::func::FuncOp main = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_THAT(main, NotNull());

  std::optional<OpSharding> sharding =
      ExtractShardyArgShardingFromFrontendAttrs(main, 0, std::nullopt);
  EXPECT_FALSE(sharding.has_value());
}

TEST_F(AttributeExporterTest, ExtractShardyResultShardingFromFrontendAttrs) {
  constexpr absl::string_view mlir_source = R"mlir(
    module attributes {mhlo.frontend_attributes = {xla.sdy.meshes =
      "{mesh = #sdy.mesh<[\"x\"=2, \"y\"=4, \"z\"=4]>}"
    }} {
      func.func @main(%arg0: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
        %0 = stablehlo.custom_call @xla.sdy.FuncResultSharding(%arg0) {has_side_effect = true, mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, [{\"x\", \"y\", ?}, {\"z\"}]>]>"}} : (tensor<8x8xf32>) -> tensor<8x8xf32>
        %1 = stablehlo.custom_call @xla.sdy.FuncResultSharding(%arg0) {has_side_effect = true, mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, [{}, {}]>]>"}} : (tensor<8x8xf32>) -> tensor<8x8xf32>
        return %0, %1 : tensor<8x8xf32>, tensor<8x8xf32>
      }
    }
  )mlir";
  TF_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          ParseMlirModule(mlir_source));

  mlir::func::FuncOp main = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_THAT(main, NotNull());

  std::optional<mlir::DictionaryAttr> sdy_meshes =
      xla::sdy::tryGetFrontendAttr<mlir::DictionaryAttr>(
          *module, xla::sdy::kMeshesRoundTripAttr);
  ASSERT_TRUE(sdy_meshes.has_value());

  // Check the sharding on the first result.
  std::optional<OpSharding> sharding =
      ExtractShardyResultShardingFromFrontendAttrs(main, 0, sdy_meshes);

  TF_ASSERT_OK_AND_ASSIGN(xla::HloSharding expected_sharding,
                          xla::ParseSharding("{devices=[8,4]<=[32]}"));
  EXPECT_THAT(sharding, Optional(EqualsProto(expected_sharding.ToProto())));

  // Check the sharding on the second result.
  sharding = ExtractShardyResultShardingFromFrontendAttrs(main, 1, sdy_meshes);

  TF_ASSERT_OK_AND_ASSIGN(expected_sharding,
                          xla::ParseSharding("{replicated}"));
  EXPECT_THAT(sharding, Optional(EqualsProto(expected_sharding.ToProto())));
}

TEST_F(AttributeExporterTest,
       ExtractShardyResultShardingFromFrontendAttrsInlinedMesh) {
  constexpr absl::string_view mlir_source = R"mlir(
    module @test {
      func.func @main(%arg0: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
        %0 = stablehlo.custom_call @xla.sdy.FuncResultSharding(%arg0) {has_side_effect = true, mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding_per_value<[<mesh<[\"x\"=2, \"y\"=4, \"z\"=4]>, [{\"x\", \"y\", ?}, {\"z\"}]>]>"}} : (tensor<8x8xf32>) -> tensor<8x8xf32>
        %1 = stablehlo.custom_call @xla.sdy.FuncResultSharding(%arg0) {has_side_effect = true, mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding_per_value<[<mesh<[\"x\"=2, \"y\"=4, \"z\"=4]>, [{}, {}]>]>"}} : (tensor<8x8xf32>) -> tensor<8x8xf32>
        return %0, %1 : tensor<8x8xf32>, tensor<8x8xf32>
      }
    }
  )mlir";
  TF_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          ParseMlirModule(mlir_source));

  mlir::func::FuncOp main = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_THAT(main, NotNull());

  std::optional<mlir::DictionaryAttr> sdy_meshes =
      xla::sdy::tryGetFrontendAttr<mlir::DictionaryAttr>(
          *module, xla::sdy::kMeshesRoundTripAttr);

  // Check the sharding on the first result.
  std::optional<OpSharding> sharding =
      ExtractShardyResultShardingFromFrontendAttrs(main, 0, sdy_meshes);

  TF_ASSERT_OK_AND_ASSIGN(xla::HloSharding expected_sharding,
                          xla::ParseSharding("{devices=[8,4]<=[32]}"));
  EXPECT_THAT(sharding, Optional(EqualsProto(expected_sharding.ToProto())));

  // Check the sharding on the second result.
  sharding = ExtractShardyResultShardingFromFrontendAttrs(main, 1, sdy_meshes);

  TF_ASSERT_OK_AND_ASSIGN(expected_sharding,
                          xla::ParseSharding("{replicated}"));
  EXPECT_THAT(sharding, Optional(EqualsProto(expected_sharding.ToProto())));
}

TEST_F(AttributeExporterTest,
       ExtractShardyResultShardingFromFrontendAttrsNoSharding) {
  constexpr absl::string_view mlir_source = R"mlir(
    module @test {
      func.func @main(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
        %0 = stablehlo.add %arg0, %arg0 : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
        return %0 : tensor<8x8xf32>
      }
    }
  )mlir";
  TF_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          ParseMlirModule(mlir_source));

  mlir::func::FuncOp main = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_THAT(main, NotNull());

  std::optional<OpSharding> sharding =
      ExtractShardyResultShardingFromFrontendAttrs(main, 0, std::nullopt);
  EXPECT_FALSE(sharding.has_value());
}

TEST_F(AttributeExporterTest, ConvertReplicaGroups_MeshAxesFromFrontendAttrs) {
  constexpr absl::string_view mlir_source = R"mlir(
    module @jit_f attributes {
      mhlo.frontend_attributes = {
        xla.sdy.meshes = "{mesh = #sdy.mesh<[\"data\"=2, \"seq\"=2]>}"
      }
    } {
      func.func private @mesh()
      func.func @main(%arg0: tensor<f32>) -> tensor<f32> {
        %0 = "stablehlo.all_reduce"(%arg0) <{
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = #stablehlo.replica_group_mesh_axes<
            mesh = @mesh,
            axes = [#stablehlo.axis_ref<name = "seq">]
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
  TF_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          ParseMlirModule(mlir_source));

  mlir::func::FuncOp main = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_THAT(main, NotNull());

  mlir::Operation* op = &main.getBody().front().front();
  auto replica_groups = op->getAttr("replica_groups");
  ASSERT_TRUE(replica_groups);

  TF_ASSERT_OK_AND_ASSIGN(auto device_list,
                          xla::ConvertReplicaGroups(replica_groups, op));
  EXPECT_EQ(device_list->version(),
            xla::CollectiveDeviceListVersion::kMeshAxes);
  EXPECT_EQ(device_list->ToString(), "mesh['data'=2,'seq'=2] {'seq'}");
}

TEST_F(AttributeExporterTest,
       ConvertReplicaGroupsStableHloMeshAxesMultipleMeshes) {
  constexpr absl::string_view mlir_source = R"mlir(
    module @jit_f {
      sdy.mesh @mesh = <["replica"=1, "data"=2, "seq"=1, "model"=1]>
      sdy.mesh @mesh_1 = <["replica"=1, "data"=1, "seq"=2, "model"=1]>
      func.func @main(%arg0: tensor<f32>) -> tensor<f32> {
        %0 = "stablehlo.all_reduce"(%arg0) <{
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = #stablehlo.replica_group_mesh_axes<
            mesh = @mesh_1,
            axes = [#stablehlo.axis_ref<name = "seq">]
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
  TF_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          ParseMlirModule(mlir_source));

  mlir::func::FuncOp main = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_THAT(main, NotNull());

  mlir::Operation* op = &main.getBody().front().front();
  auto replica_groups = op->getAttr("replica_groups");
  ASSERT_TRUE(replica_groups);

  TF_ASSERT_OK_AND_ASSIGN(auto device_list,
                          xla::ConvertReplicaGroups(replica_groups, op));
  EXPECT_EQ(device_list->version(),
            xla::CollectiveDeviceListVersion::kMeshAxes);
  EXPECT_EQ(device_list->ToString(),
            "mesh['replica'=1,'data'=1,'seq'=2,'model'=1] {'seq'}");
  xla::HloPrintOptions options;
  options.set_print_full_replica_group_list(true);
  EXPECT_EQ(device_list->ToString(options), "{{0,1}}");
}

TEST_F(AttributeExporterTest, ConvertReplicaGroupsMhloMeshAxesMultipleMeshes) {
  constexpr absl::string_view mlir_source = R"mlir(
    module @jit_f {
      sdy.mesh @mesh = <["replica"=1, "data"=2, "seq"=1, "model"=1]>
      sdy.mesh @mesh_1 = <["replica"=1, "data"=1, "seq"=2, "model"=1]>

      func.func @main(%arg0: tensor<f32>) -> tensor<f32> {
        %0 = "mhlo.all_reduce"(%arg0) <{
          channel_handle = #mhlo.channel_handle<handle = 1, type = 0>,
          replica_groups = #mhlo.replica_group_mesh_axes<
            mesh = @mesh_1,
            axes = [#mhlo.axis_ref<name = "seq">]
          >,
          use_global_device_ids
        }> ({
        ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
          %1 = "mhlo.add"(%arg1, %arg2) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "mhlo.return"(%1) : (tensor<f32>) -> ()
        }) : (tensor<f32>) -> tensor<f32>
        return %0 : tensor<f32>
      }
    }
  )mlir";
  TF_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          ParseMlirModule(mlir_source));

  mlir::func::FuncOp main = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_THAT(main, NotNull());

  mlir::Operation* op = &main.getBody().front().front();
  auto replica_groups = op->getAttr("replica_groups");
  ASSERT_TRUE(replica_groups);

  TF_ASSERT_OK_AND_ASSIGN(auto device_list,
                          xla::ConvertReplicaGroups(replica_groups, op));
  EXPECT_EQ(device_list->version(),
            xla::CollectiveDeviceListVersion::kMeshAxes);
  EXPECT_EQ(device_list->ToString(),
            "mesh['replica'=1,'data'=1,'seq'=2,'model'=1] {'seq'}");
  xla::HloPrintOptions options;
  options.set_print_full_replica_group_list(true);
  EXPECT_EQ(device_list->ToString(options), "{{0,1}}");
}

TEST_F(AttributeExporterTest, ConvertReplicaGroupsMhloMeshAxesSubAxisOverflow) {
  constexpr absl::string_view mlir_source = R"mlir(
    module @jit_f {
      sdy.mesh @mesh = <["seq"=8]>

      func.func @main(%arg0: tensor<f32>) -> tensor<f32> {
        %0 = "mhlo.all_reduce"(%arg0) <{
          channel_handle = #mhlo.channel_handle<handle = 1, type = 0>,
          replica_groups = #mhlo.replica_group_mesh_axes<
            mesh = @mesh,
            axes = [#mhlo.axis_ref<name = "seq", sub_axis_info = (4611686018427387904)4>]
          >,
          use_global_device_ids
        }> ({
        ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
          %1 = "mhlo.add"(%arg1, %arg2) : (tensor<f32>, tensor<f32>) -> tensor<f32>
          "mhlo.return"(%1) : (tensor<f32>) -> ()
        }) : (tensor<f32>) -> tensor<f32>
        return %0 : tensor<f32>
      }
    }
  )mlir";
  TF_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          ParseMlirModule(mlir_source));

  mlir::func::FuncOp main = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_THAT(main, NotNull());

  mlir::Operation* op = &main.getBody().front().front();
  auto replica_groups = op->getAttr("replica_groups");
  ASSERT_TRUE(replica_groups);

  EXPECT_THAT(
      xla::ConvertReplicaGroups(replica_groups, op),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("sub-axis pre_size * size overflows int64_t")));
}

TEST_F(AttributeExporterTest, ConvertOriginalValueNullAttr) {
  mlir::mhlo::OriginalValueAttr attr;
  std::optional<xla::OriginalValueProto> proto = ConvertOriginalValue(attr);
  EXPECT_FALSE(proto.has_value());
}

TEST_F(AttributeExporterTest, ConvertOriginalValueSyntheticCall) {
  mlir::mhlo::OriginalValueAttr attr = mlir::mhlo::OriginalValueAttr::get(
      context_.get(), /*is_synthetic_call=*/true,
      /*elements=*/llvm::ArrayRef<mlir::mhlo::OriginalValueElementAttr>());

  std::optional<xla::OriginalValueProto> proto = ConvertOriginalValue(attr);
  ASSERT_TRUE(proto.has_value());
  EXPECT_TRUE(proto->is_synthetic_call());
  EXPECT_EQ(proto->elements_size(), 0);
}

TEST_F(AttributeExporterTest, ConvertOriginalValueWithElements) {
  mlir::mhlo::OriginalArrayAttr array_attr = mlir::mhlo::OriginalArrayAttr::get(
      context_.get(), mlir::StringAttr::get(context_.get(), "inst1"),
      llvm::ArrayRef<int64_t>({1, 2}));

  mlir::mhlo::OriginalValueElementAttr el_attr1 =
      mlir::mhlo::OriginalValueElementAttr::get(
          context_.get(), llvm::ArrayRef<int64_t>({0}), array_attr);

  mlir::mhlo::OriginalValueElementAttr el_attr2 =
      mlir::mhlo::OriginalValueElementAttr::get(
          context_.get(), llvm::ArrayRef<int64_t>({1}), std::nullopt);

  mlir::mhlo::OriginalValueAttr attr = mlir::mhlo::OriginalValueAttr::get(
      context_.get(), /*is_synthetic_call=*/false,
      llvm::ArrayRef<mlir::mhlo::OriginalValueElementAttr>(
          {el_attr1, el_attr2}));

  std::optional<xla::OriginalValueProto> proto = ConvertOriginalValue(attr);
  ASSERT_TRUE(proto.has_value());
  EXPECT_FALSE(proto->is_synthetic_call());
  ASSERT_EQ(proto->elements_size(), 2);

  const auto& el1 = proto->elements(0);
  EXPECT_THAT(el1.shape_index(), ::testing::ElementsAre(0));
  ASSERT_TRUE(el1.has_original_array());
  EXPECT_EQ(el1.original_array().instruction_name(), "inst1");
  EXPECT_THAT(el1.original_array().shape_index(), ::testing::ElementsAre(1, 2));

  const auto& el2 = proto->elements(1);
  EXPECT_THAT(el2.shape_index(), ::testing::ElementsAre(1));
  EXPECT_FALSE(el2.has_original_array());
}

TEST_F(AttributeExporterTest, ConvertOriginalValueFromWhileOp) {
  constexpr absl::string_view mlir_source = R"mlir(
    module @test {
      func.func @main(%arg0: tensor<i32> {mhlo.original_value = #mhlo.original_value<false, [<[], <"a", []>>]>}, %arg1: tensor<i32>, %arg2: tensor<i32> {mhlo.original_value = #mhlo.original_value<false, [<[], <"c", []>>]>}) -> (tensor<i32>) {
        %c = stablehlo.constant {mhlo.original_value = #mhlo.original_value<false, [<[], <"c", []>>]>} dense<0> : tensor<i32>
        %0:2 = stablehlo.while(%iterArg = %c, %iterArg_0 = %arg0) : tensor<i32>, tensor<i32> attributes {mhlo.original_value = #mhlo.original_value<false, [<[0], <"while_0", [0]>>, <[1], <"while_1", [1]>>]>}
        cond {
          %total = stablehlo.add %arg1, %arg2 : tensor<i32>
          %1 = stablehlo.compare  LT, %iterArg, %total : (tensor<i32>, tensor<i32>) -> tensor<i1>
          stablehlo.return %1 : tensor<i1>
        } do {
          %1 = stablehlo.add %iterArg, %iterArg_0 : tensor<i32>
          stablehlo.return %1, %1: tensor<i32>, tensor<i32>
        }
        return %0#1 : tensor<i32>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       ParseMlirModule(mlir_source));

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ConvertMlirHloToHloModule(*module));

  xla::HloInstruction* while_instr = nullptr;
  for (xla::HloInstruction* instr :
       hlo_module->entry_computation()->instructions()) {
    if (instr->opcode() == xla::HloOpcode::kWhile) {
      while_instr = instr;
      break;
    }
  }
  ASSERT_THAT(while_instr, NotNull());

  std::shared_ptr<xla::OriginalValue> original_value =
      while_instr->original_value();
  ASSERT_THAT(original_value, NotNull());
  EXPECT_FALSE(original_value->is_synthetic_call());

  // Element 0: from "while_0"
  auto val0 = original_value->original_array({0});
  ASSERT_TRUE(val0.has_value());
  EXPECT_EQ(val0->instruction_name, "while_0");
  EXPECT_THAT(val0->shape_index, ::testing::ElementsAre(0));

  // Element 1: from "while_1"
  auto val1 = original_value->original_array({1});
  ASSERT_TRUE(val1.has_value());
  EXPECT_EQ(val1->instruction_name, "while_1");
  EXPECT_THAT(val1->shape_index, ::testing::ElementsAre(1));

  // Element 2: from %arg1 (has no original value, so empty placeholder)
  auto val2 = original_value->original_array({2});
  EXPECT_FALSE(val2.has_value());

  // Element 3: from %arg2 (has original value "c" with shape index empty)
  auto val3 = original_value->original_array({3});
  ASSERT_TRUE(val3.has_value());
  EXPECT_EQ(val3->instruction_name, "c");
  EXPECT_TRUE(val3->shape_index.empty());

  xla::HloVerifier verifier(/*layout_sensitive=*/false,
                            /*allow_mixed_precision=*/false);
  EXPECT_OK(verifier.Run(hlo_module.get()).status());
}

TEST_F(AttributeExporterTest, ProjectOriginalValueProtoSingleResult) {
  xla::OriginalValueProto proto;
  proto.set_is_synthetic_call(false);
  auto* el = proto.add_elements();
  el->add_shape_index(0);
  auto* array = el->mutable_original_array();
  array->set_instruction_name("a");
  array->add_shape_index(0);

  // When num_results <= 1, ProjectOriginalValueProto should return the original
  // value proto unchanged if index < num_results.
  std::optional<xla::OriginalValueProto> projected1 =
      ProjectOriginalValueProto(proto, /*index=*/0, /*num_results=*/1);
  ASSERT_TRUE(projected1.has_value());
  EXPECT_FALSE(projected1->is_synthetic_call());
  ASSERT_EQ(projected1->elements_size(), 1);
  EXPECT_THAT(projected1->elements(0).shape_index(), ::testing::ElementsAre(0));
  EXPECT_EQ(projected1->elements(0).original_array().instruction_name(), "a");

  // When index >= num_results, ProjectOriginalValueProto should return
  // std::nullopt.
  std::optional<xla::OriginalValueProto> projected_oob =
      ProjectOriginalValueProto(proto, /*index=*/1, /*num_results=*/1);
  EXPECT_FALSE(projected_oob.has_value());
}

TEST_F(AttributeExporterTest, ProjectOriginalValueProtoMultiResult) {
  xla::OriginalValueProto proto;
  proto.set_is_synthetic_call(false);

  // Element 1: index [0, 1] -> "a" index [0]
  auto* el1 = proto.add_elements();
  el1->add_shape_index(0);
  el1->add_shape_index(1);
  el1->mutable_original_array()->set_instruction_name("a");
  el1->mutable_original_array()->add_shape_index(0);

  // Element 2: index [1, 2] -> "b" index [1]
  auto* el2 = proto.add_elements();
  el2->add_shape_index(1);
  el2->add_shape_index(2);
  el2->mutable_original_array()->set_instruction_name("b");
  el2->mutable_original_array()->add_shape_index(1);

  // Project result index 0 of 2 results:
  std::optional<xla::OriginalValueProto> projected0 =
      ProjectOriginalValueProto(proto, /*index=*/0, /*num_results=*/2);
  ASSERT_TRUE(projected0.has_value());
  ASSERT_EQ(projected0->elements_size(), 1);
  EXPECT_THAT(projected0->elements(0).shape_index(), ::testing::ElementsAre(1));
  EXPECT_EQ(projected0->elements(0).original_array().instruction_name(), "a");

  // Project result index 1 of 2 results:
  std::optional<xla::OriginalValueProto> projected1 =
      ProjectOriginalValueProto(proto, /*index=*/1, /*num_results=*/2);
  ASSERT_TRUE(projected1.has_value());
  ASSERT_EQ(projected1->elements_size(), 1);
  EXPECT_THAT(projected1->elements(0).shape_index(), ::testing::ElementsAre(2));
  EXPECT_EQ(projected1->elements(0).original_array().instruction_name(), "b");

  // When index >= num_results, ProjectOriginalValueProto should return
  // std::nullopt.
  std::optional<xla::OriginalValueProto> projected_oob =
      ProjectOriginalValueProto(proto, /*index=*/2, /*num_results=*/2);
  EXPECT_FALSE(projected_oob.has_value());
}

TEST_F(AttributeExporterTest, ProjectOriginalValueProtoIndexOutOfBounds) {
  xla::OriginalValueProto proto;
  proto.set_is_synthetic_call(true);

  // When index >= num_results, ProjectOriginalValueProto should return
  // std::nullopt.
  std::optional<xla::OriginalValueProto> projected_oob =
      ProjectOriginalValueProto(proto, /*index=*/2, /*num_results=*/2);
  EXPECT_FALSE(projected_oob.has_value());
}

TEST_F(AttributeExporterTest, ProjectOriginalValueProtoNullOpt) {
  std::optional<xla::OriginalValueProto> projected =
      ProjectOriginalValueProto(std::nullopt, /*index=*/0, /*num_results=*/1);
  EXPECT_FALSE(projected.has_value());
}

TEST_F(AttributeExporterTest, ProjectOriginalValueProtoEmptyLeaf) {
  // Test case where the input only has an empty original value element, and its
  // shape index is empty.
  xla::OriginalValueProto empty_proto;
  empty_proto.set_is_synthetic_call(false);
  empty_proto.add_elements();

  std::optional<xla::OriginalValueProto> projected_empty =
      ProjectOriginalValueProto(empty_proto, /*index=*/0, /*num_results=*/1);
  ASSERT_TRUE(projected_empty.has_value());
  EXPECT_FALSE(projected_empty->is_synthetic_call());
  ASSERT_EQ(projected_empty->elements_size(), 1);
  EXPECT_TRUE(projected_empty->elements(0).shape_index().empty());
  EXPECT_FALSE(projected_empty->elements(0).has_original_array());
}

TEST_F(AttributeExporterTest,
       ExportsShardyFrontendAttrsWithMissingOrMalformedMeshAndSubAxes) {
  // Exact OpenXLA #39824 / #47343 reproducer: xla.sdy.sharding without module
  // xla.sdy.meshes exports cleanly with unsharded parameter and preserved attr.
  constexpr absl::string_view kIssue39824 = R"mlir(
    module @jit_matmul attributes {
      mhlo.cross_program_prefetches = [],
      mhlo.input_output_alias = [],
      mhlo.is_dynamic = false,
      mhlo.num_partitions = 2 : i32,
      mhlo.use_auto_spmd_partitioning = false
    } {
      func.func @main(
        %arg0: tensor<8x3xf64> {mhlo.frontend_attributes = {
          xla.sdy.sharding = "#sdy.sharding<@mesh, [{\22x\22}, {}]>"
        }},
        %arg1: tensor<f64>) -> tensor<8x3xf64> {
        %0 = stablehlo.dot_general %arg1, %arg0,
          contracting_dims = [] x [], precision = [DEFAULT, DEFAULT]
          : (tensor<f64>, tensor<8x3xf64>) -> tensor<8x3xf64>
        return %0 : tensor<8x3xf64>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> issue_mod,
                       ParseMlirModule(kIssue39824));
  HloProto hlo_proto;
  ASSERT_TRUE(ConvertMlirHloToHlo(*issue_mod, &hlo_proto,
                                  /*use_tuple_args=*/false,
                                  /*return_tuple=*/false)
                  .ok());
  ASSERT_OK_AND_ASSIGN(HloModuleConfig mod_config,
                       HloModule::CreateModuleConfigFromProto(
                           hlo_proto.hlo_module(), DebugOptions()));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hlo_mod,
      HloModule::CreateFromProto(hlo_proto.hlo_module(), mod_config));
  ASSERT_TRUE(HloVerifier(/*layout_sensitive=*/false,
                          /*allow_mixed_precision=*/false)
                  .Run(hlo_mod.get())
                  .ok());
  const HloInstruction* p0 =
      hlo_mod->entry_computation()->parameter_instruction(0);
  EXPECT_FALSE(p0->has_sharding());
  EXPECT_THAT(
      p0->get_frontend_attribute("xla.sdy.sharding"),
      Optional(absl::string_view("#sdy.sharding<@mesh, [{\"x\"}, {}]>")));

  // Engaged-null sdy_meshes (non-dict xla.sdy.meshes="42"), missing @mesh in
  // non-empty dict, non-MeshAttr entry, invalid C-escape, malformed text under
  // BaseScopedDiagnosticHandler, invalid sub-axes (incl. (1)2+(3)2 on size 12),
  // valid separated (1)2+(6)2 on size 12, size-1 axis, and rank-0 scalar.
  constexpr absl::string_view kEdgeShardings = R"mlir(
    module attributes {mhlo.frontend_attributes = {xla.sdy.meshes = "42"}} {
      func.func private @external_fn(tensor<8xf32>) -> tensor<8xf32>
      func.func @main(
        %a0: tensor<8xf32> {mhlo.frontend_attributes = {
          xla.sdy.sharding = "#sdy.sharding<@mesh, [{\"x\"}]>"}},
        %a1: tensor<8xf32> {mhlo.frontend_attributes = {
          xla.sdy.sharding = "\\xinvalid"}},
        %a2: tensor<8xf32> {mhlo.frontend_attributes = {
          xla.sdy.sharding = "#sdy.sharding<not_valid"}},
        %a3: tensor<12xf32> {mhlo.frontend_attributes = {
          xla.sdy.sharding = "#sdy.sharding<mesh<[\"x\"=12]>, [{\"x\":(1)2, \"x\":(3)2}]>"}},
        %a4: tensor<12xf32> {mhlo.frontend_attributes = {
          xla.sdy.sharding = "#sdy.sharding<mesh<[\"x\"=12]>, [{\"x\":(1)2, \"x\":(6)2}]>"}},
        %a5: tensor<8xf32> {mhlo.frontend_attributes = {
          xla.sdy.sharding = "#sdy.sharding<mesh<[\"x\"=1]>, [{\"x\"}]>"}},
        %a6: tensor<f32> {mhlo.frontend_attributes = {
          xla.sdy.sharding = "#sdy.sharding<mesh<[\"x\"=2]>, []>"}},
        %a7: tensor<8xf32> {mhlo.frontend_attributes = {
          xla.sdy.sharding = "#sdy.sharding<mesh<[\"a\"=4611686018427387904, \"b\"=4]>, [{\"a\"}]>"}},
        %a8: tensor<8xf32> {mhlo.frontend_attributes = {
          xla.sdy.sharding = "#sdy.sharding<mesh<[\"x\"=8]>, [{\"x\":(1)3}]>"}},
        %a9: tensor<8xf32> {mhlo.frontend_attributes = {
          xla.sdy.sharding = "#sdy.sharding<mesh<[\"x\"=4]>, [{\"x\", \"x\"}]>"}}
      ) -> (tensor<8xf32>, tensor<8xf32>, tensor<8xf32>) {
        %r0 = stablehlo.custom_call @xla.sdy.FuncResultSharding(%a0)
          : (tensor<8xf32>) -> tensor<8xf32>
        %r1 = stablehlo.custom_call @xla.sdy.FuncResultSharding(%a0) {
          mhlo.frontend_attributes = {
            xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, [{\"x\"}]>, <@mesh, [{}]>]>"
          }} : (tensor<8xf32>) -> tensor<8xf32>
        %r2 = stablehlo.custom_call @xla.sdy.FuncResultSharding(%a0) {
          mhlo.frontend_attributes = {
            xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, [{\"x\"}]>]>"
          }} : (tensor<8xf32>) -> tensor<8xf32>
        return %r0, %r1, %r2 : tensor<8xf32>, tensor<8xf32>, tensor<8xf32>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> edge_mod,
                       ParseMlirModule(kEdgeShardings));
  mlir::BaseScopedDiagnosticHandler diag(context_.get());
  std::optional<mlir::DictionaryAttr> engaged_null =
      xla::sdy::tryGetFrontendAttr<mlir::DictionaryAttr>(*edge_mod,
                                                         "xla.sdy.meshes");
  ASSERT_TRUE(engaged_null.has_value());
  ASSERT_FALSE(*engaged_null);
  auto non_mesh_dict = mlir::DictionaryAttr::get(
      context_.get(),
      {mlir::NamedAttribute(
          mlir::StringAttr::get(context_.get(), "mesh"),
          mlir::IntegerAttr::get(mlir::IntegerType::get(context_.get(), 64),
                                 42))});
  auto other_mesh_dict = mlir::cast<mlir::DictionaryAttr>(
      mlir::parseAttribute("{other = #sdy.mesh<[\"x\"=2]>}", context_.get()));
  mlir::func::FuncOp main = edge_mod->lookupSymbol<mlir::func::FuncOp>("main");
  mlir::func::FuncOp ext =
      edge_mod->lookupSymbol<mlir::func::FuncOp>("external_fn");
  ASSERT_TRUE(main && ext);

  // Null function, OOB indices, external and unterminated single-block FuncOps.
  EXPECT_EQ(ExtractShardyArgShardingFromFrontendAttrs(mlir::func::FuncOp(), 0,
                                                      std::nullopt),
            std::nullopt);
  EXPECT_EQ(ExtractShardyResultShardingFromFrontendAttrs(mlir::func::FuncOp(),
                                                         0, std::nullopt),
            std::nullopt);
  EXPECT_EQ(ExtractShardyArgShardingFromFrontendAttrs(main, -1, std::nullopt),
            std::nullopt);
  EXPECT_EQ(ExtractShardyArgShardingFromFrontendAttrs(main, 99, std::nullopt),
            std::nullopt);
  EXPECT_EQ(
      ExtractShardyResultShardingFromFrontendAttrs(main, -1, std::nullopt),
      std::nullopt);
  EXPECT_EQ(
      ExtractShardyResultShardingFromFrontendAttrs(main, 99, std::nullopt),
      std::nullopt);
  EXPECT_EQ(ExtractShardyResultShardingFromFrontendAttrs(ext, 0, std::nullopt),
            std::nullopt);
  ext.addEntryBlock();  // Single block with no terminator.
  EXPECT_EQ(ExtractShardyResultShardingFromFrontendAttrs(ext, 0, std::nullopt),
            std::nullopt);

  EXPECT_EQ(ExtractShardyArgShardingFromFrontendAttrs(main, 0, engaged_null),
            std::nullopt);
  EXPECT_EQ(ExtractShardyArgShardingFromFrontendAttrs(main, 0, non_mesh_dict),
            std::nullopt);
  EXPECT_EQ(ExtractShardyArgShardingFromFrontendAttrs(main, 0, other_mesh_dict),
            std::nullopt);
  for (int64_t bad_arg : {1, 2, 3, 7, 8, 9}) {
    EXPECT_EQ(
        ExtractShardyArgShardingFromFrontendAttrs(main, bad_arg, std::nullopt),
        std::nullopt)
        << bad_arg;
  }
  for (int64_t ok_arg : {4, 5, 6}) {
    EXPECT_TRUE(
        ExtractShardyArgShardingFromFrontendAttrs(main, ok_arg, std::nullopt)
            .has_value())
        << ok_arg;
  }
  for (int64_t bad_res : {0, 1, 2}) {
    EXPECT_EQ(ExtractShardyResultShardingFromFrontendAttrs(main, bad_res,
                                                           engaged_null),
              std::nullopt)
        << bad_res;
  }
  // Confirm silent parse did not leak diagnostics into outer handler.
  EXPECT_TRUE(diag.ConsumeStatus().ok());
}

TEST_F(AttributeExporterTest,
       RejectsNonMeshFrontendAttrsNullOpSymbolsAndEmptyStablehloMesh) {
  constexpr absl::string_view kBadFrontendMesh = R"mlir(
    module attributes {
      mhlo.frontend_attributes = {xla.sdy.meshes = "{mesh = 42}"}
    } {
      func.func @main(%arg0: tensor<f32>) -> tensor<f32> {
        %0 = "mhlo.all_reduce"(%arg0) <{
          replica_groups = #mhlo.replica_group_mesh_axes<
            mesh = @mesh, axes = [#mhlo.axis_ref<name = "x">]>
        }> ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          %s = mhlo.add %a, %b : tensor<f32>
          mhlo.return %s : tensor<f32>
        }) : (tensor<f32>) -> tensor<f32>
        return %0 : tensor<f32>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> bad_mod,
                       ParseMlirModule(kBadFrontendMesh));
  mlir::Operation* op = &bad_mod->lookupSymbol<mlir::func::FuncOp>("main")
                             .getBody()
                             .front()
                             .front();
  mlir::Attribute sym_rg = op->getAttr("replica_groups");
  EXPECT_THAT(ConvertReplicaGroups(sym_rg, op),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // op == nullptr rejects symbol ref instead of dereferencing null, while
  // accepting inlined SDY and StableHLO meshes.
  EXPECT_THAT(ConvertReplicaGroups(sym_rg, nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ConvertReplicaGroupsToV1(sym_rg, nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  mlir::Attribute inline_shlo = mlir::parseAttribute(
      "#stablehlo.replica_group_mesh_axes<mesh = #stablehlo.mesh<axes = "
      "[#stablehlo.mesh_axis<name = \"x\", size = 2>]>, axes = "
      "[#stablehlo.axis_ref<name = \"x\">]>",
      context_.get());
  ASSERT_TRUE(inline_shlo);
  ASSERT_OK_AND_ASSIGN(auto inline_groups,
                       ConvertReplicaGroupsToV1(inline_shlo, nullptr));
  EXPECT_EQ(inline_groups.size(), 1);
  auto inline_mhlo = mlir::mhlo::ReplicaGroupMeshAxesAttr::get(
      context_.get(),
      mlir::sdy::MeshAttr::get(context_.get(), {mlir::sdy::MeshAxisAttr::get(
                                                   context_.get(), "x", 2)}),
      mlir::ArrayAttr::get(context_.get(), {mlir::mhlo::AxisRefAttr::get(
                                               context_.get(), "x", nullptr)}));
  ASSERT_OK_AND_ASSIGN(auto inline_mhlo_groups,
                       ConvertReplicaGroupsToV1(inline_mhlo, nullptr));
  EXPECT_EQ(inline_mhlo_groups.size(), 1);

  // Empty/non-symbol StableHLO mesh attr must not grab 1-entry xla.sdy.meshes.
  constexpr absl::string_view kSingleEntry = R"mlir(
    module attributes {
      mhlo.frontend_attributes = {xla.sdy.meshes = "{only = #sdy.mesh<[\"x\"=2]>}"}
    } {
      func.func @main(%arg0: tensor<f32>) -> tensor<f32> {
        return %arg0 : tensor<f32>
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> single_mod,
                       ParseMlirModule(kSingleEntry));
  mlir::Operation* ret = &single_mod->lookupSymbol<mlir::func::FuncOp>("main")
                              .getBody()
                              .front()
                              .front();
  auto empty_sym_rg = mlir::stablehlo::ReplicaGroupMeshAxesAttr::get(
      context_.get(), mlir::FlatSymbolRefAttr::get(context_.get(), ""),
      mlir::ArrayAttr::get(context_.get(), {}));
  auto empty_str_rg = mlir::mhlo::ReplicaGroupMeshAxesAttr::get(
      context_.get(), mlir::StringAttr::get(context_.get(), ""),
      mlir::ArrayAttr::get(context_.get(), {}));
  auto int_mesh_rg = mlir::mhlo::ReplicaGroupMeshAxesAttr::get(
      context_.get(),
      mlir::IntegerAttr::get(mlir::IntegerType::get(context_.get(), 64), 7),
      mlir::ArrayAttr::get(context_.get(), {}));
  EXPECT_THAT(ConvertReplicaGroups(empty_sym_rg, ret),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ConvertReplicaGroups(empty_str_rg, ret),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ConvertReplicaGroups(int_mesh_rg, ret),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(AttributeExporterTest,
       ValidatesMeshOverflowDeviceIdsSubAxesAndEmptyAxesMeshes) {
  auto make_shlo_rg = [&](absl::string_view mesh_txt,
                          absl::string_view axes_txt) {
    return mlir::parseAttribute(
        std::string("#stablehlo.replica_group_mesh_axes<mesh = ") +
            std::string(mesh_txt) + ", axes = " + std::string(axes_txt) + ">",
        context_.get());
  };

  // Axis-product int64 overflow on SDY mesh (0 UBSan overflow).
  auto sdy_overflow_mesh = mlir::sdy::MeshAttr::get(
      context_.get(),
      {mlir::sdy::MeshAxisAttr::get(context_.get(), "a", 4611686018427387904LL),
       mlir::sdy::MeshAxisAttr::get(context_.get(), "b", 4)});
  auto mhlo_overflow = mlir::mhlo::ReplicaGroupMeshAxesAttr::get(
      context_.get(), sdy_overflow_mesh,
      mlir::ArrayAttr::get(context_.get(), {}));
  EXPECT_THAT(ConvertReplicaGroups(mhlo_overflow, nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Non-positive/duplicate/null axes, i32/ui64/rank-2/empty/mismatched/non-perm
  // device_ids, non-AxisRefAttr element, and invalid sub-axes.
  EXPECT_THAT(
      ConvertReplicaGroups(
          mlir::mhlo::ReplicaGroupMeshAxesAttr::get(
              context_.get(),
              mlir::sdy::MeshAttr::get(
                  context_.get(),
                  {mlir::sdy::MeshAxisAttr::get(context_.get(), "x", 8)}),
              mlir::ArrayAttr::get(
                  context_.get(),
                  {mlir::IntegerAttr::get(
                      mlir::IntegerType::get(context_.get(), 64), 42)})),
          nullptr),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ConvertReplicaGroups(
                  mlir::mhlo::ReplicaGroupMeshAxesAttr::get(
                      context_.get(), mlir::Attribute(), mlir::ArrayAttr()),
                  nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      ConvertReplicaGroups(
          mlir::mhlo::ReplicaGroupMeshAxesAttr::get(
              context_.get(), mlir::sdy::MeshAttr::get(context_.get(), {}),
              mlir::ArrayAttr()),
          nullptr),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      ConvertReplicaGroups(
          mlir::mhlo::ReplicaGroupMeshAxesAttr::get(
              context_.get(),
              mlir::stablehlo::MeshAttr::get(
                  context_.get(), {mlir::stablehlo::MeshAxisAttr()}, nullptr),
              mlir::ArrayAttr::get(context_.get(), {})),
          nullptr),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ConvertReplicaGroups(
                  make_shlo_rg("#stablehlo.mesh<axes = ["
                               "#stablehlo.mesh_axis<name = \"x\", size = 0>]>",
                               "[]"),
                  nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument));
  for (const auto& [mesh, axes] :
       std::vector<std::pair<absl::string_view, absl::string_view>>{
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = -2>]>",
            "[]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 2>, #stablehlo.mesh_axis<name = \"x\", size = 2>]>",
            "[]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 2>], device_ids = dense<[0, 1]> : tensor<2xi32>>",
            "[]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 2>], device_ids = dense<[0, 1]> : tensor<2xui64>>",
            "[]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 2>], device_ids = dense<[[0, 1]]> : tensor<1x2xi64>>",
            "[]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 2>], device_ids = dense<[]> : tensor<0xi64>>",
            "[]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 2>], device_ids = dense<[0, 1, 2]> : tensor<3xi64>>",
            "[]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 2>], device_ids = dense<[0, 0]> : tensor<2xi64>>",
            "[]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 8>]>",
            "[#stablehlo.axis_ref<name = \"x\", sub_axis_info = (1)3>]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 8>]>",
            "[#stablehlo.axis_ref<name = \"x\", sub_axis_info = (1)8>]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 8>]>",
            "[#stablehlo.axis_ref<name = \"x\">, "
            "#stablehlo.axis_ref<name = \"x\">]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 8>]>",
            "[#stablehlo.axis_ref<name = \"x\", sub_axis_info = (1)4>, "
            "#stablehlo.axis_ref<name = \"x\", sub_axis_info = (2)2>]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 12>]>",
            "[#stablehlo.axis_ref<name = \"x\", sub_axis_info = (1)2>, "
            "#stablehlo.axis_ref<name = \"x\", sub_axis_info = (3)2>]"},
           {"#stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = \"x\", "
            "size = 8>]>",
            "[#stablehlo.axis_ref<name = \"x\", sub_axis_info = (1)2>, "
            "#stablehlo.axis_ref<name = \"x\", sub_axis_info = (2)2>]"},
       }) {
    mlir::Attribute bad_rg = make_shlo_rg(mesh, axes);
    ASSERT_TRUE(bad_rg) << mesh << " / " << axes;
    EXPECT_THAT(ConvertReplicaGroups(bad_rg, nullptr),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << mesh << " / " << axes;
  }

  // Explicit iota device_ids=[0,1,2,3] routes through IotaTileAssignment.
  ASSERT_OK_AND_ASSIGN(
      auto iota_dl,
      ConvertReplicaGroups(
          make_shlo_rg("#stablehlo.mesh<axes = ["
                       "#stablehlo.mesh_axis<name = \"a\", size = 2>, "
                       "#stablehlo.mesh_axis<name = \"b\", size = 2>], "
                       "device_ids = dense<[0, 1, 2, 3]> : tensor<4xi64>>",
                       "[#stablehlo.axis_ref<name = \"a\">]"),
          nullptr));
  EXPECT_EQ(iota_dl->ToString(), "mesh['a'=2,'b'=2] {'a'}");

  // Empty-axes meshes: <[]> and <[], device_ids=[]> export to mesh[] {} (not
  // single_device[device_id=0] {}); single non-negative device_ids=[0]/[3]
  // export to single_device; multi-element or negative device_ids error.
  auto make_empty_shlo_rg = [&](mlir::DenseIntElementsAttr dev_ids) {
    return mlir::Attribute(mlir::stablehlo::ReplicaGroupMeshAxesAttr::get(
        context_.get(),
        mlir::stablehlo::MeshAttr::get(context_.get(), {}, dev_ids),
        mlir::ArrayAttr::get(context_.get(), {})));
  };
  auto make_i64_1d = [&](llvm::ArrayRef<int64_t> vals) {
    return mlir::DenseIntElementsAttr::get(
        mlir::RankedTensorType::get({static_cast<int64_t>(vals.size())},
                                    mlir::IntegerType::get(context_.get(), 64)),
        vals);
  };
  for (mlir::Attribute empty_attr : {
           mlir::Attribute(mlir::mhlo::ReplicaGroupMeshAxesAttr::get(
               context_.get(), mlir::sdy::MeshAttr::get(context_.get(), {}),
               mlir::ArrayAttr::get(context_.get(), {}))),
           make_empty_shlo_rg(nullptr),
           make_empty_shlo_rg(make_i64_1d({})),
       }) {
    ASSERT_OK_AND_ASSIGN(auto dl, ConvertReplicaGroups(empty_attr, nullptr));
    EXPECT_EQ(dl->ToString(), "mesh[] {}");
    EXPECT_TRUE(dl->replica_groups().empty());
  }
  ASSERT_OK_AND_ASSIGN(
      auto sd0,
      ConvertReplicaGroups(make_empty_shlo_rg(make_i64_1d({0})), nullptr));
  EXPECT_EQ(sd0->ToString(), "single_device[device_id=0] {}");
  ASSERT_OK_AND_ASSIGN(
      auto sd3,
      ConvertReplicaGroups(make_empty_shlo_rg(make_i64_1d({3})), nullptr));
  EXPECT_EQ(sd3->ToString(), "single_device[device_id=3] {}");
  ASSERT_OK_AND_ASSIGN(
      auto sdy_sd3,
      ConvertReplicaGroups(
          mlir::mhlo::ReplicaGroupMeshAxesAttr::get(
              context_.get(), mlir::sdy::MeshAttr::get(context_.get(), {}, {3}),
              mlir::ArrayAttr::get(context_.get(), {})),
          nullptr));
  EXPECT_EQ(sdy_sd3->ToString(), "single_device[device_id=3] {}");
  const std::vector<std::vector<int64_t>> kBadEmptyDeviceIds = {
      {0, 1}, {2, 3}, {-1}};
  for (const std::vector<int64_t>& bad_empty : kBadEmptyDeviceIds) {
    EXPECT_THAT(ConvertReplicaGroups(make_empty_shlo_rg(make_i64_1d(bad_empty)),
                                     nullptr),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST_F(AttributeExporterTest,
       ValidatesExtractXlaShapeOnMalformedZeroResultAndNestedInvalidTypes) {
  constexpr absl::string_view kOps = R"mlir(
    module {
      func.func private @nested_idx() -> tuple<tensor<f32>, tensor<1xindex>>
      func.func @main(%a: tensor<f32>) {
        %bad = stablehlo.add %a, %a {xla_shape = "not_a_shape"} : tensor<f32>
        %nest = call @nested_idx() : () -> tuple<tensor<f32>, tensor<1xindex>>
        %empty = mhlo.tuple : tuple<>
        %tok_op = "stablehlo.create_token"() : () -> !stablehlo.token
        return
      }
    }
  )mlir";
  ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                       ParseMlirModule(kOps));
  auto it = module->lookupSymbol<mlir::func::FuncOp>("main")
                .getBody()
                .front()
                .begin();
  mlir::Operation* bad_op = &*it++;
  mlir::Operation* nest_op = &*it++;
  mlir::Operation* empty_op = &*it++;
  mlir::Operation* tok_op = &*it++;
  mlir::Operation* zero_res_op = &*it;

  {
    mlir::BaseScopedDiagnosticHandler diag(context_.get());
    EXPECT_TRUE(mlir::failed(ExtractXlaShape(bad_op)));
    EXPECT_FALSE(diag.ConsumeStatus().ok());
  }
  {
    mlir::BaseScopedDiagnosticHandler diag(context_.get());
    EXPECT_TRUE(mlir::failed(ExtractXlaShape(nest_op)));
    EXPECT_THAT(diag.ConsumeStatus().message(),
                HasSubstr("result #0 type is not supported"));
  }
  auto empty_shape = ExtractXlaShape(empty_op);
  ASSERT_TRUE(mlir::succeeded(empty_shape));
  EXPECT_TRUE(empty_shape->IsTuple() && empty_shape->tuple_shapes().empty());
  auto tok_shape = ExtractXlaShape(tok_op);
  ASSERT_TRUE(mlir::succeeded(tok_shape));
  EXPECT_TRUE(tok_shape->IsToken());
  auto zero_shape = ExtractXlaShape(zero_res_op);
  ASSERT_TRUE(mlir::succeeded(zero_shape));
  EXPECT_TRUE(zero_shape->IsTuple() && zero_shape->tuple_shapes().empty());
}

TEST_F(AttributeExporterTest,
       ValidatesDenseReplicaGroupsNx2AttributesAndInputOutputAliases) {
  auto parse_dense = [&](absl::string_view s) {
    return mlir::cast<mlir::DenseIntElementsAttr>(
        mlir::parseAttribute(s, context_.get()));
  };

  // Null, negative < -1, non-trailing -1 padding, and unsigned > INT64_MAX.
  EXPECT_FALSE(ConvertReplicaGroups(mlir::DenseIntElementsAttr()).ok());
  for (absl::string_view bad : {
           "dense<[[0, -2]]> : tensor<1x2xi64>",
           "dense<[[0, -1, 1]]> : tensor<1x3xi64>",
           "dense<[[-1, 0]]> : tensor<1x2xi64>",
           "dense<[[0, -2]]> : tensor<1x2xsi64>",
           "dense<[[18446744073709551615]]> : tensor<1x1xui64>",
           "dense<[[9223372036854775808]]> : tensor<1x1xui64>",
       }) {
    EXPECT_THAT(ConvertReplicaGroups(parse_dense(bad)),
                StatusIs(absl::StatusCode::kInvalidArgument))
        << bad;
  }
  // Valid trailing -1 padding on i64 and si64, empty 0x0, and valid ui64.
  ASSERT_OK_AND_ASSIGN(
      auto padded,
      ConvertReplicaGroups(parse_dense(
          "dense<[[0, 2, 4, -1], [1, 3, 5, 6]]> : tensor<2x4xi64>")));
  ASSERT_EQ(padded.size(), 2);
  EXPECT_THAT(padded[0].replica_ids(), ::testing::ElementsAre(0, 2, 4));
  EXPECT_THAT(padded[1].replica_ids(), ::testing::ElementsAre(1, 3, 5, 6));
  ASSERT_OK_AND_ASSIGN(
      auto si64_ok,
      ConvertReplicaGroups(parse_dense("dense<[[0, -1]]> : tensor<1x2xsi64>")));
  ASSERT_EQ(si64_ok.size(), 1);
  EXPECT_THAT(si64_ok[0].replica_ids(), ::testing::ElementsAre(0));
  ASSERT_OK_AND_ASSIGN(
      auto ui64_ok,
      ConvertReplicaGroups(parse_dense("dense<[[0, 1]]> : tensor<1x2xui64>")));
  ASSERT_EQ(ui64_ok.size(), 1);
  EXPECT_THAT(ui64_ok[0].replica_ids(), ::testing::ElementsAre(0, 1));
  ASSERT_OK_AND_ASSIGN(
      auto empty_rg,
      ConvertReplicaGroups(mlir::DenseIntElementsAttr::get(
          mlir::RankedTensorType::get(
              {0, 0}, mlir::IntegerType::get(context_.get(), 64)),
          llvm::ArrayRef<int64_t>{})));
  EXPECT_TRUE(empty_rg.empty());

  // ConvertNx2Attribute: null and non-signless-i64 rejected, signless i64 OK.
  EXPECT_FALSE(ConvertNx2Attribute(mlir::DenseIntElementsAttr()).ok());
  for (absl::string_view bad_nx2 : {
           "dense<[[0, 1]]> : tensor<1x2xi32>",
           "dense<[[0, 1]]> : tensor<1x2xui64>",
           "dense<[[0, 1]]> : tensor<1x2xsi64>",
       }) {
    EXPECT_FALSE(ConvertNx2Attribute(parse_dense(bad_nx2)).ok()) << bad_nx2;
  }
  ASSERT_OK_AND_ASSIGN(
      auto ok_nx2,
      ConvertNx2Attribute(parse_dense("dense<[[-1, 2]]> : tensor<1x2xi64>")));
  EXPECT_THAT(ok_nx2,
              ::testing::ElementsAre(std::pair<int64_t, int64_t>{-1, 2}));

  // ConvertInputOutputAlias: malformed dicts and i128/ui64/si64 rejected.
  for (absl::string_view bad_alias : {
           "[{}]",
           "[42]",
           "[{alias = {}, output_index = array<i64: 0>}]",
           "[{alias = {kind = \"must_alias\", parameter_index = array<i64: 0>, "
           "parameter_number = 0 : i128}, output_index = array<i64: 0>}]",
           "[{alias = {kind = \"must_alias\", parameter_index = array<i64: 0>, "
           "parameter_number = 0 : ui64}, output_index = array<i64: 0>}]",
           "[{alias = {kind = \"must_alias\", parameter_index = array<i64: 0>, "
           "parameter_number = 0 : si64}, output_index = array<i64: 0>}]",
       }) {
    auto arr = mlir::cast<mlir::ArrayAttr>(
        mlir::parseAttribute(bad_alias, context_.get()));
    EXPECT_EQ(ConvertInputOutputAlias(arr.getValue()), std::nullopt)
        << bad_alias;
  }
  auto ok_alias = mlir::cast<mlir::ArrayAttr>(mlir::parseAttribute(
      "[{alias = {kind = \"must_alias\", parameter_index = array<i64: 1>, "
      "parameter_number = 2 : i64}, output_index = array<i64: 0>}]",
      context_.get()));
  ASSERT_TRUE(ConvertInputOutputAlias(ok_alias.getValue()).has_value());
}

}  // namespace
}  // namespace xla
