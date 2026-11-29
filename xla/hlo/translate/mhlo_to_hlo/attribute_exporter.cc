/* Copyright 2020 The OpenXLA Authors.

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

#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/LogicalResult.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "stablehlo/dialect/Base.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/array.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/translate/hlo_to_mhlo/hlo_utils.h"
#include "xla/hlo/translate/mhlo_to_hlo/type_to_shape.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/mlir_hlo/utils/unregistered_attributes.h"
#include "xla/overflow_util.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/shardy/stablehlo_round_trip/export_shardings.h"
#include "xla/service/spmd/shardy/utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::mlir::sdy::MeshAttr;

template <typename AttrTy>
AttrTy TryParseFrontendAttr(mlir::DictionaryAttr dict_attr,
                            llvm::StringRef attr_name) {
  auto str_attr =
      dict_attr
          ? mlir::dyn_cast_or_null<mlir::StringAttr>(dict_attr.get(attr_name))
          : nullptr;
  std::string unescaped;
  std::string error;
  if (!str_attr ||
      !absl::CUnescape(absl::string_view(str_attr.getValue().data(),
                                         str_attr.getValue().size()),
                       &unescaped, &error)) {
    return nullptr;
  }
  mlir::ScopedDiagnosticHandler silent(
      str_attr.getContext(), [](mlir::Diagnostic&) { return mlir::success(); });
  return mlir::dyn_cast_or_null<AttrTy>(
      mlir::parseAttribute(unescaped, str_attr.getContext()));
}

MeshAttr getSdyMeshAttr(mlir::sdy::TensorShardingAttr sharding,
                        std::optional<mlir::DictionaryAttr> sdy_meshes) {
  mlir::Attribute mesh_or_ref = sharding ? sharding.getMeshOrRef() : nullptr;
  if (auto mesh = mlir::dyn_cast_or_null<MeshAttr>(mesh_or_ref)) {
    return mesh;
  }
  if (sdy_meshes.has_value() && *sdy_meshes) {
    if (auto ref =
            mlir::dyn_cast_or_null<mlir::FlatSymbolRefAttr>(mesh_or_ref)) {
      return mlir::dyn_cast_or_null<MeshAttr>(sdy_meshes->get(ref.getValue()));
    }
  }
  return nullptr;
}

// Looks up a mesh in the module's frontend attributes.
absl::StatusOr<mlir::sdy::MeshAttr> FindMeshInFrontendAttributes(
    mlir::ModuleOp module_op, absl::string_view failed_lookup_name) {
  auto parsed_dict = TryParseFrontendAttr<mlir::DictionaryAttr>(
      module_op->getAttrOfType<mlir::DictionaryAttr>(
          "mhlo.frontend_attributes"),
      "xla.sdy.meshes");
  if (!parsed_dict) {
    return InvalidArgument("Could not find mesh symbol: %s",
                           failed_lookup_name);
  }
  mlir::sdy::MeshAttr mesh_attr;
  if (auto mesh_val = parsed_dict.get(llvm::StringRef(
          failed_lookup_name.data(), failed_lookup_name.size()))) {
    mesh_attr = mlir::dyn_cast<mlir::sdy::MeshAttr>(mesh_val);
  } else if (parsed_dict.size() == 1) {
    mesh_attr =
        mlir::dyn_cast<mlir::sdy::MeshAttr>(parsed_dict.begin()->getValue());
  }
  if (!mesh_attr) {
    return InvalidArgument("Could not find mesh symbol: %s",
                           failed_lookup_name);
  }
  return mesh_attr;
}

std::string ExtractMeshSymbolName(mlir::Attribute mesh_ref) {
  if (auto flat = mlir::dyn_cast_or_null<mlir::FlatSymbolRefAttr>(mesh_ref)) {
    return flat.getValue().str();
  }
  if (auto str = mlir::dyn_cast_or_null<mlir::StringAttr>(mesh_ref)) {
    return str.getValue().str();
  }
  return "";
}

// Finds the SDY mesh attribute referenced by the MHLO attribute.
absl::StatusOr<mlir::sdy::MeshAttr> FindSdyMeshAttribute(
    mlir::mhlo::ReplicaGroupMeshAxesAttr attr, mlir::Operation* op) {
  mlir::Attribute mesh_ref = attr ? attr.getMesh() : nullptr;
  if (auto inline_mesh =
          mlir::dyn_cast_or_null<mlir::sdy::MeshAttr>(mesh_ref)) {
    return inline_mesh;
  }
  std::string mesh_name = ExtractMeshSymbolName(mesh_ref);
  if (mesh_name.empty()) {
    return InvalidArgument("Expected mesh symbol or inlined mesh attribute");
  }
  if (op == nullptr) {
    return InvalidArgument("Could not find mesh symbol: %s", mesh_name);
  }
  if (auto mesh_op =
          mlir::SymbolTable::lookupNearestSymbolFrom<mlir::sdy::MeshOp>(
              op, mlir::StringAttr::get(op->getContext(), mesh_name))) {
    return mesh_op.getMesh();
  }
  auto module_op = op->getParentOfType<mlir::ModuleOp>();
  if (!module_op) {
    return InvalidArgument("Could not find mesh symbol: %s", mesh_name);
  }
  return FindMeshInFrontendAttributes(module_op, mesh_name);
}

mlir::stablehlo::MeshAttr ConvertSdyMeshToStablehloMesh(
    mlir::sdy::MeshAttr sdy_mesh, mlir::MLIRContext* context) {
  llvm::SmallVector<mlir::stablehlo::MeshAxisAttr> stablehloAxes;
  for (auto axis : sdy_mesh.getAxes()) {
    stablehloAxes.push_back(mlir::stablehlo::MeshAxisAttr::get(
        context, axis.getName(), axis.getSize()));
  }
  mlir::DenseIntElementsAttr device_ids;
  if (!sdy_mesh.getDeviceIds().empty()) {
    auto i64_type = mlir::IntegerType::get(context, 64);
    auto tensor_type = mlir::RankedTensorType::get(
        {static_cast<int64_t>(sdy_mesh.getDeviceIds().size())}, i64_type);
    device_ids = mlir::DenseIntElementsAttr::get(
        tensor_type, llvm::ArrayRef<int64_t>(sdy_mesh.getDeviceIds().begin(),
                                             sdy_mesh.getDeviceIds().end()));
  }
  return mlir::stablehlo::MeshAttr::get(context, stablehloAxes, device_ids);
}

// Finds the StableHLO mesh attribute referenced by the StableHLO attribute.
absl::StatusOr<mlir::stablehlo::MeshAttr> FindStablehloMeshAttribute(
    mlir::stablehlo::ReplicaGroupMeshAxesAttr attr, mlir::Operation* op) {
  mlir::Attribute mesh_ref = attr ? attr.getMesh() : nullptr;
  if (auto inline_mesh =
          mlir::dyn_cast_or_null<mlir::stablehlo::MeshAttr>(mesh_ref)) {
    return inline_mesh;
  }
  std::string mesh_name = ExtractMeshSymbolName(mesh_ref);
  if (mesh_name.empty() || op == nullptr) {
    return InvalidArgument("Expected mesh symbol or inlined mesh attribute");
  }
  if (auto mesh_op =
          mlir::SymbolTable::lookupNearestSymbolFrom<mlir::sdy::MeshOp>(
              op, mlir::StringAttr::get(op->getContext(), mesh_name))) {
    return ConvertSdyMeshToStablehloMesh(mesh_op.getMesh(), op->getContext());
  }
  if (auto module_op = op->getParentOfType<mlir::ModuleOp>()) {
    auto sdy_mesh_or = FindMeshInFrontendAttributes(module_op, mesh_name);
    if (sdy_mesh_or.ok()) {
      return ConvertSdyMeshToStablehloMesh(*sdy_mesh_or, op->getContext());
    }
  }
  return InvalidArgument("Expected mesh symbol or inlined mesh attribute");
}

struct MeshInfo {
  std::vector<std::string> axes_names;
  std::vector<int64_t> axes_sizes;
  std::vector<int64_t> device_ids;
  bool has_device_ids = false;
};

MeshInfo ExtractSdyMeshInfo(mlir::sdy::MeshAttr mesh_attr) {
  MeshInfo info;
  info.axes_names.reserve(mesh_attr.getAxes().size());
  info.axes_sizes.reserve(mesh_attr.getAxes().size());
  for (auto axis : mesh_attr.getAxes()) {
    info.axes_names.push_back(axis.getName().str());
    info.axes_sizes.push_back(axis.getSize());
  }
  if (!mesh_attr.getDeviceIds().empty()) {
    info.has_device_ids = true;
    info.device_ids.assign(mesh_attr.getDeviceIds().begin(),
                           mesh_attr.getDeviceIds().end());
  }
  return info;
}

absl::StatusOr<MeshInfo> ExtractStablehloMeshInfo(
    mlir::stablehlo::MeshAttr stablehlo_mesh_attr) {
  MeshInfo info;
  info.axes_names.reserve(stablehlo_mesh_attr.getAxes().size());
  info.axes_sizes.reserve(stablehlo_mesh_attr.getAxes().size());
  for (auto axis_attr : stablehlo_mesh_attr.getAxes()) {
    auto axis =
        mlir::dyn_cast_or_null<mlir::stablehlo::MeshAxisAttr>(axis_attr);
    if (!axis) {
      return InvalidArgument("Expected MeshAxisAttr in mesh axes");
    }
    info.axes_names.push_back(axis.getName().str());
    info.axes_sizes.push_back(axis.getSize());
  }
  if (mlir::DenseIntElementsAttr ids = stablehlo_mesh_attr.getDeviceIds()) {
    auto type = mlir::dyn_cast<mlir::RankedTensorType>(ids.getType());
    if (!type || !type.hasStaticShape() || type.getRank() != 1 ||
        !type.getElementType().isSignlessInteger(64)) {
      return InvalidArgument("Expected rank-1 signless i64 mesh device_ids");
    }
    info.has_device_ids = true;
    info.device_ids.assign(ids.getValues<int64_t>().begin(),
                           ids.getValues<int64_t>().end());
  }
  return info;
}

absl::StatusOr<xla::Mesh> BuildXlaMesh(const MeshInfo& info) {
  if (info.axes_names.empty()) {
    if (!info.has_device_ids || info.device_ids.empty()) {
      return xla::Mesh();
    }
    if (info.device_ids.size() == 1 && info.device_ids[0] >= 0) {
      return xla::Mesh(info.device_ids[0]);
    }
    return InvalidArgument("Invalid device_ids for empty-axes mesh");
  }
  int64_t total_size = 1;
  std::vector<absl::string_view> axes_names_sv;
  axes_names_sv.reserve(info.axes_names.size());
  for (int64_t i = 0; i < static_cast<int64_t>(info.axes_sizes.size()); ++i) {
    auto [product, overflow] =
        OverflowSafeMultiply(total_size, info.axes_sizes[i]);
    if (info.axes_sizes[i] <= 0 || overflow) {
      return InvalidArgument("Invalid or overflowing mesh axis size");
    }
    total_size = product;
    axes_names_sv.push_back(info.axes_names[i]);
  }
  bool is_iota = true;
  if (info.has_device_ids) {
    if (static_cast<int64_t>(info.device_ids.size()) != total_size) {
      return InvalidArgument("Mesh device_ids count does not match axes");
    }
    for (int64_t i = 0; i < total_size; ++i) {
      if (info.device_ids[i] != i) {
        is_iota = false;
        break;
      }
    }
  }
  if (is_iota) {
    ABSL_ASSIGN_OR_RETURN(IotaTileAssignment iota,
                          IotaTileAssignment::TryCreate(info.axes_sizes));
    return xla::Mesh::TryCreate(TileAssignment(std::move(iota)), axes_names_sv);
  }
  auto device_assignment =
      std::make_shared<xla::Array<int64_t>>(info.axes_sizes);
  device_assignment->SetValues(info.device_ids);
  return xla::Mesh::TryCreate(TileAssignment(std::move(device_assignment)),
                              axes_names_sv);
}

template <typename AxisRefAttrTy>
absl::StatusOr<xla::AxisRef> ConvertAxisRef(
    AxisRefAttrTy axis_ref, const std::vector<std::string>& axes_names) {
  absl::string_view name(axis_ref.getName().data(), axis_ref.getName().size());
  auto it = absl::c_find(axes_names, name);
  if (it == axes_names.end()) {
    return InvalidArgument("Unknown axis %s", name);
  }
  int64_t index = std::distance(axes_names.begin(), it);
  if (auto sub = axis_ref.getSubAxisInfo()) {
    ABSL_RETURN_IF_ERROR(
        xla::AxisRef::ValidateSubAxis(sub.getPreSize(), sub.getSize()));
    return xla::AxisRef(index, {sub.getPreSize(), sub.getSize()});
  }
  return xla::AxisRef(index);
}

std::optional<OpSharding> CreateOpShardingFromSdySharding(
    mlir::sdy::TensorShardingAttr sdy_sharding,
    std::optional<mlir::DictionaryAttr> sdy_meshes) {
  MeshAttr mesh = getSdyMeshAttr(sdy_sharding, sdy_meshes);
  if (!mesh) {
    return std::nullopt;
  }
  MeshInfo info = ExtractSdyMeshInfo(mesh);
  absl::StatusOr<xla::Mesh> xla_mesh = BuildXlaMesh(info);
  if (!xla_mesh.ok()) {
    return std::nullopt;
  }
  std::vector<xla::AxisRef> all_axes;
  auto add_axes = [&](llvm::ArrayRef<mlir::sdy::AxisRefAttr> axes) {
    for (mlir::sdy::AxisRefAttr axis : axes) {
      if (!axis) {
        return false;
      }
      absl::StatusOr<xla::AxisRef> ref = ConvertAxisRef(axis, info.axes_names);
      if (!ref.ok()) {
        return false;
      }
      all_axes.push_back(*ref);
    }
    return true;
  };
  for (mlir::sdy::DimensionShardingAttr dim : sdy_sharding.getDimShardings()) {
    if (!add_axes(dim.getAxes())) {
      return std::nullopt;
    }
  }
  if (!add_axes(sdy_sharding.getReplicatedAxes()) ||
      !add_axes(sdy_sharding.getUnreducedAxes()) ||
      !xla::ValidateSpanOfAxes(all_axes, *xla_mesh,
                               /*allow_mergeable_neighbors=*/true)
           .ok()) {
    return std::nullopt;
  }
  return xla::sdy::convertToHloSharding(
             sdy_sharding,
             [mesh](mlir::sdy::TensorShardingAttr) { return mesh; })
      .ToProto();
}

// Builds a list of AxisRefs from a ReplicaGroupMeshAxesAttr.
template <typename AttrTy, typename AxisRefAttrTy>
absl::StatusOr<std::vector<xla::AxisRef>> BuildAxisRefs(
    AttrTy attr, const std::vector<std::string>& axes_names) {
  if (!attr || !attr.getAxes()) {
    return InvalidArgument("Missing axes in replica_group_mesh_axes");
  }
  std::vector<xla::AxisRef> group_axes;
  for (mlir::Attribute axis_ref_attr : attr.getAxes()) {
    auto axis_ref = mlir::dyn_cast_or_null<AxisRefAttrTy>(axis_ref_attr);
    if (!axis_ref) {
      return InvalidArgument("Expected AxisRefAttr in replica_group_mesh_axes");
    }
    ABSL_ASSIGN_OR_RETURN(xla::AxisRef converted,
                          ConvertAxisRef(axis_ref, axes_names));
    group_axes.push_back(converted);
  }
  return group_axes;
}

// Converts an MHLO mesh axes replica group attribute to XLA.
absl::StatusOr<std::unique_ptr<xla::CollectiveDeviceListBase>>
ConvertMhloMeshAxes(mlir::mhlo::ReplicaGroupMeshAxesAttr attr,
                    mlir::Operation* op) {
  ABSL_ASSIGN_OR_RETURN(auto mesh_attr, FindSdyMeshAttribute(attr, op));
  MeshInfo info = ExtractSdyMeshInfo(mesh_attr);
  ABSL_ASSIGN_OR_RETURN(xla::Mesh xla_mesh, BuildXlaMesh(info));
  ABSL_ASSIGN_OR_RETURN(
      auto group_axes,
      (BuildAxisRefs<mlir::mhlo::ReplicaGroupMeshAxesAttr,
                     mlir::mhlo::AxisRefAttr>(attr, info.axes_names)));
  ABSL_ASSIGN_OR_RETURN(xla::MeshAxesReplicaGroupList list,
                        xla::MeshAxesReplicaGroupList::TryCreate(
                            std::move(xla_mesh), std::move(group_axes)));
  return std::make_unique<xla::MeshAxesReplicaGroupList>(std::move(list));
}

// Converts a StableHLO mesh axes replica group attribute to XLA.
absl::StatusOr<std::unique_ptr<xla::CollectiveDeviceListBase>>
ConvertStablehloMeshAxes(mlir::stablehlo::ReplicaGroupMeshAxesAttr attr,
                         mlir::Operation* op) {
  ABSL_ASSIGN_OR_RETURN(auto mesh_attr, FindStablehloMeshAttribute(attr, op));
  ABSL_ASSIGN_OR_RETURN(MeshInfo info, ExtractStablehloMeshInfo(mesh_attr));
  ABSL_ASSIGN_OR_RETURN(xla::Mesh xla_mesh, BuildXlaMesh(info));
  ABSL_ASSIGN_OR_RETURN(
      auto group_axes,
      (BuildAxisRefs<mlir::stablehlo::ReplicaGroupMeshAxesAttr,
                     mlir::stablehlo::AxisRefAttr>(attr, info.axes_names)));
  ABSL_ASSIGN_OR_RETURN(xla::MeshAxesReplicaGroupList list,
                        xla::MeshAxesReplicaGroupList::TryCreate(
                            std::move(xla_mesh), std::move(group_axes)));
  return std::make_unique<xla::MeshAxesReplicaGroupList>(std::move(list));
}

}  // namespace

ConvolutionDimensionNumbers ConvertConvDimensionNumbers(
    mlir::mhlo::ConvDimensionNumbersAttr input) {
  ConvolutionDimensionNumbers output;

  output.set_input_batch_dimension(input.getInputBatchDimension());
  output.set_input_feature_dimension(input.getInputFeatureDimension());
  for (auto v : input.getInputSpatialDimensions()) {
    output.add_input_spatial_dimensions(v);
  }

  output.set_kernel_input_feature_dimension(
      input.getKernelInputFeatureDimension());
  output.set_kernel_output_feature_dimension(
      input.getKernelOutputFeatureDimension());

  for (auto v : input.getKernelSpatialDimensions()) {
    output.add_kernel_spatial_dimensions(v);
  }

  output.set_output_batch_dimension(input.getOutputBatchDimension());
  output.set_output_feature_dimension(input.getOutputFeatureDimension());

  for (auto v : input.getOutputSpatialDimensions()) {
    output.add_output_spatial_dimensions(v);
  }

  return output;
}

ConvolutionDimensionNumbers ConvertConvDimensionNumbers(
    mlir::stablehlo::ConvDimensionNumbersAttr input) {
  ConvolutionDimensionNumbers output;

  output.set_input_batch_dimension(input.getInputBatchDimension());
  output.set_input_feature_dimension(input.getInputFeatureDimension());
  for (auto v : input.getInputSpatialDimensions()) {
    output.add_input_spatial_dimensions(v);
  }

  output.set_kernel_input_feature_dimension(
      input.getKernelInputFeatureDimension());
  output.set_kernel_output_feature_dimension(
      input.getKernelOutputFeatureDimension());

  for (auto v : input.getKernelSpatialDimensions()) {
    output.add_kernel_spatial_dimensions(v);
  }

  output.set_output_batch_dimension(input.getOutputBatchDimension());
  output.set_output_feature_dimension(input.getOutputFeatureDimension());

  for (auto v : input.getOutputSpatialDimensions()) {
    output.add_output_spatial_dimensions(v);
  }

  return output;
}

absl::StatusOr<xla::PrecisionConfig::Algorithm> ConvertDotAlgorithm(
    mlir::mhlo::DotAlgorithmAttr attr) {
  auto algorithm = mlir::hlo::detail::getKnownDotAlgorithm(
      attr.getLhsPrecisionType(), attr.getRhsPrecisionType(),
      attr.getAccumulationType(), attr.getLhsComponentCount(),
      attr.getRhsComponentCount(), attr.getNumPrimitiveOperations(),
      attr.getAllowImpreciseAccumulation());
  if (failed(algorithm)) {
    return Internal("Unknown dot algorithm");
  }

  switch (algorithm.value()) {
    case mlir::hlo::detail::KnownDotAlgorithm::ANY_F8_ANY_F8_F32:
      return xla::PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32;
    case mlir::hlo::detail::KnownDotAlgorithm::ANY_F8_ANY_F8_F32_FAST_ACCUM:
      return xla::PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32_FAST_ACCUM;
    case mlir::hlo::detail::KnownDotAlgorithm::F16_F16_F16:
      return xla::PrecisionConfig::ALG_DOT_F16_F16_F16;
    case mlir::hlo::detail::KnownDotAlgorithm::F16_F16_F32:
      return xla::PrecisionConfig::ALG_DOT_F16_F16_F32;
    case mlir::hlo::detail::KnownDotAlgorithm::BF16_BF16_BF16:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_BF16;
    case mlir::hlo::detail::KnownDotAlgorithm::BF16_BF16_F32:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32;
    case mlir::hlo::detail::KnownDotAlgorithm::BF16_BF16_F32_X3:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3;
    case mlir::hlo::detail::KnownDotAlgorithm::F8E4M3FN_F8E4M3FN_F32_X3:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_FP8X3;
    case mlir::hlo::detail::KnownDotAlgorithm::F8E4M3FN_F8E4M3FN_F32_X4:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_FP8X4;
    case mlir::hlo::detail::KnownDotAlgorithm::BF16_BF16_F32_X6:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6;
    case mlir::hlo::detail::KnownDotAlgorithm::BF16_BF16_F32_X9:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9;
    case mlir::hlo::detail::KnownDotAlgorithm::TF32_TF32_F32:
      return xla::PrecisionConfig::ALG_DOT_TF32_TF32_F32;
    case mlir::hlo::detail::KnownDotAlgorithm::TF32_TF32_F32_X3:
      return xla::PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3;
    case mlir::hlo::detail::KnownDotAlgorithm::F32_F32_F32:
      return xla::PrecisionConfig::ALG_DOT_F32_F32_F32;
    case mlir::hlo::detail::KnownDotAlgorithm::F64_F64_F64:
      return xla::PrecisionConfig::ALG_DOT_F64_F64_F64;
  }
  return Internal("Unknown dot algorithm");
}

absl::StatusOr<xla::PrecisionConfig::Algorithm> ConvertDotAlgorithm(
    mlir::stablehlo::DotAlgorithmAttr attr) {
  auto algorithm = mlir::hlo::detail::getKnownDotAlgorithm(
      attr.getLhsPrecisionType(), attr.getRhsPrecisionType(),
      attr.getAccumulationType(), attr.getLhsComponentCount(),
      attr.getRhsComponentCount(), attr.getNumPrimitiveOperations(),
      attr.getAllowImpreciseAccumulation());
  if (failed(algorithm)) {
    return Internal("Unknown dot algorithm");
  }

  switch (algorithm.value()) {
    case mlir::hlo::detail::KnownDotAlgorithm::ANY_F8_ANY_F8_F32:
      return xla::PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32;
    case mlir::hlo::detail::KnownDotAlgorithm::ANY_F8_ANY_F8_F32_FAST_ACCUM:
      return xla::PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32_FAST_ACCUM;
    case mlir::hlo::detail::KnownDotAlgorithm::F16_F16_F16:
      return xla::PrecisionConfig::ALG_DOT_F16_F16_F16;
    case mlir::hlo::detail::KnownDotAlgorithm::F16_F16_F32:
      return xla::PrecisionConfig::ALG_DOT_F16_F16_F32;
    case mlir::hlo::detail::KnownDotAlgorithm::BF16_BF16_BF16:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_BF16;
    case mlir::hlo::detail::KnownDotAlgorithm::BF16_BF16_F32:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32;
    case mlir::hlo::detail::KnownDotAlgorithm::BF16_BF16_F32_X3:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3;
    case mlir::hlo::detail::KnownDotAlgorithm::F8E4M3FN_F8E4M3FN_F32_X3:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_FP8X3;
    case mlir::hlo::detail::KnownDotAlgorithm::F8E4M3FN_F8E4M3FN_F32_X4:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_FP8X4;
    case mlir::hlo::detail::KnownDotAlgorithm::BF16_BF16_F32_X6:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6;
    case mlir::hlo::detail::KnownDotAlgorithm::BF16_BF16_F32_X9:
      return xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9;
    case mlir::hlo::detail::KnownDotAlgorithm::TF32_TF32_F32:
      return xla::PrecisionConfig::ALG_DOT_TF32_TF32_F32;
    case mlir::hlo::detail::KnownDotAlgorithm::TF32_TF32_F32_X3:
      return xla::PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3;
    case mlir::hlo::detail::KnownDotAlgorithm::F32_F32_F32:
      return xla::PrecisionConfig::ALG_DOT_F32_F32_F32;
    case mlir::hlo::detail::KnownDotAlgorithm::F64_F64_F64:
      return xla::PrecisionConfig::ALG_DOT_F64_F64_F64;
  }
  return Internal("Unknown dot algorithm");
}

// Converts a replica groups attribute from MLIR to HLO.
// The attribute can be either a dense elements attribute (V1) or a
// ReplicaGroupMeshAxesAttr (V3).
// For V3, it looks up the corresponding mesh attribute, extracts mesh info,
// builds the XLA mesh, and builds the axis references.
absl::StatusOr<std::unique_ptr<xla::CollectiveDeviceListBase>>
ConvertReplicaGroups(mlir::Attribute replica_groups, mlir::Operation* op) {
  if (!replica_groups) {
    return std::make_unique<xla::CollectiveDeviceList>(
        std::vector<ReplicaGroup>());
  }

  if (auto dense_attr =
          mlir::dyn_cast<mlir::DenseIntElementsAttr>(replica_groups)) {
    ABSL_ASSIGN_OR_RETURN(std::vector<ReplicaGroup> groups,
                          ConvertReplicaGroups(dense_attr));
    return std::make_unique<xla::CollectiveDeviceList>(std::move(groups));
  }

  if (auto attr = mlir::dyn_cast<mlir::mhlo::ReplicaGroupMeshAxesAttr>(
          replica_groups)) {
    return ConvertMhloMeshAxes(attr, op);
  }
  if (auto attr = mlir::dyn_cast<mlir::stablehlo::ReplicaGroupMeshAxesAttr>(
          replica_groups)) {
    return ConvertStablehloMeshAxes(attr, op);
  }

  return InvalidArgument("Unknown replica groups attribute type");
}

// Convert replica group from MLIR encoding to HLO.
// See HloFunctionImporter::ConvertReplicaGroups for the MLIR encoding.
absl::StatusOr<std::vector<ReplicaGroup>> ConvertReplicaGroups(
    mlir::DenseIntElementsAttr input) {
  mlir::RankedTensorType type =
      input ? mlir::dyn_cast<mlir::RankedTensorType>(input.getType()) : nullptr;
  if (!type || !type.hasStaticShape() || type.getRank() != 2 ||
      !type.getElementType().isInteger(/*width=*/64)) {
    return Internal("Expected replica group to be a rank 2 tensor of i64");
  }
  const bool is_unsigned = type.getElementType().isUnsignedInteger();
  // rank 0 is num_groups, rank 1 is group size.
  auto replica_group_values_it = input.getValues<llvm::APInt>().begin();
  std::vector<ReplicaGroup> replica_groups(type.getDimSize(0));
  for (ReplicaGroup& group : replica_groups) {
    bool saw_padding = false;
    for (int64_t element_idx = 0; element_idx < type.getDimSize(1);
         ++element_idx, ++replica_group_values_it) {
      const int64_t id = (*replica_group_values_it).getSExtValue();
      if ((is_unsigned && id < 0) || id < -1) {
        return InvalidArgument("Invalid replica id in replica_groups");
      }
      // For replica group attribute, -1 indicates trailing padding added by
      // HloFunctionImporter::ConvertReplicaGroups and is dropped on export.
      if (id == -1) {
        saw_padding = true;
      } else if (saw_padding) {
        return InvalidArgument("Non-trailing -1 padding in replica_groups");
      } else {
        group.add_replica_ids(id);
      }
    }
  }
  return replica_groups;
}

absl::StatusOr<std::vector<ReplicaGroup>> ConvertReplicaGroupsToV1(
    mlir::Attribute replica_groups, mlir::Operation* op) {
  if (auto dense_attr =
          mlir::dyn_cast_or_null<mlir::DenseIntElementsAttr>(replica_groups)) {
    return ConvertReplicaGroups(dense_attr);
  }
  ABSL_ASSIGN_OR_RETURN(auto device_list,
                        ConvertReplicaGroups(replica_groups, op));
  return device_list->replica_groups();
}

// Convert a (N, 2) dense attribute to a list of tuples. This is the way padding
// and source-target pairs are defined in HLO.
absl::StatusOr<std::vector<std::pair<int64_t, int64_t>>> ConvertNx2Attribute(
    std::optional<mlir::DenseIntElementsAttr> optional_attr) {
  if (!optional_attr.has_value()) {
    return std::vector<std::pair<int64_t, int64_t>>{};
  }
  mlir::DenseIntElementsAttr attr = *optional_attr;
  auto type =
      attr ? mlir::dyn_cast<mlir::RankedTensorType>(attr.getType()) : nullptr;
  if (!type || !type.hasStaticShape() || type.getRank() != 2 ||
      type.getShape()[1] != 2 || !type.getElementType().isSignlessInteger(64)) {
    return Internal("expected Nx2 attribute to be a tensor of shape Nx2");
  }
  auto it = attr.getValues<int64_t>().begin();
  std::vector<std::pair<int64_t, int64_t>> out(attr.getNumElements() / 2);
  for (auto& item : out) {
    int64_t first = *it;
    ++it;
    int64_t second = *it;
    ++it;
    item = {first, second};
  }
  return out;
}

absl::StatusOr<TriangularSolveOptions::Transpose> ConvertTranspose(
    llvm::StringRef transpose_string) {
  std::optional<mlir::mhlo::Transpose> transpose =
      mlir::mhlo::symbolizeTranspose(transpose_string);
  if (!transpose) {
    return InvalidArgument("Unknown transpose type %s", transpose_string.str());
  }

  switch (*transpose) {
    case mlir::mhlo::Transpose::NO_TRANSPOSE:
      return TriangularSolveOptions::NO_TRANSPOSE;
    case mlir::mhlo::Transpose::TRANSPOSE:
      return TriangularSolveOptions::TRANSPOSE;
    case mlir::mhlo::Transpose::ADJOINT:
      return TriangularSolveOptions::ADJOINT;
    case mlir::mhlo::Transpose::TRANSPOSE_INVALID:
      return TriangularSolveOptions::TRANSPOSE_INVALID;
    default:
      return InvalidArgument("Unknown transpose enum value #%d", *transpose);
  }
}

absl::StatusOr<xla::CustomCallSchedule> ConvertCustomCallSchedule(
    mlir::mhlo::CustomCallSchedule schedule) {
  switch (schedule) {
    case mlir::mhlo::CustomCallSchedule::NONE:
      return xla::CustomCallSchedule::SCHEDULE_NONE;
    case mlir::mhlo::CustomCallSchedule::LATEST:
      return xla::CustomCallSchedule::SCHEDULE_LATEST;
    case mlir::mhlo::CustomCallSchedule::EARLIEST:
      return xla::CustomCallSchedule::SCHEDULE_EARLIEST;
    default:
      return InvalidArgument("Unknown CustomCallSchedule enum value #%d",
                             schedule);
  }
}

absl::StatusOr<xla::CustomCallApiVersion> ConvertCustomCallApiVersion(
    mlir::stablehlo::CustomCallApiVersion api_version) {
  switch (api_version) {
    case mlir::stablehlo::CustomCallApiVersion::API_VERSION_UNSPECIFIED:
      return xla::CustomCallApiVersion::API_VERSION_UNSPECIFIED;
    case mlir::stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL:
      return xla::CustomCallApiVersion::API_VERSION_ORIGINAL;
    case mlir::stablehlo::CustomCallApiVersion::API_VERSION_STATUS_RETURNING:
      return xla::CustomCallApiVersion::API_VERSION_STATUS_RETURNING;
    case mlir::stablehlo::CustomCallApiVersion::
        API_VERSION_STATUS_RETURNING_UNIFIED:
      return xla::CustomCallApiVersion::API_VERSION_STATUS_RETURNING_UNIFIED;
    case mlir::stablehlo::CustomCallApiVersion::API_VERSION_TYPED_FFI:
      return xla::CustomCallApiVersion::API_VERSION_TYPED_FFI;
    default:
      return InvalidArgument("Unknown CustomCallApiVersion enum value #%d",
                             api_version);
  }
}

absl::StatusOr<xla::CustomCallApiVersion> ConvertCustomCallApiVersion(
    mlir::mhlo::CustomCallApiVersion api_version) {
  switch (api_version) {
    case mlir::mhlo::CustomCallApiVersion::API_VERSION_UNSPECIFIED:
      return xla::CustomCallApiVersion::API_VERSION_UNSPECIFIED;
    case mlir::mhlo::CustomCallApiVersion::API_VERSION_ORIGINAL:
      return xla::CustomCallApiVersion::API_VERSION_ORIGINAL;
    case mlir::mhlo::CustomCallApiVersion::API_VERSION_STATUS_RETURNING:
      return xla::CustomCallApiVersion::API_VERSION_STATUS_RETURNING;
    case mlir::mhlo::CustomCallApiVersion::API_VERSION_STATUS_RETURNING_UNIFIED:
      return xla::CustomCallApiVersion::API_VERSION_STATUS_RETURNING_UNIFIED;
    case mlir::mhlo::CustomCallApiVersion::API_VERSION_TYPED_FFI:
      return xla::CustomCallApiVersion::API_VERSION_TYPED_FFI;
    default:
      return InvalidArgument("Unknown CustomCallApiVersion enum value #%d",
                             api_version);
  }
}

std::optional<xla::OpSharding> ConvertSharding(llvm::StringRef sharding) {
  xla::OpSharding sharding_proto;
  if (sharding_proto.ParseFromArray(sharding.data(), sharding.size())) {
    return sharding_proto;
  }
  absl::StatusOr<xla::HloSharding> sharding_cpp =
      xla::ParseSharding(absl::string_view(sharding.data(), sharding.size()));
  if (sharding_cpp.ok()) {
    return sharding_cpp->ToProto();
  }
  return std::nullopt;
}

std::optional<xla::OriginalValueProto> ConvertOriginalValue(
    const mlir::mhlo::OriginalValueAttr& original_value_attr) {
  if (!original_value_attr) {
    return std::nullopt;
  }

  bool is_synthetic_call = original_value_attr.getIsSyntheticCall();
  xla::OriginalValueProto original_value;
  original_value.set_is_synthetic_call(is_synthetic_call);

  if (is_synthetic_call) {
    if (!original_value_attr.getElements().empty()) {
      LOG(WARNING) << "Synthetic call has original arrays.\n";
    }
    return original_value;
  }

  llvm::ArrayRef<mlir::mhlo::OriginalValueElementAttr>
      original_value_element_attrs = original_value_attr.getElements();
  if (original_value_element_attrs.empty()) {
    LOG(WARNING) << "Empty original value.\n";
    return original_value;
  }

  for (const auto& original_value_element_attr : original_value_element_attrs) {
    // Skip if the element is not set. This should not happen if the original
    // value attribute is well-formed.
    if (!original_value_element_attr) {
      continue;
    }
    OriginalValueElementProto* original_value_element =
        original_value.add_elements();

    for (const auto& i : original_value_element_attr.getShapeIndex()) {
      original_value_element->add_shape_index(i);
    }
    std::optional<mlir::mhlo::OriginalArrayAttr> original_array_attr =
        original_value_element_attr.getOriginalArray();
    if (original_array_attr.has_value()) {
      OriginalArray original_array = {
          original_array_attr->getInstructionName().str(),
          ShapeIndex(original_array_attr->getShapeIndex())};
      *original_value_element->mutable_original_array() =
          original_array.ToProto();
    }
  }

  return original_value;
}

std::optional<xla::HloInputOutputAliasProto> ConvertInputOutputAlias(
    llvm::ArrayRef<mlir::Attribute> aliasing) {
  if (aliasing.empty()) {
    return std::nullopt;
  }

  xla::HloInputOutputAliasProto input_output_alias_proto;
  for (mlir::Attribute attr : aliasing) {
    auto entry_attr = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(attr);
    auto alias_attr =
        entry_attr ? entry_attr.getAs<mlir::DictionaryAttr>("alias") : nullptr;
    auto output_attr =
        entry_attr ? entry_attr.getAs<mlir::DenseI64ArrayAttr>("output_index")
                   : nullptr;
    if (!alias_attr || !output_attr) {
      return std::nullopt;
    }
    auto param_index_attr =
        alias_attr.getAs<mlir::DenseI64ArrayAttr>("parameter_index");
    auto pnum = alias_attr.getAs<mlir::IntegerAttr>("parameter_number");
    auto kind_attr = alias_attr.getAs<mlir::StringAttr>("kind");
    if (!param_index_attr || !pnum || !kind_attr ||
        !pnum.getType().isSignlessInteger() ||
        pnum.getValue().getBitWidth() < 1 ||
        pnum.getValue().getBitWidth() > 64) {
      return std::nullopt;
    }
    mlir::ArrayRef<int64_t> output_index = output_attr.asArrayRef();
    mlir::ArrayRef<int64_t> parameter_index = param_index_attr.asArrayRef();
    HloInputOutputAliasProto::AliasEntryProto entry;
    entry.mutable_output_shape_index()->Add(output_index.begin(),
                                            output_index.end());
    entry.set_parameter_number(pnum.getInt());
    entry.mutable_parameter_shape_index()->Add(parameter_index.begin(),
                                               parameter_index.end());
    mlir::StringRef kind = kind_attr.getValue();
    if (kind == "may_alias") {
      entry.set_kind(xla::Kind::MAY_ALIAS);
    } else if (kind == "must_alias") {
      entry.set_kind(xla::Kind::MUST_ALIAS);
    } else {
      entry.set_kind(xla::Kind::UNDEFINED_ALIAS);
    }
    input_output_alias_proto.add_entries()->Swap(&entry);
  }
  return input_output_alias_proto;
}

DotDimensionNumbers ConvertDotDimensionNumbers(
    mlir::mhlo::DotDimensionNumbersAttr input) {
  DotDimensionNumbers output;

  for (auto v : input.getLhsBatchingDimensions()) {
    output.add_lhs_batch_dimensions(v);
  }

  for (auto v : input.getRhsBatchingDimensions()) {
    output.add_rhs_batch_dimensions(v);
  }

  for (auto v : input.getLhsContractingDimensions()) {
    output.add_lhs_contracting_dimensions(v);
  }

  for (auto v : input.getRhsContractingDimensions()) {
    output.add_rhs_contracting_dimensions(v);
  }

  return output;
}

DotDimensionNumbers ConvertDotDimensionNumbers(
    absl::Span<const int64_t> lhs_batch, absl::Span<const int64_t> lhs_contract,
    absl::Span<const int64_t> rhs_batch,
    absl::Span<const int64_t> rhs_contract) {
  DotDimensionNumbers output;
  for (auto v : lhs_batch) {
    output.add_lhs_batch_dimensions(v);
  }

  for (auto v : rhs_batch) {
    output.add_rhs_batch_dimensions(v);
  }

  for (auto v : lhs_contract) {
    output.add_lhs_contracting_dimensions(v);
  }

  for (auto v : rhs_contract) {
    output.add_rhs_contracting_dimensions(v);
  }

  return output;
}

absl::StatusOr<std::vector<int64_t>> ConvertMlirArrayAttrToInt64Array(
    const mlir::ArrayAttr& array) {
  int rank = array.size();
  std::vector<int64_t> converted_array(rank);
  for (int i = 0; i < rank; i++) {
    mlir::IntegerAttr attr = mlir::dyn_cast<mlir::IntegerAttr>(array[i]);
    if (!attr) {
      return Internal("Type Error: Expected layout integer attribute");
    }
    converted_array[i] = attr.getInt();
  }
  return converted_array;
}

std::optional<xla::OpSharding> ExtractShardyArgShardingFromFrontendAttrs(
    mlir::func::FuncOp function, int64_t arg_num,
    std::optional<mlir::DictionaryAttr> sdy_meshes) {
  if (!function || arg_num < 0 || arg_num >= function.getNumArguments()) {
    return std::nullopt;
  }
  if (auto sdy_sharding = TryParseFrontendAttr<mlir::sdy::TensorShardingAttr>(
          xla::sdy::getFuncArgFrontendAttrs(function, arg_num),
          xla::ToStringRef(HloSharding::kShardingFrontendAttrName))) {
    return CreateOpShardingFromSdySharding(sdy_sharding, sdy_meshes);
  }
  return std::nullopt;
}

std::optional<xla::OpSharding> ExtractShardyResultShardingFromFrontendAttrs(
    mlir::func::FuncOp function, int64_t res_num,
    std::optional<mlir::DictionaryAttr> sdy_meshes) {
  if (!function || res_num < 0 || !llvm::hasSingleElement(function.getBody()) ||
      !function.getBody().front().mightHaveTerminator()) {
    return std::nullopt;
  }
  mlir::Operation* terminator = function.getBody().front().getTerminator();
  if (res_num >= terminator->getNumOperands()) {
    return std::nullopt;
  }
  auto custom_call_op = mlir::dyn_cast_or_null<mlir::stablehlo::CustomCallOp>(
      terminator->getOperand(res_num).getDefiningOp());
  if (!custom_call_op || custom_call_op.getCallTargetName() !=
                             xla::sdy::kFuncResultShardingTargetName) {
    return std::nullopt;
  }
  auto sharding_per_value_attr =
      TryParseFrontendAttr<mlir::sdy::TensorShardingPerValueAttr>(
          xla::sdy::getFrontendAttrs(custom_call_op),
          xla::ToStringRef(HloSharding::kShardingFrontendAttrName));
  if (!sharding_per_value_attr || sharding_per_value_attr.size() != 1) {
    return std::nullopt;
  }
  return CreateOpShardingFromSdySharding(sharding_per_value_attr.getSharding(0),
                                         sdy_meshes);
}

namespace {

std::optional<xla::Shape> ConvertTypeToValidatedShape(mlir::Type type);

std::optional<xla::Shape> ConvertTupleTypesToValidatedShape(
    llvm::ArrayRef<mlir::Type> types) {
  std::vector<xla::Shape> elements;
  elements.reserve(types.size());
  for (mlir::Type sub_type : types) {
    std::optional<xla::Shape> sub_shape = ConvertTypeToValidatedShape(sub_type);
    if (!sub_shape.has_value()) {
      return std::nullopt;
    }
    elements.push_back(*std::move(sub_shape));
  }
  return xla::ShapeUtil::MakeTupleShape(elements);
}

std::optional<xla::Shape> ConvertTypeToValidatedShape(mlir::Type type) {
  if (auto tuple_type = mlir::dyn_cast<mlir::TupleType>(type)) {
    return ConvertTupleTypesToValidatedShape(tuple_type.getTypes());
  }
  if (auto bundle_type = mlir::dyn_cast<mlir::mhlo::AsyncBundleType>(type)) {
    return ConvertTupleTypesToValidatedShape(bundle_type.getTypes());
  }
  xla::Shape shape = xla::TypeToShape(type);
  bool invalid = false;
  xla::ShapeUtil::ForEachSubshape(
      shape, [&](const xla::Shape& s, const xla::ShapeIndex&) {
        if (s.element_type() == xla::PRIMITIVE_TYPE_INVALID) {
          invalid = true;
        }
      });
  if (invalid) {
    return std::nullopt;
  }
  return shape;
}

}  // namespace

mlir::FailureOr<xla::Shape> ExtractXlaShape(mlir::Operation* op) {
  if (auto attr = op->getAttrOfType<mlir::StringAttr>(xla::kXlaShape)) {
    absl::StatusOr<xla::Shape> shape = xla::ParseShape(
        absl::string_view(attr.getValue().data(), attr.getValue().size()));
    if (!shape.ok()) {
      return op->emitError() << "invalid xla_shape attribute";
    }
    return *std::move(shape);
  }
  std::vector<xla::Shape> subshapes;
  subshapes.reserve(op->getNumResults());
  for (auto [index, result] : llvm::enumerate(op->getResults())) {
    std::optional<xla::Shape> subshape =
        ConvertTypeToValidatedShape(result.getType());
    if (!subshape.has_value()) {
      return op->emitError() << "result #" << index << " type is not supported";
    }
    subshapes.push_back(*std::move(subshape));
  }
  if (subshapes.size() != 1) {
    return xla::ShapeUtil::MakeTupleShape(subshapes);
  }
  return subshapes[0];
}

std::optional<OriginalValueProto> ProjectOriginalValueProto(
    const std::optional<OriginalValueProto>& original_value, unsigned index,
    unsigned num_results) {
  if (!original_value || index >= num_results) {
    return std::nullopt;
  }

  OriginalValueProto projected;
  projected.set_is_synthetic_call(original_value->is_synthetic_call());

  if (num_results <= 1) {
    *projected.mutable_elements() = original_value->elements();
    return projected;
  }

  for (const auto& element : original_value->elements()) {
    if (element.shape_index_size() > 0 && element.shape_index(0) == index) {
      auto* new_element = projected.add_elements();
      for (int i = 1; i < element.shape_index_size(); ++i) {
        new_element->add_shape_index(element.shape_index(i));
      }
      if (element.has_original_array()) {
        *new_element->mutable_original_array() = element.original_array();
      }
    }
  }

  return projected;
}

std::optional<OriginalValueProto> ComposeOriginalValueProto(
    llvm::ArrayRef<std::optional<OriginalValueProto>> protos) {
  if (protos.empty()) {
    return std::nullopt;
  }

  bool has_any_value = false;
  for (const auto& proto : protos) {
    if (proto) {
      has_any_value = true;
      break;
    }
  }
  if (!has_any_value) {
    return std::nullopt;
  }

  OriginalValueProto composed;
  composed.set_is_synthetic_call(false);

  if (protos.size() == 1) {
    return protos[0];
  }

  for (unsigned i = 0; i < protos.size(); ++i) {
    if (!protos[i]) {
      continue;
    }
    for (const auto& element : protos[i]->elements()) {
      auto* new_element = composed.add_elements();
      new_element->add_shape_index(i);
      for (int64_t idx : element.shape_index()) {
        new_element->add_shape_index(idx);
      }
      if (element.has_original_array()) {
        *new_element->mutable_original_array() = element.original_array();
      }
    }
  }

  return composed;
}

OriginalValueProto CreateEmptyOriginalValueProto(const Shape& shape) {
  OriginalValueProto proto;
  proto.set_is_synthetic_call(false);
  ShapeUtil::ForEachLeafShape(
      shape, [&](const Shape& /*subshape*/, const ShapeIndex& index) {
        auto* element = proto.add_elements();
        for (int64_t idx : index) {
          element->add_shape_index(idx);
        }
      });
  return proto;
}

}  // namespace xla
