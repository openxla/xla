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

#include "xla/service/spmd/shardy/shardy_xla_pass.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "re2/re2.h"
#include "shardy/common/file_utils.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/transforms/common/partitioner_stage.h"
#include "shardy/dialect/sdy/transforms/common/propagation_options.h"
#include "shardy/dialect/sdy/transforms/export/utils.h"
#include "shardy/dialect/sdy/transforms/propagation/passes.h"
#include "tsl/platform/path.h"
#include "tsl/platform/platform.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_module_metadata.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/ir/mesh_and_axis.h"
#include "xla/hlo/ir/named_sharding.h"
#include "xla/hlo/ir/stack_frames.h"
#include "xla/hlo/parallel/hlo_parallel_utils.h"
#include "xla/hlo/pass/hlo_pass_context.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/hlo/pass/hlo_pass_options.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/hlo/translate/stablehlo.h"
#include "xla/hlo/utils/hlo_sharding_util.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/service/computation_layout.h"
#include "xla/service/dump.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/shardy/sdy_round_trip/pipelines.h"
#include "xla/service/spmd/shardy/stablehlo_round_trip/stablehlo_export.h"
#include "xla/service/spmd/shardy/stablehlo_round_trip/stablehlo_import.h"
#include "xla/service/spmd/shardy/utils.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/framework/mlir/status_scoped_diagnostic_handler.h"
#include "xla/tsl/platform/env.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace sdy {

namespace {

std::string uniqueModuleName(const HloModule& module) {
  std::string result;
  absl::StrAppendFormat(&result, "module_%04d", module.unique_id());
  if (!module.name().empty()) {
    absl::StrAppend(&result, ".", module.name());
  }
  return result;
}

// Creates a vector of HloComputation, which is used to replace the old
// computations in the HloModule. It is adapted from CreateAndSanitizeFromProto
// in internal xla/tests/fuzzing/hlo_fuzzer_utils.cc.
absl::Status createFromProtoAndReplaceComputations(
    HloModule* module, const HloModuleProto& proto) {
  absl::flat_hash_map<int64_t, HloComputation*> idToComputation;
  std::vector<std::unique_ptr<HloComputation>> computations;
  HloComputation* entryComputation = nullptr;

  // Create HLO computations from proto.
  for (const HloComputationProto& computationProto : proto.computations()) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<HloComputation> computation,
        HloComputation::CreateFromProto(computationProto, idToComputation));
    CHECK_NE(computation.get(), nullptr);
    const int64_t computationId = computationProto.id();
    CHECK_NE(computationId, -1);
    CHECK(!idToComputation.contains(computationId));
    idToComputation[computationId] = computation.get();
    if (computationId == proto.entry_computation_id()) {
      CHECK_EQ(entryComputation, nullptr);
      entryComputation = computation.get();
    }
    computations.push_back(std::move(computation));
  }

  CHECK_NE(entryComputation, nullptr);

  // Sort the computations by their proto id.
  absl::c_sort(computations, [](const std::unique_ptr<HloComputation>& a,
                                const std::unique_ptr<HloComputation>& b) {
    return a->unique_id() < b->unique_id();
  });
  // Add computations to the module. Make computation and instruction names
  // unique. Re-assign unique IDs to the computations and instructions.
  for (std::unique_ptr<HloComputation>& computation : computations) {
    HloComputation* newComputation =
        module->AddComputationAndUnifyNamesAndIds(std::move(computation),
                                                  /*is_entry=*/false);
    if (newComputation == entryComputation) {
      module->ReplaceEntryComputation(newComputation);
    }
  }

  // Remove the old computations, which are currently dead.
  CHECK_OK(HloDCE().Run(module));

  ABSL_ASSIGN_OR_RETURN(StackFrames stack_frames,
                        StackFrames::FromProto(proto.stack_frame_index()));
  module->set_stack_frames(std::move(stack_frames));

  return absl::OkStatus();
}

// A map from the original shape indices of each parameter to the flattened
// parameter number.
using OriginalParamIndexToFlattenedNum =
    std::vector<absl::flat_hash_map<ShapeIndex, int64_t>>;

int64_t getFlattenedParamNumber(
    const OriginalParamIndexToFlattenedNum& originalParamIndexToFlattenedNum,
    int64_t paramNumber, const ShapeIndex& paramIndex) {
  return originalParamIndexToFlattenedNum[paramNumber].at(paramIndex);
}

// Returns a map from the original shape indices of each parameter to the
// flattened parameter number.
OriginalParamIndexToFlattenedNum getOriginalParamIndexToFlattenedNum(
    HloModule* hloModule) {
  OriginalParamIndexToFlattenedNum originalParamIndexToFlattened;
  HloComputation* entryComputation = hloModule->entry_computation();
  originalParamIndexToFlattened.reserve(entryComputation->num_parameters());
  int64_t paramNumber = 0;
  for (HloInstruction* paramInstruction :
       entryComputation->parameter_instructions()) {
    auto& paramMap = originalParamIndexToFlattened.emplace_back();
    ShapeUtil::ForEachLeafShape(paramInstruction->shape(),
                                [&](const Shape&, const ShapeIndex& index) {
                                  paramMap[index] = paramNumber++;
                                });
  }
  return originalParamIndexToFlattened;
}

// Flattens the given `shape`.
Shape getFlattenedShape(const Shape& shape) {
  std::vector<Shape> flattenedShapes;
  ShapeUtil::ForEachLeafShape(shape,
                              [&](const Shape& subShape, const ShapeIndex&) {
                                flattenedShapes.push_back(subShape);
                              });
  return ShapeUtil::MakeValidatedMaybeTupleShape(flattenedShapes).value();
}

// Get the flattened version of a computation layout.
//
// If `useTupleArgs` is true, the returned flattened computation layout will
// account for the flattened parameters being wrapped in a single tuple
// parameter.
ComputationLayout getFlattenedComputationLayout(
    const ComputationLayout& computationLayout, bool useTupleArgs) {
  // Flatten the result layout.
  ComputationLayout flattenedComputationLayout = ComputationLayout(
      ShapeLayout(getFlattenedShape(computationLayout.result_shape())));

  // Flatten the parameter layout.
  // When `useTupleArgs` is true, we will use a single flattened tuple for the
  // params. So this single Shape will hold the layout of all params.
  Shape tupleShape;
  tupleShape.set_element_type(PrimitiveType::TUPLE);
  for (int64_t i = 0; i != computationLayout.parameter_count(); ++i) {
    ShapeUtil::ForEachLeafShape(
        computationLayout.parameter_shape(i),
        [&](const Shape& subShape, const ShapeIndex&) {
          if (useTupleArgs) {
            *tupleShape.add_tuple_shapes() = subShape;
          } else {
            flattenedComputationLayout.add_parameter_layout(
                ShapeLayout(subShape));
          }
        });
  }
  if (useTupleArgs) {
    flattenedComputationLayout.add_parameter_layout(ShapeLayout(tupleShape));
  }
  return flattenedComputationLayout;
}

// Updates the entry computation layout of `hloModule` after Shardy device-local
// code generation by copying layouts from `oldLayout` to the new local program
// shape and canonicalizing layouts for any parameter or output whose shape
// changed during partitioning.
absl::Status updateEntryComputationLayout(HloModule* hloModule,
                                          const ComputationLayout& oldLayout) {
  ProgramShape newProgramShape =
      hloModule->entry_computation()->ComputeProgramShape();

  // Record which parameters changed shape and copy the original parameter
  // layouts onto the new local parameter shapes.
  mlir::SmallVector<bool> updateParametersLayout(
      newProgramShape.parameters_size());
  for (int64_t i = 0; i < newProgramShape.parameters_size(); ++i) {
    const Shape& oldParamShape = oldLayout.parameter_shape(i);
    Shape* newParamShape = newProgramShape.mutable_parameters(i);
    updateParametersLayout[i] =
        !Shape::Equal().IgnoreLayout()(oldParamShape, *newParamShape);
    ABSL_RETURN_IF_ERROR(
        LayoutUtil::CopyLayoutBetweenShapes(oldParamShape, newParamShape));
  }

  // Record which outputs changed shape and copy the original result layout onto
  // the new local result shape.
  const Shape& oldResultShape = oldLayout.result_shape();
  Shape* newResultShape = newProgramShape.mutable_result();
  mlir::SmallVector<bool> updateOutputLayout;
  if (newResultShape->IsTuple()) {
    updateOutputLayout.reserve(newResultShape->tuple_shapes().size());
    for (int64_t i = 0; i < newResultShape->tuple_shapes().size(); ++i) {
      updateOutputLayout.push_back(!Shape::Equal().IgnoreLayout()(
          oldResultShape.tuple_shapes(i), newResultShape->tuple_shapes(i)));
    }
  } else {
    updateOutputLayout.push_back(
        !Shape::Equal().IgnoreLayout()(oldResultShape, *newResultShape));
  }
  ABSL_RETURN_IF_ERROR(
      LayoutUtil::CopyLayoutBetweenShapes(oldResultShape, newResultShape));
  *hloModule->mutable_entry_computation_layout() =
      ComputationLayout(newProgramShape, /*ignore_layouts=*/false);

  // Give the changed parameter and output shapes canonical layouts.
  return hlo_sharding_util::CanonicalizeLayoutAfterShardingPropagation(
      hloModule, updateOutputLayout, updateParametersLayout);
}

// Returns the corresponding parameter number and index dependent on whether the
// returned HLO module will have a single tuple level tuple.
// - If `useTupleArgs` is true, then the param number will be 0 since there is
//   only one tuple param (holding the flattened params), with the param index
//   holding the location in that single tuple.
// - If `useTupleArgs` is false, then the param index will be ShapeIndex() since
//   all params are fully flattened with no tuple, and param number will be the
//   location in the flattened params.
std::pair<int64_t, ShapeIndex> getFlattenedParamNumberAndIndex(
    const OriginalParamIndexToFlattenedNum& originalParamIndexToFlattenedNum,
    int64_t parameterNumber, const ShapeIndex& parameterIndex,
    bool useTupleArgs) {
  int64_t flattenedIndex = getFlattenedParamNumber(
      originalParamIndexToFlattenedNum, parameterNumber, parameterIndex);
  if (useTupleArgs) {
    return {0, ShapeIndex{flattenedIndex}};
  }
  return {flattenedIndex, ShapeIndex()};
}

// Get the flattened version of a input-output alias config.
//
// If `useTupleArgs` is true, the returned flattened alias config will
// account for the flattened parameters being wrapped in a single tuple
// parameter.
HloInputOutputAliasConfig getFlattenedInputOutputAliasConfig(
    const HloInputOutputAliasConfig& inputOutputAliasConfig,
    const Shape& flattenedOutputShape,
    const OriginalParamIndexToFlattenedNum& originalParamIndexToFlattenedNum,
    bool useTupleArgs) {
  HloInputOutputAliasConfig flattenedInputOutputAliasConfig(
      flattenedOutputShape);
  int64_t resultIndex = 0;
  ShapeUtil::ForEachLeafShape(
      inputOutputAliasConfig.shape(),
      [&](const Shape&, const ShapeIndex& index) {
        if (const std::optional<HloInputOutputAliasConfig::Alias>& alias =
                inputOutputAliasConfig.GetAliasedParameter(index)) {
          auto [paramNumber, paramIndex] = getFlattenedParamNumberAndIndex(
              originalParamIndexToFlattenedNum, alias->parameter_number,
              alias->parameter_index, useTupleArgs);
          CHECK_OK(flattenedInputOutputAliasConfig.SetUpAlias(
              flattenedInputOutputAliasConfig.shape().IsTuple()
                  ? ShapeIndex{resultIndex}
                  : ShapeIndex(),
              paramNumber, paramIndex, alias->kind));
        }
        ++resultIndex;
      });
  return flattenedInputOutputAliasConfig;
}

// Get the flattened version of a buffer donors config.
//
// If `useTupleArgs` is true, the returned flattened buffer donors config will
// account for the flattened parameters being wrapped in a single tuple
// parameter.
HloBufferDonorConfig getFlattenedBufferDonorsConfig(
    const HloBufferDonorConfig& bufferDonorsConfig,
    const OriginalParamIndexToFlattenedNum& originalParamIndexToFlattenedNum,
    bool useTupleArgs) {
  HloBufferDonorConfig flattenedBufferDonorsConfig;
  for (const HloBufferDonorConfig::BufferDonor& bufferDonor :
       bufferDonorsConfig.buffer_donor()) {
    auto [paramNumber, paramIndex] = getFlattenedParamNumberAndIndex(
        originalParamIndexToFlattenedNum, bufferDonor.param_number,
        bufferDonor.param_index, useTupleArgs);
    CHECK_OK(
        flattenedBufferDonorsConfig.AddBufferDonor(paramNumber, paramIndex));
  }
  return flattenedBufferDonorsConfig;
}

// Remove `attributeNames` from the frontend attributes of `hloModule`.
void removeFrontendAttributes(HloModule* hloModule,
                              mlir::ArrayRef<mlir::StringRef> attributeNames) {
  FrontendAttributes feAttrs = hloModule->frontend_attributes();
  auto* map = feAttrs.mutable_map();
  for (const auto& attributeName : attributeNames) {
    map->erase(attributeName);
  }
  hloModule->set_frontend_attributes(feAttrs);
}

std::string getShardyDirIfShouldDump(const HloModule& hloModule,
                                     absl::string_view passName,
                                     bool isShardyVerbose) {
  const DebugOptions& debugOptions = hloModule.config().debug_options();
  if (!debugOptions.xla_enable_dumping()) {
    return "";
  }
  std::string shardyDir = debugOptions.xla_dump_to();
  if (shardyDir.empty()) {
    return "";
  }
  if (!DumpingEnabledForHloModule(hloModule)) {
    return "";
  }
  if (isShardyVerbose) {
    return shardyDir;
  }
  absl::string_view regex = debugOptions.xla_dump_hlo_pass_re();
  if (regex.empty() || !RE2::PartialMatch(passName, regex)) {
    return "";
  }
  return shardyDir;
}

absl::Status runShardingPropagation(HloModule* hloModule,
                                    mlir::ModuleOp mlirModule,
                                    bool importMhloShardings,
                                    mlir::sdy::PropagationOptions options,
                                    absl::string_view passName) {
  VLOG(1) << "Using Shardy for XLA SPMD propagation.";

  const DebugOptions& debugOptions = hloModule->config().debug_options();
  bool isShardyVerbose =
      absl::StrContains(debugOptions.xla_dump_hlo_pass_re(), kShardyVerbose);
  std::string shardyDir =
      getShardyDirIfShouldDump(*hloModule, passName, isShardyVerbose);

  if (shardyDir == "sponge") {
    if (tsl::io::GetTestUndeclaredOutputsDir(&shardyDir) &&
        !shardyDir.empty()) {
      LOG(INFO) << "Shardy dump directory is sponge on undeclared outputs dir: "
                << shardyDir;
    } else {
      shardyDir.clear();
      LOG(WARNING) << "\"sponge\" specified as dump directory but "
                      "TEST_UNDECLARED_OUTPUTS_DIR is not set!";
    }
  }

  if (isShardyVerbose) {
    options.verifySingleMeshConsistency = true;
  }

  if (!shardyDir.empty()) {
    if (isShardyVerbose) {
      options.debugPropagationEdgeSharding = true;
      options.debugShardingOrigins = true;
    }
    shardyDir =
        tsl::io::JoinPath(shardyDir, "shardy", uniqueModuleName(*hloModule));
    LOG(INFO) << "Using Shardy output directory: " << shardyDir;
    ABSL_RETURN_IF_ERROR(tsl::Env::Default()->RecursivelyCreateDir(shardyDir));
  }
  // MLIR pipeline: (1) import, (2) Shardy, and (3) export.

  bool enableVerifier = false;
  if constexpr (tsl::kIsDebugBuild) {
    enableVerifier = true;
  }

  mlir::PassManager pm(mlirModule->getContext());
  pm.enableVerifier(enableVerifier);
  int dumpIndex = 0;
  pm.addPass(mlir::sdy::createSaveModuleOpPass(shardyDir, "input_module",
                                               dumpIndex++));

  bool enableHloShardingV3 =
      hloModule->config().debug_options().xla_enable_hlo_sharding_v3();
  // Fallback is required to support models exported earlier with mixed
  // serialization disabled. One such use case is ifrt where support for mixed
  // serialization was added recently here cl/900438035 but we need to wait for
  // 6 months compatibility window.
  // TODO (b/519501636): Remove this fallback once 6 months compatibility window
  // for ifrt has passed in Nov'2026.
  if (enableHloShardingV3 && (xla::sdy::hasFrontendMhloShardings(mlirModule) ||
                              xla::sdy::hasFrontendMeshes(mlirModule))) {
    // Fallback checks for mhlo sharding is not sufficient, we need to check for
    // meshes as well to handle shard map cases.
    LOG(WARNING)
        << "Module contains sdy shardings or meshes in frontend_attributes "
           "even when HloShardingV3 is enabled. This is probably due to stale "
           "model export, try re-exporting the model on HEAD (with "
           "HloShardingV3 enabled). Disabling HloShardingV3 here to prevent "
           "conflicts during Shardy import";
    hloModule->mutable_config()
        .mutable_debug_options()
        .set_xla_enable_hlo_sharding_v3(false);
    enableHloShardingV3 = false;
  }

  if (importMhloShardings) {
    // This branch is only used for testing. It allows us to test the module
    // with hlo shardings without the frontend attributes.
    LOG(WARNING) << "ShardyXLA is run against a module with HLO shardings. It "
                    "should be used only for testing.";
    auto spanToArrayRef = [](absl::Span<const bool> span) {
      return mlir::ArrayRef<bool>(span.data(), span.size());
    };

    addStablehloImportPipeline(
        pm,
        spanToArrayRef(hloModule->config()
                           .allow_spmd_sharding_propagation_to_parameters()),
        spanToArrayRef(
            hloModule->config().allow_spmd_sharding_propagation_to_output()),
        enableHloShardingV3);
  } else {
    // This branch is in production.
    addSdyRoundTripImportPipeline(pm, /*enableConstantImport=*/true,
                                  /*liftAndDedupMeshes=*/true,
                                  enableHloShardingV3);
  }

  // NOTE: if we are using auto-spmd, we will use conservative propagation
  // since the TOAST cost model cannot account for split axes or padding.
  options.dumpDirectory = shardyDir;
  options.conservativePropagation = hloModule->use_auto_spmd_partitioning();
  options.enableAutoPartitioning = hloModule->use_auto_spmd_partitioning();
  mlir::sdy::addPropagationPipeline(pm, dumpIndex, options);

  bool shardyGeneratesDeviceCode =
      !options.avoidExportForPartitioning &&
      !options.enablePerInstructionPartitioning &&
      options.partitionerStage ==
          mlir::sdy::PartitionerStage::kConvertGlobalToLocal;
  xla::sdy::StablehloExportPipelineOptions stablehloExportPipelineOptions;
  stablehloExportPipelineOptions.addMissingShardingToControlFlow =
      !shardyGeneratesDeviceCode;
  stablehloExportPipelineOptions.enableHloShardingV3 = enableHloShardingV3;
  stablehloExportPipelineOptions.exportAllReduceScatter =
      debugOptions.xla_sdy_export_all_reduce_scatter();
  stablehloExportPipelineOptions.simplifyReplicatedShardings = true;
  stablehloExportPipelineOptions.clearReverseOpSharding =
      options.clearReverseOpSharding;
  addStablehloExportPipeline(pm, stablehloExportPipelineOptions);
  pm.addPass(mlir::sdy::createSaveModuleOpPass(shardyDir, "output_module",
                                               dumpIndex++));
  tsl::StatusScopedDiagnosticHandler diagnosticHandler(
      mlirModule->getContext());
  return diagnosticHandler.consumeStatus(pm.run(mlirModule));
}

constexpr int64_t kMaxDisplayedItems = 8;

bool isManualComputationShapeCustomCall(const HloInstruction* instruction) {
  if (instruction->opcode() != HloOpcode::kCustomCall) {
    return false;
  }
  absl::string_view target = instruction->custom_call_target();
  return target == toStringView(kGlobalToLocalShapeCallTargetName) ||
         target == toStringView(kLocalToGlobalShapeCallTargetName);
}

std::optional<int64_t> checkedMultiply(int64_t lhs, int64_t rhs) {
  if (lhs < 0 || rhs < 0) {
    return std::nullopt;
  }
  if (lhs == 0 || rhs == 0) {
    return 0;
  }
  if (lhs > std::numeric_limits<int64_t>::max() / rhs) {
    return std::nullopt;
  }
  return lhs * rhs;
}

struct ParsedMeshInfo {
  std::string description;
  // Total number of devices (1 for empty or single-device meshes), or
  // std::nullopt if multiplying axis sizes overflows int64_t.
  std::optional<int64_t> numDevices;
  bool isEmpty = false;
  bool isSingleDevice = false;
  // First explicit device ID outside [0, numPartitions), if any.
  std::optional<int64_t> outOfRangeDeviceId;
};

void appendDeviceIdsInfo(ParsedMeshInfo& info,
                         absl::Span<const int64_t> deviceIds,
                         int64_t numPartitions) {
  int64_t count = std::min<int64_t>(deviceIds.size(), kMaxDisplayedItems);
  std::string formatted = absl::StrJoin(deviceIds.first(count), ", ");
  if (deviceIds.size() > count) {
    absl::StrAppend(&formatted, ", ...");
  }
  absl::StrAppend(&info.description, ", device_ids=[", formatted, "]");
  const int64_t* outOfRangeIt = absl::c_find_if(
      deviceIds,
      [numPartitions](int64_t id) { return id < 0 || id >= numPartitions; });
  if (outOfRangeIt != deviceIds.end()) {
    info.outOfRangeDeviceId = *outOfRangeIt;
  }
}

ParsedMeshInfo parseSdyMesh(mlir::sdy::MeshAttr mesh, int64_t numPartitions) {
  ParsedMeshInfo info;
  info.isEmpty = mesh.empty();
  info.isSingleDevice = mesh.isSingleDevice();

  std::vector<std::string> axes;
  axes.reserve(mesh.getAxes().size());
  std::optional<int64_t> totalSize = 1;
  for (mlir::sdy::MeshAxisAttr axis : mesh.getAxes()) {
    axes.push_back(absl::StrCat("\"", toStringView(axis.getName()),
                                "\"=", axis.getSize()));
    if (totalSize.has_value()) {
      totalSize = checkedMultiply(*totalSize, axis.getSize());
    }
  }
  info.description = absl::StrCat("[", absl::StrJoin(axes, ", "), "]");

  if (mlir::ArrayRef<int64_t> deviceIds = mesh.getDeviceIds();
      !deviceIds.empty()) {
    appendDeviceIdsInfo(info,
                        absl::MakeConstSpan(deviceIds.data(), deviceIds.size()),
                        numPartitions);
  }

  info.numDevices = (info.isEmpty || info.isSingleDevice) ? 1 : totalSize;
  return info;
}

ParsedMeshInfo parseXlaMesh(const Mesh& mesh, int64_t numPartitions) {
  ParsedMeshInfo info;
  info.isSingleDevice = mesh.IsSingleDevice();
  if (info.isSingleDevice) {
    int64_t deviceId = mesh.device_assignment().first();
    info.description = "[]";
    info.numDevices = 1;
    appendDeviceIdsInfo(info, absl::MakeConstSpan(&deviceId, 1), numPartitions);
    return info;
  }

  absl::Span<const std::string> axisNames = mesh.axis_names();
  if (axisNames.empty()) {
    info.description = "[]";
    info.isEmpty = true;
    info.numDevices = 1;
    return info;
  }

  absl::Span<const int64_t> axisSizes = mesh.axis_sizes();
  std::vector<std::string> axes;
  axes.reserve(axisNames.size());
  std::optional<int64_t> totalSize = 1;
  for (int64_t i = 0; i < axisNames.size(); ++i) {
    axes.push_back(absl::StrCat("\"", axisNames[i], "\"=", axisSizes[i]));
    if (totalSize.has_value()) {
      totalSize = checkedMultiply(*totalSize, axisSizes[i]);
    }
  }
  info.description = absl::StrCat("[", absl::StrJoin(axes, ", "), "]");
  info.numDevices = totalSize;

  if (!mesh.device_assignment().iota().has_value()) {
    const auto& array = mesh.device_assignment().array();
    appendDeviceIdsInfo(info,
                        absl::MakeConstSpan(array.data(), array.num_elements()),
                        numPartitions);
  }
  return info;
}

// Lazily parses Shardy frontend attributes when a manual computation shape
// custom call is present, so modules without such calls pay no MLIR setup cost.
class FrontendMeshParser {
 public:
  explicit FrontendMeshParser(const HloModule& hloModule)
      : hloModule(hloModule) {}

  template <typename AttrTy>
  AttrTy parseAttr(absl::string_view rawValue) {
    ensureInitialized();
    if (mlir::Attribute attr = mlir::parseAttribute(
            mlir::StringRef(rawValue.data(), rawValue.size()), context.get())) {
      if (auto typed = mlir::dyn_cast<AttrTy>(attr)) {
        return typed;
      }
    }
    std::string unescaped;
    std::string error;
    if (!absl::CUnescape(rawValue, &unescaped, &error) ||
        unescaped == rawValue) {
      return nullptr;
    }
    return mlir::dyn_cast_or_null<AttrTy>(
        mlir::parseAttribute(unescaped, context.get()));
  }

  mlir::sdy::MeshAttr lookupMesh(mlir::StringRef name) {
    ensureInitialized();
    if (!moduleMeshes) {
      return nullptr;
    }
    return mlir::dyn_cast_or_null<mlir::sdy::MeshAttr>(moduleMeshes.get(name));
  }

  mlir::sdy::MeshAttr findUniqueMeshWithAxes(
      mlir::ArrayRef<mlir::sdy::AxisRefAttr> axes) {
    ensureInitialized();
    if (!moduleMeshes || axes.empty()) {
      return nullptr;
    }
    mlir::sdy::MeshAttr match;
    for (mlir::NamedAttribute entry : moduleMeshes) {
      auto mesh = mlir::dyn_cast<mlir::sdy::MeshAttr>(entry.getValue());
      if (!mesh) {
        continue;
      }
      bool hasAllAxes = absl::c_all_of(axes, [&](mlir::sdy::AxisRefAttr axis) {
        return mesh.hasAxis(axis.getName());
      });
      if (!hasAllAxes) {
        continue;
      }
      if (match) {
        return nullptr;
      }
      match = mesh;
    }
    return match;
  }

 private:
  void ensureInitialized() {
    if (context != nullptr) {
      return;
    }
    context = std::make_unique<mlir::MLIRContext>(
        mlir::MLIRContext::Threading::DISABLED);
    context->loadDialect<mlir::sdy::SdyDialect>();
    diagnosticHandler.emplace(
        context.get(), [](mlir::Diagnostic&) { return mlir::success(); });
    const auto& moduleAttrs = hloModule.frontend_attributes().map();
    if (auto it = moduleAttrs.find(toStringView(kMeshesRoundTripAttr));
        it != moduleAttrs.end()) {
      moduleMeshes = parseAttr<mlir::DictionaryAttr>(it->second);
    }
  }

  const HloModule& hloModule;
  std::unique_ptr<mlir::MLIRContext> context;
  std::optional<mlir::ScopedDiagnosticHandler> diagnosticHandler;
  mlir::DictionaryAttr moduleMeshes;
};

struct ManualComputationInfo {
  std::vector<ParsedMeshInfo> meshes;
  // Set when value shardings had only empty (or missing) meshes and
  // `manual_axes` uniquely identified a module mesh.
  std::optional<ParsedMeshInfo> manualAxesMesh;
  bool allMeshesResolved = false;
  std::string unresolvedMeshName;
  std::string manualAxesDescription;
  // Product of manual axis sizes (1 when manual axes are empty), or
  // std::nullopt if manual axes are unresolved or overflow int64_t.
  std::optional<int64_t> manualAxesSize = 1;
};

void populateXlaManualAxesInfo(const Mesh& mesh,
                               absl::Span<const AxisRef> manualAxes,
                               ManualComputationInfo& info) {
  if (manualAxes.empty()) {
    return;
  }
  absl::Span<const std::string> axisNames = mesh.axis_names();
  std::vector<std::string> formattedAxes;
  formattedAxes.reserve(manualAxes.size());
  std::optional<int64_t> totalSize = 1;
  for (const AxisRef& axisRef : manualAxes) {
    int64_t axisIndex = axisRef.mesh_axis_index();
    if (axisIndex < 0 || axisIndex >= axisNames.size()) {
      totalSize = std::nullopt;
      continue;
    }
    if (axisRef.sub_axis_info().has_value()) {
      formattedAxes.push_back(absl::StrCat("\"", axisNames[axisIndex], "\":(",
                                           axisRef.sub_axis_info()->pre_size,
                                           ")", axisRef.sub_axis_info()->size));
    } else {
      formattedAxes.push_back(absl::StrCat("\"", axisNames[axisIndex], "\""));
    }
    if (totalSize.has_value()) {
      totalSize = checkedMultiply(*totalSize, axisRef.size(mesh));
    }
  }
  if (!formattedAxes.empty()) {
    info.manualAxesDescription =
        absl::StrCat("{", absl::StrJoin(formattedAxes, ", "), "}");
  }
  info.manualAxesSize = totalSize;
}

const NamedSharding* findNamedShardingWithManualAxes(
    const HloSharding& sharding) {
  if (sharding.IsTuple()) {
    for (const HloSharding& element : sharding.tuple_elements()) {
      if (const NamedSharding* found =
              findNamedShardingWithManualAxes(element)) {
        return found;
      }
    }
    return nullptr;
  }
  if (sharding.UseNamedShardingLeaf() &&
      !sharding.named_sharding().manual_axes().empty()) {
    return &sharding.named_sharding();
  }
  return nullptr;
}

// Under HloShardingV3, `LocalToGlobalShape` holds global out shardings while
// its manual computation call operand carries the manual axes.
const NamedSharding* findProducerCallManualAxesSharding(
    const HloInstruction* localToGlobal) {
  for (const HloInstruction* operand : localToGlobal->operands()) {
    const HloInstruction* candidate =
        operand->opcode() == HloOpcode::kGetTupleElement ? operand->operand(0)
                                                         : operand;
    if (candidate->opcode() == HloOpcode::kCall && candidate->has_sharding() &&
        absl::StrContains(candidate->to_apply()->name(),
                          toStringView(kManualComputationFuncName))) {
      if (const NamedSharding* named =
              findNamedShardingWithManualAxes(candidate->sharding())) {
        return named;
      }
    }
  }
  return nullptr;
}

ManualComputationInfo parseManualComputationInfo(
    const HloInstruction* instruction, int64_t numPartitions,
    FrontendMeshParser& parser) {
  ManualComputationInfo info;
  bool isGlobalToLocal = instruction->custom_call_target() ==
                         toStringView(kGlobalToLocalShapeCallTargetName);
  absl::string_view shardingsKey =
      toStringView(isGlobalToLocal ? kInShardings : kOutShardings);
  absl::string_view manualAxesKey = toStringView(kManualAxes);

  const auto& feAttrs = instruction->frontend_attributes().map();
  auto shardingsIt = feAttrs.find(shardingsKey);
  auto manualAxesIt = feAttrs.find(manualAxesKey);
  if (shardingsIt != feAttrs.end() || manualAxesIt != feAttrs.end()) {
    mlir::sdy::MeshAttr primaryMesh;
    if (shardingsIt != feAttrs.end()) {
      if (auto shardings =
              parser.parseAttr<mlir::sdy::TensorShardingPerValueAttr>(
                  shardingsIt->second);
          shardings && !shardings.empty()) {
        bool allResolved = true;
        for (mlir::sdy::TensorShardingAttr sharding :
             shardings.getShardings()) {
          mlir::sdy::MeshAttr mesh =
              mlir::dyn_cast<mlir::sdy::MeshAttr>(sharding.getMeshOrRef());
          if (!mesh) {
            if (auto symRef = mlir::dyn_cast<mlir::FlatSymbolRefAttr>(
                    sharding.getMeshOrRef())) {
              mesh = parser.lookupMesh(symRef.getValue());
              if (!mesh && info.unresolvedMeshName.empty()) {
                info.unresolvedMeshName =
                    absl::StrCat("@", toStringView(symRef.getValue()));
              }
            }
          }
          if (!mesh) {
            allResolved = false;
            continue;
          }
          info.meshes.push_back(parseSdyMesh(mesh, numPartitions));
          if (!primaryMesh || (primaryMesh.empty() && !mesh.empty())) {
            primaryMesh = mesh;
          }
        }
        info.allMeshesResolved = allResolved;
      }
    }

    if (manualAxesIt != feAttrs.end()) {
      auto manualAxes =
          parser.parseAttr<mlir::sdy::ManualAxesAttr>(manualAxesIt->second);
      if (!manualAxes) {
        info.manualAxesSize = std::nullopt;
        info.allMeshesResolved = false;
      } else if (!manualAxes.empty()) {
        std::vector<std::string> axisStrings;
        axisStrings.reserve(manualAxes.getValue().size());
        for (mlir::sdy::AxisRefAttr axis : manualAxes.getValue()) {
          axisStrings.push_back(axis.toString());
        }
        info.manualAxesDescription =
            absl::StrCat("{", absl::StrJoin(axisStrings, ", "), "}");

        mlir::sdy::MeshAttr meshForAxes = primaryMesh;
        if (!meshForAxes || meshForAxes.empty()) {
          if (mlir::sdy::MeshAttr fallback =
                  parser.findUniqueMeshWithAxes(manualAxes.getValue())) {
            meshForAxes = fallback;
            info.manualAxesMesh = parseSdyMesh(fallback, numPartitions);
          }
        }

        std::optional<int64_t> totalSize = 1;
        for (mlir::sdy::AxisRefAttr axis : manualAxes.getValue()) {
          if (!meshForAxes || !meshForAxes.hasAxis(axis.getName())) {
            totalSize = std::nullopt;
            break;
          }
          totalSize = checkedMultiply(*totalSize, axis.getSize(meshForAxes));
          if (!totalSize.has_value()) {
            break;
          }
        }
        info.manualAxesSize = totalSize;
      }
    }
    return info;
  }

  if (!instruction->has_sharding()) {
    return info;
  }
  const HloSharding& hloSharding = instruction->sharding();
  absl::Span<const HloSharding> leaves =
      hloSharding.IsTuple()
          ? absl::Span<const HloSharding>(hloSharding.tuple_elements())
          : absl::MakeConstSpan(&hloSharding, 1);
  if (leaves.empty()) {
    return info;
  }

  bool allResolved = true;
  for (const HloSharding& leaf : leaves) {
    if (!leaf.UseNamedShardingLeaf()) {
      allResolved = false;
      continue;
    }
    info.meshes.push_back(
        parseXlaMesh(leaf.named_sharding().mesh(), numPartitions));
  }
  info.allMeshesResolved = allResolved;

  if (const NamedSharding* manualNamed =
          findNamedShardingWithManualAxes(hloSharding)) {
    populateXlaManualAxesInfo(manualNamed->mesh(), manualNamed->manual_axes(),
                              info);
  } else if (!isGlobalToLocal) {
    if (const NamedSharding* callNamed =
            findProducerCallManualAxesSharding(instruction)) {
      populateXlaManualAxesInfo(callNamed->mesh(), callNamed->manual_axes(),
                                info);
      if (absl::c_all_of(info.meshes, [](const ParsedMeshInfo& mesh) {
            return mesh.isEmpty;
          })) {
        info.manualAxesMesh = parseXlaMesh(callNamed->mesh(), numPartitions);
      }
    }
  }
  return info;
}

bool isDirectIdentityCustomCall(const HloInstruction* instruction) {
  return instruction->operand_count() == 1 &&
         Shape::Equal().IgnoreLayout()(instruction->operand(0)->shape(),
                                       instruction->shape());
}

bool hasIdentityShapes(const HloInstruction* instruction) {
  if (isDirectIdentityCustomCall(instruction)) {
    return true;
  }
  const Shape& resultShape = instruction->shape();
  if (!resultShape.IsTuple() ||
      resultShape.tuple_shapes().size() != instruction->operand_count()) {
    return false;
  }
  for (int64_t i = 0; i < instruction->operand_count(); ++i) {
    if (!Shape::Equal().IgnoreLayout()(instruction->operand(i)->shape(),
                                       resultShape.tuple_shapes(i))) {
      return false;
    }
  }
  return true;
}

// Returns true when `instruction` comes from a manual computation over a single
// device (such as `#sdy.mesh<["x"=1]>` or `#sdy.mesh<[]>`) in a
// single-partition module, where replacing the shape custom call with its
// operand(s) is semantically exact.
bool isDegenerateSinglePartitionCustomCall(const HloInstruction* instruction,
                                           const ManualComputationInfo& info,
                                           int64_t numPartitions) {
  if (numPartitions != 1 || !info.allMeshesResolved || info.meshes.empty() ||
      static_cast<int64_t>(info.meshes.size()) !=
          instruction->operand_count() ||
      info.manualAxesSize != 1 || !hasIdentityShapes(instruction)) {
    return false;
  }
  auto isValidSingleDeviceMesh = [](const ParsedMeshInfo& mesh) {
    return mesh.numDevices == 1 && !mesh.outOfRangeDeviceId.has_value();
  };
  if (info.manualAxesMesh.has_value() &&
      !isValidSingleDeviceMesh(*info.manualAxesMesh)) {
    return false;
  }
  return absl::c_all_of(info.meshes, isValidSingleDeviceMesh);
}

const ParsedMeshInfo* findMismatchedMesh(const ManualComputationInfo& info,
                                         int64_t numPartitions) {
  auto isMismatched = [numPartitions](const ParsedMeshInfo& mesh) {
    return (!mesh.isEmpty && !mesh.isSingleDevice &&
            mesh.numDevices != numPartitions) ||
           mesh.outOfRangeDeviceId.has_value();
  };
  for (const ParsedMeshInfo& mesh : info.meshes) {
    if (isMismatched(mesh)) {
      return &mesh;
    }
  }
  if (info.manualAxesMesh.has_value() && isMismatched(*info.manualAxesMesh)) {
    return &*info.manualAxesMesh;
  }
  return nullptr;
}

const ParsedMeshInfo* selectDiagnosticMesh(const ManualComputationInfo& info,
                                           int64_t numPartitions) {
  if (const ParsedMeshInfo* mismatched =
          findMismatchedMesh(info, numPartitions)) {
    return mismatched;
  }
  for (const ParsedMeshInfo& mesh : info.meshes) {
    if (!mesh.isEmpty) {
      return &mesh;
    }
  }
  if (info.manualAxesMesh.has_value() && !info.manualAxesMesh->isEmpty) {
    return &*info.manualAxesMesh;
  }
  if (!info.meshes.empty()) {
    return &info.meshes.front();
  }
  return info.manualAxesMesh.has_value() ? &*info.manualAxesMesh : nullptr;
}

template <typename GetShapeFn>
std::string formatShapeTuple(int64_t total, GetShapeFn getShape) {
  int64_t count = std::min<int64_t>(total, kMaxDisplayedItems);
  std::vector<std::string> parts;
  parts.reserve(count + (total > count ? 1 : 0));
  for (int64_t i = 0; i < count; ++i) {
    parts.push_back(ShapeUtil::HumanString(getShape(i)));
  }
  if (total > count) {
    parts.push_back("...");
  }
  return absl::StrCat("(", absl::StrJoin(parts, ", "), ")");
}

std::string formatOperandShapes(const HloInstruction& instruction) {
  if (instruction.operand_count() == 1) {
    return ShapeUtil::HumanString(instruction.operand(0)->shape());
  }
  return formatShapeTuple(instruction.operand_count(),
                          [&](int64_t i) -> const Shape& {
                            return instruction.operand(i)->shape();
                          });
}

std::string formatResultShapes(const HloInstruction& instruction) {
  const Shape& shape = instruction.shape();
  if (!shape.IsTuple()) {
    return ShapeUtil::HumanString(shape);
  }
  if (shape.tuple_shapes().size() == 1 && instruction.operand_count() == 1 &&
      !instruction.operand(0)->shape().IsTuple()) {
    return ShapeUtil::HumanString(shape.tuple_shapes(0));
  }
  return formatShapeTuple(
      shape.tuple_shapes().size(),
      [&](int64_t i) -> const Shape& { return shape.tuple_shapes(i); });
}

std::string formatDeviceCount(int64_t numDevices) {
  return absl::StrCat(numDevices, numDevices == 1 ? " device" : " devices");
}

std::string formatSourceLocation(const HloModule& hloModule,
                                 const HloInstruction& instruction) {
  const OpMetadata& metadata = instruction.metadata();
  if (metadata.stack_frame_id() != 0) {
    HloStackFrame frame =
        hloModule.get_stack_frame(StackFrameId{metadata.stack_frame_id()});
    if (!frame.empty()) {
      return absl::StrCat(frame);
    }
  }
  if (!metadata.source_file().empty()) {
    if (metadata.source_line() > 0) {
      return absl::StrCat(metadata.source_file(), ":", metadata.source_line());
    }
    return metadata.source_file();
  }
  return "";
}

absl::Status formatManualComputationError(const HloModule& hloModule,
                                          const HloInstruction& instruction,
                                          const ManualComputationInfo& info,
                                          const ParsedMeshInfo* mesh,
                                          bool runSdyShardingPropagation) {
  int64_t numPartitions = hloModule.config().num_partitions();
  int64_t replicaCount = hloModule.config().replica_count();
  std::string moduleConfig = absl::StrCat("num_partitions=", numPartitions);
  if (replicaCount > 1) {
    absl::StrAppend(&moduleConfig, " and replica_count=", replicaCount);
  }

  std::string manualAxesClause;
  if (!info.manualAxesDescription.empty()) {
    if (info.manualAxesSize.has_value()) {
      manualAxesClause =
          absl::StrCat(" (manual_axes=", info.manualAxesDescription, ", size ",
                       *info.manualAxesSize, ")");
    } else {
      manualAxesClause =
          absl::StrCat(" (manual_axes=", info.manualAxesDescription, ")");
    }
  }

  constexpr absl::string_view kPrefix = "Shardy manual computation (shard_map)";
  std::string meshSubject;
  if (mesh != nullptr && mesh->numDevices.has_value()) {
    meshSubject =
        absl::StrCat(kPrefix, " uses mesh ", mesh->description, " with ",
                     formatDeviceCount(*mesh->numDevices), manualAxesClause);
  }

  std::string headline;
  absl::string_view guidance =
      "Ensure the enclosing computation is compiled with a mesh and partition "
      "count matching the manual computation.";
  if (mesh != nullptr && mesh->outOfRangeDeviceId.has_value() &&
      (mesh->isSingleDevice || mesh->numDevices == numPartitions)) {
    headline = absl::StrCat(
        kPrefix, " uses mesh ", mesh->description, manualAxesClause,
        " with device id ", *mesh->outOfRangeDeviceId, " outside [0, ",
        numPartitions, ") for a module compiled with ", moduleConfig);
  } else if (mesh != nullptr && !mesh->numDevices.has_value()) {
    headline = absl::StrCat(
        kPrefix, " uses mesh ", mesh->description, manualAxesClause,
        " whose device count overflows int64_t and cannot be partitioned for a "
        "module compiled with ",
        moduleConfig);
  } else if (mesh != nullptr && !mesh->isSingleDevice &&
             mesh->numDevices != numPartitions) {
    headline = absl::StrCat(
        meshSubject,
        ", which cannot be partitioned for a module compiled with ",
        moduleConfig);
  } else if (!runSdyShardingPropagation && numPartitions > 1) {
    if (!hloModule.config().use_spmd_partitioning()) {
      absl::StrAppend(&moduleConfig, " and use_spmd_partitioning=false");
    }
    headline =
        !meshSubject.empty()
            ? absl::StrCat(
                  meshSubject,
                  ", which cannot be partitioned because Shardy sharding "
                  "propagation is disabled for a module compiled with ",
                  moduleConfig)
            : absl::StrCat(
                  kPrefix, manualAxesClause,
                  " cannot be partitioned because Shardy sharding "
                  "propagation is disabled for a module compiled with ",
                  moduleConfig);
    guidance =
        "Enable SPMD partitioning with Shardy sharding propagation for this "
        "module.";
  } else if (!meshSubject.empty() && mesh->numDevices == 1 &&
             numPartitions == 1 && info.allMeshesResolved &&
             info.manualAxesSize == 1) {
    headline = absl::StrCat(
        meshSubject,
        ", which has incompatible global and local shapes or shardings for a "
        "module compiled with ",
        moduleConfig);
  } else if (!info.unresolvedMeshName.empty()) {
    headline = absl::StrCat(
        kPrefix, " references unresolved mesh ", info.unresolvedMeshName,
        manualAxesClause,
        " and cannot be partitioned for a module compiled with ", moduleConfig);
  } else if (!meshSubject.empty()) {
    headline = absl::StrCat(
        meshSubject,
        ", which cannot be partitioned for a module compiled with ",
        moduleConfig);
  } else {
    headline = absl::StrCat(
        kPrefix, manualAxesClause,
        " cannot be partitioned for a module compiled with ", moduleConfig);
  }

  bool isGlobalToLocal = instruction.custom_call_target() ==
                         toStringView(kGlobalToLocalShapeCallTargetName);
  std::string operandShapes = formatOperandShapes(instruction);
  std::string resultShapes = formatResultShapes(instruction);
  std::vector<std::string> details = {
      absl::StrCat("instruction %", instruction.name()),
      absl::StrCat("target ", instruction.custom_call_target()),
      isGlobalToLocal ? absl::StrCat("global shape ", operandShapes,
                                     " -> local shape ", resultShapes)
                      : absl::StrCat("local shape ", operandShapes,
                                     " -> global shape ", resultShapes),
  };
  if (!instruction.metadata().op_name().empty()) {
    details.push_back(
        absl::StrCat("op_name=\"", instruction.metadata().op_name(), "\""));
  }
  std::string sourceLocation = formatSourceLocation(hloModule, instruction);
  if (!sourceLocation.empty()) {
    details.push_back(absl::StrCat("source ", sourceLocation));
  }

  return absl::InvalidArgumentError(absl::StrCat(
      headline, " (", absl::StrJoin(details, ", "), "). ", guidance));
}

// When Shardy sharding propagation is disabled, placeholder
// `xla.sdy.GlobalToLocalShape` and `xla.sdy.LocalToGlobalShape` custom calls
// will not be imported by `SdyRoundTripShardMapImportPass` and have no backend
// emitter. Erases verified single-device no-op calls on `num_partitions == 1`
// and rejects all remaining calls with an actionable compile-time diagnostic.
absl::StatusOr<bool> validateOrEraseManualComputationCustomCalls(
    HloModule* hloModule,
    const absl::flat_hash_set<absl::string_view>& executionThreads,
    absl::string_view passName) {
  int64_t numPartitions = hloModule->config().num_partitions();
  FrontendMeshParser parser(*hloModule);
  std::vector<HloInstruction*> toErase;

  // Visit callers before callees so nested manual computations report the
  // outermost mismatch first, while keeping post-order within each computation
  // so `GlobalToLocalShape` precedes its paired `LocalToGlobalShape`.
  std::vector<HloComputation*> computations =
      hloModule->MakeComputationPostOrder(executionThreads);
  for (auto it = computations.rbegin(); it != computations.rend(); ++it) {
    for (HloInstruction* instruction : (*it)->MakeInstructionPostOrder()) {
      if (!isManualComputationShapeCustomCall(instruction)) {
        continue;
      }
      ManualComputationInfo info =
          parseManualComputationInfo(instruction, numPartitions, parser);
      if (!isDegenerateSinglePartitionCustomCall(instruction, info,
                                                 numPartitions)) {
        return formatManualComputationError(
            *hloModule, *instruction, info,
            selectDiagnosticMesh(info, numPartitions),
            /*runSdyShardingPropagation=*/false);
      }
      toErase.push_back(instruction);
    }
  }

  for (HloInstruction* instruction : toErase) {
    HloComputation* computation = instruction->parent();
    if (isDirectIdentityCustomCall(instruction)) {
      HloInstruction* operand = instruction->mutable_operand(0);
      ABSL_RETURN_IF_ERROR(instruction->SafelyDropAllControlDependencies());
      ABSL_RETURN_IF_ERROR(instruction->ReplaceAllUsesWith(operand, passName));
      ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(instruction));
    } else {
      instruction->clear_sharding();
      ABSL_RETURN_IF_ERROR(computation->ReplaceWithNewInstruction(
          instruction, HloInstruction::CreateTuple(instruction->operands()),
          /*preserve_sharding=*/false, /*relay_control_dependency=*/true,
          /*remove_unused_operands=*/false,
          /*preserve_frontend_attributes=*/false));
    }
  }
  return !toErase.empty();
}

// Rejects manual computations whose mesh size (or explicit device IDs) does not
// match the module partition count when running Shardy sharding propagation.
// Modules with `num_partitions == 1` and neither SPMD partitioning nor Shardy
// device-local partitioning enabled are skipped so standalone propagation tests
// that omit `num_partitions` continue to run.
absl::Status validateManualComputationMeshSizes(
    const HloModule& hloModule,
    const absl::flat_hash_set<absl::string_view>& executionThreads,
    const mlir::sdy::PropagationOptions& propagationOptions) {
  int64_t numPartitions = hloModule.config().num_partitions();
  if (numPartitions < 1 ||
      (numPartitions == 1 && !hloModule.config().use_spmd_partitioning() &&
       !mlir::sdy::shardyGeneratesDeviceCode(propagationOptions))) {
    return absl::OkStatus();
  }

  FrontendMeshParser parser(hloModule);
  std::vector<HloComputation*> computations =
      hloModule.MakeComputationPostOrder(executionThreads);
  for (auto it = computations.rbegin(); it != computations.rend(); ++it) {
    for (const HloInstruction* instruction :
         (*it)->MakeInstructionPostOrder()) {
      if (!isManualComputationShapeCustomCall(instruction)) {
        continue;
      }
      ManualComputationInfo info =
          parseManualComputationInfo(instruction, numPartitions, parser);
      if (const ParsedMeshInfo* mismatched =
              findMismatchedMesh(info, numPartitions)) {
        return formatManualComputationError(hloModule, *instruction, info,
                                            mismatched,
                                            /*runSdyShardingPropagation=*/true);
      }
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> eraseInlineableAttrForShardyManualComputations(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& executionThreads) {
  bool changed = false;
  for (HloComputation* computation : module->computations(executionThreads)) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kCall &&
          absl::StrContains(instruction->to_apply()->name(),
                            toStringView(kManualComputationFuncName))) {
        if (std::optional<std::string> inlineable =
                instruction->get_frontend_attribute(
                    parallel::kInlineableAttr)) {
          absl::string_view value = *inlineable;
          TF_RET_CHECK(value == "false" ||
                       value == parallel::kXlaLateInlinePolicy ||
                       value == "auto")
              << "Unexpected inlineable attribute value: " << value;
          instruction->erase_frontend_attribute(parallel::kInlineableAttr);
          // TODO(b/436603025). CallInliner do not inline the Shardy related
          // manual computations based on the callee name. We have to rename the
          // callee to a name such that it can be inlined. If we can remove the
          // special handling in CallInliner, we can remove this renaming.
          module->SetAndUniquifyComputationName(instruction->to_apply(),
                                                "inlineable_callee");
          changed = true;
        }
      }
    }
  }
  return changed;
}

}  // namespace

absl::StatusOr<bool> ShardyXLA::RunImpl(
    HloModule* hloModule,
    const absl::flat_hash_set<absl::string_view>& executionThreads) {
  auto moduleFrontendAttrs = hloModule->frontend_attributes().map();
  bool useTupleArgs = moduleFrontendAttrs.contains(kUseTupleArgs);
  bool importMhloShardings = moduleFrontendAttrs.contains(kImportMhloShardings);

  // If propagation is enabled, we don't need to erase the inlineable attribute
  // for manual computations, since StablehloExportPipeline can handle it.
  if (!runSdyShardingPropagation) {
    ABSL_ASSIGN_OR_RETURN(bool erasedCustomCalls,
                          validateOrEraseManualComputationCustomCalls(
                              hloModule, executionThreads, name()));
    ABSL_ASSIGN_OR_RETURN(bool erasedInlineableAttrs,
                          eraseInlineableAttrForShardyManualComputations(
                              hloModule, executionThreads));
    if (!useTupleArgs) {
      // Nothing more to do.
      return erasedCustomCalls || erasedInlineableAttrs;
    }
  } else {
    ABSL_RETURN_IF_ERROR(validateManualComputationMeshSizes(
        *hloModule, executionThreads, propagationOptions));
  }

  // The auto-spmd flag is present in both the HLO module and the config. Apply
  // auto spmd partitioning if either is true.
  if (hloModule->use_auto_spmd_partitioning() ||
      hloModule->config().use_auto_spmd_partitioning()) {
    hloModule->set_use_auto_spmd_partitioning(true);
  }

  // HLO -> StableHLO
  auto mlirContext = std::make_unique<mlir::MLIRContext>();
  loadAllRequiredDialects(mlirContext.get());
  ABSL_ASSIGN_OR_RETURN(
      mlir::OwningOpRef<mlir::ModuleOp> mlirModule,
      xla::ConvertHloToStablehlo(*mlirContext.get(), hloModule));

  // Store the entry computation layout, input-output alias config, and buffer
  // donors, which will be restored in the end, since MLIR does not preserve
  // those properties.
  ComputationLayout flattenedEntryComputationLayout =
      getFlattenedComputationLayout(hloModule->entry_computation_layout(),
                                    useTupleArgs);
  OriginalParamIndexToFlattenedNum originalParamIndexToFlattenedNum =
      getOriginalParamIndexToFlattenedNum(hloModule);
  HloInputOutputAliasConfig oldInputOutputAliasConfig =
      hloModule->input_output_alias_config();
  HloBufferDonorConfig flattenedBufferDonorsConfig =
      getFlattenedBufferDonorsConfig(hloModule->buffer_donor_config(),
                                     originalParamIndexToFlattenedNum,
                                     useTupleArgs);

  if (runSdyShardingPropagation) {
    propagationOptions.replicaCount = hloModule->config().replica_count();
    propagationOptions.partitionCount = hloModule->config().num_partitions();
    ABSL_RETURN_IF_ERROR(runShardingPropagation(hloModule, mlirModule.get(),
                                                importMhloShardings,
                                                propagationOptions, name()));
  }

  // TODO(b/431836696): Remove once issue is fixed.
  if (useTupleArgs) {
    mlirModule.get()->removeAttr(
        "mhlo.xla_entry_computation_parameter_layouts");
    mlirModule.get()->removeAttr("mhlo.xla_entry_computation_parameter_tiles");
  }

  // StableHlo -> HLO
  HloProto hloProto;
  ABSL_RETURN_IF_ERROR(ConvertStablehloWithManyArgsToHloProto(
      *mlirModule, &hloProto, useTupleArgs));
  ABSL_RETURN_IF_ERROR(
      createFromProtoAndReplaceComputations(hloModule, hloProto.hlo_module()));

  // If the module returns a single tensor as result with sharding,
  // ConvertMlirHloToHlo still generates the tuple and get-tuple-element as the
  // root instructions. We use the TupleSimplifier as a temporary solution.
  CHECK_OK(TupleSimplifier().Run(hloModule));

  hloModule->set_input_output_alias_config(getFlattenedInputOutputAliasConfig(
      oldInputOutputAliasConfig,
      hloModule->entry_computation()->root_instruction()->shape(),
      originalParamIndexToFlattenedNum, useTupleArgs));
  hloModule->set_buffer_donor_config(std::move(flattenedBufferDonorsConfig));

  if (runSdyShardingPropagation &&
      mlir::sdy::shardyGeneratesDeviceCode(propagationOptions)) {
    const HloModuleProto& proto = hloProto.hlo_module();
    if (proto.has_spmd_output_sharding()) {
      ABSL_ASSIGN_OR_RETURN(
          HloSharding hlo_sharding,
          HloSharding::FromProto(proto.spmd_output_sharding()));
      hloModule->set_spmd_output_sharding(std::move(hlo_sharding));
    }
    if (!proto.spmd_parameters_shardings().empty() ||
        proto.has_spmd_output_sharding()) {
      std::vector<HloSharding> param_shardings;
      param_shardings.reserve(proto.spmd_parameters_shardings_size());
      for (const auto& sharding_proto : proto.spmd_parameters_shardings()) {
        ABSL_ASSIGN_OR_RETURN(HloSharding sharding,
                              HloSharding::FromProto(sharding_proto));
        param_shardings.push_back(std::move(sharding));
      }
      hloModule->set_spmd_parameters_shardings(std::move(param_shardings));
    }

    ABSL_RETURN_IF_ERROR(updateEntryComputationLayout(
        hloModule, flattenedEntryComputationLayout));
  } else {
    // Restore entry computation layout.
    *hloModule->mutable_entry_computation_layout() =
        std::move(flattenedEntryComputationLayout);

    ABSL_RETURN_IF_ERROR(
        hlo_sharding_util::CanonicalizeLayoutAfterShardingPropagation(
            hloModule,
            hloModule->config().allow_spmd_sharding_propagation_to_output(),
            hloModule->config()
                .allow_spmd_sharding_propagation_to_parameters()));
  }

  // We don't fully replace the HLO module, so it will continue to have the
  // temporary frontend attributes. So clean them up as XLA won't need them.
  removeFrontendAttributes(
      hloModule, {kUseTupleArgs, kImportMhloShardings, kMeshesRoundTripAttr,
                  kInTupleShardings, kOutTupleShardings});

  return true;
}

namespace {

class ShardyXLAFactory : public HloPassFactory {
 public:
  absl::string_view name() const override { return "shardy-xla"; }

  absl::StatusOr<std::unique_ptr<HloPassInterface>> Create(
      const HloPassContext&, const HloPassOptions& options) const override {
    return std::make_unique<ShardyXLA>(
        options.Get<bool>("run_sharding_propagation").value_or(true));
  }
};

const HloPassFactory* const kShardyXLARegistration =
    RegisterHloPassFactory<ShardyXLAFactory>();

}  // namespace

}  // namespace sdy
}  // namespace xla
