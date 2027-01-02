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

#include "xla/backends/gpu/hlo/transforms/composite_rewriter.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/permutation_util.h"
#include "xla/service/decision.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace {

absl::StatusOr<DotDimensionNumbers> ParseDimensionNumbers(
    absl::string_view composite_attributes) {
  mlir::MLIRContext context;
  mlir::Attribute attr = mlir::parseAttribute(composite_attributes, &context);
  mlir::DictionaryAttr dict_attrs = mlir::dyn_cast<mlir::DictionaryAttr>(attr);
  if (!dict_attrs.contains("dimension_numbers")) {
    return absl::InvalidArgumentError(
        "dimension_numbers are not set in composite attributes");
  }

  mlir::ArrayAttr dim_numbers =
      mlir::dyn_cast<mlir::ArrayAttr>(dict_attrs.get("dimension_numbers"));
  if (!dim_numbers || dim_numbers.size() != 2) {
    return absl::InvalidArgumentError(
        "dimension_numbers must be array of size 2");
  }

  mlir::ArrayAttr contracting = mlir::dyn_cast<mlir::ArrayAttr>(dim_numbers[0]);
  mlir::ArrayAttr batch = mlir::dyn_cast<mlir::ArrayAttr>(dim_numbers[1]);
  if (!contracting || contracting.size() != 2 || !batch || batch.size() != 2) {
    return absl::InvalidArgumentError(
        "invalid contracting or batch dimensions");
  }

  mlir::ArrayAttr lhs_contracting =
      mlir::dyn_cast<mlir::ArrayAttr>(contracting[0]);
  mlir::ArrayAttr rhs_contracting =
      mlir::dyn_cast<mlir::ArrayAttr>(contracting[1]);
  mlir::ArrayAttr lhs_batch = mlir::dyn_cast<mlir::ArrayAttr>(batch[0]);
  mlir::ArrayAttr rhs_batch = mlir::dyn_cast<mlir::ArrayAttr>(batch[1]);

  if (!lhs_contracting || !rhs_contracting || !lhs_batch || !rhs_batch) {
    return absl::InvalidArgumentError("Invalid dimension_numbers structure");
  }

  DotDimensionNumbers dnums;
  for (mlir::Attribute dim : lhs_contracting) {
    dnums.add_lhs_contracting_dimensions(
        mlir::cast<mlir::IntegerAttr>(dim).getInt());
  }
  for (mlir::Attribute dim : rhs_contracting) {
    dnums.add_rhs_contracting_dimensions(
        mlir::cast<mlir::IntegerAttr>(dim).getInt());
  }
  for (mlir::Attribute dim : lhs_batch) {
    dnums.add_lhs_batch_dimensions(mlir::cast<mlir::IntegerAttr>(dim).getInt());
  }
  for (mlir::Attribute dim : rhs_batch) {
    dnums.add_rhs_batch_dimensions(mlir::cast<mlir::IntegerAttr>(dim).getInt());
  }
  return dnums;
}

Decision IsScaledDotComposite(const HloInstruction* instruction) {
  if (instruction->opcode() != HloOpcode::kCall) {
    return Decision::Forbid("instruction is not a call");
  }
  auto call = Cast<HloCallInstruction>(instruction);
  if (!call->is_composite()) {
    return Decision::Forbid(
        absl::StrCat(instruction->name(), " is not composite"));
  }
  if (!call->has_frontend_attributes()) {
    return Decision::Forbid("No frontend attributes");
  }
  std::optional<std::string> composite_name =
      call->get_frontend_attribute("composite.name");
  if (!composite_name.has_value() || *composite_name != "xla.scaled_dot") {
    return Decision::Forbid(
        composite_name.has_value()
            ? absl::StrCat("composite.name is not xla.scaled_dot: ",
                           *composite_name)
            : "composite.name attribute is missing");
  }
  return Decision::Allow();
}

Decision HasSupportedDimensionNumbers(
    const DotDimensionNumbers& dot_dimension_numbers) {
  if (dot_dimension_numbers.lhs_contracting_dimensions_size() != 1 ||
      dot_dimension_numbers.rhs_contracting_dimensions_size() != 1) {
    return Decision::Forbid(
        absl::StrCat("Expected 1 contracting dimension on LHS and RHS, got: ",
                     dot_dimension_numbers.DebugString()));
  }
  if (dot_dimension_numbers.lhs_batch_dimensions_size() > 1 ||
      dot_dimension_numbers.rhs_batch_dimensions_size() > 1) {
    return Decision::Forbid(
        absl::StrCat("Expected at most 1 batch dimension on LHS and RHS, got: ",
                     dot_dimension_numbers.DebugString()));
  }
  return Decision::Allow();
}

absl::Status RewriteScaledDot(
    HloComputation* computation, HloCallInstruction* call,
    const DotDimensionNumbers& dot_dimension_numbers) {
  PrecisionConfig precision{};
  precision.mutable_operand_precision()->Resize(2, PrecisionConfig::DEFAULT);
  auto* scaled_dot =
      computation->AddInstruction(HloInstruction::CreateScaledDot(
          call->shape(), call->mutable_operand(0), call->mutable_operand(1),
          call->mutable_operand(2), call->mutable_operand(3),
          dot_dimension_numbers, precision));
  scaled_dot->set_metadata(call->metadata());
  ABSL_RETURN_IF_ERROR(call->ReplaceAllUsesWith(scaled_dot));
  ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(call));
  return absl::OkStatus();
}

bool IsSupportedMergeSortedType(PrimitiveType type) {
  switch (type) {
    case F16:
    case BF16:
    case F32:
    case F64:
    case S8:
    case S16:
    case S32:
    case S64:
    case U8:
    case U16:
    case U32:
    case U64:
      return true;
    default:
      return false;
  }
}

// Returns the merge dimension, or std::nullopt if the composite attributes do
// not contain a valid one.
std::optional<int64_t> GetMergeSortedDimension(const HloCallInstruction* call) {
  std::optional<std::string> composite_attributes =
      call->get_frontend_attribute("composite.attributes");
  if (!composite_attributes.has_value()) {
    return std::nullopt;
  }
  mlir::MLIRContext context;
  auto attributes = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
      mlir::parseAttribute(*composite_attributes, &context));
  if (!attributes) {
    return std::nullopt;
  }
  auto dimension = attributes.getAs<mlir::IntegerAttr>("dimension");
  if (!dimension || !dimension.getType().isSignlessInteger() ||
      dimension.getType().getIntOrFloatBitWidth() > 64) {
    return std::nullopt;
  }
  return dimension.getInt();
}

// Checks the operands and the result against version 0 of the
// `xla.merge_sorted` contract:
//   (T[..., n, ...], T[..., m, ...]) ->
//       (T[..., n + m, ...], s32[..., n + m, ...])
Decision CanRewriteMergeSorted(const HloCallInstruction* call,
                               int64_t dimension) {
  if (call->get_frontend_attribute("composite.version").value_or("0") != "0") {
    return Decision::Forbid("unsupported composite version");
  }
  if (call->operand_count() != 2) {
    return Decision::Forbid("expected 2 operands");
  }
  const Shape& lhs = call->operand(0)->shape();
  const Shape& rhs = call->operand(1)->shape();
  if (!lhs.IsArray() || !rhs.IsArray() || lhs.is_dynamic() ||
      rhs.is_dynamic()) {
    return Decision::Forbid("operands must be static arrays");
  }
  if (!IsSupportedMergeSortedType(lhs.element_type())) {
    return Decision::Forbid(absl::StrCat(
        "unsupported element type: ", PrimitiveType_Name(lhs.element_type())));
  }
  const int64_t rank = lhs.dimensions().size();
  if (rhs.dimensions().size() != rank) {
    return Decision::Forbid("operands must have the same rank");
  }
  if (dimension < 0 || dimension >= rank) {
    return Decision::Forbid("dimension is out of range");
  }
  if (ShapeUtil::IsZeroElementArray(lhs) ||
      ShapeUtil::IsZeroElementArray(rhs)) {
    return Decision::Forbid("operands must not be empty");
  }
  Shape expected_rhs = lhs;
  expected_rhs.set_dimensions(dimension, rhs.dimensions(dimension));
  if (!ShapeUtil::Compatible(rhs, expected_rhs)) {
    return Decision::Forbid(
        "operands must match in element type and non-merge dimensions");
  }
  // The returned permutation is s32.
  const int64_t lhs_dim = lhs.dimensions(dimension);
  const int64_t rhs_dim = rhs.dimensions(dimension);
  if (lhs_dim > std::numeric_limits<int32_t>::max() - rhs_dim) {
    return Decision::Forbid("merged dimension does not fit in s32");
  }
  const int64_t merged_size = lhs_dim + rhs_dim;
  if (call->shape().is_dynamic()) {
    return Decision::Forbid("result must be static");
  }
  Shape merged_keys = lhs;
  merged_keys.set_dimensions(dimension, merged_size);
  const Shape expected_result = ShapeUtil::MakeTupleShape(
      {merged_keys, ShapeUtil::ChangeElementType(merged_keys, S32)});
  if (!ShapeUtil::Compatible(call->shape(), expected_result)) {
    return Decision::Forbid("unexpected result shape");
  }
  return Decision::Allow();
}

// `__gpu$MergeSorted` merges along the last dimension, so other dimensions are
// transposed into that position and back.
absl::Status RewriteMergeSorted(HloComputation* computation,
                                HloCallInstruction* call, int64_t dimension) {
  const OpMetadata* metadata = &call->metadata();
  HloInstruction* lhs = call->mutable_operand(0);
  HloInstruction* rhs = call->mutable_operand(1);
  const int64_t rank = lhs->shape().dimensions().size();

  // The replacement is not a composite, but should keep any other attributes.
  call->erase_frontend_attribute("composite.name");
  call->erase_frontend_attribute("composite.attributes");
  call->erase_frontend_attribute("composite.version");

  HloInstruction* replacement;
  if (dimension == rank - 1) {
    replacement = computation->AddInstruction(
        HloInstruction::CreateCustomCall(call->shape(), {lhs, rhs},
                                         kMergeSortedCustomCallTarget),
        metadata);
  } else {
    std::vector<int64_t> to_last;
    to_last.reserve(rank);
    for (int64_t i = 0; i < rank; ++i) {
      if (i != dimension) {
        to_last.push_back(i);
      }
    }
    to_last.push_back(dimension);
    const std::vector<int64_t> from_last = InversePermutation(to_last);

    auto transpose_to_last = [&](HloInstruction* operand) {
      return computation->AddInstruction(
          HloInstruction::CreateTranspose(
              ShapeUtil::PermuteDimensions(to_last, operand->shape()), operand,
              to_last),
          metadata);
    };
    const Shape& keys_shape = call->shape().tuple_shapes(0);
    const Shape& indices_shape = call->shape().tuple_shapes(1);
    HloInstruction* merged = computation->AddInstruction(
        HloInstruction::CreateCustomCall(
            ShapeUtil::MakeTupleShape(
                {ShapeUtil::PermuteDimensions(to_last, keys_shape),
                 ShapeUtil::PermuteDimensions(to_last, indices_shape)}),
            {transpose_to_last(lhs), transpose_to_last(rhs)},
            kMergeSortedCustomCallTarget),
        metadata);
    if (call->has_frontend_attributes()) {
      merged->set_frontend_attributes(call->frontend_attributes());
    }
    auto transpose_result = [&](int64_t index, const Shape& shape) {
      HloInstruction* element = computation->AddInstruction(
          HloInstruction::CreateGetTupleElement(merged, index), metadata);
      return computation->AddInstruction(
          HloInstruction::CreateTranspose(shape, element, from_last), metadata);
    };
    replacement = computation->AddInstruction(
        HloInstruction::CreateTuple({transpose_result(0, keys_shape),
                                     transpose_result(1, indices_shape)}),
        metadata);
  }
  return computation
      ->ReplaceInstruction(call, replacement, /*preserve_sharding=*/false,
                           /*relay_control_dependency=*/true)
      .status();
}

// Rewrites `instruction` if it is an eligible `xla.merge_sorted` composite.
// Anything else is left unchanged, so that CallInliner falls back to the
// decomposition of the composite.
absl::StatusOr<bool> MaybeRewriteMergeSorted(HloComputation* computation,
                                             HloInstruction* instruction) {
  auto* call = DynCast<HloCallInstruction>(instruction);
  if (call == nullptr || !call->is_composite() ||
      call->get_frontend_attribute("composite.name") != "xla.merge_sorted") {
    return false;
  }
  const HloModuleConfig& config = computation->parent()->config();
  if (!config.debug_options()
           .xla_gpu_experimental_enable_merge_sorted_emitter()) {
    return false;
  }
  // SPMD partitioning cannot shard the batch dimensions of an opaque custom
  // call and would gather the full operands on every device.
  if (config.num_partitions() > 1) {
    VLOG(3) << "Not rewriting " << call->name()
            << ": multiple partitions are not supported";
    return false;
  }
  std::optional<int64_t> dimension = GetMergeSortedDimension(call);
  if (!dimension.has_value()) {
    VLOG(3) << "Not rewriting " << call->name()
            << ": missing or invalid dimension attribute";
    return false;
  }
  if (Decision d = CanRewriteMergeSorted(call, *dimension); !d) {
    VLOG(3) << "Not rewriting " << call->name() << ": " << d.Explain();
    return false;
  }
  ABSL_RETURN_IF_ERROR(RewriteMergeSorted(computation, call, *dimension));
  return true;
}

const HloPassFactory* const kCompositeRewriterRegistration =
    RegisterHloPassFactory<DefaultHloPassFactory<CompositeRewriter>>(
        "composite-rewriter");

}  // namespace

absl::StatusOr<bool> CompositeRewriter::RewriteComputation(
    HloComputation* computation) {
  bool changed = false;
  for (HloInstruction* instruction : computation->MakeInstructionPostOrder()) {
    ABSL_ASSIGN_OR_RETURN(bool rewrote_merge_sorted,
                          MaybeRewriteMergeSorted(computation, instruction));
    if (rewrote_merge_sorted) {
      changed = true;
      continue;
    }
    if (Decision d = IsScaledDotComposite(instruction); !d) {
      VLOG(5) << d.Explain();
      continue;
    }
    auto* call = Cast<HloCallInstruction>(instruction);
    std::optional<std::string> composite_attributes =
        call->get_frontend_attribute("composite.attributes");
    if (!composite_attributes.has_value()) {
      return absl::InvalidArgumentError(
          "composite.attributes is not set for xla.scaled_dot");
    }
    ABSL_ASSIGN_OR_RETURN(DotDimensionNumbers dot_dimension_numbers,
                          ParseDimensionNumbers(*composite_attributes));

    if (Decision d = HasSupportedDimensionNumbers(dot_dimension_numbers); !d) {
      LOG(ERROR) << d.Explain();
      continue;
    }

    ABSL_RETURN_IF_ERROR(
        RewriteScaledDot(computation, call, dot_dimension_numbers));
    changed = true;
  }
  return changed;
}

absl::StatusOr<bool> CompositeRewriter::RunImpl(
    HloModule* module, const absl::flat_hash_set<absl::string_view>&) {
  bool changed = false;
  for (HloComputation* computation : module->computations()) {
    ABSL_ASSIGN_OR_RETURN(bool result, RewriteComputation(computation));
    changed |= result;
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
