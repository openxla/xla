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

#include "xla/tpu_ctl/ir/xla_tpu_ctl_ops.h"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "xla/tpu_ctl/ir/xla_tpu_ctl_attrs.h"

#define GET_OP_CLASSES
#include "xla/tpu_ctl/ir/xla_tpu_ctl_ops.cc.inc"

namespace xla::tpu_ctl {

namespace {

mlir::LogicalResult VerifyNoUnknownUnprefixedAttributes(mlir::Operation* op) {
  for (mlir::NamedAttribute attr : op->getDiscardableAttrs()) {
    llvm::StringRef name = attr.getName().getValue();
    if (!name.contains('.')) {
      return op->emitOpError()
             << "unexpected attribute '" << name
             << "'; only defined properties and dialect prefixed discardable "
                "attributes are allowed";
    }
  }
  return mlir::success();
}

bool IsZeroDimI32Tensor(mlir::Type type) {
  auto tensor_type = mlir::dyn_cast<mlir::RankedTensorType>(type);
  return tensor_type && tensor_type.getRank() == 0 &&
         tensor_type.getElementType().isSignlessInteger(32);
}

mlir::LogicalResult VerifyStartIndices(mlir::Operation* op,
                                       mlir::ValueRange start_indices,
                                       int64_t expected_rank) {
  if (static_cast<int64_t>(start_indices.size()) != expected_rank) {
    return op->emitOpError()
           << "expected " << expected_rank
           << " start_indices operands to match tensor rank, got "
           << start_indices.size();
  }
  mlir::Type expected_elem_type;
  for (auto [index, val] : llvm::enumerate(start_indices)) {
    auto idx_type = mlir::dyn_cast<mlir::RankedTensorType>(val.getType());
    if (!idx_type || idx_type.getRank() != 0) {
      return op->emitOpError()
             << "start_indices operand #" << index
             << " must be a 0D integer tensor, got " << val.getType();
    }
    mlir::Type elem_type = idx_type.getElementType();
    if (!mlir::isa<mlir::IntegerType>(elem_type) || elem_type.isInteger(1)) {
      return op->emitOpError() << "start_indices operand #" << index
                               << " must have a non boolean integer element "
                                  "type, got "
                               << val.getType();
    }
    if (!expected_elem_type) {
      expected_elem_type = elem_type;
    } else if (elem_type != expected_elem_type) {
      return op->emitOpError()
             << "start_indices operand #" << index << " has element type "
             << elem_type << ", expected " << expected_elem_type
             << " to match start_indices operand #0";
    }
  }
  return mlir::success();
}

}  // namespace

mlir::LogicalResult YieldOp::verify() {
  if (mlir::failed(VerifyNoUnknownUnprefixedAttributes(*this))) {
    return mlir::failure();
  }
  mlir::Operation* parent = getOperation()->getParentOp();
  mlir::TypeRange expected_types = parent->getResultTypes();
  mlir::TypeRange actual_types = getValues().getTypes();
  if (actual_types.size() != expected_types.size()) {
    return emitOpError() << "yields " << actual_types.size()
                         << " values, but parent '" << parent->getName()
                         << "' expects " << expected_types.size();
  }
  for (auto [index, pair] :
       llvm::enumerate(llvm::zip(actual_types, expected_types))) {
    auto [actual, expected] = pair;
    if (actual != expected) {
      return emitOpError() << "operand #" << index << " has type " << actual
                           << ", but parent '" << parent->getName()
                           << "' expects " << expected;
    }
  }
  return mlir::success();
}

mlir::LogicalResult PipelineOp::verify() {
  if (mlir::failed(VerifyNoUnknownUnprefixedAttributes(*this))) {
    return mlir::failure();
  }
  if (getGrid().empty()) {
    return emitOpError("grid must have at least one dimension");
  }
  for (auto [index, bound] : llvm::enumerate(getGrid())) {
    if (!IsZeroDimI32Tensor(bound.getType())) {
      return emitOpError() << "grid operand #" << index
                           << " must be a 0D tensor<i32>, got "
                           << bound.getType();
    }
  }
  if (std::optional<int64_t> level = getBufferingLevel();
      level.has_value() && *level < 1) {
    return emitOpError() << "buffering_level must be >= 1, got " << *level;
  }
  if (std::optional<int64_t> limit = getScopedVmemLimitKib();
      limit.has_value() && *limit <= 0) {
    return emitOpError() << "scoped_vmem_limit_kib must be > 0, got " << *limit;
  }

  mlir::TypeRange init_types = getInits().getTypes();
  mlir::TypeRange result_types = getResults().getTypes();
  if (init_types.size() != result_types.size()) {
    return emitOpError() << "expects result count (" << result_types.size()
                         << ") to match inits count (" << init_types.size()
                         << ")";
  }
  for (auto [index, pair] :
       llvm::enumerate(llvm::zip(init_types, result_types))) {
    auto [init_ty, res_ty] = pair;
    if (init_ty != res_ty) {
      return emitOpError() << "result #" << index << " has type " << res_ty
                           << ", expected init type " << init_ty;
    }
  }

  mlir::Block& block = getBody().front();
  size_t num_grid = getGrid().size();
  size_t expected_args = num_grid + init_types.size();
  if (block.getNumArguments() != expected_args) {
    return emitOpError() << "body block must have " << expected_args
                         << " arguments (" << num_grid << " grid coords + "
                         << init_types.size() << " carries), got "
                         << block.getNumArguments();
  }
  for (size_t i = 0; i < num_grid; ++i) {
    mlir::Type arg_type = block.getArgument(i).getType();
    if (!IsZeroDimI32Tensor(arg_type)) {
      return emitOpError() << "body grid coordinate argument #" << i
                           << " must be a 0D tensor<i32>, got " << arg_type;
    }
  }
  for (size_t i = 0; i < init_types.size(); ++i) {
    mlir::Type arg_type = block.getArgument(num_grid + i).getType();
    if (arg_type != init_types[i]) {
      return emitOpError() << "body carry argument #" << i << " has type "
                           << arg_type << ", expected " << init_types[i];
    }
  }
  if (block.empty() || !mlir::isa<YieldOp>(block.back())) {
    return emitOpError("body block must be terminated by xla_tpu_ctl.yield");
  }
  return mlir::success();
}

mlir::LogicalResult BlockSliceOp::verify() {
  if (mlir::failed(VerifyNoUnknownUnprefixedAttributes(*this))) {
    return mlir::failure();
  }
  auto src_type = mlir::cast<mlir::RankedTensorType>(getSrc().getType());
  auto result_type = mlir::cast<mlir::RankedTensorType>(getResult().getType());
  int64_t rank = src_type.getRank();

  if (mlir::failed(VerifyStartIndices(*this, getStartIndices(), rank))) {
    return mlir::failure();
  }

  llvm::ArrayRef<int64_t> slice_sizes = getSliceSizes();
  if (static_cast<int64_t>(slice_sizes.size()) != rank) {
    return emitOpError() << "expected slice_sizes to have " << rank
                         << " elements to match src rank, got "
                         << slice_sizes.size();
  }
  for (int64_t dim = 0; dim < rank; ++dim) {
    if (slice_sizes[dim] < 0) {
      return emitOpError() << "slice_sizes[" << dim
                           << "] must be non negative, got "
                           << slice_sizes[dim];
    }
    if (!src_type.isDynamicDim(dim) &&
        slice_sizes[dim] > src_type.getDimSize(dim)) {
      return emitOpError() << "slice_sizes[" << dim << "] (" << slice_sizes[dim]
                           << ") exceeds src dimension size ("
                           << src_type.getDimSize(dim) << ")";
    }
  }

  if (result_type.getElementType() != src_type.getElementType()) {
    return emitOpError() << "result element type "
                         << result_type.getElementType()
                         << " does not match src element type "
                         << src_type.getElementType();
  }
  if (result_type.getRank() != rank || !result_type.hasStaticShape() ||
      result_type.getShape() != slice_sizes) {
    return emitOpError() << "result type " << result_type
                         << " must have static shape matching slice_sizes";
  }
  return mlir::success();
}

mlir::LogicalResult BlockUpdateOp::verify() {
  if (mlir::failed(VerifyNoUnknownUnprefixedAttributes(*this))) {
    return mlir::failure();
  }
  auto dst_type = mlir::cast<mlir::RankedTensorType>(getDst().getType());
  auto update_type = mlir::cast<mlir::RankedTensorType>(getUpdate().getType());
  auto result_type = mlir::cast<mlir::RankedTensorType>(getResult().getType());

  if (result_type != dst_type) {
    return emitOpError() << "result type " << result_type
                         << " must match dst type " << dst_type;
  }
  int64_t rank = dst_type.getRank();
  if (update_type.getRank() != rank) {
    return emitOpError() << "update rank (" << update_type.getRank()
                         << ") must match dst rank (" << rank << ")";
  }
  if (update_type.getElementType() != dst_type.getElementType()) {
    return emitOpError() << "update element type "
                         << update_type.getElementType()
                         << " does not match dst element type "
                         << dst_type.getElementType();
  }
  for (int64_t dim = 0; dim < rank; ++dim) {
    if (!dst_type.isDynamicDim(dim) && !update_type.isDynamicDim(dim) &&
        update_type.getDimSize(dim) > dst_type.getDimSize(dim)) {
      return emitOpError() << "update dimension " << dim << " ("
                           << update_type.getDimSize(dim)
                           << ") exceeds dst dimension ("
                           << dst_type.getDimSize(dim) << ")";
    }
  }
  if (mlir::failed(VerifyStartIndices(*this, getStartIndices(), rank))) {
    return mlir::failure();
  }
  return mlir::success();
}

mlir::LogicalResult FusionOp::verify() {
  if (mlir::failed(VerifyNoUnknownUnprefixedAttributes(*this))) {
    return mlir::failure();
  }
  if (std::optional<llvm::StringRef> group = getFusionGroup();
      group.has_value()) {
    if (group->empty()) {
      return emitOpError("fusion_group must not be empty");
    }
    if (!getAllowSplit()) {
      // Stop at the nearest IsolatedFromAbove ancestor so verification remains
      // thread safe under multithreaded pass execution. Cross function
      // duplicates are checked by ExportToStablehloPass.
      mlir::Operation* scope = getOperation();
      while (mlir::Operation* parent = scope->getParentOp()) {
        scope = parent;
        if (scope->hasTrait<mlir::OpTrait::IsIsolatedFromAbove>()) {
          break;
        }
      }
      FusionOp previous;
      scope->walk<mlir::WalkOrder::PreOrder>([&](FusionOp other) {
        if (other.getOperation() == getOperation()) {
          return mlir::WalkResult::interrupt();
        }
        if (!other.getAllowSplit() && other.getFusionGroup() == *group) {
          previous = other;
          return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      });
      if (previous) {
        mlir::InFlightDiagnostic diag =
            emitOpError()
            << "duplicate fusion_group '" << *group
            << "' on non splittable (allow_split = false) fusion; each "
               "MUST_FUSE fusion_group must be unique";
        diag.attachNote(previous.getLoc())
            << "previous fusion with the same fusion_group";
        return diag;
      }
    }
  }
  if (std::optional<int64_t> limit = getScopedVmemLimitKib();
      limit.has_value() && *limit <= 0) {
    return emitOpError() << "scoped_vmem_limit_kib must be > 0, got " << *limit;
  }
  if (std::optional<int64_t> level = getBufferingLevel();
      level.has_value() && *level < 1) {
    return emitOpError() << "buffering_level must be >= 1, got " << *level;
  }
  if (std::optional<int64_t> fuse_limit = getFuseLimit();
      fuse_limit.has_value() && *fuse_limit < 1) {
    return emitOpError() << "fuse_limit must be >= 1, got " << *fuse_limit;
  }

  mlir::Block& block = getBody().front();
  mlir::TypeRange input_types = getInputs().getTypes();
  if (block.getNumArguments() != input_types.size()) {
    return emitOpError() << "body block must have " << input_types.size()
                         << " arguments matching inputs, got "
                         << block.getNumArguments();
  }
  for (auto [index, pair] :
       llvm::enumerate(llvm::zip(block.getArgumentTypes(), input_types))) {
    auto [arg_ty, input_ty] = pair;
    if (arg_ty != input_ty) {
      return emitOpError() << "body argument #" << index << " has type "
                           << arg_ty << ", expected input type " << input_ty;
    }
  }
  if (block.empty() || !mlir::isa<YieldOp>(block.back())) {
    return emitOpError("body block must be terminated by xla_tpu_ctl.yield");
  }

  if (std::optional<mlir::ArrayAttr> spaces = getInMemorySpaces();
      spaces.has_value()) {
    if (spaces->size() != getInputs().size()) {
      return emitOpError() << "in_memory_spaces length (" << spaces->size()
                           << ") must match inputs count ("
                           << getInputs().size() << ")";
    }
    for (auto [index, attr] : llvm::enumerate(*spaces)) {
      if (mlir::isa<mlir::UnitAttr>(attr)) {
        continue;
      }
      auto space_attr = mlir::dyn_cast<MemorySpaceAttr>(attr);
      if (!space_attr) {
        return emitOpError()
               << "in_memory_spaces entry #" << index
               << " must be an #xla_tpu_ctl.memory_space attribute or unit";
      }
      if (auto color_op = getInputs()[index].getDefiningOp<ColorOp>()) {
        if (color_op.getMemorySpace() != space_attr.getValue()) {
          return emitOpError()
                 << "operand #" << index << " has in_memory_spaces constraint "
                 << stringifyMemorySpace(space_attr.getValue())
                 << ", which contradicts defining xla_tpu_ctl.color memory "
                    "space "
                 << stringifyMemorySpace(color_op.getMemorySpace());
        }
      }
    }
  }
  return mlir::success();
}

mlir::LogicalResult ColorOp::verify() {
  if (mlir::failed(VerifyNoUnknownUnprefixedAttributes(*this))) {
    return mlir::failure();
  }
  if (getMemorySpace() == MemorySpace::kHbm) {
    if (getOperation()->getParentOfType<FusionOp>() != nullptr) {
      return emitOpError(
          "HBM color constraint is forbidden inside an xla_tpu_ctl.fusion "
          "body");
    }
    for (mlir::Operation* parent = getOperation()->getParentOp();
         parent != nullptr; parent = parent->getParentOp()) {
      if (auto pipeline = mlir::dyn_cast<PipelineOp>(parent);
          pipeline && pipeline.getPipelined()) {
        return emitOpError(
            "HBM color constraint is forbidden inside a pipelined "
            "xla_tpu_ctl.pipeline body");
      }
    }
  }
  if (getSite() == ColorSite::kProducer) {
    if (auto block_arg = mlir::dyn_cast<mlir::BlockArgument>(getInput())) {
      if (mlir::isa_and_nonnull<PipelineOp>(
              block_arg.getOwner()->getParentOp())) {
        return emitOpError(
            "producer color constraint cannot be applied directly to an "
            "xla_tpu_ctl.pipeline block argument");
      }
    }
  }
  return mlir::success();
}

mlir::LogicalResult LayoutOp::verify() {
  if (mlir::failed(VerifyNoUnknownUnprefixedAttributes(*this))) {
    return mlir::failure();
  }
  LayoutAttr layout = getLayout();
  if (mlir::failed(LayoutAttr::verify([&]() { return emitOpError(); },
                                      layout.getMinorToMajor(),
                                      layout.getTiles()))) {
    return mlir::failure();
  }
  auto input_type = mlir::cast<mlir::RankedTensorType>(getInput().getType());
  int64_t rank = input_type.getRank();
  if (static_cast<int64_t>(layout.getMinorToMajor().size()) != rank) {
    return emitOpError() << "layout minor_to_major length ("
                         << layout.getMinorToMajor().size()
                         << ") must match input tensor rank (" << rank << ")";
  }
  return mlir::success();
}

mlir::LogicalResult WindowConfigOp::verify() {
  if (mlir::failed(VerifyNoUnknownUnprefixedAttributes(*this))) {
    return mlir::failure();
  }
  if (getInput().getDefiningOp() == nullptr) {
    return emitOpError(
        "input must be defined by an operation, not a block argument");
  }
  llvm::ArrayRef<int64_t> output_bounds = getOutputWindowBounds();
  if (output_bounds.empty()) {
    return emitOpError("output_window_bounds must not be empty");
  }
  for (auto [index, bound] : llvm::enumerate(output_bounds)) {
    if (bound <= 0) {
      return emitOpError() << "output_window_bounds[" << index
                           << "] must be > 0, got " << bound;
    }
  }
  auto input_type = mlir::cast<mlir::RankedTensorType>(getInput().getType());
  int64_t rank = input_type.getRank();
  if (static_cast<int64_t>(output_bounds.size()) != rank) {
    return emitOpError() << "output_window_bounds length ("
                         << output_bounds.size()
                         << ") must match input tensor rank (" << rank << ")";
  }
  llvm::ArrayRef<int64_t> kernel_bounds = getKernelWindowBounds();
  if (kernel_bounds.empty()) {
    return emitOpError("kernel_window_bounds must not be empty");
  }
  for (auto [index, bound] : llvm::enumerate(kernel_bounds)) {
    if (bound <= 0) {
      return emitOpError() << "kernel_window_bounds[" << index
                           << "] must be > 0, got " << bound;
    }
  }
  if (static_cast<int64_t>(kernel_bounds.size()) != rank) {
    return emitOpError() << "kernel_window_bounds length ("
                         << kernel_bounds.size()
                         << ") must match input tensor rank (" << rank << ")";
  }
  return mlir::success();
}

}  // namespace xla::tpu_ctl
