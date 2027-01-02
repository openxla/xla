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
#include "xla/backends/gpu/codegen/merge_sorted.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "xla/backends/gpu/codegen/emitters/ir/xla_gpu_ops.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/backends/gpu/codegen/kernels/custom_kernel.h"
#include "xla/backends/gpu/codegen/kernels/ptx_custom_kernel.h"
#include "xla/backends/gpu/codegen/pdl_utils.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter_context.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/kernel_api_builder.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/emitters/type_util.h"
#include "xla/codegen/mlir_kernel_source.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

namespace arith = ::mlir::arith;
namespace scf = ::mlir::scf;
namespace tensor = ::mlir::tensor;

using ::llvm::SmallVector;
using ::mlir::ImplicitLocOpBuilder;
using ::mlir::MLIRContext;
using ::mlir::OpBuilder;
using ::mlir::RankedTensorType;
using ::mlir::Type;
using ::mlir::TypeRange;
using ::mlir::Value;
using ::mlir::ValueRange;
using ::mlir::func::FuncOp;

constexpr int64_t kMaxItemsPerThread = 4;
constexpr int64_t kMaxThreadsPerBlock = 256;
constexpr int64_t kMinThreadsPerBlock = 32;
constexpr int64_t kMaxGridY = 65535;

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

bool HasDefaultDescendingLayout(const Shape& shape) {
  return LayoutUtil::LayoutsInShapesEqual(
      shape,
      ShapeUtil::MakeShapeWithDescendingLayout(shape.element_type(),
                                               shape.dimensions()),
      Layout::Equal().IgnoreMemorySpace().IgnoreElementSize());
}

int64_t BinarySearchSteps(int64_t max_span) {
  return 64 - llvm::countl_zero(static_cast<uint64_t>(max_span));
}

SmallVector<Value> EmitIfElse(
    ImplicitLocOpBuilder& b, Value condition, TypeRange result_types,
    absl::FunctionRef<SmallVector<Value>(ImplicitLocOpBuilder&)> then_fn,
    absl::FunctionRef<SmallVector<Value>(ImplicitLocOpBuilder&)> else_fn) {
  auto if_op =
      scf::IfOp::create(b, result_types, condition, /*withElseRegion=*/true);
  OpBuilder then_b = if_op.getThenBodyBuilder();
  ImplicitLocOpBuilder implicit_then_b(b.getLoc(), then_b);
  scf::YieldOp::create(implicit_then_b, then_fn(implicit_then_b));

  OpBuilder else_b = if_op.getElseBodyBuilder();
  ImplicitLocOpBuilder implicit_else_b(b.getLoc(), else_b);
  scf::YieldOp::create(implicit_else_b, else_fn(implicit_else_b));

  return SmallVector<Value>(if_op.getResults().begin(),
                            if_op.getResults().end());
}

SmallVector<Value> EmitUpdateIf(
    ImplicitLocOpBuilder& b, Value condition, ValueRange values,
    absl::FunctionRef<SmallVector<Value>(ImplicitLocOpBuilder&)>
        updated_values_fn) {
  return EmitIfElse(b, condition, TypeRange(values), updated_values_fn,
                    [&](ImplicitLocOpBuilder&) {
                      return SmallVector<Value>(values.begin(), values.end());
                    });
}

SmallVector<Value> EmitFor(ImplicitLocOpBuilder& b, Value lb, Value ub,
                           Value step, ValueRange init_args,
                           absl::FunctionRef<SmallVector<Value>(
                               ImplicitLocOpBuilder&, Value, ValueRange)>
                               body_fn) {
  auto for_op =
      scf::ForOp::create(b, lb, ub, step, init_args,
                         [](OpBuilder&, mlir::Location, Value, ValueRange) {});
  ImplicitLocOpBuilder body_b(b.getLoc(), for_op.getBody(),
                              for_op.getBody()->begin());
  scf::YieldOp::create(body_b, body_fn(body_b, for_op.getInductionVar(),
                                       for_op.getRegionIterArgs()));
  return SmallVector<Value>(for_op.getResults().begin(),
                            for_op.getResults().end());
}

SmallVector<Value> SyncThreads(ImplicitLocOpBuilder& b, ValueRange tensors) {
  mlir::ResultRange synced =
      SyncThreadsOp::create(b, TypeRange(tensors), tensors,
                            mlir::gpu::BarrierScope::Workgroup)
          .getResults();
  return SmallVector<Value>(synced.begin(), synced.end());
}

// Strict weak ordering matching JAX/NumPy ascending total order:
//   -inf < -finite < (-0.0 == +0.0) < +finite < +inf < (-NaN == +NaN).
Value EmitLessThan(ImplicitLocOpBuilder& b, Value x, Value y,
                   PrimitiveType elem_type) {
  if (primitive_util::IsFloatingPointType(elem_type)) {
    Value olt = arith::CmpFOp::create(b, arith::CmpFPredicate::OLT, x, y);
    Value x_ord = arith::CmpFOp::create(b, arith::CmpFPredicate::ORD, x, x);
    Value y_uno = arith::CmpFOp::create(b, arith::CmpFPredicate::UNO, y, y);
    return arith::OrIOp::create(b, olt, arith::AndIOp::create(b, x_ord, y_uno));
  }
  if (primitive_util::IsSignedIntegralType(elem_type)) {
    return arith::CmpIOp::create(b, arith::CmpIPredicate::slt, x, y);
  }
  return arith::CmpIOp::create(b, arith::CmpIPredicate::ult, x, y);
}

Value EmitNot(ImplicitLocOpBuilder& b, Value cond) {
  return arith::XOrIOp::create(
      b, cond, arith::ConstantIntOp::create(b, b.getI1Type(), 1));
}

SmallVector<Value> MakeCoords(const SmallVector<Value>& batch_coords,
                              Value col) {
  SmallVector<Value> coords(batch_coords.begin(), batch_coords.end());
  coords.push_back(col);
  return coords;
}

// Computes the Merge Path partition point `a_idx` in [max(0, diag - nb),
// min(diag, na)] such that `A[0..a_idx)` and `B[0..diag - a_idx)` form the
// stable prefix of length `diag` (ties break A-before-B).
Value EmitMergePath(
    ImplicitLocOpBuilder& b, Value diag, Value na, Value nb, int64_t num_steps,
    PrimitiveType elem_type,
    absl::FunctionRef<Value(ImplicitLocOpBuilder&, Value)> load_a,
    absl::FunctionRef<Value(ImplicitLocOpBuilder&, Value)> load_b) {
  Value c0 = arith::ConstantIndexOp::create(b, 0);
  Value c1 = arith::ConstantIndexOp::create(b, 1);
  Value diag_gt_nb =
      arith::CmpIOp::create(b, arith::CmpIPredicate::ugt, diag, nb);
  Value lo_init = arith::SelectOp::create(
      b, diag_gt_nb, arith::SubIOp::create(b, diag, nb), c0);
  Value hi_init = arith::MinUIOp::create(b, diag, na);

  SmallVector<Value> bounds = EmitFor(
      b, c0, arith::ConstantIndexOp::create(b, num_steps), c1,
      ValueRange{lo_init, hi_init},
      [&](ImplicitLocOpBuilder& loop_b, Value /*iv*/,
          ValueRange iter_args) -> SmallVector<Value> {
        Value lo = iter_args[0];
        Value hi = iter_args[1];
        Value active =
            arith::CmpIOp::create(loop_b, arith::CmpIPredicate::ult, lo, hi);
        return EmitUpdateIf(
            loop_b, active, ValueRange{lo, hi},
            [&](ImplicitLocOpBuilder& if_b) -> SmallVector<Value> {
              Value mid = arith::AddIOp::create(
                  if_b, lo,
                  arith::ShRUIOp::create(
                      if_b, arith::SubIOp::create(if_b, hi, lo), c1));
              Value b_idx = arith::SubIOp::create(
                  if_b, arith::SubIOp::create(if_b, diag, c1), mid);
              Value a_val = load_a(if_b, mid);
              Value b_val = load_b(if_b, b_idx);
              // If B[b_idx] < A[mid], A[mid] must stay out of the prefix.
              // On ties (B[b_idx] == A[mid]), EmitLessThan is false, so A[mid]
              // enters the prefix first (A-before-B stability).
              Value b_lt_a = EmitLessThan(if_b, b_val, a_val, elem_type);
              Value next_lo = arith::SelectOp::create(
                  if_b, b_lt_a, lo, arith::AddIOp::create(if_b, mid, c1));
              Value next_hi = arith::SelectOp::create(if_b, b_lt_a, mid, hi);
              return {next_lo, next_hi};
            });
      });
  return bounds[0];
}

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> CreateMergeSortedMlirModule(
    MLIRContext& mlir_context, const HloCustomCallInstruction* custom_call,
    const BufferAssignment* buffer_assignment,
    absl::string_view entry_function_name,
    const LaunchDimensions& launch_dimensions, int64_t num_threads,
    int64_t items_per_thread, int64_t tile_size, int64_t num_tiles,
    int64_t batch_size, const emitters::KernelArguments::Options& arg_options) {
  mlir::OpBuilder builder(&mlir_context);
  auto loc = mlir::NameLoc::get(builder.getStringAttr(custom_call->name()));
  mlir::OwningOpRef<mlir::ModuleOp> module = llvm_ir::CreateMlirModuleOp(loc);

  const Shape& lhs_shape = custom_call->operand(0)->shape();
  const Shape& rhs_shape = custom_call->operand(1)->shape();
  int64_t rank = lhs_shape.dimensions().size();
  int64_t n = lhs_shape.dimensions(rank - 1);
  int64_t m = rhs_shape.dimensions(rank - 1);
  int64_t total = n + m;
  PrimitiveType elem_type = lhs_shape.element_type();

  const Shape& out_keys_shape = custom_call->shape().tuple_shapes(0);
  const Shape& out_indices_shape = custom_call->shape().tuple_shapes(1);
  bool force_64_bit = ShapeUtil::ByteSizeOf(out_keys_shape) >
                          std::numeric_limits<int32_t>::max() ||
                      ShapeUtil::ByteSizeOf(out_indices_shape) >
                          std::numeric_limits<int32_t>::max();
  emitters::SetIndexDataLayout(*module, *custom_call, force_64_bit);

  ABSL_ASSIGN_OR_RETURN(
      FuncOp entry_func,
      emitters::EmitKernelApi(*module, *custom_call, buffer_assignment,
                              GetDefaultBufferAlignment(), entry_function_name,
                              arg_options));
  SetBackendKind(&mlir_context, entry_func, BackendKind::kGpu);

  ImplicitLocOpBuilder b(loc, entry_func);
  b.setInsertionPointToStart(entry_func.addEntryBlock());

  Value lhs = entry_func.getArgument(0);
  Value rhs = entry_func.getArgument(1);
  Value out_keys = entry_func.getArgument(2);
  Value out_indices = entry_func.getArgument(3);

  Type mlir_elem_type = emitters::PrimitiveTypeToMlirType(elem_type, b);
  Type i32_type = b.getI32Type();

  SmallVector<Value> ids =
      MlirKernelEmitter::EmitThreadAndBlockIds(b, launch_dimensions);
  Value tid = ids[0];
  Value block_x = ids[3];
  Value block_y = ids[4];

  Value c0 = arith::ConstantIndexOp::create(b, 0);
  Value c1 = arith::ConstantIndexOp::create(b, 1);
  Value c2 = arith::ConstantIndexOp::create(b, 2);
  Value n_val = arith::ConstantIndexOp::create(b, n);
  Value m_val = arith::ConstantIndexOp::create(b, m);
  Value total_val = arith::ConstantIndexOp::create(b, total);
  Value tile_size_val = arith::ConstantIndexOp::create(b, tile_size);

  Value tile_start = arith::MulIOp::create(b, block_x, tile_size_val);
  Value tile_end = arith::MinUIOp::create(
      b, arith::AddIOp::create(b, tile_start, tile_size_val), total_val);

  int64_t grid_y = std::min<int64_t>(batch_size, kMaxGridY);
  Value batch_limit = arith::ConstantIndexOp::create(b, batch_size);
  Value batch_step = arith::ConstantIndexOp::create(b, grid_y);

  auto emit_batch_row = [&](ImplicitLocOpBuilder& row_b, Value batch_idx,
                            Value cur_keys,
                            Value cur_indices) -> SmallVector<Value> {
    // Delinearize batch_idx into coordinates for dims [0, rank - 1).
    SmallVector<Value> batch_coords(rank - 1);
    Value rem = batch_idx;
    for (int64_t d = rank - 2; d >= 0; --d) {
      Value dim_size =
          arith::ConstantIndexOp::create(row_b, lhs_shape.dimensions(d));
      batch_coords[d] = arith::RemUIOp::create(row_b, rem, dim_size);
      rem = arith::DivUIOp::create(row_b, rem, dim_size);
    }

    // O(1) disjoint fast path:
    //   left_first  <=> !(rhs[0] < lhs[n - 1])  (lhs[n - 1] <= rhs[0])
    //   right_first <=> rhs[m - 1] < lhs[0]
    Value a_last = tensor::ExtractOp::create(
        row_b, lhs,
        MakeCoords(batch_coords, arith::ConstantIndexOp::create(row_b, n - 1)));
    Value b_first =
        tensor::ExtractOp::create(row_b, rhs, MakeCoords(batch_coords, c0));
    Value left_first =
        EmitNot(row_b, EmitLessThan(row_b, b_first, a_last, elem_type));

    Value b_last = tensor::ExtractOp::create(
        row_b, rhs,
        MakeCoords(batch_coords, arith::ConstantIndexOp::create(row_b, m - 1)));
    Value a_first =
        tensor::ExtractOp::create(row_b, lhs, MakeCoords(batch_coords, c0));
    Value right_first = EmitLessThan(row_b, b_last, a_first, elem_type);
    Value is_disjoint = arith::OrIOp::create(row_b, left_first, right_first);

    return EmitIfElse(
        row_b, is_disjoint,
        TypeRange{cur_keys.getType(), cur_indices.getType()},
        [&](ImplicitLocOpBuilder& fast_b) -> SmallVector<Value> {
          Value out_k = cur_keys;
          Value out_i = cur_indices;
          for (int64_t item = 0; item < items_per_thread; ++item) {
            Value lane_off = arith::AddIOp::create(
                fast_b, tid,
                arith::ConstantIndexOp::create(fast_b, item * num_threads));
            Value pos = arith::AddIOp::create(fast_b, tile_start, lane_off);
            Value in_bounds = arith::CmpIOp::create(
                fast_b, arith::CmpIPredicate::ult, pos, tile_end);
            SmallVector<Value> updated = EmitUpdateIf(
                fast_b, in_bounds, ValueRange{out_k, out_i},
                [&](ImplicitLocOpBuilder& w_b) -> SmallVector<Value> {
                  SmallVector<Value> kv = EmitIfElse(
                      w_b, left_first, TypeRange{mlir_elem_type, i32_type},
                      [&](ImplicitLocOpBuilder& lf_b) -> SmallVector<Value> {
                        Value in_lhs = arith::CmpIOp::create(
                            lf_b, arith::CmpIPredicate::ult, pos, n_val);
                        Value key = EmitIfElse(
                            lf_b, in_lhs, TypeRange{mlir_elem_type},
                            [&](ImplicitLocOpBuilder& l_b)
                                -> SmallVector<Value> {
                              return {tensor::ExtractOp::create(
                                  l_b, lhs, MakeCoords(batch_coords, pos))};
                            },
                            [&](ImplicitLocOpBuilder& r_b)
                                -> SmallVector<Value> {
                              Value r_pos =
                                  arith::SubIOp::create(r_b, pos, n_val);
                              return {tensor::ExtractOp::create(
                                  r_b, rhs, MakeCoords(batch_coords, r_pos))};
                            })[0];
                        Value src_idx =
                            arith::IndexCastOp::create(lf_b, i32_type, pos);
                        return {key, src_idx};
                      },
                      [&](ImplicitLocOpBuilder& rf_b) -> SmallVector<Value> {
                        Value in_rhs = arith::CmpIOp::create(
                            rf_b, arith::CmpIPredicate::ult, pos, m_val);
                        return EmitIfElse(
                            rf_b, in_rhs, TypeRange{mlir_elem_type, i32_type},
                            [&](ImplicitLocOpBuilder& r_b)
                                -> SmallVector<Value> {
                              Value key = tensor::ExtractOp::create(
                                  r_b, rhs, MakeCoords(batch_coords, pos));
                              Value src = arith::IndexCastOp::create(
                                  r_b, i32_type,
                                  arith::AddIOp::create(r_b, n_val, pos));
                              return {key, src};
                            },
                            [&](ImplicitLocOpBuilder& l_b)
                                -> SmallVector<Value> {
                              Value l_pos =
                                  arith::SubIOp::create(l_b, pos, m_val);
                              Value key = tensor::ExtractOp::create(
                                  l_b, lhs, MakeCoords(batch_coords, l_pos));
                              Value src = arith::IndexCastOp::create(
                                  l_b, i32_type, l_pos);
                              return {key, src};
                            });
                      });
                  SmallVector<Value> dst_coords = MakeCoords(batch_coords, pos);
                  Value next_k =
                      tensor::InsertOp::create(w_b, kv[0], out_k, dst_coords);
                  Value next_i =
                      tensor::InsertOp::create(w_b, kv[1], out_i, dst_coords);
                  return {next_k, next_i};
                });
            out_k = updated[0];
            out_i = updated[1];
          }
          return {out_k, out_i};
        },
        [&](ImplicitLocOpBuilder& merge_b) -> SmallVector<Value> {
          // Step 1: Determine CTA slice [a0, a1) in A and [b0, b1) in B.
          Value a0, a1;
          if (num_tiles == 1) {
            a0 = c0;
            a1 = n_val;
          } else {
            Value diag_shmem = AllocateSharedOp::create(
                merge_b, RankedTensorType::get({2}, i32_type));
            Value is_search_thread = arith::CmpIOp::create(
                merge_b, arith::CmpIPredicate::ult, tid, c2);
            diag_shmem = EmitUpdateIf(
                merge_b, is_search_thread, ValueRange{diag_shmem},
                [&](ImplicitLocOpBuilder& s_b) -> SmallVector<Value> {
                  Value is_first = arith::CmpIOp::create(
                      s_b, arith::CmpIPredicate::eq, tid, c0);
                  Value diag = arith::SelectOp::create(s_b, is_first,
                                                       tile_start, tile_end);
                  int64_t global_steps = BinarySearchSteps(std::min(n, m));
                  Value part_a = EmitMergePath(
                      s_b, diag, n_val, m_val, global_steps, elem_type,
                      [&](ImplicitLocOpBuilder& lb, Value idx) {
                        return tensor::ExtractOp::create(
                                   lb, lhs, MakeCoords(batch_coords, idx))
                            .getResult();
                      },
                      [&](ImplicitLocOpBuilder& lb, Value idx) {
                        return tensor::ExtractOp::create(
                                   lb, rhs, MakeCoords(batch_coords, idx))
                            .getResult();
                      });
                  Value part_a_i32 =
                      arith::IndexCastOp::create(s_b, i32_type, part_a);
                  return {tensor::InsertOp::create(s_b, part_a_i32, diag_shmem,
                                                   ValueRange{tid})};
                })[0];
            diag_shmem = SyncThreads(merge_b, ValueRange{diag_shmem})[0];
            a0 = arith::IndexCastOp::create(
                merge_b, merge_b.getIndexType(),
                tensor::ExtractOp::create(merge_b, diag_shmem, ValueRange{c0}));
            a1 = arith::IndexCastOp::create(
                merge_b, merge_b.getIndexType(),
                tensor::ExtractOp::create(merge_b, diag_shmem, ValueRange{c1}));
          }

          // Clamp bounds so unsorted inputs (UB by contract) stay strictly
          // in-bounds and never cause an illegal memory access.
          a1 = arith::MaxUIOp::create(merge_b, a0, a1);
          Value tile_len_expected =
              arith::SubIOp::create(merge_b, tile_end, tile_start);
          Value b0 = arith::SubIOp::create(merge_b, tile_start, a0);
          Value tile_na = arith::MinUIOp::create(
              merge_b, arith::SubIOp::create(merge_b, a1, a0),
              tile_len_expected);
          Value rem_b = arith::SubIOp::create(merge_b, m_val, b0);
          Value tile_nb = arith::MinUIOp::create(
              merge_b,
              arith::SubIOp::create(merge_b, tile_len_expected, tile_na),
              rem_b);
          Value tile_len = arith::AddIOp::create(merge_b, tile_na, tile_nb);
          Value tile_last_idx = arith::SelectOp::create(
              merge_b,
              arith::CmpIOp::create(merge_b, arith::CmpIPredicate::ugt,
                                    tile_len, c0),
              arith::SubIOp::create(merge_b, tile_len, c1), c0);

          // Step 2: Coalesced load of A[a0..a1) followed by B[b0..b1) into
          // shared memory.
          Value keys_shmem = AllocateSharedOp::create(
              merge_b, RankedTensorType::get({tile_size}, mlir_elem_type));
          Value out_keys_shmem = AllocateSharedOp::create(
              merge_b, RankedTensorType::get({tile_size}, mlir_elem_type));
          Value idx_shmem = AllocateSharedOp::create(
              merge_b, RankedTensorType::get({tile_size}, i32_type));

          for (int64_t item = 0; item < items_per_thread; ++item) {
            Value s_idx = arith::AddIOp::create(
                merge_b, tid,
                arith::ConstantIndexOp::create(merge_b, item * num_threads));
            Value in_tile = arith::CmpIOp::create(
                merge_b, arith::CmpIPredicate::ult, s_idx, tile_len);
            keys_shmem = EmitUpdateIf(
                merge_b, in_tile, ValueRange{keys_shmem},
                [&](ImplicitLocOpBuilder& ld_b) -> SmallVector<Value> {
                  Value from_a = arith::CmpIOp::create(
                      ld_b, arith::CmpIPredicate::ult, s_idx, tile_na);
                  Value val = EmitIfElse(
                      ld_b, from_a, TypeRange{mlir_elem_type},
                      [&](ImplicitLocOpBuilder& a_b) -> SmallVector<Value> {
                        Value ga = arith::AddIOp::create(a_b, a0, s_idx);
                        return {tensor::ExtractOp::create(
                            a_b, lhs, MakeCoords(batch_coords, ga))};
                      },
                      [&](ImplicitLocOpBuilder& b_b) -> SmallVector<Value> {
                        Value gb = arith::AddIOp::create(
                            b_b, b0,
                            arith::SubIOp::create(b_b, s_idx, tile_na));
                        return {tensor::ExtractOp::create(
                            b_b, rhs, MakeCoords(batch_coords, gb))};
                      })[0];
                  return {tensor::InsertOp::create(ld_b, val, keys_shmem,
                                                   ValueRange{s_idx})};
                })[0];
          }
          keys_shmem = SyncThreads(merge_b, ValueRange{keys_shmem})[0];

          // Step 3: Per-thread SMEM Merge Path + K-element register serial
          // merge.
          Value t_diag0 = arith::MinUIOp::create(
              merge_b,
              arith::MulIOp::create(
                  merge_b, tid,
                  arith::ConstantIndexOp::create(merge_b, items_per_thread)),
              tile_len);
          int64_t smem_steps = BinarySearchSteps(tile_size / 2);
          Value a_cur = EmitMergePath(
              merge_b, t_diag0, tile_na, tile_nb, smem_steps, elem_type,
              [&](ImplicitLocOpBuilder& lb, Value idx) {
                return tensor::ExtractOp::create(lb, keys_shmem,
                                                 ValueRange{idx})
                    .getResult();
              },
              [&](ImplicitLocOpBuilder& lb, Value idx) {
                return tensor::ExtractOp::create(
                           lb, keys_shmem,
                           ValueRange{arith::AddIOp::create(lb, tile_na, idx)})
                    .getResult();
              });
          Value b_cur = arith::SubIOp::create(merge_b, t_diag0, a_cur);

          Value n_plus_b0 = arith::AddIOp::create(merge_b, n_val, b0);
          for (int64_t item = 0; item < items_per_thread; ++item) {
            Value has_a = arith::CmpIOp::create(
                merge_b, arith::CmpIPredicate::ult, a_cur, tile_na);
            Value has_b = arith::CmpIOp::create(
                merge_b, arith::CmpIPredicate::ult, b_cur, tile_nb);
            Value safe_a =
                arith::MinUIOp::create(merge_b, a_cur, tile_last_idx);
            Value safe_b = arith::MinUIOp::create(
                merge_b, arith::AddIOp::create(merge_b, tile_na, b_cur),
                tile_last_idx);
            Value ka = tensor::ExtractOp::create(merge_b, keys_shmem,
                                                 ValueRange{safe_a});
            Value kb = tensor::ExtractOp::create(merge_b, keys_shmem,
                                                 ValueRange{safe_b});
            Value kb_lt_ka = EmitLessThan(merge_b, kb, ka, elem_type);
            Value take_b = arith::AndIOp::create(
                merge_b, has_b,
                arith::OrIOp::create(merge_b, EmitNot(merge_b, has_a),
                                     kb_lt_ka));

            Value chosen_key = arith::SelectOp::create(merge_b, take_b, kb, ka);
            Value src_a = arith::AddIOp::create(merge_b, a0, a_cur);
            Value src_b = arith::AddIOp::create(merge_b, n_plus_b0, b_cur);
            Value chosen_src = arith::IndexCastOp::create(
                merge_b, i32_type,
                arith::SelectOp::create(merge_b, take_b, src_b, src_a));

            Value next_a = arith::AddIOp::create(merge_b, a_cur, c1);
            Value next_b = arith::AddIOp::create(merge_b, b_cur, c1);
            a_cur = arith::SelectOp::create(merge_b, take_b, a_cur, next_a);
            b_cur = arith::SelectOp::create(merge_b, take_b, next_b, b_cur);

            Value local_pos = arith::AddIOp::create(
                merge_b, t_diag0,
                arith::ConstantIndexOp::create(merge_b, item));
            Value valid = arith::CmpIOp::create(
                merge_b, arith::CmpIPredicate::ult, local_pos, tile_len);
            SmallVector<Value> updated = EmitUpdateIf(
                merge_b, valid, ValueRange{out_keys_shmem, idx_shmem},
                [&](ImplicitLocOpBuilder& st_b) -> SmallVector<Value> {
                  Value nk = tensor::InsertOp::create(
                      st_b, chosen_key, out_keys_shmem, ValueRange{local_pos});
                  Value ni = tensor::InsertOp::create(
                      st_b, chosen_src, idx_shmem, ValueRange{local_pos});
                  return {nk, ni};
                });
            out_keys_shmem = updated[0];
            idx_shmem = updated[1];
          }

          SmallVector<Value> synced =
              SyncThreads(merge_b, ValueRange{out_keys_shmem, idx_shmem});
          out_keys_shmem = synced[0];
          idx_shmem = synced[1];

          Value out_k = cur_keys;
          Value out_i = cur_indices;
          for (int64_t item = 0; item < items_per_thread; ++item) {
            Value s_idx = arith::AddIOp::create(
                merge_b, tid,
                arith::ConstantIndexOp::create(merge_b, item * num_threads));
            Value in_tile = arith::CmpIOp::create(
                merge_b, arith::CmpIPredicate::ult, s_idx, tile_len);
            SmallVector<Value> updated = EmitUpdateIf(
                merge_b, in_tile, ValueRange{out_k, out_i},
                [&](ImplicitLocOpBuilder& wb_b) -> SmallVector<Value> {
                  Value g_pos = arith::AddIOp::create(wb_b, tile_start, s_idx);
                  SmallVector<Value> dst_coords =
                      MakeCoords(batch_coords, g_pos);
                  Value kv = tensor::ExtractOp::create(wb_b, out_keys_shmem,
                                                       ValueRange{s_idx});
                  Value iv = tensor::ExtractOp::create(wb_b, idx_shmem,
                                                       ValueRange{s_idx});
                  Value nk =
                      tensor::InsertOp::create(wb_b, kv, out_k, dst_coords);
                  Value ni =
                      tensor::InsertOp::create(wb_b, iv, out_i, dst_coords);
                  return {nk, ni};
                });
            out_k = updated[0];
            out_i = updated[1];
          }
          return {out_k, out_i};
        });
  };

  if (batch_size <= kMaxGridY) {
    SmallVector<Value> out = emit_batch_row(b, block_y, out_keys, out_indices);
    out_keys = out[0];
    out_indices = out[1];
  } else {
    SmallVector<Value> out = EmitFor(
        b, block_y, batch_limit, batch_step, ValueRange{out_keys, out_indices},
        [&](ImplicitLocOpBuilder& loop_b, Value batch_idx,
            ValueRange iter_args) {
          return emit_batch_row(loop_b, batch_idx, iter_args[0], iter_args[1]);
        });
    out_keys = out[0];
    out_indices = out[1];
  }

  mlir::func::ReturnOp::create(b, ValueRange{out_keys, out_indices});
  return module;
}

}  // namespace

AsyncThunkSequence EmitMergeSorted(const HloCustomCallInstruction* custom_call,
                                   ThunkEmitterContext* thunk_emitter_context) {
  TF_RET_CHECK(custom_call->operand_count() == 2);
  TF_RET_CHECK(custom_call->output_to_operand_aliasing().empty());
  const Shape& lhs_shape = custom_call->operand(0)->shape();
  const Shape& rhs_shape = custom_call->operand(1)->shape();
  TF_RET_CHECK(lhs_shape.IsArray() && rhs_shape.IsArray());
  TF_RET_CHECK(!lhs_shape.is_dynamic() && !rhs_shape.is_dynamic());
  TF_RET_CHECK(lhs_shape.element_type() == rhs_shape.element_type());
  TF_RET_CHECK(IsSupportedMergeSortedType(lhs_shape.element_type()));
  int64_t rank = lhs_shape.dimensions().size();
  TF_RET_CHECK(rank >= 1 && rhs_shape.dimensions().size() == rank);
  int64_t n = lhs_shape.dimensions(rank - 1);
  int64_t m = rhs_shape.dimensions(rank - 1);
  TF_RET_CHECK(n > 0 && m > 0);
  TF_RET_CHECK(n <= std::numeric_limits<int32_t>::max() - m);
  int64_t total = n + m;
  int64_t batch_size = 1;
  for (int64_t d = 0; d < rank - 1; ++d) {
    TF_RET_CHECK(lhs_shape.dimensions(d) == rhs_shape.dimensions(d));
    batch_size *= lhs_shape.dimensions(d);
  }
  TF_RET_CHECK(batch_size > 0);

  TF_RET_CHECK(custom_call->shape().IsTuple() &&
               custom_call->shape().tuple_shapes().size() == 2);
  const Shape& out_keys_shape = custom_call->shape().tuple_shapes(0);
  const Shape& out_indices_shape = custom_call->shape().tuple_shapes(1);
  TF_RET_CHECK(out_keys_shape.IsArray() && out_indices_shape.IsArray());
  TF_RET_CHECK(!out_keys_shape.is_dynamic() && !out_indices_shape.is_dynamic());
  Shape expected_keys_shape = lhs_shape;
  expected_keys_shape.set_dimensions(rank - 1, total);
  TF_RET_CHECK(ShapeUtil::Compatible(out_keys_shape, expected_keys_shape));
  TF_RET_CHECK(ShapeUtil::Compatible(
      out_indices_shape,
      ShapeUtil::ChangeElementType(expected_keys_shape, S32)));

  TF_RET_CHECK(HasDefaultDescendingLayout(lhs_shape));
  TF_RET_CHECK(HasDefaultDescendingLayout(rhs_shape));
  TF_RET_CHECK(HasDefaultDescendingLayout(out_keys_shape));
  TF_RET_CHECK(HasDefaultDescendingLayout(out_indices_shape));

  int64_t items_per_thread = kMaxItemsPerThread;
  int64_t num_threads = kMaxThreadsPerBlock;
  if (total <= 512) {
    items_per_thread = 2;
    int64_t needed_threads = (total + items_per_thread - 1) / items_per_thread;
    num_threads = std::clamp<int64_t>(
        static_cast<int64_t>(llvm::PowerOf2Ceil(needed_threads)),
        kMinThreadsPerBlock, kMaxThreadsPerBlock);
  } else if (total <= 1024) {
    items_per_thread = 4;
    num_threads = 256;
  } else if (total <= 32768) {
    // Increase CTA count to saturate SMs on small/medium single-row merges.
    items_per_thread = 2;
    num_threads = 128;
  } else if (total <= 262144) {
    items_per_thread = 4;
    num_threads = 128;
  }
  int64_t tile_size = num_threads * items_per_thread;
  int64_t num_tiles = (total + tile_size - 1) / tile_size;
  int64_t grid_y = std::min<int64_t>(batch_size, kMaxGridY);

  LaunchDimensions launch_dimensions(se::BlockDim(num_tiles, grid_y, 1),
                                     se::ThreadDim(num_threads, 1, 1));

  const bool use_pdl = IsPdlEnabled(
      custom_call->GetModule()->config().debug_options(),
      thunk_emitter_context->gpu_device_info().gpu_compute_capability());
  // Under PDL, CUDA can launch this kernel before a predecessor's global stores
  // finish draining, so non-read-only operands cannot use non-coherent
  // (`ld.global.nc`) loads.
  const emitters::KernelArguments::Options arg_options{
      .require_readonly_for_invariance = use_pdl};
  ABSL_ASSIGN_OR_RETURN(
      emitters::KernelArguments kernel_arguments,
      emitters::KernelArguments::Create(
          thunk_emitter_context->buffer_assignment(),
          GetDefaultBufferAlignment(), custom_call, arg_options));
  int devices_in_process =
      thunk_emitter_context->gpu_topology().num_devices_per_process();

  std::string op_name(custom_call->name());
  std::string fingerprint = absl::StrCat(
      "MergeSorted(", emitters::GetArgumentFingerprint(kernel_arguments.args()),
      ")",
      custom_call->ToString(
          HloPrintOptions::Fingerprint().set_print_original_value(false)),
      ",T=", tile_size, ",P=", num_threads, use_pdl ? ",pdl," : ",",
      launch_dimensions.ToString());

  auto compile = [&]() -> Future<KernelReuseCache::Entry> {
    std::string sanitized_kernel_name =
        thunk_emitter_context->GetSanitizedUniqueName(op_name);

    BorrowedMlirContext borrowed_context =
        thunk_emitter_context->BorrowMlirContext();
    MLIRContext* mlir_context = borrowed_context->get();
    mlir_context->appendDialectRegistry(
        MlirKernelEmitter::GetDialectRegistry());
    mlir_context->loadAllAvailableDialects();

    ABSL_ASSIGN_OR_RETURN(
        mlir::OwningOpRef<mlir::ModuleOp> mlir_module,
        CreateMergeSortedMlirModule(*mlir_context, custom_call,
                                    &thunk_emitter_context->buffer_assignment(),
                                    sanitized_kernel_name, launch_dimensions,
                                    num_threads, items_per_thread, tile_size,
                                    num_tiles, batch_size, arg_options));

    GpuKernelSpec spec(std::move(sanitized_kernel_name), launch_dimensions,
                       kernel_arguments, std::nullopt, use_pdl);
    MlirKernelDefinition kernel_def(
        spec, MlirKernelSource(nullptr, std::move(mlir_module)));
    return thunk_emitter_context->kernel_compiler()
        ->CompileToTargetBinary(std::move(kernel_def), fingerprint,
                                std::move(borrowed_context),
                                *custom_call->GetModule(), /*unroll_factor=*/0)
        .Map([spec = std::move(spec)](std::vector<uint8_t> cubin) mutable {
          KernelReuseCache::Entry entry{
              std::string{spec.name()}, spec.launch_dimensions(),
              /*shmem_bytes=*/0,
              std::make_shared<const std::vector<uint8_t>>(std::move(cubin))};
          entry.use_pdl = spec.use_pdl();
          return entry;
        });
  };

  auto [kernel_future, cached] =
      thunk_emitter_context->kernel_cache().GetWithStatus(
          fingerprint, kernel_arguments, compile);
  if (cached) {
    VLOG(2) << op_name << " reuses previously compiled merge_sorted kernel";
  }

  Thunk::ThunkInfo thunk_info = Thunk::ThunkInfo::WithProfileAnnotation(
      custom_call, thunk_emitter_context->GetNextThunkId());

  return kernel_future.Map([thunk_info = std::move(thunk_info),
                            devices_in_process, use_pdl](
                               const KernelReuseCache::Kernel& compiled) mutable
                           -> absl::StatusOr<ThunkSequence> {
    GpuKernelSpec spec(compiled.spec.name(), compiled.spec.launch_dimensions(),
                       compiled.spec.kernel_arguments(), std::nullopt, use_pdl);
    ABSL_ASSIGN_OR_RETURN(
        CustomKernel custom_kernel,
        kernel::CreateSharedCubinCustomKernel(spec, compiled.binary));
    return ThunkSequence::Of<CustomKernelThunk>(
        std::move(thunk_info), std::move(custom_kernel),
        spec.kernel_arguments(), devices_in_process, spec.use_pdl());
  });
}

}  // namespace xla::gpu
