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

#include "xla/codegen/tiling/tiling_space.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/numeric/bits.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"
#include "xla/codegen/tiling/tile.h"
#include "xla/codegen/tiling/tiling_util.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

std::string HloPtrToString(const HloInstruction* hlo) {
  return hlo == nullptr ? "nullptr" : hlo->ToString();
}

bool HasIndexWiseVariadic(const HloFusionAdaptor& fusion) {
  return absl::c_any_of(fusion.MakeInstructionPostOrder(),
                        [](const HloInstructionAdaptor& instr) {
                          return IsIndexWiseVariadic(instr.instruction());
                        });
}

bool IsTwoShotCollective(const HloInstruction& hlo) {
  absl::StatusOr<GpuBackendConfig> gpu_config =
      hlo.backend_config<GpuBackendConfig>();
  return gpu_config.ok() &&
         gpu_config->collective_backend_config().kernel_strategy() ==
             CollectiveBackendConfig::KERNEL_STRATEGY_TRITON_TWO_SHOT;
}

}  // namespace

int64_t GetResultDimensionOffset(const HloInstruction& hlo,
                                 int64_t result_index) {
  if (!hlo.shape().IsTuple()) {
    return result_index * hlo.shape().dimensions().size();
  }
  if (!IsIndexWiseVariadic(hlo)) {
    return 0;
  }
  int64_t offset = 0;
  for (int64_t i = 0; i < result_index; ++i) {
    offset += hlo.shape().tuple_shapes(i).dimensions().size();
  }
  return offset;
}

bool IsIndexWiseVariadic(const HloInstruction& hlo) {
  return HloPredicateIsOp<HloOpcode::kAllGather, HloOpcode::kReduceScatter>(
             &hlo) &&
         hlo.operand_count() > 1;
}

llvm::DenseMap<SymbolicExpr, SymbolicExpr> GetTileSizeReplacementMap(
    const TilingSpace& tiling_space) {
  mlir::MLIRContext* ctx = tiling_space.mlir_context();
  llvm::SmallVector<TilingSpace::DimensionInfo, 4> dims =
      tiling_space.dimensions();
  const bool has_per_output_tiles = tiling_space.HasPerOutputTiles();
  llvm::DenseMap<SymbolicExpr, SymbolicExpr> replacement_map;
  for (const TilingSpace::DimensionInfo& dim : dims) {
    const int64_t tile_size = *dim.tile_size;
    replacement_map[CreateSymbolExpr(dim.id.value(), dims.size(), ctx)] =
        CreateSymbolicConstant(tile_size, ctx);
    // If the tile size covers the dimension, replace the dimension with 0,
    // except for a variadic peer-buffer dimension that the scheduler pushes out
    // of bounds on padded programs.
    const bool is_variadic_peer_buffer_dim =
        has_per_output_tiles && dim.peer_dim.has_value() &&
        dim.peer_dim->mode == TilingSpace::PeerIndexing::kPerPeerBuffer;
    if (tiling_space.GetNumTiles(dim) == 1 && !is_variadic_peer_buffer_dim) {
      replacement_map[CreateDimExpr(dim.id.value(), ctx)] =
          CreateSymbolicConstant(0, ctx);
    }
  }
  return replacement_map;
}

std::string TilingSpace::DimensionInfo::ToString() const {
  std::stringstream ss;
  absl::string_view type_str = "sequential";
  if (type == DimensionSemantics::kParallel) {
    type_str = "parallel";
  } else if (type == DimensionSemantics::kReplica) {
    type_str = "replica";
  }
  ss << id << " type: " << type_str << " size: " << dimension_size;
  if (tile_size.has_value()) {
    ss << " tile size: " << *tile_size;
  }
  ss << " dim ID:" << dim_position << " hlo: " << HloPtrToString(hlo);
  return ss.str();
}

void TilingSpace::AppendDimension(const HloInstruction* hlo,
                                  int64_t dim_position, int64_t dim_size,
                                  DimensionSemantics dim_type) {
  dimensions_.push_back(DimensionInfo{TiledDimId(dimensions_.size()), dim_size,
                                      dim_type, hlo, dim_position});
  hlo_to_dimension_[std::make_pair(hlo, dim_position)] = &dimensions_.back();
}

void TilingSpace::AppendRTVar(const HloInstruction* hlo, int64_t operand_id,
                              const HloInstruction* rt_var,
                              int64_t upper_bound) {
  rt_vars_.push_back(RTVarInfo{
      static_cast<int64_t>(rt_vars_.size()),
      Interval{0, upper_bound},
      rt_var,
  });
  hlo_to_rt_var_[std::make_pair(hlo, operand_id)] = &rt_vars_.back();
}

absl::Status TilingSpace::ProcessInstruction(const HloInstruction& hlo) {
  switch (hlo.opcode()) {
    case HloOpcode::kDot:
    case HloOpcode::kScaledDot:
      ProcessDotLike(hlo);
      break;
    case HloOpcode::kReduce:
      ProcessReduce(hlo);
      break;
    case HloOpcode::kAllGather:
      // TODO(b/579307586): Remove collective-specific check once phase-based
      // collective codegen supersedes `kReplica` tiling.
      if (IsTwoShotCollective(hlo)) {
        ABSL_RETURN_IF_ERROR(AddReplicaDimensions(
            hlo, Cast<HloAllGatherInstruction>(&hlo)->all_gather_dimension(),
            PeerIndexing::kPerPeerBuffer));
      }
      break;
    case HloOpcode::kReduceScatter:
      ABSL_RETURN_IF_ERROR(AddReplicaDimensions(
          hlo, Cast<HloReduceScatterInstruction>(&hlo)->scatter_dimension(),
          PeerIndexing::kStridedWithinShard));
      break;
    case HloOpcode::kScan:
      return ProcessScan(hlo);
    case HloOpcode::kDynamicSlice:
      ProcessDynamicSlice(hlo);
      break;
    case HloOpcode::kGather:
      return ProcessGather(hlo);
    case HloOpcode::kGetTupleElement:
      ProcessGetTupleElement(hlo);
      break;
    case HloOpcode::kRaggedDot:
      ProcessRaggedDot(hlo);
      break;
    default:
      if (HloInstruction::IsOpElementwise(hlo.opcode())) {
        for (int64_t i = 0; i < hlo.shape().dimensions().size(); ++i) {
          auto it = hlo_to_dimension_.find(std::make_pair(&hlo, i));
          if (it != hlo_to_dimension_.end()) {
            const DimensionInfo* dim_info = it->second;
            for (const HloInstruction* operand : hlo.operands()) {
              if (operand->shape().dimensions().size() ==
                  hlo.shape().dimensions().size()) {
                hlo_to_dimension_[std::make_pair(operand, i)] = dim_info;
              }
            }
          }
        }
      }
      // TODO(goncharov): should have a explicit list of supported instructions?
      break;
  }
  return absl::OkStatus();
}

// Add dot contraction dimensions in the order of contracting dimensions.
void TilingSpace::ProcessDotLike(const HloInstruction& hlo) {
  const Shape& lhs_shape = hlo.operand(0)->shape();
  const DotDimensionNumbers& dim_numbers = hlo.dot_dimension_numbers();
  int64_t output_rank = hlo.shape().dimensions().size();
  for (auto [index, contracting_dim_id] :
       llvm::enumerate(dim_numbers.lhs_contracting_dimensions())) {
    AppendDimension(&hlo, output_rank + index,
                    lhs_shape.dimensions(contracting_dim_id),
                    DimensionSemantics::kSequential);
  }
}

// Add reduction dimensions.
void TilingSpace::ProcessReduce(const HloInstruction& hlo) {
  auto reduce = Cast<HloReduceInstruction>(&hlo);
  const Shape& input_shape = reduce->operand(0)->shape();
  int64_t output_rank = GetFirstShape(reduce).dimensions().size();
  for (auto [index, reduction_dim_id] : llvm::enumerate(reduce->dimensions())) {
    AppendDimension(&hlo, output_rank + index,
                    input_shape.dimensions(reduction_dim_id),
                    DimensionSemantics::kSequential);
  }
}

// Adds a `kReplica` dimension for each output of `hlo` and links it to
// `peer_dim` (gather dim for two-shot all-gather, scatter dim for
// reduce-scatter). One-shot all-gathers derive the peer from the output tile
// offset and need no extra dimension.
absl::Status TilingSpace::AddReplicaDimensions(const HloInstruction& hlo,
                                               int64_t peer_dim,
                                               PeerIndexing mode) {
  const int64_t num_replicas = Cast<HloCollectiveInstruction>(&hlo)
                                   ->device_list()
                                   ->num_devices_per_group();
  if (num_replicas <= 1) {
    return absl::OkStatus();
  }
  const int64_t num_results = hlo.operand_count();
  const int64_t total_result_dims = GetResultDimensionOffset(hlo, num_results);
  for (int64_t result_index = 0; result_index < num_results; ++result_index) {
    auto it = hlo_to_dimension_.find(std::make_pair(
        &hlo, GetResultDimensionOffset(hlo, result_index) + peer_dim));
    if (it == hlo_to_dimension_.end()) {
      return absl::UnimplementedError(absl::StrCat(
          "Peer dimension ", peer_dim, " of output ", result_index, " of ",
          hlo.name(),
          " could not be located in the tiling space. Only get-tuple-element "
          "and elementwise instructions are supported between a ",
          HloOpcodeString(hlo.opcode()), " and the fusion root."));
    }
    const TiledDimId peer_dim_id = it->second->id;
    AppendDimension(&hlo, total_result_dims + result_index, num_replicas,
                    DimensionSemantics::kReplica);
    dimensions_[peer_dim_id.value()].peer_dim =
        PeerDimInfo{dimensions_.back().id, mode};
  }
  return absl::OkStatus();
}

// Register sequential dimensions and RTVars for a kRaggedDot instruction.
//
// --- kRaggedNonContracting ---
//   Shape: LHS (M_total, K) × RHS (G, K, N) × group_sizes (G,) → (M_total, N)
//   G is NOT in the output → registered as kSequential outer loop.
//   K (contracting) → kSequential.
//   M, N are already kParallel from root processing.
//
//   RTVar (ragged_dot, 2): group_size[g]
//     Array RTVar indexed by the G sequential dim's loop IV.
//     Used to build the runtime M-dimension upper-bound mask.
//   last_m (= sum of group_sizes[0..g-1]):
//     NOT an RTVar.  The emitter maintains it as a loop-carried iter_arg
//     of the G scf::ForOp and adds it directly to M pointer arithmetic.
//
// --- kRaggedContracting ---
//   Shape: LHS (M_total, K) × RHS (K, N) × group_sizes (G,) → (G, K, N)
//   G IS in the output (dim 0) → kParallel (from root processing).
//   Programs are assigned to (g, k_tile, n_tile) output tiles.
//   G is a tile-ownership dimension, never a scan loop.
//   M (ragged contracting) → kSequential (inner accumulation per tile).
//
//   RTVar (ragged_dot, 2):  group_size[g]
//     Bounds the M sequential loop for each group.
//   RTVar (ragged_dot, -1): start_m[g]   (absolute M offset / prefix sum)
//     Provides the absolute M offset.  G is kParallel so no loop-carried
//     last_m.  How each of these RTVars is materialized at emit time (a
//     per-iteration load vs. an explicit prefix-sum loop) is decided by the
//     emitter based on the ragged-dot variant; see EmitRaggedDot.
void TilingSpace::ProcessRaggedDot(const HloInstruction& hlo) {
  const auto* ragged_dot = Cast<HloRaggedDotInstruction>(&hlo);
  const RaggedDotDimensionNumbers& ragged_dims =
      ragged_dot->ragged_dot_dimension_numbers();
  const DotDimensionNumbers& dot_dims = ragged_dims.dot_dimension_numbers();

  const int64_t lhs_ragged_dim = ragged_dims.lhs_ragged_dimensions(0);
  const Shape& lhs_shape = hlo.operand(0)->shape();
  const HloInstruction* group_sizes_hlo = hlo.operand(2);
  const int64_t M_total = lhs_shape.dimensions(lhs_ragged_dim);

  // Determine the ragged mode by checking where the ragged dim appears.
  const bool is_batch =
      absl::c_count(dot_dims.lhs_batch_dimensions(), lhs_ragged_dim) > 0;
  const bool is_contracting =
      absl::c_count(dot_dims.lhs_contracting_dimensions(), lhs_ragged_dim) > 0;

  const int64_t output_rank =
      static_cast<int64_t>(hlo.shape().dimensions().size());

  if (is_batch) {
    // kRaggedBatch: output [B_total, M, N] — all kParallel (from root).
    // K contracting → kSequential.  Identical to ProcessDotLike.
    for (auto [index, lhs_k_dim] :
         llvm::enumerate(dot_dims.lhs_contracting_dimensions())) {
      AppendDimension(
          &hlo,
          /*dim_position=*/output_rank + static_cast<int64_t>(index),
          lhs_shape.dimensions(lhs_k_dim), DimensionSemantics::kSequential);
    }
    return;  // No RTVar needed — computation = regular batched dot.
  }

  if (!is_contracting) {
    // kRaggedNonContracting — G is not in the output; it runs as a sequential
    // outer loop. Register G as kSequential outer loop (dim_position =
    // output_rank + 0). G = RHS size along the group dimension (works for both
    // non-batched [G] and batched [B, G] group_sizes tensors).
    const int64_t G =
        hlo.operand(1)->shape().dimensions(ragged_dims.rhs_group_dimensions(0));
    AppendDimension(&hlo, /*dim_position=*/output_rank, G,
                    DimensionSemantics::kSequential);

    // Register K contracting dimension(s) as kSequential (dim_position =
    // output_rank + 1 + i).
    for (auto [index, lhs_k_dim] :
         llvm::enumerate(dot_dims.lhs_contracting_dimensions())) {
      AppendDimension(
          &hlo,
          /*dim_position=*/output_rank + 1 + static_cast<int64_t>(index),
          lhs_shape.dimensions(lhs_k_dim), DimensionSemantics::kSequential);
    }

    // group_size[g]: array RTVar — at emit time load group_sizes[g_loop_iv].
    // The emitter uses this to mask the M dimension: offs_m < group_size_g.
    // last_m is NOT registered here; it is a loop-carried iter_arg maintained
    // by the emitter (see EmitRaggedDot, kRaggedNonContracting).
    AppendRTVar(&hlo, /*operand_id=*/2, group_sizes_hlo,
                /*upper_bound=*/M_total);
    return;
  }

  // kRaggedContracting: G is kParallel (output dim 0, from grid).
  // Grid = G × K × N.
  // M sequential (inner accumulation); start_m computed as prefix sum.
  AppendDimension(&hlo, /*dim_position=*/output_rank, M_total,
                  DimensionSemantics::kSequential);

  // group_size[g]: RTVar bounding the M sequential loop per group.
  // Keyed at operand_id=2.  Materialized by the emitter as a load of
  // group_sizes[g] (see EmitRaggedDot, kRaggedContracting).
  AppendRTVar(&hlo, /*operand_id=*/2, group_sizes_hlo,
              /*upper_bound=*/M_total);

  // start_m[g]: absolute M offset for the group.  Keyed at the sentinel
  // operand_id=-1 to distinguish it from the group_size RTVar above (both
  // reference the same group_sizes hlo).  Materialized by the emitter as an
  // explicit prefix sum over group_sizes[0..g-1] (see EmitRaggedDot,
  // kRaggedContracting), since G is kParallel and there is no loop-carried
  // last_m to accumulate it.
  AppendRTVar(&hlo, /*operand_id=*/-1, group_sizes_hlo,
              /*upper_bound=*/M_total);
}

// Ensure scan dimensions are sequential within the thread block.
absl::Status TilingSpace::ProcessScan(const HloInstruction& hlo) {
  auto scan = Cast<HloScanInstruction>(&hlo);
  int64_t scan_dim_idx = scan->scan_dimension();

  auto it = hlo_to_dimension_.find(std::make_pair(&hlo, scan_dim_idx));
  if (it == hlo_to_dimension_.end()) {
    // Otherwise the scan dimension would stay parallel and each block would
    // compute an independent prefix sum of its tile.
    return absl::UnimplementedError(absl::StrCat(
        "Scan dimension ", scan_dim_idx, " of ", hlo.name(),
        " could not be located in the tiling space. Only get-tuple-element and "
        "elementwise instructions are supported between a scan and the fusion "
        "root."));
  }

  dimensions_[it->second->id.value()].type = DimensionSemantics::kSequential;
  dimensions_[it->second->id.value()].hlo = &hlo;
  return absl::OkStatus();
}

// Add offsets of dynamic slice.
void TilingSpace::ProcessDynamicSlice(const HloInstruction& hlo) {
  auto ds = Cast<HloDynamicSliceInstruction>(&hlo);
  const int64_t first_index_num = ds->first_index_operand_number();
  CHECK(ds->operand(first_index_num)->shape().dimensions().empty())
      << "b/118437727: Old form, not supported.";

  const Shape& input_shape = ds->operand(0)->shape();
  for (auto [dim, slice_size] : llvm::enumerate(ds->dynamic_slice_sizes())) {
    AppendRTVar(&hlo, dim + first_index_num, ds->operand(dim + first_index_num),
                input_shape.dimensions(dim) - slice_size);
  }
}

absl::Status TilingSpace::ProcessGather(const HloInstruction& hlo) {
  const auto* gather = Cast<HloGatherInstruction>(&hlo);
  const GatherDimensionNumbers& dnums = gather->gather_dimension_numbers();
  // Single-indexed gather with no batching dimensions uses a single runtime
  // variable for the dynamic slice offset in `operand(1)`.
  if (dnums.start_index_map_size() != 1 ||
      !dnums.operand_batching_dims().empty() ||
      !dnums.start_indices_batching_dims().empty()) {
    return absl::UnimplementedError(absl::StrCat(
        "Only gather with a single indexed dimension and no batching "
        "dimensions is supported in ",
        gather->ToString()));
  }
  int64_t indexed_dim = dnums.start_index_map(0);
  int64_t slice_size = gather->gather_slice_sizes()[indexed_dim];
  const Shape& operand_shape = gather->operand(0)->shape();
  AppendRTVar(&hlo, /*operand_id=*/1, gather->operand(1),
              operand_shape.dimensions(indexed_dim) - slice_size);
  return absl::OkStatus();
}

const Shape& GetFirstShape(const HloInstruction* instr, int64_t index) {
  return instr->shape().IsTuple()
             ? ShapeUtil::GetSubshape(instr->shape(), {index})
             : instr->shape();
}

// Propagate dimensions from get-tuple-element to its operand.
void TilingSpace::ProcessGetTupleElement(const HloInstruction& hlo) {
  const int64_t offset =
      GetResultDimensionOffset(*hlo.operand(0), hlo.tuple_index());
  for (int64_t i = 0; i < hlo.shape().dimensions().size(); ++i) {
    auto it = hlo_to_dimension_.find(std::make_pair(&hlo, i));
    if (it != hlo_to_dimension_.end()) {
      const DimensionInfo* dim_info = it->second;
      hlo_to_dimension_[std::make_pair(hlo.operand(0), offset + i)] = dim_info;
    }
  }
}

void TilingSpace::ProcessElementwise(const HloInstructionAdaptor& adaptor) {
  const HloInstruction& hlo = adaptor.instruction();
  int64_t rank = hlo.shape().dimensions().size();
  for (const HloInstructionAdaptor& operand : adaptor.GetOperands()) {
    const HloInstruction* operand_hlo = &operand.instruction();
    if (GetFirstShape(operand_hlo).dimensions() != hlo.shape().dimensions()) {
      continue;
    }
    for (int64_t i = 0; i < rank; ++i) {
      auto it = hlo_to_dimension_.find(std::make_pair(&hlo, i));
      if (it != hlo_to_dimension_.end()) {
        // Do not overwrite: the operand may own the dimension already, for
        // example as another root of a multi-output fusion.
        hlo_to_dimension_.insert({std::make_pair(operand_hlo, i), it->second});
      }
    }
  }
}

std::string TilingSpace::ToString() const {
  std::stringstream ss;
  ss << "Dimensions:\n";
  for (const auto& dim : dimensions_) {
    ss << dim.ToString() << "\n";
  }
  if (!rt_vars_.empty()) {
    ss << "Runtime variables:\n";
    for (const auto& rt_var : rt_vars_) {
      ss << rt_var.id << " bounds: " << rt_var.bounds
         << " hlo: " << HloPtrToString(rt_var.hlo) << "\n";
    }
  }
  ss << "Root tiles:\n";
  for (const auto& [index, tile] : llvm::enumerate(tiled_roots_)) {
    ss << index << " root tile: " << tile.ToString(/*print_variables=*/false)
       << "\n";
  }
  if (!divisibility_constraints_.empty()) {
    ss << "Divisibility constraints:\n";
    for (const auto& c : divisibility_constraints_) {
      ss << c.expr.ToString(dimensions_.size()) << " is multiple of "
         << c.tile_size.ToString(dimensions_.size()) << "\n";
    }
  }
  return ss.str();
}

const TilingSpace::DimensionInfo& TilingSpace::GetDimensionInfo(
    const HloInstruction& hlo, int64_t dim_position) const {
  auto it = hlo_to_dimension_.find(std::make_pair(&hlo, dim_position));
  CHECK(it != hlo_to_dimension_.end())
      << "Dimension not found for " << hlo.ToString() << " dimension "
      << dim_position;
  return *it->second;
}

bool TilingSpace::HasPerPeerBuffer(const HloInstruction& hlo,
                                   int64_t dim_position) const {
  auto it = hlo_to_dimension_.find(std::make_pair(&hlo, dim_position));
  return it != hlo_to_dimension_.end() && it->second->peer_dim.has_value() &&
         it->second->peer_dim->mode == PeerIndexing::kPerPeerBuffer;
}

std::optional<const TilingSpace::RTVarInfo*> TilingSpace::GetRTVarInfo(
    const HloInstruction& hlo, int64_t operand_id) const {
  auto it = hlo_to_rt_var_.find(std::make_pair(&hlo, operand_id));
  if (it == hlo_to_rt_var_.end()) {
    return std::nullopt;
  }
  return it->second;
}

bool TilingSpace::HasPerOutputTiles(const HloInstructionAdaptor& hlo) const {
  return IsIndexWiseVariadic(hlo.instruction());
}

bool TilingSpace::HasPerOutputTiles() const {
  return absl::c_any_of(hlo_to_dimension_, [](const auto& kv) {
    return IsIndexWiseVariadic(*kv.first.first);
  });
}

absl::Status TilingSpace::AssignTileSizes(
    absl::Span<const int64_t> tile_sizes) {
  if (!is_symbolic_) {
    return absl::InternalError(
        "Tile sizes have already been assigned to this tiling space.");
  }
  is_symbolic_ = false;

  int64_t tile_size_index = 0;
  for (DimensionInfo& dim : dimensions_) {
    if (dim.type == DimensionSemantics::kReplica) {
      dim.tile_size = 1;
    } else {
      CHECK_LT(tile_size_index, tile_sizes.size());
      dim.tile_size = tile_sizes[tile_size_index++];
    }
  }
  CHECK_EQ(tile_size_index, tile_sizes.size());

  llvm::DenseMap<SymbolicExpr, SymbolicExpr> replacement_map =
      GetTileSizeReplacementMap(*this);

  for (const auto& c : divisibility_constraints_) {
    SymbolicExpr replaced_size = c.tile_size.Replace(replacement_map);
    if (replaced_size.GetType() != SymbolicExprType::kConstant) {
      return absl::InternalError(absl::StrFormat(
          "Expected tile size symbol to evaluate to a constant after "
          "replacement, but got %s.",
          replaced_size.ToString(dimensions_.size())));
    }
    int64_t concrete_tile_size = replaced_size.GetValue();
    SymbolicExpr replaced_expr = c.expr.Replace(replacement_map);
    if (!replaced_expr.IsMultipleOf(concrete_tile_size)) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Divisibility constraint not satisfied: %s is not a clean multiple "
          "of %d.",
          replaced_expr.ToString(dimensions_.size()), concrete_tile_size));
    }
  }

  InitSimplificationIndexing();

  for (auto& tiled_root : tiled_roots_) {
    tiled_root.Replace(replacement_map);
    tiled_root.Simplify();
  }
  return absl::OkStatus();
}

absl::Status TilingSpace::InitializeDimensions(
    absl::Span<const HloInstructionAdaptor> roots) {
  TF_RET_CHECK(dimensions_.empty()) << "Already initialized.";

  for (const auto& root : roots) {
    const Shape& root_shape = root.shape();
    const HloInstruction& root_hlo = root.instruction();
    if (!root_shape.IsArray() && root.opcode() != HloOpcode::kReduce &&
        root.opcode() != HloOpcode::kReduceWindow &&
        root.opcode() != HloOpcode::kScan) {
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported root shape ", root_shape.ToString(),
                       " for root ", root_hlo.ToString()));
    }

    const Shape& shape = GetFirstShape(&root_hlo);
    for (auto [index, dim] : llvm::enumerate(shape.dimensions())) {
      DimensionSemantics dim_type = DimensionSemantics::kParallel;
      if (root.opcode() == HloOpcode::kScan) {
        auto scan = Cast<HloScanInstruction>(&root_hlo);
        if (index == scan->scan_dimension()) {
          dim_type = DimensionSemantics::kSequential;
        }
      }
      AppendDimension(&root_hlo, index, dim, dim_type);
    }
  }
  return absl::OkStatus();
}

absl::Status TilingSpace::InitializeDimensionsForSameShapeMultiOutputFusion(
    absl::Span<const HloInstructionAdaptor> roots) {
  TF_RET_CHECK(dimensions_.empty()) << "Already initialized.";
  TF_RET_CHECK(!roots.empty()) << "Roots cannot be empty.";
  TF_RET_CHECK(
      IsSameShapeMultiOutputFusion(roots, Shape::Equal().IgnoreElementType()))
      << "Roots have different shapes.";

  // This handles the specific case where all roots of a multi-output fusion
  // share the same shape (ignoring element type). We assume we can reuse the
  // same tiling for every root. This lets us significantly reduce the search
  // space.

  const HloInstructionAdaptor& first_root = roots[0];
  absl::Span<const HloInstructionAdaptor> rest_roots = roots.subspan(1);

  ABSL_RETURN_IF_ERROR(InitializeDimensions({first_root}));

  // Propagate the dimensions from the first root to the rest of the roots.
  // We can reuse first roots' `dims` because all roots have the same shape.
  absl::Span<const int64_t> dims =
      GetFirstShape(&first_root.instruction()).dimensions();

  for (auto [index, dim] : llvm::enumerate(dims)) {
    const DimensionInfo& dim_info =
        GetDimensionInfo(first_root.instruction(), index);

    for (const HloInstructionAdaptor& root : rest_roots) {
      hlo_to_dimension_[std::make_pair(&root.instruction(), index)] = &dim_info;
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<TilingSpace>> TilingSpace::Create(
    const HloFusionAdaptor& fusion, mlir::MLIRContext* ctx) {
  RegisterSymbolicExprStorage(ctx);
  auto tiling_space = std::make_unique<TilingSpace>();
  tiling_space->mlir_context_ = ctx;
  auto roots = fusion.GetRoots();
  TF_RET_CHECK(!roots.empty()) << "Fusion has no roots";

  // Append dimensions. This is necessary because symbols are created using the
  // total number of dimensions, which needs to be known before any symbols are
  // generated.
  const HloModule* module = fusion.GetRoots().back().instruction().GetModule();
  TF_RET_CHECK(module) << "Fusion has no module";
  const DebugOptions& debug_options = module->config().debug_options();

  if (roots.size() == 1 || HasIndexWiseVariadic(fusion)) {
    ABSL_RETURN_IF_ERROR(tiling_space->InitializeDimensions(roots));
  } else if (
      IsSameShapeMultiOutputFusion(roots, Shape::Equal().IgnoreElementType()) &&
      debug_options
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion()) {
    ABSL_RETURN_IF_ERROR(
        tiling_space->InitializeDimensionsForSameShapeMultiOutputFusion(roots));
  } else {
    // TODO(b/502910372): Support arbitrary multi-output fusions.
    return absl::UnimplementedError(
        "TilingSpace does not support fusions with multiple roots.");
  }

  // Iterator in reversed post-order (use-before-def).
  auto post_order = fusion.MakeInstructionPostOrder();
  for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
    ABSL_RETURN_IF_ERROR(tiling_space->ProcessInstruction(it->instruction()));
    if (HloInstruction::IsOpElementwise(it->opcode())) {
      tiling_space->ProcessElementwise(*it);
    }
  }

  // Second pass: Create the root tiles now that
  // `tiling_space->num_dimensions()` is known.
  for (const HloInstructionAdaptor& root : roots) {
    absl::Span<const int64_t> dims =
        GetFirstShape(&root.instruction()).dimensions();
    llvm::SmallVector<DimTile> dim_tiles;
    dim_tiles.reserve(dims.size());
    for (auto [index, dim] : llvm::enumerate(dims)) {
      const DimensionInfo& dim_info =
          tiling_space->GetDimensionInfo(root.instruction(), index);
      dim_tiles.push_back(tiling_space->GetDefaultRootDimTile(dim_info, dim));
    }
    Tile root_tile{*tiling_space, std::move(dim_tiles)};
    const Shape& root_shape = root.shape();
    if (root_shape.IsTuple()) {
      for (int64_t i = 0, e = root_shape.tuple_shapes().size(); i < e; ++i) {
        tiling_space->tiled_roots_.push_back(root_tile);
      }
    } else {
      tiling_space->tiled_roots_.push_back(std::move(root_tile));
    }
  }

  return tiling_space;
}

std::unique_ptr<TilingSpace> TilingSpace::Clone(
    mlir::MLIRContext* target_context) const {
  const bool rebind =
      target_context != nullptr && target_context != mlir_context_;
  if (rebind) {
    // Only the default root tiles of a symbolic space can be rebuilt in another
    // context. Constraints hold expressions of this space's context, so they
    // must be trivial.
    CHECK(is_symbolic_) << "Cloning into another MLIRContext is only "
                           "supported for a symbolic TilingSpace.";
    CHECK(divisibility_constraints_.empty())
        << "Cloning a TilingSpace with constraints into another MLIRContext is "
           "not supported.";
    RegisterSymbolicExprStorage(target_context);
  }

  auto cloned = std::make_unique<TilingSpace>();
  cloned->mlir_context_ = rebind ? target_context : mlir_context_;
  cloned->is_symbolic_ = is_symbolic_;
  cloned->tile_constraints_ = tile_constraints_;
  cloned->divisibility_constraints_ = divisibility_constraints_;

  cloned->dimensions_ = dimensions_;
  cloned->hlo_to_dimension_.reserve(hlo_to_dimension_.size());
  // Populating an unordered map from another unordered map is order-independent
  // since keys are unique and elements are only accessed via direct lookups.
  // NOLINTNEXTLINE
  for (const auto& [key, dim_ptr] : hlo_to_dimension_) {
    cloned->hlo_to_dimension_[key] = &cloned->dimensions_[dim_ptr->id.value()];
  }

  cloned->rt_vars_ = rt_vars_;
  cloned->hlo_to_rt_var_.reserve(hlo_to_rt_var_.size());
  // Populating an unordered map from another unordered map is order-independent
  // since keys are unique and elements are only accessed via direct lookups.
  // NOLINTNEXTLINE
  for (const auto& [key, rt_var_ptr] : hlo_to_rt_var_) {
    cloned->hlo_to_rt_var_[key] = &cloned->rt_vars_[rt_var_ptr->id];
  }

  cloned->tiled_roots_.reserve(tiled_roots_.size());
  for (const auto& root_tile : tiled_roots_) {
    if (!rebind) {
      cloned->tiled_roots_.push_back(
          root_tile.CloneWithNewTilingSpace(*cloned));
      continue;
    }
    // A symbolic root tile is the default one built by Create, whose size is
    // the symbol of its dimension.
    llvm::SmallVector<DimTile> dim_tiles;
    dim_tiles.reserve(root_tile.dim_tiles().size());
    for (const DimTile& dim_tile : root_tile.dim_tiles()) {
      dim_tiles.push_back(cloned->GetDefaultRootDimTile(
          cloned->dimensions_[dim_tile.size.GetValue() - num_dimensions()],
          dim_tile.upper_bound.GetValue()));
    }
    cloned->tiled_roots_.push_back(Tile{*cloned, std::move(dim_tiles)});
  }

  cloned->domain_map_ = domain_map_;

  return cloned;
}

DimTile TilingSpace::GetDefaultRootDimTile(const DimensionInfo& dim_info,
                                           int64_t dim_size) const {
  SymbolicExpr tile_size =
      CreateSymbolExpr(dim_info.id.value(), num_dimensions(), mlir_context_);
  if (!dim_info.peer_dim.has_value()) {
    return GetDefaultDimTile(dim_info.id, tile_size, dim_size);
  }
  const int64_t num_replicas =
      dimensions_[dim_info.peer_dim->dim_id.value()].dimension_size;
  if (dim_info.peer_dim->mode == PeerIndexing::kPerPeerBuffer) {
    return GetDefaultDimTile(dim_info.id, tile_size,
                             dim_info.dimension_size / num_replicas);
  }
  SymbolicExpr tile_id = CreateDimExpr(dim_info.id.value(), mlir_context_);
  SymbolicExpr replica_id =
      CreateDimExpr(dim_info.peer_dim->dim_id.value(), mlir_context_);
  return DimTile{(tile_id * (tile_size * num_replicas) + replica_id * tile_size)
                     .Canonicalize(),
                 tile_size, CreateSymbolicConstant(1, mlir_context_),
                 CreateSymbolicConstant(dim_size, mlir_context_)};
}

int64_t TilingSpace::GetNumTiles(const DimensionInfo& dim) const {
  CHECK(!is_symbolic_);
  CHECK(dim.tile_size.has_value());
  const int64_t step =
      *dim.tile_size *
      (dim.peer_dim.has_value()
           ? dimensions_[dim.peer_dim->dim_id.value()].dimension_size
           : 1);
  return llvm::divideCeil(dim.dimension_size, step);
}

int64_t TilingSpace::num_parallel_dimensions() const {
  return absl::c_count_if(dimensions_, [](const DimensionInfo& dim) {
    return dim.type == DimensionSemantics::kParallel;
  });
}

int64_t TilingSpace::num_sequential_dimensions() const {
  return absl::c_count_if(dimensions_, [](const DimensionInfo& dim) {
    return dim.type == DimensionSemantics::kSequential;
  });
}

void TilingSpace::InitSimplificationIndexing() {
  CHECK(!is_symbolic_) << "Tile sizes must be assigned before initializing "
                          "cached indexing map variables.";
  CHECK(domain_map_.IsUndefined())
      << "InitSimplificationIndexing must be called once";

  const bool has_per_output_tiles = HasPerOutputTiles();
  std::vector<IndexingMap::Variable> dim_vars;
  std::vector<IndexingMap::Variable> range_vars;
  dim_vars.reserve(dimensions_.size());
  range_vars.reserve(dimensions_.size());
  for (const DimensionInfo& dim_info : dimensions_) {
    int64_t tile_size = dim_info.tile_size.value();
    CHECK_GT(tile_size, 0);
    const bool is_variadic_peer_buffer_dim =
        has_per_output_tiles && dim_info.peer_dim.has_value() &&
        dim_info.peer_dim->mode == PeerIndexing::kPerPeerBuffer;
    int64_t upper_bound = is_variadic_peer_buffer_dim
                              ? std::numeric_limits<int32_t>::max()
                              : GetNumTiles(dim_info);
    dim_vars.push_back(IndexingMap::Variable{0, upper_bound - 1});
    // Even though ts_X must already be replaced with constants right now, we
    // initialize their bounds to [tile_size, tile_size] for completeness.
    range_vars.push_back(IndexingMap::Variable{tile_size, tile_size});
  }
  std::vector<IndexingMap::Variable> rt_vars;
  rt_vars.reserve(rt_vars_.size());
  for (const RTVarInfo& rt_var : rt_vars_) {
    rt_vars.push_back(IndexingMap::Variable{rt_var.bounds});
  }
  domain_map_ = IndexingMap(
      SymbolicMap::Get(mlir_context(), dimensions_.size(),
                       dimensions_.size() + rt_vars.size(), {}),
      std::move(dim_vars), std::move(range_vars), std::move(rt_vars));
}

TilingSpace::SimplificationResult TilingSpace::SimplifyExpressions(
    const llvm::SmallVector<SymbolicExpr>& expressions,
    llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints) const {
  SimplificationResult result;
  if (is_symbolic_) {
    result.expressions.reserve(expressions.size());
    llvm::DenseMap<SymbolicExpr, SymbolicExpr> cache;
    for (const auto& expr : expressions) {
      result.expressions.push_back(expr.Canonicalize(cache));
    }
    return result;
  }
  CHECK(!domain_map_.IsUndefined());
  if (domain_map_.IsKnownEmpty()) {
    result.expressions = expressions;
    result.is_known_empty = true;
    return result;
  }
  if (constraints.empty() && absl::c_all_of(expressions, [](SymbolicExpr expr) {
        return expr.GetType() == SymbolicExprType::kConstant;
      })) {
    result.expressions = expressions;
    return result;
  }
  // TODO(b/565301234): add constraints from tiling space? They don't seem to
  // be used in the current implementation.
  SymbolicMap map =
      SymbolicMap::Get(mlir_context(), dimensions_.size(),
                       dimensions_.size() + rt_vars_.size(), expressions);
  IndexingMap indexing_map(
      map, domain_map_.GetDimVars(), domain_map_.GetRangeVars(),
      domain_map_.GetRTVars(),
      absl::MakeConstSpan(constraints.data(), constraints.size()));
  VLOG(2) << "SimplifyExpressions original map: " << indexing_map;
  bool simplified =
      indexing_map.Simplify(IndexingMap::SimplifyPointDimensions::kReplace);
  VLOG(2) << "SimplifyExpressions simplified map: " << simplified << " "
          << indexing_map;
  if (indexing_map.IsKnownEmpty()) {
    // IndexingMap resets all results to 0 when the domain is empty, so we
    // return the original expressions instead.
    VLOG(2) << "Constraints are infeasible, expressions are not simplified: "
            << absl::StrJoin(constraints, ", ",
                             [](std::string* out, const auto& c) {
                               absl::StrAppend(out, c.first.ToString(), " in ",
                                               c.second.ToString());
                             });
    result.expressions = expressions;
    result.is_known_empty = true;
    return result;
  }
  result.expressions = std::move(indexing_map).GetSymbolicMap().GetResults();
  return result;
}

llvm::SmallVector<Interval> TilingSpace::ComputeExpressionRanges(
    llvm::ArrayRef<SymbolicExpr> expressions,
    llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints) const {
  CHECK(!is_symbolic_)
      << "Tile sizes must be assigned before computing expression ranges.";
  CHECK(!domain_map_.IsUndefined());
  if (expressions.empty()) {
    return {};
  }
  if (domain_map_.IsKnownEmpty()) {
    return llvm::SmallVector<Interval>(expressions.size(), Interval{0, -1});
  }
  SymbolicMap map = SymbolicMap::Get(
      mlir_context(), dimensions_.size(), dimensions_.size() + rt_vars_.size(),
      llvm::SmallVector<SymbolicExpr>(expressions.begin(), expressions.end()));
  IndexingMap indexing_map(
      map, domain_map_.GetDimVars(), domain_map_.GetRangeVars(),
      domain_map_.GetRTVars(),
      absl::MakeConstSpan(constraints.data(), constraints.size()));
  indexing_map.Simplify();
  if (indexing_map.IsKnownEmpty()) {
    return llvm::SmallVector<Interval>(expressions.size(), Interval{0, -1});
  }
  return indexing_map.ComputeResultRanges();
}

absl::StatusOr<std::vector<int64_t>> GetPowerOf2TileSizesInRange(
    int64_t dim_size, int64_t min_tile_size, int64_t max_tile_size) {
  if (dim_size < 0) {
    return absl::InvalidArgumentError("Dimension size must be non-negative.");
  }
  if (min_tile_size < 1) {
    return absl::InvalidArgumentError("Minimum tile size must be positive.");
  }
  if (dim_size == 0) {
    return std::vector<int64_t>{0};
  }

  std::vector<int64_t> result;
  result.reserve(absl::bit_width(static_cast<uint64_t>(dim_size)));
  for (int64_t tile_size = llvm::PowerOf2Ceil(min_tile_size);
       tile_size < dim_size && tile_size <= max_tile_size; tile_size *= 2) {
    result.push_back(tile_size);
  }
  result.push_back(dim_size);
  return result;
}

namespace {

int64_t TilePowerOf2Ceil(int64_t x) {
  return x <= 1 ? 1
                : static_cast<int64_t>(
                      llvm::PowerOf2Ceil(static_cast<uint64_t>(x)));
}

bool CheckExpandBracket(int64_t tile_size,
                        llvm::ArrayRef<int64_t> suffix_strides) {
  if (tile_size <= 1 || suffix_strides.empty()) {
    return true;
  }
  if (tile_size > suffix_strides[0]) {
    return tile_size % suffix_strides[0] == 0;
  }
  for (size_t k = 1; k < suffix_strides.size(); ++k) {
    if (tile_size > suffix_strides[k]) {
      return (tile_size % suffix_strides[k] == 0) &&
             (suffix_strides[k - 1] % tile_size == 0);
    }
  }
  return true;
}

enum class SlotClass : uint8_t {
  kUnassigned,
  kOne,
  kOneOrFull,
  kPartial,
  kFull,
};

SlotClass ClassifyCollapseSlot(const TilingSpace::CollapseSlot& slot,
                               int64_t tile_size) {
  bool is_one = (tile_size == 1);
  bool is_full = (tile_size == slot.dim_size) ||
                 (tile_size * slot.stride == slot.dim_size);
  if (is_one && is_full) {
    return SlotClass::kOneOrFull;
  }
  if (is_one) {
    return SlotClass::kOne;
  }
  if (is_full) {
    return SlotClass::kFull;
  }
  return SlotClass::kPartial;
}

bool SatisfiesAllExpandTargets(
    llvm::ArrayRef<TilingSpace::ExpandTarget> targets, int64_t collapsed_size,
    int64_t collapsed_stride, int64_t outer_step) {
  for (const TilingSpace::ExpandTarget& target : targets) {
    if (!target.IsSatisfiedByCollapsed(collapsed_size, collapsed_stride,
                                       outer_step)) {
      return false;
    }
  }
  return true;
}

// Incremental backtracking checker for `CollapseConstraint`s under arbitrary
// dimension assignment orders (including across transposes).
class CollapseConstraintTracker {
 public:
  CollapseConstraintTracker(
      llvm::ArrayRef<TilingSpace::CollapseConstraint> constraints,
      llvm::ArrayRef<int> dim_id_to_search_idx,
      llvm::MutableArrayRef<std::vector<int64_t>> domains,
      bool pad_to_power_of_two)
      : pad_to_power_of_two_(pad_to_power_of_two), dim_refs_(domains.size()) {
    states_.reserve(constraints.size());
    for (int ci = 0; ci < static_cast<int>(constraints.size()); ++ci) {
      const auto& c = constraints[ci];
      int n = static_cast<int>(c.slots.size());
      if (n == 0) {
        continue;
      }
      State st;
      st.constraint = &c;
      st.slot_class.assign(n, SlotClass::kUnassigned);
      st.assigned_size.assign(n, 1);
      st.can_be_full.assign(n, false);
      st.can_be_one.assign(n, false);
      st.suffix_products.assign(n, 1);
      for (int k = n - 2; k >= 0; --k) {
        st.suffix_products[k] =
            st.suffix_products[k + 1] * c.slots[k + 1].dim_size;
      }

      for (int k = 0; k < n; ++k) {
        const auto& slot = c.slots[k];
        if (slot.dim_id < 0) {
          SlotClass cls = ClassifyCollapseSlot(slot, slot.fixed_size);
          st.slot_class[k] = cls;
          st.assigned_size[k] = slot.fixed_size;
          st.can_be_full[k] =
              (cls == SlotClass::kFull || cls == SlotClass::kOneOrFull);
          st.can_be_one[k] =
              (cls == SlotClass::kOne || cls == SlotClass::kOneOrFull);
          ++st.assigned_count;
          continue;
        }
        if (slot.dim_id >= static_cast<int64_t>(dim_id_to_search_idx.size()) ||
            dim_id_to_search_idx[slot.dim_id] < 0) {
          // Conservative: ignore constraint if a slot isn't a search dimension.
          st.ignored = true;
          break;
        }
        int idx = dim_id_to_search_idx[slot.dim_id];
        for (int64_t raw_ts : domains[idx]) {
          int64_t ts = Effective(raw_ts);
          SlotClass cls = ClassifyCollapseSlot(slot, ts);
          if (cls == SlotClass::kFull || cls == SlotClass::kOneOrFull) {
            st.can_be_full[k] = true;
          }
          if (cls == SlotClass::kOne || cls == SlotClass::kOneOrFull) {
            st.can_be_one[k] = true;
          }
        }
      }
      if (st.ignored) {
        continue;
      }

      // Pre-filter domains against chained collapse->expand targets: drop any
      // tile size > 1 that cannot participate in any valid contiguous run
      // [p,q].
      if (!c.expand_targets.empty()) {
        llvm::SmallVector<bool, 8> useful_as_interior_full(n, false);
        auto run_valid = [&](int p, int q, int64_t lead_ts) {
          for (int m = p + 1; m <= q; ++m) {
            if (!st.can_be_full[m]) {
              return false;
            }
          }
          for (int m = 0; m < p; ++m) {
            if (!st.can_be_one[m]) {
              return false;
            }
          }
          for (int m = q + 1; m < n; ++m) {
            if (!st.can_be_one[m]) {
              return false;
            }
          }
          int64_t collapsed_size =
              lead_ts * (st.suffix_products[p] / st.suffix_products[q]);
          int64_t outer_step = p > 0 ? st.suffix_products[p - 1] : 0;
          return SatisfiesAllExpandTargets(c.expand_targets, collapsed_size,
                                           st.suffix_products[q], outer_step);
        };

        bool any_lead_valid = false;
        llvm::SmallVector<llvm::SmallVector<bool, 8>, 8> keep_as_lead(n);
        for (int p = 0; p < n; ++p) {
          if (c.slots[p].dim_id < 0) {
            SlotClass cls = st.slot_class[p];
            if (cls != SlotClass::kOne && cls != SlotClass::kOneOrFull) {
              for (int q = p; q < n; ++q) {
                if (run_valid(p, q, st.assigned_size[p])) {
                  any_lead_valid = true;
                  for (int m = p + 1; m <= q; ++m) {
                    useful_as_interior_full[m] = true;
                  }
                }
              }
            }
            continue;
          }
          int idx = dim_id_to_search_idx[c.slots[p].dim_id];
          keep_as_lead[p].assign(domains[idx].size(), false);
          for (size_t vi = 0; vi < domains[idx].size(); ++vi) {
            int64_t ts = Effective(domains[idx][vi]);
            SlotClass cls = ClassifyCollapseSlot(c.slots[p], ts);
            if (cls == SlotClass::kOne || cls == SlotClass::kOneOrFull) {
              continue;
            }
            for (int q = p; q < n; ++q) {
              if (run_valid(p, q, ts)) {
                keep_as_lead[p][vi] = true;
                any_lead_valid = true;
                for (int m = p + 1; m <= q; ++m) {
                  useful_as_interior_full[m] = true;
                }
              }
            }
          }
        }

        bool all_ones_valid = true;
        for (int k = 0; k < n; ++k) {
          if (!st.can_be_one[k]) {
            all_ones_valid = false;
            break;
          }
        }

        for (int p = 0; p < n; ++p) {
          if (c.slots[p].dim_id < 0) {
            continue;
          }
          int idx = dim_id_to_search_idx[c.slots[p].dim_id];
          std::vector<int64_t> filtered;
          filtered.reserve(domains[idx].size());
          st.can_be_full[p] = false;
          st.can_be_one[p] = false;
          for (size_t vi = 0; vi < domains[idx].size(); ++vi) {
            int64_t raw_ts = domains[idx][vi];
            int64_t ts = Effective(raw_ts);
            SlotClass cls = ClassifyCollapseSlot(c.slots[p], ts);
            bool keep = false;
            if (cls == SlotClass::kOne || cls == SlotClass::kOneOrFull) {
              keep = all_ones_valid || any_lead_valid;
            } else if (keep_as_lead[p][vi]) {
              keep = true;
            } else if (cls == SlotClass::kFull && useful_as_interior_full[p]) {
              keep = true;
            }
            if (keep) {
              filtered.push_back(raw_ts);
              if (cls == SlotClass::kFull || cls == SlotClass::kOneOrFull) {
                st.can_be_full[p] = true;
              }
              if (cls == SlotClass::kOne || cls == SlotClass::kOneOrFull) {
                st.can_be_one[p] = true;
              }
            }
          }
          domains[idx] = std::move(filtered);
          if (domains[idx].empty()) {
            feasible_ = false;
            return;
          }
        }
      }

      for (int k = 0; k < n; ++k) {
        if (!st.can_be_one[k]) {
          if (st.first_forced_active < 0) {
            st.first_forced_active = k;
          }
          st.last_forced_active = k;
        }
      }

      int state_idx = static_cast<int>(states_.size());
      for (int k = 0; k < n; ++k) {
        if (c.slots[k].dim_id >= 0) {
          int idx = dim_id_to_search_idx[c.slots[k].dim_id];
          dim_refs_[idx].push_back({state_idx, k});
        }
      }
      states_.push_back(std::move(st));
      if (!IsStateFeasible(states_.back())) {
        feasible_ = false;
        return;
      }
    }
  }

  bool is_feasible() const { return feasible_; }
  bool empty() const { return states_.empty(); }

  bool TryAssign(int search_idx, int64_t raw_tile_size) {
    const auto& refs = dim_refs_[search_idx];
    if (refs.empty()) {
      return true;
    }
    int64_t ts = Effective(raw_tile_size);
    int applied = 0;
    for (const auto& [state_idx, slot_idx] : refs) {
      State& st = states_[state_idx];
      st.slot_class[slot_idx] =
          ClassifyCollapseSlot(st.constraint->slots[slot_idx], ts);
      st.assigned_size[slot_idx] = ts;
      ++st.assigned_count;
      ++applied;
      if (!IsStateFeasible(st)) {
        for (int r = 0; r < applied; ++r) {
          auto [si, ki] = refs[r];
          states_[si].slot_class[ki] = SlotClass::kUnassigned;
          states_[si].assigned_size[ki] = 1;
          --states_[si].assigned_count;
        }
        return false;
      }
    }
    return true;
  }

  void Unassign(int search_idx) {
    for (const auto& [state_idx, slot_idx] : dim_refs_[search_idx]) {
      State& st = states_[state_idx];
      st.slot_class[slot_idx] = SlotClass::kUnassigned;
      st.assigned_size[slot_idx] = 1;
      --st.assigned_count;
    }
  }

 private:
  struct State {
    const TilingSpace::CollapseConstraint* constraint = nullptr;
    llvm::SmallVector<SlotClass, 8> slot_class;
    llvm::SmallVector<int64_t, 8> assigned_size;
    llvm::SmallVector<bool, 8> can_be_full;
    llvm::SmallVector<bool, 8> can_be_one;
    llvm::SmallVector<int64_t, 8> suffix_products;
    int first_forced_active = -1;
    int last_forced_active = -1;
    int assigned_count = 0;
    bool ignored = false;
  };

  int64_t Effective(int64_t raw_ts) const {
    return pad_to_power_of_two_ ? TilePowerOf2Ceil(raw_ts) : raw_ts;
  }

  static bool IsStateFeasible(const State& st) {
    int n = static_cast<int>(st.slot_class.size());
    int first = st.first_forced_active;
    int last = st.last_forced_active;
    for (int k = 0; k < n; ++k) {
      SlotClass cls = st.slot_class[k];
      if (cls == SlotClass::kPartial || cls == SlotClass::kFull) {
        first = (first < 0) ? k : std::min(first, k);
        last = std::max(last, k);
      }
    }
    if (first >= 0) {
      for (int k = first + 1; k <= last; ++k) {
        SlotClass cls = st.slot_class[k];
        if (cls == SlotClass::kFull) {
          continue;
        }
        if (cls == SlotClass::kUnassigned && st.can_be_full[k]) {
          continue;
        }
        return false;
      }
    }
    if (!st.constraint->expand_targets.empty() && st.assigned_count == n &&
        first >= 0) {
      int64_t collapsed_size =
          st.assigned_size[first] *
          (st.suffix_products[first] / st.suffix_products[last]);
      int64_t outer_step = first > 0 ? st.suffix_products[first - 1] : 0;
      return SatisfiesAllExpandTargets(st.constraint->expand_targets,
                                       collapsed_size, st.suffix_products[last],
                                       outer_step);
    }
    return true;
  }

  bool pad_to_power_of_two_ = false;
  bool feasible_ = true;
  llvm::SmallVector<State, 4> states_;
  std::vector<llvm::SmallVector<std::pair<int, int>, 2>> dim_refs_;
};

}  // namespace

bool TilingSpace::ExpandConstraint::IsSatisfiedBy(int64_t tile_size) const {
  return CheckExpandBracket(tile_size, suffix_strides);
}

bool TilingSpace::ExpandTarget::IsSatisfiedByCollapsed(
    int64_t collapsed_size, int64_t collapsed_stride,
    int64_t outer_step) const {
  if (collapsed_size <= 1 || suffix_strides.empty()) {
    return true;
  }
  if (collapsed_stride == 1) {
    if (!CheckExpandBracket(collapsed_size, suffix_strides)) {
      return false;
    }
    if (outer_step > 0) {
      int64_t align = collapsed_size > suffix_strides[0] ? suffix_strides[0]
                                                         : collapsed_size;
      if (outer_step % align != 0) {
        return false;
      }
    }
    return true;
  }
  for (size_t i = 0; i + 1 < suffix_strides.size(); ++i) {
    if (suffix_strides[i] == collapsed_stride) {
      if (i == 0) {
        return true;
      }
      int64_t target_dim = suffix_strides[i - 1] / suffix_strides[i];
      if (target_dim % collapsed_size != 0) {
        return false;
      }
      if (outer_step > 0 &&
          (outer_step % collapsed_stride != 0 ||
           (outer_step / collapsed_stride) % collapsed_size != 0)) {
        return false;
      }
      return true;
    }
  }
  return false;
}

bool TilingSpace::FlatTileConstraints::IsSatisfiedBy(
    const TilingSpace& space, llvm::ArrayRef<int64_t> tile_sizes,
    bool pad_to_power_of_two) const {
  if (unsatisfiable) {
    return false;
  }
  llvm::SmallVector<int, 16> dim_id_to_idx(space.num_dimensions(), -1);
  int idx = 0;
  for (const DimensionInfo& dim : space.dimensions_) {
    if (dim.type != DimensionSemantics::kReplica) {
      dim_id_to_idx[dim.id.value()] = idx++;
    }
  }
  if (static_cast<size_t>(idx) != tile_sizes.size()) {
    return false;
  }
  auto get_eff = [&](int64_t dim_id) -> std::optional<int64_t> {
    if (dim_id < 0 || dim_id >= static_cast<int64_t>(dim_id_to_idx.size()) ||
        dim_id_to_idx[dim_id] < 0) {
      return std::nullopt;
    }
    int64_t raw = tile_sizes[dim_id_to_idx[dim_id]];
    return pad_to_power_of_two ? TilePowerOf2Ceil(raw) : raw;
  };
  for (int64_t dim_id : unit_only_dims) {
    if (auto ts = get_eff(dim_id); ts.has_value() && *ts != 1) {
      return false;
    }
  }
  for (const ExpandConstraint& ec : expand_constraints) {
    if (auto ts = get_eff(ec.dim_id);
        ts.has_value() && !ec.IsSatisfiedBy(*ts)) {
      return false;
    }
  }
  std::vector<std::vector<int64_t>> singleton_domains;
  singleton_domains.reserve(tile_sizes.size());
  for (int64_t raw : tile_sizes) {
    singleton_domains.push_back({raw});
  }
  CollapseConstraintTracker tracker(collapse_constraints, dim_id_to_idx,
                                    singleton_domains, pad_to_power_of_two);
  if (!tracker.is_feasible()) {
    return false;
  }
  for (int i = 0; i < static_cast<int>(tile_sizes.size()); ++i) {
    if (!tracker.TryAssign(i, tile_sizes[i])) {
      return false;
    }
  }
  return true;
}

absl::Status TilingSpace::ForEachValidTiling(
    TileSizesForDimFn get_valid_tile_sizes_for_dim,
    const TilingSearchOptions& options,
    absl::FunctionRef<bool(llvm::ArrayRef<int64_t>)> on_tiling) const {
  if (options.constraints != nullptr && options.constraints->unsatisfiable) {
    return absl::OkStatus();
  }
  if (options.max_candidates.has_value() && *options.max_candidates <= 0) {
    return absl::OkStatus();
  }

  llvm::SmallVector<int, 16> dim_id_to_idx(dimensions_.size(), -1);
  llvm::SmallVector<bool, 16> counts_toward_product;
  std::vector<std::vector<int64_t>> domains;
  domains.reserve(dimensions_.size());

  llvm::SmallVector<bool, 16> is_unit_only(dimensions_.size(), false);
  llvm::SmallVector<llvm::SmallVector<const ExpandConstraint*, 1>, 16>
      expand_by_dim(dimensions_.size());
  if (options.constraints != nullptr) {
    for (int64_t dim_id : options.constraints->unit_only_dims) {
      if (dim_id >= 0 && dim_id < static_cast<int64_t>(is_unit_only.size())) {
        is_unit_only[dim_id] = true;
      }
    }
    for (const ExpandConstraint& ec : options.constraints->expand_constraints) {
      if (ec.dim_id >= 0 &&
          ec.dim_id < static_cast<int64_t>(expand_by_dim.size())) {
        expand_by_dim[ec.dim_id].push_back(&ec);
      }
    }
  }

  for (const DimensionInfo& dim : dimensions_) {
    if (dim.type == DimensionSemantics::kReplica) {
      continue;
    }
    int64_t dim_id = dim.id.value();
    bool check_prod = options.max_padded_tile_elements.has_value() &&
                      (!options.bound_parallel_only ||
                       dim.type == DimensionSemantics::kParallel);
    ABSL_ASSIGN_OR_RETURN(std::vector<int64_t> candidates,
                          get_valid_tile_sizes_for_dim(dim));
    std::vector<int64_t> filtered;
    filtered.reserve(candidates.size());
    for (int64_t raw_ts : candidates) {
      int64_t padded = TilePowerOf2Ceil(raw_ts);
      if (check_prod && padded > *options.max_padded_tile_elements) {
        continue;
      }
      int64_t eff = options.pad_to_power_of_two ? padded : raw_ts;
      if (is_unit_only[dim_id] && eff != 1) {
        continue;
      }
      bool expand_ok = true;
      for (const ExpandConstraint* ec : expand_by_dim[dim_id]) {
        if (!ec->IsSatisfiedBy(eff)) {
          expand_ok = false;
          break;
        }
      }
      if (expand_ok) {
        filtered.push_back(raw_ts);
      }
    }
    if (filtered.empty()) {
      return absl::OkStatus();
    }
    dim_id_to_idx[dim_id] = static_cast<int>(domains.size());
    counts_toward_product.push_back(check_prod);
    domains.push_back(std::move(filtered));
  }

  std::optional<CollapseConstraintTracker> tracker;
  if (options.constraints != nullptr &&
      !options.constraints->collapse_constraints.empty()) {
    tracker.emplace(options.constraints->collapse_constraints, dim_id_to_idx,
                    domains, options.pad_to_power_of_two);
    if (!tracker->is_feasible()) {
      return absl::OkStatus();
    }
  }

  const int num_dims = static_cast<int>(domains.size());
  llvm::SmallVector<int64_t, 8> current(num_dims, 1);
  int64_t emitted = 0;
  bool stop = false;

  auto dfs = [&](auto& self, int idx, int64_t running_product) -> void {
    if (stop) {
      return;
    }
    if (idx == num_dims) {
      ++emitted;
      if (!on_tiling(current) || (options.max_candidates.has_value() &&
                                  emitted >= *options.max_candidates)) {
        stop = true;
      }
      return;
    }
    const bool check_prod = counts_toward_product[idx];
    for (int64_t raw_ts : domains[idx]) {
      int64_t next_product = running_product;
      if (check_prod) {
        int64_t padded = TilePowerOf2Ceil(raw_ts);
        if (padded > *options.max_padded_tile_elements / running_product) {
          continue;
        }
        next_product = running_product * padded;
      }
      if (tracker.has_value() && !tracker->TryAssign(idx, raw_ts)) {
        continue;
      }
      current[idx] = raw_ts;
      self(self, idx + 1, next_product);
      if (tracker.has_value()) {
        tracker->Unassign(idx);
      }
      if (stop) {
        return;
      }
    }
  };
  dfs(dfs, 0, 1);
  return absl::OkStatus();
}

absl::StatusOr<std::vector<llvm::SmallVector<int64_t, 4>>>
TilingSpace::GetValidTilings(
    TileSizesForDimFn get_valid_tile_sizes_for_dim) const {
  TilingSearchOptions options;
  if (!tile_constraints_.empty()) {
    options.constraints = &tile_constraints_;
  }
  std::vector<llvm::SmallVector<int64_t, 4>> valid_tilings;
  ABSL_RETURN_IF_ERROR(ForEachValidTiling(get_valid_tile_sizes_for_dim, options,
                                          [&](llvm::ArrayRef<int64_t> tiling) {
                                            valid_tilings.emplace_back(
                                                tiling.begin(), tiling.end());
                                            return true;
                                          }));
  return valid_tilings;
}

absl::StatusOr<std::vector<llvm::SmallVector<int64_t, 4>>>
TilingSpace::GetValidTilings() const {
  return GetValidTilings([](const DimensionInfo& dim) {
    return GetPowerOf2TileSizesInRange(dim.dimension_size);
  });
}
}  // namespace xla::gpu
