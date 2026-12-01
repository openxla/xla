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

#include "xla/backends/gpu/hlo/transforms/convert_triton_gemm_config.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/cost_model/triton_emitter_constraints.h"
#include "xla/codegen/tiling/tile.h"
#include "xla/codegen/tiling/tiled_hlo.h"
#include "xla/codegen/tiling/tiling_space.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/call_graph.h"
#include "xla/service/decision.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/gpu/matmul_utils.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

using ::mlir::MLIRContext;
using ::xla::xtile::BlockLevelParameters;

// Extracts the TritonGemmConfig from the given fusion's backend config.
absl::StatusOr<TritonGemmConfig> GetTritonGemmConfig(
    const HloFusionInstruction& fusion) {
  ABSL_ASSIGN_OR_RETURN(auto gpu_config,
                        fusion.backend_config<GpuBackendConfig>());
  const FusionBackendConfig& backend_config =
      gpu_config.fusion_backend_config();
  if (!backend_config.has_triton_gemm_config()) {
    return absl::NotFoundError(
        "The fusion's backend config doesn't have a triton_gemm_config.");
  }
  return TritonGemmConfig::FromProto(backend_config.triton_gemm_config());
}

absl::Status IsDot(const HloInstruction& dot) {
  if (HloPredicateIsNotOp<HloOpcode::kDot, HloOpcode::kScaledDot>(&dot)) {
    return absl::InternalError(
        absl::StrCat("Expected a dot instruction but got ", dot.ToString()));
  }
  return absl::OkStatus();
}

bool IsScaledDotWithTritonEnabled(const HloModuleConfig& module_config) {
  const DebugOptions& debug_options = module_config.debug_options();
  return debug_options.xla_gpu_experimental_scaled_dot_with_triton();
}

class ConvertTritonGemmConfigVisitor : public DfsHloRewriteVisitor {
 public:
  explicit ConvertTritonGemmConfigVisitor(
      MLIRContext* mlir_context,
      const se::DeviceDescription& device_description)
      : mlir_context_(mlir_context), device_description_(device_description) {}

 private:
  absl::Status HandleFusion(HloInstruction* instruction) override {
    HloFusionInstruction* fusion = Cast<HloFusionInstruction>(instruction);
    // Check if we target this fusion.
    absl::StatusOr<TritonGemmConfig> config = GetTritonGemmConfig(*fusion);
    if (absl::IsNotFound(config.status())) {
      VLOG(2) << "Skipping fusion as it does not have a TritonGemmConfig";
      return absl::OkStatus();
    }
    ABSL_RETURN_IF_ERROR(config.status());
    return RewriteFusion(fusion, *config);
  }

  absl::Status RewriteFusion(HloFusionInstruction* fusion,
                             const TritonGemmConfig& config) {
    HloComputation* computation = fusion->called_computation();

    std::vector<HloOpcode> dot_opcodes = {HloOpcode::kDot};
    bool scaled_dot_enabled =
        IsScaledDotWithTritonEnabled(fusion->GetModule()->config());
    if (scaled_dot_enabled) {
      dot_opcodes.push_back(HloOpcode::kScaledDot);
    }
    HloInstruction* dot =
        hlo_query::GetFirstInstructionWithOpcode(*computation, dot_opcodes);
    if (dot == nullptr) {
      VLOG(2) << "Skipping fusion as it has no dot instruction";
      return absl::OkStatus();
    }

    // Annotate the dot with the contraction tile size.
    ABSL_ASSIGN_OR_RETURN(xla::xtile::Tile tile_sizes,
                          dot->backend_config<xla::xtile::Tile>());
    tile_sizes.add_sizes(config.block_k);
    ABSL_RETURN_IF_ERROR(dot->set_backend_config(tile_sizes));

    // Annotate the fusion itself with the block-level parameters.
    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                          fusion->backend_config<GpuBackendConfig>());
    FusionBackendConfig& backend_config =
        *gpu_config.mutable_fusion_backend_config();
    backend_config.clear_triton_gemm_config();
    backend_config.set_kind(kTritonNestedGemmFusionKind);

    ABSL_ASSIGN_OR_RETURN(BlockLevelParameters block_level_parameters,
                          FindBlockLevelParameters(dot, config, mlir_context_,
                                                   device_description_));

    *backend_config.mutable_block_level_fusion_config() =
        block_level_parameters.ToBlockLevelFusionConfig();
    ABSL_RETURN_IF_ERROR(fusion->set_backend_config(gpu_config));

    MarkAsChanged();
    if (CodegenDecision can_codegen_computation = IsTritonSupportedComputation(
            *fusion->called_computation(),
            device_description_.gpu_compute_capability());
        !scaled_dot_enabled && !can_codegen_computation) {
      return absl::InternalError(absl::StrCat(
          "Computation of fusion ", fusion->ToString(),
          " is not supported by Triton: ", can_codegen_computation.Explain()));
    }
    return absl::OkStatus();
  }

  MLIRContext* mlir_context_;
  const se::DeviceDescription& device_description_;
};

// Sparse representation of a `parallel_tile_sizes` vector equal to `1`
// everywhere except at up to two distinct `(root_pos, tile_size)` entries
// (sorted by ascending `root_pos`, with `tile_size != 1`).
struct SparseParallelPlacement {
  llvm::SmallVector<std::pair<int64_t, int64_t>, 2> entries;

  bool operator==(const SparseParallelPlacement& other) const = default;
};

// Exact ascending lexicographic comparison of the full `root_rank` vectors
// represented by `a` and `b`, in O(1) time.
bool SparsePlacementLexLess(const SparseParallelPlacement& a,
                            const SparseParallelPlacement& b) {
  size_t i = 0;
  size_t j = 0;
  while (i < a.entries.size() && j < b.entries.size()) {
    if (a.entries[i].first == b.entries[j].first) {
      if (a.entries[i].second != b.entries[j].second) {
        return a.entries[i].second < b.entries[j].second;
      }
      ++i;
      ++j;
    } else if (a.entries[i].first < b.entries[j].first) {
      return a.entries[i].second < 1;
    } else {
      return 1 < b.entries[j].second;
    }
  }
  if (i < a.entries.size()) {
    return a.entries[i].second < 1;
  }
  if (j < b.entries.size()) {
    return 1 < b.entries[j].second;
  }
  return false;
}

// Collects candidate placements of non-unit dot M/N tile sizes among root
// parallel dimensions by inspecting the symbolic tile propagated to `dot`, in
// exact ascending lexicographic order of `parallel_tile_sizes`.
std::vector<SparseParallelPlacement> CollectSymbolicDotPlacements(
    const TiledHloComputation& symbolic,
    const TiledHloInstruction& symbolic_dot, const HloInstruction* dot,
    int64_t root_rank, absl::Span<const int64_t> dim_id_to_root_pos,
    absl::Span<const int64_t> mn_tile_sizes, int64_t block_k) {
  constexpr size_t kMaxFreePositionsWhenPaired = 8;

  struct NonUnitMn {
    int64_t dot_dim_idx;
    int64_t target_size;
  };
  const int64_t dot_rank = dot->shape().dimensions().size();
  llvm::SmallVector<NonUnitMn, 2> non_unit_mn;
  for (int64_t k = 0; k < static_cast<int64_t>(mn_tile_sizes.size()); ++k) {
    if (mn_tile_sizes[k] != 1) {
      non_unit_mn.push_back(
          {dot_rank - static_cast<int64_t>(mn_tile_sizes.size()) + k,
           mn_tile_sizes[k]});
    }
  }
  if (non_unit_mn.empty()) {
    return {SparseParallelPlacement{}};
  }

  const TilingSpace& sym_space = symbolic.tiling_space();
  const int64_t num_dims = sym_space.num_dimensions();
  const auto& constraints = sym_space.tile_constraints();
  if (constraints.unsatisfiable) {
    return {};
  }

  // Maps referenced `TilingSpace` variables (both tile ID `d_i` and tile size
  // `s_i`) back to root parallel dimension positions.
  auto collect_referenced_root_positions =
      [&](const llvm::DenseSet<VariableID>& vars) {
        llvm::SmallVector<int64_t, 4> positions;
        for (VariableID v : vars) {
          int64_t dim_id = -1;
          if (v >= 0 && v < num_dims) {
            dim_id = v;
          } else if (v >= num_dims && v < 2 * num_dims) {
            dim_id = v - num_dims;
          }
          if (dim_id >= 0 &&
              dim_id < static_cast<int64_t>(dim_id_to_root_pos.size()) &&
              dim_id_to_root_pos[dim_id] >= 0) {
            int64_t pos = dim_id_to_root_pos[dim_id];
            if (!absl::c_linear_search(positions, pos)) {
              positions.push_back(pos);
            }
          }
        }
        absl::c_sort(positions);
        return positions;
      };

  llvm::DenseSet<VariableID> constraint_vars;
  llvm::DenseSet<SymbolicExpr> constraint_visited;
  for (const auto& [expr, interval] : symbolic_dot.tile().constraints()) {
    (void)interval;
    expr.GetUsedVariables(constraint_vars, constraint_visited);
  }

  llvm::ArrayRef<DimTile> dot_dims = symbolic_dot.tile().dim_tiles();
  llvm::SmallVector<bool, 16> referenced_by_dot(root_rank, false);
  for (int64_t pos : collect_referenced_root_positions(constraint_vars)) {
    referenced_by_dot[pos] = true;
  }
  {
    llvm::DenseSet<VariableID> all_dot_vars;
    llvm::DenseSet<SymbolicExpr> visited;
    for (const DimTile& dt : dot_dims) {
      dt.size.GetUsedVariables(all_dot_vars, visited);
    }
    for (int64_t pos : collect_referenced_root_positions(all_dot_vars)) {
      referenced_by_dot[pos] = true;
    }
  }

  // Unreferenced root positions (e.g. introduced by an epilogue broadcast), in
  // descending order so lexicographically smallest placements come first.
  std::vector<int64_t> free_positions;
  for (int64_t pos = root_rank - 1; pos >= 0; --pos) {
    if (!referenced_by_dot[pos]) {
      free_positions.push_back(pos);
    }
  }

  // Evaluate symbolic sizes at unit parallel tile sizes (with `block_k` on dot
  // sequential dims) to detect dot dimensions whose tile size already equals
  // `target_size` (e.g. a full dimension tile from an epilogue reduction).
  llvm::SmallVector<int64_t, 32> unit_vars(
      2 * num_dims + sym_space.num_rt_vars(), 0);
  for (const TilingSpace::DimensionInfo& dim : sym_space.dimensions()) {
    unit_vars[num_dims + dim.id.value()] =
        (dim.type == TilingSpace::DimensionSemantics::kSequential &&
         dim.hlo == dot)
            ? block_k
            : 1;
  }

  llvm::SmallVector<bool, 16> is_unit_only_pos(root_rank, false);
  for (int64_t dim_id : constraints.unit_only_dims) {
    if (dim_id >= 0 &&
        dim_id < static_cast<int64_t>(dim_id_to_root_pos.size()) &&
        dim_id_to_root_pos[dim_id] >= 0) {
      is_unit_only_pos[dim_id_to_root_pos[dim_id]] = true;
    }
  }
  llvm::SmallVector<llvm::SmallVector<const TilingSpace::ExpandConstraint*, 1>,
                    16>
      expand_by_pos(root_rank);
  for (const TilingSpace::ExpandConstraint& ec :
       constraints.expand_constraints) {
    if (ec.dim_id >= 0 &&
        ec.dim_id < static_cast<int64_t>(dim_id_to_root_pos.size()) &&
        dim_id_to_root_pos[ec.dim_id] >= 0) {
      expand_by_pos[dim_id_to_root_pos[ec.dim_id]].push_back(&ec);
    }
  }

  // Pre-filter positions ruled out by unary reshape constraints; full collapse
  // constraints (including strided trailing unit slots and sequential `block_k`
  // slots) are verified via `FlatTileConstraints::IsSatisfiedBy` before
  // concrete tiling.
  auto position_allowed_for_size = [&](int64_t pos, int64_t target_size) {
    if (is_unit_only_pos[pos]) {
      return false;
    }
    for (const TilingSpace::ExpandConstraint* ec : expand_by_pos[pos]) {
      if (!ec->IsSatisfiedBy(target_size)) {
        return false;
      }
    }
    return true;
  };

  llvm::SmallVector<std::vector<int64_t>, 2> candidate_positions(
      non_unit_mn.size());
  for (size_t j = 0; j < non_unit_mn.size(); ++j) {
    const NonUnitMn& entry = non_unit_mn[j];
    if (entry.dot_dim_idx < 0 ||
        entry.dot_dim_idx >= static_cast<int64_t>(dot_dims.size())) {
      return {};
    }

    llvm::DenseSet<VariableID> vars = constraint_vars;
    dot_dims[entry.dot_dim_idx].size.GetUsedVariables(vars);
    for (int64_t pos : collect_referenced_root_positions(vars)) {
      if (position_allowed_for_size(pos, entry.target_size)) {
        candidate_positions[j].push_back(pos);
      }
    }

    if (dot_dims[entry.dot_dim_idx].size.Evaluate(unit_vars) ==
        entry.target_size) {
      size_t added_free = 0;
      const size_t free_cap = non_unit_mn.size() == 2
                                  ? kMaxFreePositionsWhenPaired
                                  : free_positions.size();
      for (int64_t pos : free_positions) {
        if (added_free >= free_cap) {
          break;
        }
        if (position_allowed_for_size(pos, entry.target_size) &&
            !absl::c_linear_search(candidate_positions[j], pos)) {
          candidate_positions[j].push_back(pos);
          ++added_free;
        }
      }
    }
    if (candidate_positions[j].empty()) {
      return {};
    }
  }

  std::vector<SparseParallelPlacement> placements;
  if (non_unit_mn.size() == 1) {
    placements.reserve(candidate_positions[0].size());
    for (int64_t p0 : candidate_positions[0]) {
      placements.push_back({{{p0, non_unit_mn[0].target_size}}});
    }
  } else {
    placements.reserve(candidate_positions[0].size() *
                       candidate_positions[1].size());
    for (int64_t p0 : candidate_positions[0]) {
      for (int64_t p1 : candidate_positions[1]) {
        if (p0 == p1) {
          continue;
        }
        SparseParallelPlacement placement;
        if (p0 < p1) {
          placement.entries = {{p0, non_unit_mn[0].target_size},
                               {p1, non_unit_mn[1].target_size}};
        } else {
          placement.entries = {{p1, non_unit_mn[1].target_size},
                               {p0, non_unit_mn[0].target_size}};
        }
        placements.push_back(std::move(placement));
      }
    }
  }

  absl::c_sort(placements, SparsePlacementLexLess);
  placements.erase(std::unique(placements.begin(), placements.end()),
                   placements.end());
  return placements;
}

}  // namespace

absl::StatusOr<bool> ConvertTritonGemmConfig::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  auto call_graph = CallGraph::Build(module, execution_threads);
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    ConvertTritonGemmConfigVisitor visitor(mlir_context_, device_description_);
    ABSL_RETURN_IF_ERROR(computation->Accept(&visitor));
    changed |= visitor.changed();
  }
  return changed;
}

// Finds the block-level parameters using the experimental TilingSpace
// propagation framework.
absl::StatusOr<BlockLevelParameters> FindBlockLevelParameters(
    const HloFusionAdaptor& fusion_adaptor, const HloInstruction* dot,
    const TritonGemmConfig& config, MLIRContext* mlir_context,
    const se::DeviceDescription& device_description) {
  // Map `block_m` and `block_n` to their corresponding output dimensions at the
  // fusion root by inspecting the symbolic tile propagated to `dot` (with a
  // bounded permutation fallback if symbolic tiling fails), then verify that
  // concrete backward tile propagation satisfies all constraints and yields
  // `[1, ..., 1, block_m, block_n]` at `dot`. `block_m` (`block_n`) is omitted
  // if the LHS (RHS) has no non-contracting dimension.
  // TODO(b/515334583): when supported, we can propagate tile from the dot
  // directly, avoiding the need to map through output tiles.
  using DimensionSemantics = TilingSpace::DimensionSemantics;
  using DimensionInfo = TilingSpace::DimensionInfo;

  // An operand without non-contracting dimensions (vector-matrix product) has
  // no M (or N) tile.
  ABSL_ASSIGN_OR_RETURN(auto operands_dims, DotOperandDims::FromDot(dot));
  llvm::SmallVector<int64_t, 2> mn_tile_sizes;
  if (operands_dims[0].Rank(DotOperandDims::kNonContracting) > 0) {
    mn_tile_sizes.push_back(config.block_m);
  }
  if (operands_dims[1].Rank(DotOperandDims::kNonContracting) > 0) {
    mn_tile_sizes.push_back(config.block_n);
  }
  auto with_leading_ones = [&](int64_t rank) {
    llvm::SmallVector<int64_t> tile_sizes(rank - mn_tile_sizes.size(), 1);
    tile_sizes.append(mn_tile_sizes);
    return tile_sizes;
  };

  llvm::SmallVector<int64_t> expected_dot_tile_sizes =
      with_leading_ones(dot->shape().dimensions().size());
  if (fusion_adaptor.GetRoots().size() != 1) {
    return absl::InternalError(
        absl::StrCat("Expected fusion to have a single root, got ",
                     fusion_adaptor.GetRoots().size()));
  }
  int64_t root_rank = fusion_adaptor.GetRoots()[0].shape().dimensions().size();
  if (root_rank < static_cast<int64_t>(mn_tile_sizes.size())) {
    return absl::InternalError(
        absl::StrCat("Expected computation root shape to have rank >= ",
                     mn_tile_sizes.size(), ", got ", root_rank));
  }

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<TilingSpace> base_ts,
                        TilingSpace::Create(fusion_adaptor, mlir_context));
  const llvm::SmallVector<DimensionInfo, 4> base_dims = base_ts->dimensions();
  llvm::SmallVector<int64_t, 16> dim_id_to_root_pos(base_ts->num_dimensions(),
                                                    -1);
  size_t num_non_replica_dims = 0;
  for (const DimensionInfo& dim : base_dims) {
    if (dim.type != DimensionSemantics::kReplica) {
      ++num_non_replica_dims;
    }
    if (dim.type == DimensionSemantics::kParallel) {
      if (dim.dim_position < 0 || dim.dim_position >= root_rank) {
        return absl::InternalError("Parallel dimension position out of bounds");
      }
      dim_id_to_root_pos[dim.id.value()] = dim.dim_position;
    }
  }

  const TilingSpace::FlatTileConstraints* symbolic_constraints = nullptr;
  llvm::SmallVector<int64_t> tile_sizes;
  tile_sizes.reserve(num_non_replica_dims);
  auto try_candidate = [&](absl::Span<const int64_t> parallel_tile_sizes)
      -> std::optional<BlockLevelParameters> {
    tile_sizes.clear();
    for (const DimensionInfo& dim : base_dims) {
      if (dim.type == DimensionSemantics::kReplica) {
        continue;
      }
      if (dim.type == DimensionSemantics::kParallel) {
        tile_sizes.push_back(parallel_tile_sizes[dim.dim_position]);
      } else if (dim.type == DimensionSemantics::kSequential &&
                 dim.hlo == dot) {
        tile_sizes.push_back(config.block_k);
      } else {
        tile_sizes.push_back(1);
      }
    }
    if (symbolic_constraints != nullptr &&
        !symbolic_constraints->IsSatisfiedBy(*base_ts, tile_sizes,
                                             /*pad_to_power_of_two=*/false)) {
      VLOG(8) << "Skipping output tile sizes "
              << absl::StrJoin(parallel_tile_sizes, ",")
              << " due to symbolic reshape constraints.";
      return std::nullopt;
    }
    std::unique_ptr<TilingSpace> ts = base_ts->Clone();
    absl::Status assign_status = ts->AssignTileSizes(tile_sizes);
    if (!assign_status.ok()) {
      VLOG(8) << "Skipping output tile sizes "
              << absl::StrJoin(parallel_tile_sizes, ",")
              << " as tiling assignment failed: " << assign_status.message();
      return std::nullopt;
    }
    absl::StatusOr<TiledHloComputation> tiled_computation =
        TiledHloComputation::Tile(fusion_adaptor, std::move(ts));
    if (!tiled_computation.ok()) {
      VLOG(8) << "Failed to tile the computation with output tile sizes "
              << absl::StrJoin(parallel_tile_sizes, ",")
              << " with error: " << tiled_computation.status().message();
      return std::nullopt;
    }

    Decision verification_status =
        VerifyTritonConstraints(*tiled_computation, device_description);
    if (!verification_status) {
      VLOG(8) << "Candidate tiling violates Triton constraints: "
              << verification_status.Explain();
      return std::nullopt;
    }
    absl::Span<const TiledHloInstruction* const> instructions =
        tiled_computation->instructions();
    auto tiled_dot = absl::c_find_if(
        instructions, [&](const auto* tiled) { return tiled->hlo() == dot; });
    CHECK(tiled_dot != instructions.end())
        << "Dot tiled instruction not found in tiled computation";
    absl::StatusOr<llvm::SmallVector<int64_t>> static_tile_sizes =
        (*tiled_dot)->tile().GetStaticTileSizes();
    if (!static_tile_sizes.ok()) {
      VLOG(8) << "Failed to get static tile sizes for dot instruction "
              << dot->ToString()
              << " with error: " << static_tile_sizes.status().message();
      return std::nullopt;
    }

    if (*static_tile_sizes != expected_dot_tile_sizes) {
      VLOG(8) << "Skipping output tile sizes "
              << absl::StrJoin(parallel_tile_sizes, ",")
              << " as they don't produce expected dot tile sizes "
              << absl::StrJoin(expected_dot_tile_sizes, ",");
      return std::nullopt;
    }

    BlockLevelParameters params;
    params.output_tile_sizes = {std::vector<int64_t>(
        parallel_tile_sizes.begin(), parallel_tile_sizes.end())};
    params.num_warps = config.num_warps;
    params.num_ctas = config.num_ctas;
    params.num_stages = config.num_stages;
    params.is_tma_allowed = config.is_tma_allowed;
    params.is_warp_specialization_allowed =
        config.is_warp_specialization_allowed;
    params.waves_per_eu = config.waves_per_eu;
    params.mfma_size = config.mfma_size;
    return params;
  };

  absl::StatusOr<TiledHloComputation> symbolic =
      TiledHloComputation::Tile(fusion_adaptor, base_ts->Clone());
  if (symbolic.ok()) {
    symbolic_constraints = &symbolic->tiling_space().tile_constraints();
    absl::Span<const TiledHloInstruction* const> sym_instructions =
        symbolic->instructions();
    auto sym_dot = absl::c_find_if(
        sym_instructions,
        [&](const TiledHloInstruction* inst) { return inst->hlo() == dot; });
    if (sym_dot != sym_instructions.end()) {
      std::vector<SparseParallelPlacement> placements =
          CollectSymbolicDotPlacements(*symbolic, **sym_dot, dot, root_rank,
                                       dim_id_to_root_pos, mn_tile_sizes,
                                       config.block_k);
      llvm::SmallVector<int64_t> parallel_tile_sizes(root_rank, 1);
      for (const SparseParallelPlacement& placement : placements) {
        for (const auto& [pos, size] : placement.entries) {
          parallel_tile_sizes[pos] = size;
        }
        std::optional<BlockLevelParameters> result =
            try_candidate(parallel_tile_sizes);
        for (const auto& [pos, size] : placement.entries) {
          (void)size;
          parallel_tile_sizes[pos] = 1;
        }
        if (result.has_value()) {
          return std::move(*result);
        }
      }
      return absl::InternalError(
          "Couldn't find output tile sizes that satisfy TilingSpace "
          "constraints");
    }
  }

  // Fallback when symbolic tiling fails or `dot` is only nested in a sub-region
  // (capped to avoid quadratic blowup on high-rank fusions).
  constexpr int64_t kMaxFallbackPermutations = 256;
  llvm::SmallVector<int64_t> parallel_tile_sizes = with_leading_ones(root_rank);
  absl::c_sort(parallel_tile_sizes);
  int64_t attempts = 0;
  do {
    if (std::optional<BlockLevelParameters> result =
            try_candidate(parallel_tile_sizes);
        result.has_value()) {
      return std::move(*result);
    }
  } while (++attempts < kMaxFallbackPermutations &&
           absl::c_next_permutation(parallel_tile_sizes));

  return absl::InternalError(
      "Couldn't find output tile sizes that satisfy TilingSpace constraints");
}

absl::StatusOr<BlockLevelParameters> FindBlockLevelParameters(
    const HloInstruction* dot, const TritonGemmConfig& config,
    MLIRContext* mlir_context,
    const se::DeviceDescription& device_description) {
  ABSL_RETURN_IF_ERROR(IsDot(*dot));
  // This logic only works for a very narrow subset of fusions: dot is the only
  // instruction that have a contracting dimension and all tile sizes except
  // m, n, and k are 1.
  const HloComputation* computation = dot->parent();
  return FindBlockLevelParameters(
      *HloFusionAdaptor::ForComputation(computation), dot, config, mlir_context,
      device_description);
}

}  // namespace xla::gpu
